#include "stratum/editor/scene_sync.hpp"

#include "stratum/animation/gltf_skin.hpp"
#include "stratum/audio/audio_stream.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scripting/script_host.hpp"
#include "stratum/scripting/script_vm.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <fstream>
#include <sstream>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stratum::editor {

namespace {

struct TempFileGuard {
    std::filesystem::path path;
    bool armed = true;

    explicit TempFileGuard(std::filesystem::path p) : path(std::move(p)) {}
    ~TempFileGuard() {
        if (armed && !path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
    TempFileGuard(const TempFileGuard&) = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;

    void release() noexcept { armed = false; }
};

Result<std::string> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError, "Unable to open file: " + path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::filesystem::path resolve_uri_path(std::string_view uri,
                                       const std::filesystem::path& base_dir,
                                       const assets::AssetDatabase* db = nullptr) {
    if (uri.starts_with("asset://") && db) {
        if (auto resolved = db->resolve_uri(uri, base_dir)) {
            return *resolved;
        }
    }
    std::string_view raw = uri;
    if (raw.starts_with("file://")) {
        raw.remove_prefix(7);
    }
    std::filesystem::path p(raw);
    if (p.is_relative() && !base_dir.empty()) {
        p = base_dir / p;
    }
    return p;
}

// Dry-validates optional subsystem payloads (glTF skins, WAV/synth audio, .stscript VM
// compilation, native .so module loadability) during standalone LiveSceneSync staging.
Status validate_document_subsystems(const scene::SceneDocument& doc,
                                    const std::filesystem::path& base_dir,
                                    const assets::AssetDatabase* db = nullptr) {
    std::unordered_set<std::string> seen_skels;
    std::unordered_set<std::string> seen_audio;
    std::unordered_map<std::string, bool> seen_scripts;

    auto is_native_script = [](std::string_view kind, const std::filesystem::path& p) noexcept {
        if (kind == "vm" || kind == "script" || kind == "stscript") {
            return false;
        }
        return kind == "module" || kind == "native" || p.extension() == ".so";
    };

    for (const scene::SceneEntity& se : doc.entities) {
        if (se.skeleton && seen_skels.insert(se.skeleton->uri).second) {
            const std::filesystem::path p = resolve_uri_path(se.skeleton->uri, base_dir, db);
            auto sk_res = animation::load_gltf_skinned(p);
            if (!sk_res) {
                return std::unexpected(sk_res.error());
            }
        }

        if (se.audio) {
            const std::string key = (se.audio->streamed ? "S:" : "C:") + se.audio->uri;
            if (seen_audio.insert(key).second) {
                if (se.audio->streamed) {
                    const std::filesystem::path p = resolve_uri_path(se.audio->uri, base_dir, db);
                    audio::StreamingAudioSource probe;
                    if (auto st = probe.open(p); !st) {
                        return st;
                    }
                    probe.close();
                } else {
                    const std::string audio_uri = se.audio->uri.starts_with("asset://")
                        ? resolve_uri_path(se.audio->uri, base_dir, db).string()
                        : se.audio->uri;
                    auto clip_res = audio::load_audio_clip(audio_uri, base_dir);
                    if (!clip_res) {
                        return std::unexpected(clip_res.error());
                    }
                }
            }
        }

        if (se.script) {
            const std::filesystem::path p = resolve_uri_path(se.script->uri, base_dir, db);
            const bool is_module = is_native_script(se.script->kind, p);
            auto [it, inserted] = seen_scripts.emplace(se.script->uri, is_module);
            if (!inserted) {
                if (it->second != is_module) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Conflicting script kinds (vm vs module) for URI: " + se.script->uri));
                }
            } else if (is_module) {
                StratumScriptHostApi probe_api{};
                probe_api.abi_version = STRATUM_SCRIPT_ABI_VERSION;
                scripting::ScriptModuleHost probe;
                if (auto st = probe.load(p, &probe_api, nullptr); !st) {
                    return st;
                }
                probe.unload();
            } else {
                auto prog_res = scripting::ScriptVm::compile_file(p);
                if (!prog_res) {
                    return std::unexpected(prog_res.error());
                }
            }
        }
    }

    return {};
}

} // namespace

void LiveSceneSync::reset() noexcept {
    asset_db_ = nullptr;
    bound_path_.clear();
    last_mtime_ = {};
    has_mtime_ = false;
    last_written_hash_ = 0;
    last_loaded_hash_ = 0;
    last_failed_hash_ = 0;
    last_error_.clear();
    dirty_ = false;
}

// Computes a composite content hash across a .stscene file AND every transitively
// referenced .stprefab file (tolerant of partial/broken prefab writes so editing a broken
// prefab still changes the hash for anti-thrash & recovery!).
uint64_t compute_scene_tree_hash(const std::filesystem::path& scene_path,
                                 const std::string& scene_bytes,
                                 const assets::AssetDatabase* db) {
    uint64_t h = fnv1a_64(scene_bytes);
    auto parsed = scene::parse_stscene(scene_bytes);
    if (!parsed || parsed->prefab_instances.empty()) {
        return h;
    }

    const std::filesystem::path base_dir = scene_path.parent_path();
    std::unordered_set<std::string> visited;
    std::vector<std::filesystem::path> stack;

    auto push_uri = [&](std::string_view uri, const std::filesystem::path& cur_dir) {
        if (uri.empty()) return;
        const std::filesystem::path p = resolve_uri_path(uri, cur_dir, db);
        std::error_code ec;
        const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
        const std::filesystem::path eff = ec ? p.lexically_normal() : canon;
        if (visited.insert(eff.generic_string()).second) {
            stack.push_back(eff);
        }
    };

    for (const scene::ScenePrefabInstance& pi : parsed->prefab_instances) {
        push_uri(pi.prefab_uri, base_dir);
    }

    std::vector<std::pair<std::string, std::string>> prefab_payloads;
    while (!stack.empty()) {
        const std::filesystem::path cur = std::move(stack.back());
        stack.pop_back();
        const std::string key = cur.generic_string();
        if (auto pbytes = read_file_bytes(cur)) {
            prefab_payloads.emplace_back(key, *pbytes);
            if (auto pdoc = scene::parse_stprefab(*pbytes)) {
                const std::filesystem::path pdir = cur.parent_path();
                if (!pdoc->base_uri.empty()) {
                    push_uri(pdoc->base_uri, pdir);
                }
                for (const scene::ScenePrefabInstance& npi : pdoc->prefab_instances) {
                    push_uri(npi.prefab_uri, pdir);
                }
            }
        } else {
            prefab_payloads.emplace_back(key, "<missing>");
        }
    }

    std::sort(prefab_payloads.begin(), prefab_payloads.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [k, bytes] : prefab_payloads) {
        h = hash_bytes(k.data(), k.size(), h);
        h = hash_bytes(bytes.data(), bytes.size(), h);
    }
    return h;
}

Status LiveSceneSync::bind_file(const std::filesystem::path& path) {
    const assets::AssetDatabase* preserved_db = asset_db_;
    reset();
    asset_db_ = preserved_db;
    bound_path_ = path;
    if (path.empty()) {
        return {};
    }

    std::error_code ec;
    if (std::filesystem::exists(path, ec)) {
        last_mtime_ = std::filesystem::last_write_time(path, ec);
        has_mtime_ = !ec;
        if (auto bytes = read_file_bytes(path)) {
            const uint64_t h = compute_scene_tree_hash(path, *bytes, asset_db_);
            last_loaded_hash_ = h;
            last_written_hash_ = h;
        }
    }
    return {};
}

Status LiveSceneSync::save_atomic(const std::filesystem::path& path,
                                  const scene::SceneDocument& doc) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty path for save_atomic"));
    }

    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to create directory: " + ec.message()));
        }
    }

    const std::string text = scene::format_stscene(doc);

    static std::atomic<uint64_t> s_tmp_counter{0};
    const uint64_t seq = s_tmp_counter.fetch_add(1, std::memory_order_relaxed);
    const long pid = static_cast<long>(::getpid());

    std::filesystem::path tmp_path = path;
    tmp_path += std::format(".{}.{}.tmp", pid, seq);
    TempFileGuard tmp_guard(tmp_path);

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to open temp scene file: " + tmp_path.string()));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed writing temp scene file: " + tmp_path.string()));
        }
    }

    std::error_code ren_ec;
    std::filesystem::rename(tmp_path, path, ren_ec);
    if (ren_ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Atomic rename failed: " + ren_ec.message()));
    }
    tmp_guard.release();

    // Clean explicit save supersedes any crash-recovery autosave sidecar
    remove_autosave(path);

    const uint64_t hash = compute_scene_tree_hash(path, text, asset_db_);
    bound_path_ = path;
    last_written_hash_ = hash;
    last_loaded_hash_ = hash;
    last_failed_hash_ = 0;
    last_error_.clear();
    dirty_ = false;
    std::error_code mtime_ec;
    last_mtime_ = std::filesystem::last_write_time(path, mtime_ec);
    has_mtime_ = !mtime_ec;
    return {};
}

std::filesystem::path LiveSceneSync::autosave_path_for(const std::filesystem::path& scene_path) {
    if (scene_path.empty()) {
        return {};
    }
    std::filesystem::path p = scene_path;
    p += ".autosave";
    return p;
}

Status LiveSceneSync::write_autosave(const std::filesystem::path& scene_path,
                                     const scene::SceneDocument& doc) {
    const std::filesystem::path auto_path = autosave_path_for(scene_path);
    if (auto_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty scene path for autosave"));
    }
    if (auto vst = scene::validate_scene(doc); !vst) {
        return vst;
    }

    if (auto_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(auto_path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to create directory for autosave: " + ec.message()));
        }
    }

    const std::string text = scene::format_stscene(doc);
    static std::atomic<uint64_t> s_auto_tmp_seq{0};
    const uint64_t seq = s_auto_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path tmp_path = auto_path;
    tmp_path += std::format(".{}.{}.tmp", static_cast<long>(::getpid()), seq);
    TempFileGuard tmp_guard(tmp_path);

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to open temp autosave file: " + tmp_path.string()));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed writing temp autosave file: " + tmp_path.string()));
        }
    }

    std::error_code ren_ec;
    std::filesystem::rename(tmp_path, auto_path, ren_ec);
    if (ren_ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Atomic autosave rename failed: " + ren_ec.message()));
    }
    tmp_guard.release();
    return {};
}

void LiveSceneSync::remove_autosave(const std::filesystem::path& scene_path) noexcept {
    const std::filesystem::path auto_path = autosave_path_for(scene_path);
    if (auto_path.empty()) {
        return;
    }
    std::error_code ec;
    std::filesystem::remove(auto_path, ec);
}

Result<std::optional<scene::SceneDocument>> LiveSceneSync::detect_pending_autosave(
    const std::filesystem::path& scene_path) {
    const std::filesystem::path auto_path = autosave_path_for(scene_path);
    if (auto_path.empty()) {
        return std::optional<scene::SceneDocument>{};
    }

    std::error_code ec;
    if (!std::filesystem::exists(auto_path, ec) || ec) {
        return std::optional<scene::SceneDocument>{};
    }

    auto auto_bytes = read_file_bytes(auto_path);
    if (!auto_bytes || auto_bytes->empty()) {
        return std::optional<scene::SceneDocument>{};
    }

    auto parsed = scene::parse_stscene(*auto_bytes);
    if (!parsed) {
        return std::optional<scene::SceneDocument>{};
    }
    if (auto mst = scene::migrate_scene_document(*parsed); !mst) {
        return std::optional<scene::SceneDocument>{};
    }
    if (auto vst = scene::validate_scene(*parsed); !vst) {
        return std::optional<scene::SceneDocument>{};
    }

    // Compare against on-disk scene (migrated): if identical, delete redundant autosave and report none.
    if (std::filesystem::exists(scene_path, ec) && !ec) {
        if (auto disk_bytes = read_file_bytes(scene_path)) {
            if (auto disk_doc = scene::parse_stscene(*disk_bytes)) {
                (void)scene::migrate_scene_document(*disk_doc);
                if (*disk_doc == *parsed) {
                    remove_autosave(scene_path);
                    return std::optional<scene::SceneDocument>{};
                }
            } else if (*disk_bytes == *auto_bytes) {
                remove_autosave(scene_path);
                return std::optional<scene::SceneDocument>{};
            }
        }
    }

    return std::optional<scene::SceneDocument>{std::move(*parsed)};
}

Vec3 LiveSceneSync::quat_to_euler_xyz_deg(Quat q) noexcept {
    q = q.normalized();
    const float xx = q.x * q.x;
    const float yy = q.y * q.y;
    const float zz = q.z * q.z;

    const float sin_y = std::clamp(2.0f * (q.w * q.y - q.x * q.z), -1.0f, 1.0f);
    const float ry = std::asin(sin_y);
    float rx = 0.0f;
    float rz = 0.0f;

    if (std::abs(std::cos(ry)) > 1e-4f) {
        rx = std::atan2(2.0f * (q.y * q.z + q.w * q.x), 1.0f - 2.0f * (xx + yy));
        rz = std::atan2(2.0f * (q.x * q.y + q.w * q.z), 1.0f - 2.0f * (yy + zz));
    } else {
        rx = std::atan2(-2.0f * (q.y * q.z - q.w * q.x), 1.0f - 2.0f * (xx + zz));
        rz = 0.0f;
    }

    return Vec3(degrees(rx), degrees(ry), degrees(rz));
}

void LiveSceneSync::sync_ecs_transform_to_doc(const ecs::World& world,
                                              ecs::Entity entity,
                                              scene::SceneEntity& out_doc_entity) noexcept {
    if (!world.is_alive(entity)) {
        return;
    }
    if (const auto* tf = world.get<ecs::TransformComponent>(entity)) {
        out_doc_entity.pos = tf->position;
        out_doc_entity.rot = quat_to_euler_xyz_deg(tf->rotation).to_float3();
        out_doc_entity.scale = tf->scale;
    }
}

Status LiveSceneSync::sync_doc_entity_to_ecs(const scene::SceneEntity& doc_entity,
                                             ecs::World& world,
                                             assets::AssetRegistry& assets,
                                             ecs::Entity entity,
                                             const std::filesystem::path& base_dir) {
    if (!world.is_alive(entity)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Target ECS entity is not alive"));
    }

    auto resolved = scene::StagedScene::resolve_single_entity_assets(doc_entity, assets, base_dir);
    if (!resolved) {
        return std::unexpected(resolved.error());
    }

    scene::StagedScene::apply_entity_components(doc_entity, *resolved, world, entity, nullptr);
    return {};
}

Status LiveSceneSync::add_entity(scene::SceneDocument& doc,
                                 ecs::World& world,
                                 assets::AssetRegistry& assets,
                                 scene::EntityMap& entity_map,
                                 const scene::SceneEntity& entity_desc,
                                 const std::filesystem::path& base_dir) {
    scene::SceneDocument candidate = doc;
    candidate.entities.push_back(entity_desc);
    if (auto st = scene::validate_scene(candidate); !st) {
        return st;
    }

    auto resolved = scene::StagedScene::resolve_single_entity_assets(entity_desc, assets, base_dir);
    if (!resolved) {
        return std::unexpected(resolved.error());
    }

    const ecs::Entity e = world.create_entity();
    scene::StagedScene::apply_entity_components(entity_desc, *resolved, world, e, &entity_map);

    doc = std::move(candidate);
    entity_map.entities.emplace(entity_desc.name, e);

    if (!entity_desc.parent.empty()) {
        auto pit = entity_map.entities.find(entity_desc.parent);
        if (pit != entity_map.entities.end() && world.is_alive(pit->second)) {
            ecs::attach_child(world, e, pit->second);
        }
    }

    ecs::propagate_transforms(world);
    return {};
}

Status LiveSceneSync::remove_entity(scene::SceneDocument& doc,
                                    ecs::World& world,
                                    scene::EntityMap& entity_map,
                                    std::string_view name) {
    auto it = std::find_if(doc.entities.begin(), doc.entities.end(),
                           [&](const scene::SceneEntity& e) { return e.name == name; });
    if (it == doc.entities.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Entity not found in scene: " + std::string(name)));
    }

    for (scene::SceneEntity& se : doc.entities) {
        if (se.parent == name) {
            se.parent.clear();
        }
    }
    doc.entities.erase(it);

    if (auto eit = entity_map.entities.find(std::string(name)); eit != entity_map.entities.end()) {
        if (world.is_alive(eit->second)) {
            ecs::unlink_hierarchy(world, eit->second);
            world.destroy_entity(eit->second);
        }
        entity_map.entities.erase(eit);
    }

    ecs::propagate_transforms(world);
    return {};
}

Status LiveSceneSync::reparent_entity(scene::SceneDocument& doc,
                                      ecs::World& world,
                                      scene::EntityMap& entity_map,
                                      std::string_view child_name,
                                      std::string_view new_parent_name) {
    auto cit = std::find_if(doc.entities.begin(), doc.entities.end(),
                            [&](const scene::SceneEntity& e) { return e.name == child_name; });
    if (cit == doc.entities.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Child entity not found: " + std::string(child_name)));
    }

    scene::SceneDocument candidate = doc;
    for (scene::SceneEntity& se : candidate.entities) {
        if (se.name == child_name) {
            se.parent = std::string(new_parent_name);
            break;
        }
    }
    if (auto st = scene::validate_scene(candidate); !st) {
        return st;
    }

    doc = std::move(candidate);

    auto ec_it = entity_map.entities.find(std::string(child_name));
    if (ec_it != entity_map.entities.end() && world.is_alive(ec_it->second)) {
        ecs::Entity child_ent = ec_it->second;
        if (auto* hc = world.get<ecs::HierarchyComponent>(child_ent)) {
            if (hc->parent.is_valid() && world.is_alive(hc->parent)) {
                if (auto* phc = world.get<ecs::HierarchyComponent>(hc->parent)) {
                    if (phc->first_child == child_ent) {
                        phc->first_child = hc->next_sibling;
                    } else {
                        ecs::Entity cur = phc->first_child;
                        while (cur.is_valid() && world.is_alive(cur)) {
                            auto* chc = world.get<ecs::HierarchyComponent>(cur);
                            if (!chc) break;
                            if (chc->next_sibling == child_ent) {
                                chc->next_sibling = hc->next_sibling;
                                break;
                            }
                            cur = chc->next_sibling;
                        }
                    }
                }
            }
            hc->parent = ecs::Entity::null();
            hc->next_sibling = ecs::Entity::null();
        }

        if (!new_parent_name.empty()) {
            auto ep_it = entity_map.entities.find(std::string(new_parent_name));
            if (ep_it != entity_map.entities.end() && world.is_alive(ep_it->second)) {
                ecs::attach_child(world, child_ent, ep_it->second);
            }
        }
    }

    ecs::propagate_transforms(world);
    return {};
}

Status LiveSceneSync::apply_editor_mutation(scene::SceneDocument& doc,
                                            ecs::World& world,
                                            assets::AssetRegistry& assets,
                                            scene::EntityMap& entity_map,
                                            const std::filesystem::path& scene_path,
                                            const std::filesystem::path& base_dir,
                                            bool save_to_disk) {
    // Phase 1: Stage & validate all assets via StagedScene before mutating ECS state.
    auto staged = scene::StagedScene::stage_document(doc, assets, base_dir, true);
    if (!staged) {
        return std::unexpected(staged.error());
    }
    if (auto sub_st = validate_document_subsystems(staged->expanded_document(), base_dir, assets.asset_database()); !sub_st) {
        staged->rollback();
        return sub_st;
    }

    // Phase 2: Infallible ECS commit for matching existing entities (expanded entities).
    const auto& resolved_list = staged->resolved_entities();
    const auto& expanded_ents = staged->expanded_document().entities;
    for (size_t i = 0; i < expanded_ents.size(); ++i) {
        const scene::SceneEntity& se = expanded_ents[i];
        auto it = entity_map.entities.find(se.name);
        if (it != entity_map.entities.end() && world.is_alive(it->second)) {
            scene::StagedScene::apply_entity_components(
                se, resolved_list[i], world, it->second, nullptr);
        }
    }
    ecs::propagate_transforms(world);
    staged->mark_committed();
    dirty_ = true;

    if (save_to_disk && !scene_path.empty()) {
        return save_atomic(scene_path, doc);
    }
    return {};
}

Result<bool> LiveSceneSync::poll_disk_changes(scene::SceneDocument& doc,
                                              ecs::World& world,
                                              assets::AssetRegistry& assets,
                                              scene::EntityMap& entity_map,
                                              const std::filesystem::path& base_dir) {
    if (bound_path_.empty()) {
        return false;
    }

    std::error_code ec;
    if (!std::filesystem::exists(bound_path_, ec) || ec) {
        return false;
    }

    const auto mtime = std::filesystem::last_write_time(bound_path_, ec);
    if (ec) {
        return false;
    }

    auto bytes_res = read_file_bytes(bound_path_);
    if (!bytes_res || bytes_res->empty()) {
        return false;
    }

    const assets::AssetDatabase* eff_db = assets.asset_database() ? assets.asset_database() : asset_db_;
    const uint64_t file_hash = compute_scene_tree_hash(bound_path_, *bytes_res, eff_db);
    if (file_hash == last_written_hash_ || file_hash == last_loaded_hash_) {
        last_failed_hash_ = 0;
        last_error_.clear();
        last_mtime_ = mtime;
        has_mtime_ = true;
        return false;
    }
    if (last_failed_hash_ != 0 && file_hash == last_failed_hash_) {
        last_mtime_ = mtime;
        has_mtime_ = true;
        return false;
    }

    // Tolerate transient partial writes by ignoring parse/validation errors on disk poll
    auto parsed = scene::parse_stscene(*bytes_res);
    if (!parsed) {
        return false;
    }
    if (auto mst = scene::migrate_scene_document(*parsed); !mst) {
        return false;
    }
    if (auto valid = scene::validate_scene(*parsed); !valid) {
        return false;
    }

    // Phase 1: Stage & validate all prefabs, meshes, 4 PBR texture slots, and subsystem payloads
    // before mutating active doc/world/entity_map.
    auto staged = scene::StagedScene::stage_document(*parsed, assets, base_dir, true);
    if (!staged) {
        last_failed_hash_ = file_hash;
        last_error_ = staged.error().message;
        last_mtime_ = mtime;
        has_mtime_ = true;
        return std::unexpected(staged.error());
    }

    if (auto sub_st = validate_document_subsystems(staged->expanded_document(), base_dir, assets.asset_database()); !sub_st) {
        staged->rollback();
        last_failed_hash_ = file_hash;
        last_error_ = sub_st.error().message;
        last_mtime_ = mtime;
        has_mtime_ = true;
        return std::unexpected(sub_st.error());
    }

    // Phase 2: Infallible in-place reconciliation preserving surviving ecs::Entity handles,
    // hierarchies, and editor camera.
    const scene::ReconcileOptions opts{true, true};
    if (auto st = staged->commit_reconcile(doc, world, entity_map, opts); !st) {
        last_failed_hash_ = file_hash;
        last_error_ = st.error().message;
        return std::unexpected(st.error());
    }

    last_loaded_hash_ = file_hash;
    last_failed_hash_ = 0;
    last_error_.clear();
    last_mtime_ = mtime;
    has_mtime_ = true;
    dirty_ = false;
    return true;
}

Result<bool> LiveSceneSync::poll_disk_changes(runtime::EngineRuntime& runtime,
                                              const scene::ReconcileOptions& opts) {
    if (bound_path_.empty()) {
        return false;
    }

    std::error_code ec;
    if (!std::filesystem::exists(bound_path_, ec) || ec) {
        return false;
    }

    const auto mtime = std::filesystem::last_write_time(bound_path_, ec);
    if (ec) {
        return false;
    }

    auto bytes_res = read_file_bytes(bound_path_);
    if (!bytes_res || bytes_res->empty()) {
        return false;
    }

    const assets::AssetDatabase* eff_db =
        runtime.assets().asset_database() ? runtime.assets().asset_database() : asset_db_;
    const uint64_t file_hash = compute_scene_tree_hash(bound_path_, *bytes_res, eff_db);
    if (file_hash == last_written_hash_ || file_hash == last_loaded_hash_) {
        last_failed_hash_ = 0;
        last_error_.clear();
        last_mtime_ = mtime;
        has_mtime_ = true;
        return false;
    }
    if (last_failed_hash_ != 0 && file_hash == last_failed_hash_) {
        last_mtime_ = mtime;
        has_mtime_ = true;
        return false;
    }

    // Tolerate transient partial writes by ignoring parse/validation errors on disk poll
    auto parsed = scene::parse_stscene(*bytes_res);
    if (!parsed) {
        return false;
    }
    if (auto mst = scene::migrate_scene_document(*parsed); !mst) {
        return false;
    }
    if (auto valid = scene::validate_scene(*parsed); !valid) {
        return false;
    }

    // Full transactional in-place reconciliation through EngineRuntime (stages meshes,
    // all 4 texture slots, skeletons, audio, scripts, and commits preserving surviving
    // entity handles, hierarchies, camera, and VM script state).
    auto st = runtime.load_scene_document_transactional(
        *parsed, bound_path_.parent_path(), runtime::SceneTransitionMode::ReconcileInPlace, opts);
    if (!st) {
        last_failed_hash_ = file_hash;
        last_error_ = st.error().message;
        last_mtime_ = mtime;
        has_mtime_ = true;
        return std::unexpected(st.error());
    }

    last_loaded_hash_ = file_hash;
    last_failed_hash_ = 0;
    last_error_.clear();
    last_mtime_ = mtime;
    has_mtime_ = true;
    dirty_ = false;
    return true;
}

} // namespace stratum::editor
