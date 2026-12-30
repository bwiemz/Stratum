#include "stratum/editor/scene_sync.hpp"

#include "stratum/animation/gltf_skin.hpp"
#include "stratum/audio/audio_stream.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scripting/script_host.hpp"
#include "stratum/scripting/script_vm.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stratum::editor {

namespace {

Result<std::string> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
#if defined(_WIN32)
    for (int attempt = 0; !ifs.is_open() && attempt < 15; ++attempt) {
        std::error_code ec;
        if (!std::filesystem::exists(path, ec) || ec) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ifs.clear();
        ifs.open(path, std::ios::binary);
    }
#endif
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
        if (kind == "vm" || kind == "script" || kind == "stscript" ||
            kind == "blueprint" || kind == "stbp") {
            return false;
        }
        return kind == "module" || kind == "native" ||
               core::os_is_shared_library_extension(p.extension().string());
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
    conflict_disk_hash_ = 0;
    last_error_.clear();
    dirty_ = false;
    has_base_doc_ = false;
    last_poll_merged_ = false;
    disk_base_state_ = SyncDiskBaseState::Unbound;
    base_doc_ = {};
    base_revision_ = {};
    conflict_.clear();
}

static bool sync_paths_match(const std::filesystem::path& a, const std::filesystem::path& b) {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    std::error_code ec_a;
    std::error_code ec_b;
    const std::filesystem::path ca = std::filesystem::weakly_canonical(a, ec_a);
    const std::filesystem::path cb = std::filesystem::weakly_canonical(b, ec_b);
    if (!ec_a && !ec_b) {
        return ca == cb;
    }
    return a.lexically_normal() == b.lexically_normal();
}

// Computes a composite content hash across a .stscene file, every transitively
// referenced .stprefab file, and every file-backed mesh/texture asset referenced by them
// (tolerant of partial/broken writes so editing a broken file or reimporting a GLB texture/mesh
// always changes the hash for live reload & anti-thrash recovery!).
static uint64_t compute_scene_tree_hash(const std::filesystem::path& scene_path,
                                        const std::string& scene_bytes,
                                        const assets::AssetDatabase* db) {
    uint64_t h = fnv1a_64(scene_bytes);
    auto parsed = scene::parse_stscene(scene_bytes);
    if (!parsed) {
        return h;
    }

    const std::filesystem::path base_dir = scene_path.parent_path();
    std::unordered_set<std::string> visited_prefabs;
    std::vector<std::filesystem::path> stack;
    std::unordered_set<std::string> visited_assets;
    std::vector<std::filesystem::path> asset_paths;

    auto push_prefab_uri = [&](std::string_view uri, const std::filesystem::path& cur_dir) {
        if (uri.empty()) return;
        const std::filesystem::path p = resolve_uri_path(uri, cur_dir, db);
        std::error_code ec;
        const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
        const std::filesystem::path eff = ec ? p.lexically_normal() : canon;
        if (visited_prefabs.insert(eff.generic_string()).second) {
            stack.push_back(eff);
        }
    };

    auto push_asset_uri = [&](std::string_view uri, const std::filesystem::path& cur_dir) {
        if (uri.empty() || uri.starts_with("proc://") || uri.starts_with("tex://") ||
            uri.starts_with("audio://") || uri.starts_with("data:")) {
            return;
        }
        const std::filesystem::path p = resolve_uri_path(uri, cur_dir, db);
        std::error_code ec;
        const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
        const std::filesystem::path eff = ec ? p.lexically_normal() : canon;
        if (visited_assets.insert(eff.generic_string()).second) {
            asset_paths.push_back(eff);
        }
    };

    auto collect_entity_assets = [&](const scene::SceneEntity& e, const std::filesystem::path& cur_dir) {
        push_asset_uri(e.mesh, cur_dir);
        if (e.material) {
            push_asset_uri(e.material->albedo_tex, cur_dir);
            push_asset_uri(e.material->normal_tex, cur_dir);
            push_asset_uri(e.material->orm_tex, cur_dir);
            push_asset_uri(e.material->emissive_tex, cur_dir);
        }
    };

    for (const scene::SceneEntity& e : parsed->entities) {
        collect_entity_assets(e, base_dir);
    }
    for (const scene::ScenePrefabInstance& pi : parsed->prefab_instances) {
        push_prefab_uri(pi.prefab_uri, base_dir);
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
                    push_prefab_uri(pdoc->base_uri, pdir);
                }
                for (const scene::SceneEntity& pe : pdoc->entities) {
                    collect_entity_assets(pe, pdir);
                }
                for (const scene::ScenePrefabInstance& npi : pdoc->prefab_instances) {
                    push_prefab_uri(npi.prefab_uri, pdir);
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

    std::sort(asset_paths.begin(), asset_paths.end(),
              [](const auto& a, const auto& b) { return a.generic_string() < b.generic_string(); });
    for (const std::filesystem::path& ap : asset_paths) {
        const std::string k = ap.generic_string();
        h = hash_bytes(k.data(), k.size(), h);
        if (auto ah = assets::hash_file_fnv1a(ap)) {
            const uint64_t hv = *ah;
            h = hash_bytes(&hv, sizeof(hv), h);
        } else {
            constexpr std::string_view kMissing = "<missing>";
            h = hash_bytes(kMissing.data(), kMissing.size(), h);
        }
    }
    return h;
}

Status LiveSceneSync::bind_file(const std::filesystem::path& path) {
    const assets::AssetDatabase* preserved_db = asset_db_;
    const scene::SceneLockOptions preserved_opts = lock_options_;
    reset();
    asset_db_ = preserved_db;
    lock_options_ = preserved_opts;
    bound_path_ = path;
    if (path.empty()) {
        return {};
    }

    std::error_code ec;
    const auto sym_st = std::filesystem::symlink_status(path, ec);
    const bool is_enoent =
        (ec == std::errc::no_such_file_or_directory) ||
        (!ec && sym_st.type() == std::filesystem::file_type::not_found);
    if (ec && !is_enoent) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed inspecting scene path '" + path.string() + "': " + ec.message()));
    }
    const bool exists = !is_enoent;
    if (exists) {
        last_mtime_ = std::filesystem::last_write_time(path, ec);
        has_mtime_ = !ec;
        if (auto bytes = read_file_bytes(path)) {
            const uint64_t h = compute_scene_tree_hash(path, *bytes, asset_db_);
            last_loaded_hash_ = h;
            last_written_hash_ = h;
            if (auto parsed = scene::parse_stscene(*bytes)) {
                if (auto mst = scene::migrate_scene_document(*parsed); mst) {
                    base_revision_ = scene::compute_scene_revision(*parsed);
                    base_doc_ = std::move(*parsed);
                    has_base_doc_ = true;
                    disk_base_state_ = SyncDiskBaseState::KnownRevision;
                }
            }
        }
    } else {
        disk_base_state_ = SyncDiskBaseState::Absent;
    }
    return {};
}

Status LiveSceneSync::bind_new_file(const std::filesystem::path& path,
                                    const scene::SceneDocument& initial_doc) {
    const assets::AssetDatabase* preserved_db = asset_db_;
    const scene::SceneLockOptions preserved_opts = lock_options_;
    reset();
    asset_db_ = preserved_db;
    lock_options_ = preserved_opts;
    bound_path_ = path;
    base_doc_ = initial_doc;
    base_revision_ = scene::SceneRevision{};
    has_base_doc_ = true;
    disk_base_state_ = path.empty() ? SyncDiskBaseState::Unbound : SyncDiskBaseState::Absent;
    return {};
}

Status LiveSceneSync::bind_loaded_document(const std::filesystem::path& path,
                                           const scene::SceneDocument& loaded_doc) {
    const assets::AssetDatabase* preserved_db = asset_db_;
    const scene::SceneLockOptions preserved_opts = lock_options_;
    reset();
    asset_db_ = preserved_db;
    lock_options_ = preserved_opts;
    bound_path_ = path;
    base_doc_ = loaded_doc;
    base_revision_ = scene::compute_scene_revision(loaded_doc);
    has_base_doc_ = true;
    disk_base_state_ = path.empty() ? SyncDiskBaseState::Unbound : SyncDiskBaseState::KnownRevision;

    if (path.empty()) {
        return {};
    }

    std::error_code ec;
    if (std::filesystem::exists(path, ec) && !ec) {
        last_mtime_ = std::filesystem::last_write_time(path, ec);
        has_mtime_ = !ec;
        if (auto bytes = read_file_bytes(path)) {
            if (auto parsed = scene::parse_stscene(*bytes)) {
                if (auto mst = scene::migrate_scene_document(*parsed); mst) {
                    const scene::SceneRevision disk_rev = scene::compute_scene_revision(*parsed);
                    if (disk_rev == base_revision_) {
                        const uint64_t h = compute_scene_tree_hash(path, *bytes, asset_db_);
                        last_loaded_hash_ = h;
                        last_written_hash_ = h;
                    }
                }
            }
        }
    }
    return {};
}

void LiveSceneSync::sync_base_snapshot(const scene::SceneDocument& doc) {
    base_doc_ = doc;
    has_base_doc_ = true;
    if (disk_base_state_ == SyncDiskBaseState::Absent) {
        base_revision_ = scene::SceneRevision{};
    } else {
        base_revision_ = scene::compute_scene_revision(doc);
    }
}

LiveSceneSync::StateSnapshot LiveSceneSync::snapshot_state() const {
    StateSnapshot snap{};
    snap.bound_path = bound_path_;
    snap.last_mtime = last_mtime_;
    snap.has_mtime = has_mtime_;
    snap.last_written_hash = last_written_hash_;
    snap.last_loaded_hash = last_loaded_hash_;
    snap.last_failed_hash = last_failed_hash_;
    snap.conflict_disk_hash = conflict_disk_hash_;
    snap.last_error = last_error_;
    snap.dirty = dirty_;
    snap.has_base_doc = has_base_doc_;
    snap.last_poll_merged = last_poll_merged_;
    snap.disk_base_state = disk_base_state_;
    snap.base_doc = base_doc_;
    snap.base_revision = base_revision_;
    snap.conflict = conflict_;
    return snap;
}

void LiveSceneSync::restore_state(const StateSnapshot& snap) {
    bound_path_ = snap.bound_path;
    last_mtime_ = snap.last_mtime;
    has_mtime_ = snap.has_mtime;
    last_written_hash_ = snap.last_written_hash;
    last_loaded_hash_ = snap.last_loaded_hash;
    last_failed_hash_ = snap.last_failed_hash;
    conflict_disk_hash_ = snap.conflict_disk_hash;
    last_error_ = snap.last_error;
    dirty_ = snap.dirty;
    has_base_doc_ = snap.has_base_doc;
    last_poll_merged_ = snap.last_poll_merged;
    disk_base_state_ = snap.disk_base_state;
    base_doc_ = snap.base_doc;
    base_revision_ = snap.base_revision;
    conflict_ = snap.conflict;
}

void LiveSceneSync::accept_disk_as_base(const scene::SceneDocument& disk_doc,
                                        const std::filesystem::path& path,
                                        bool mark_clean) {
    base_doc_ = disk_doc;
    base_revision_ = scene::compute_scene_revision(disk_doc);
    has_base_doc_ = true;
    disk_base_state_ = SyncDiskBaseState::KnownRevision;
    conflict_.clear();
    conflict_disk_hash_ = 0;
    last_failed_hash_ = 0;
    last_error_.clear();
    last_poll_merged_ = false;
    dirty_ = !mark_clean;

    const std::filesystem::path eff_path = path.empty() ? bound_path_ : path;
    if (!eff_path.empty()) {
        bound_path_ = eff_path;
        if (auto bytes = read_file_bytes(eff_path)) {
            const uint64_t h = compute_scene_tree_hash(eff_path, *bytes, asset_db_);
            last_loaded_hash_ = h;
            if (mark_clean) {
                last_written_hash_ = h;
            }
        }
        std::error_code mtime_ec;
        last_mtime_ = std::filesystem::last_write_time(eff_path, mtime_ec);
        has_mtime_ = !mtime_ec;
    }
}

Status LiveSceneSync::save_atomic(const std::filesystem::path& path,
                                  const scene::SceneDocument& doc) {
    return save_cas(path, doc, true);
}

Status LiveSceneSync::save_cas(const std::filesystem::path& path,
                               const scene::SceneDocument& doc,
                               bool force) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty path for save_atomic"));
    }

    if (!force && conflict_.active) {
        return std::unexpected(make_error(
            ErrorCode::Conflict,
            "Unresolved external scene conflict on '" + path.filename().string() +
            "'; resolve conflict or save with force=true"));
    }

    scene::SceneWriteCondition write_cond = scene::SceneWriteCondition::force_replace();
    if (!force) {
        if (sync_paths_match(bound_path_, path) &&
            disk_base_state_ == SyncDiskBaseState::KnownRevision &&
            base_revision_.valid()) {
            write_cond = scene::SceneWriteCondition::expected(base_revision_.token);
        } else {
            write_cond = scene::SceneWriteCondition::must_be_absent();
        }
    }

    // Hold ONE SceneFileLock across precondition verification, conflict snapshot capture (on mismatch),
    // and durable atomic replace so no external write can slip in between conflict detection and load.
    auto lock_res = scene::SceneFileLock::acquire(path, lock_options_);
    if (!lock_res) {
        last_error_ = lock_res.error().message;
        return std::unexpected(lock_res.error());
    }

    scene::SceneRevision new_rev{};
    scene::SaveConflictInfo conflict_info{};
    std::string written_text;
    if (auto st = scene::save_stscene_atomic_locked(
            *lock_res, path, doc, write_cond, &new_rev, &conflict_info, &written_text); !st) {
        if (st.error().code == ErrorCode::Conflict) {
            const scene::SceneRevision local_rev = scene::compute_scene_revision(doc);
            const std::string eff_base_rev = !conflict_info.expected_revision.empty()
                ? conflict_info.expected_revision
                : (disk_base_state_ == SyncDiskBaseState::Absent ? std::string("<absent>") : base_revision_.token);
            if (auto disk_doc = scene::load_stscene(path)) {
                const scene::SceneRevision disk_rev = scene::compute_scene_revision(*disk_doc);
                scene::SceneMergeResult merge{};
                const bool base_matches_target =
                    has_base_doc_ &&
                    disk_base_state_ != SyncDiskBaseState::Unbound &&
                    sync_paths_match(bound_path_, path);
                if (base_matches_target) {
                    merge = scene::merge_scene_documents(base_doc_, doc, *disk_doc);
                } else if (conflict_info.target_already_exists) {
                    scene::SceneDocument empty_base{};
                    empty_base.schema_version = scene::kCurrentSceneSchemaVersion;
                    empty_base.name = (doc.name == disk_doc->name) ? doc.name : std::string("Untitled");
                    merge = scene::merge_scene_documents(empty_base, doc, *disk_doc);
                } else {
                    merge.merged_doc = doc;
                    merge.conflicts.push_back(scene::SceneMergeConflict{
                        "<scene>", "revision", eff_base_rev, local_rev.token, disk_rev.token});
                }
                conflict_.active = true;
                conflict_.base_revision = eff_base_rev;
                conflict_.local_revision = local_rev.token;
                conflict_.disk_revision = disk_rev.token;
                conflict_.disk_doc = *disk_doc;
                conflict_.merged_doc = std::move(merge.merged_doc);
                conflict_.conflicts = std::move(merge.conflicts);
                if (auto bytes = read_file_bytes(path)) {
                    conflict_disk_hash_ = compute_scene_tree_hash(path, *bytes, asset_db_);
                }
            } else {
                conflict_.active = true;
                conflict_.base_revision = eff_base_rev;
                conflict_.local_revision = local_rev.token;
                conflict_.disk_revision = conflict_info.actual_revision.empty()
                    ? std::string("<missing>")
                    : conflict_info.actual_revision;
                conflict_.disk_doc = {};
                conflict_.merged_doc = doc;
                conflict_.conflicts = {scene::SceneMergeConflict{
                    "<scene>", "disk", eff_base_rev, local_rev.token, conflict_.disk_revision}};
                conflict_disk_hash_ = 0u;
            }
            last_error_ = st.error().message;
        }
        return st;
    }

    // Clean explicit save supersedes any crash-recovery autosave sidecar
    remove_autosave(path);

    const uint64_t hash = compute_scene_tree_hash(path, written_text, asset_db_);
    bound_path_ = path;
    base_doc_ = doc;
    base_revision_ = new_rev;
    has_base_doc_ = true;
    disk_base_state_ = SyncDiskBaseState::KnownRevision;
    last_written_hash_ = hash;
    last_loaded_hash_ = hash;
    last_failed_hash_ = 0;
    conflict_disk_hash_ = 0;
    conflict_.clear();
    last_error_.clear();
    last_poll_merged_ = false;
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

    scene::cleanup_orphaned_scene_temps(scene_path);
    const std::string text = scene::format_stscene(doc);
    if (auto st = core::os_write_file_atomic_durable(auto_path, text, "tmp"); !st) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Atomic autosave write failed: " + st.error().message));
    }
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

    // Phase 1B: If persisting to disk, perform CAS save BEFORE committing ECS changes so
    // any Conflict or lock timeout leaves live ECS world & assets 100% untouched!
    if (save_to_disk && !scene_path.empty()) {
        if (auto save_st = save_cas(scene_path, doc, false); !save_st) {
            staged->rollback();
            return save_st;
        }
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
    if (!save_to_disk || scene_path.empty()) {
        dirty_ = true;
    }
    return {};
}

Result<bool> LiveSceneSync::poll_disk_changes(scene::SceneDocument& doc,
                                              ecs::World& world,
                                              assets::AssetRegistry& assets,
                                              scene::EntityMap& entity_map,
                                              const std::filesystem::path& base_dir) {
    last_poll_merged_ = false;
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
    if (conflict_.active && conflict_disk_hash_ == file_hash) {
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

    const scene::SceneRevision disk_rev = scene::compute_scene_revision(*parsed);
    scene::SceneDocument target_doc = *parsed;
    bool was_merged = false;

    if (dirty_) {
        const scene::SceneRevision local_rev = scene::compute_scene_revision(doc);
        if (local_rev == disk_rev && doc.prefab_instances.empty()) {
            base_doc_ = *parsed;
            base_revision_ = disk_rev;
            has_base_doc_ = true;
            disk_base_state_ = SyncDiskBaseState::KnownRevision;
            last_loaded_hash_ = file_hash;
            last_failed_hash_ = 0;
            conflict_disk_hash_ = 0;
            conflict_.clear();
            last_error_.clear();
            last_mtime_ = mtime;
            has_mtime_ = true;
            dirty_ = false;
            return false;
        }

        scene::SceneMergeResult merge{};
        if (has_base_doc_) {
            merge = scene::merge_scene_documents(base_doc_, doc, *parsed);
            if (!merge.has_conflicts()) {
                if (auto mv = scene::validate_scene(merge.merged_doc); !mv) {
                    merge.conflicts.push_back(scene::SceneMergeConflict{
                        "<scene>", "validation", "", mv.error().message, disk_rev.token});
                }
            }
        } else {
            merge.merged_doc = doc;
            merge.conflicts.push_back(scene::SceneMergeConflict{
                "<scene>", "document", "", local_rev.token, disk_rev.token});
        }

        if (merge.has_conflicts()) {
            conflict_.active = true;
            conflict_.base_revision = (disk_base_state_ == SyncDiskBaseState::Absent)
                ? std::string("<absent>")
                : base_revision_.token;
            conflict_.local_revision = local_rev.token;
            conflict_.disk_revision = disk_rev.token;
            conflict_.disk_doc = *parsed;
            conflict_.merged_doc = std::move(merge.merged_doc);
            conflict_.conflicts = std::move(merge.conflicts);
            conflict_disk_hash_ = file_hash;
            last_mtime_ = mtime;
            has_mtime_ = true;
            last_error_ = std::format(
                "Scene sync conflict ({} conflict{}) between local {} and disk {}",
                conflict_.conflicts.size(),
                conflict_.conflicts.size() == 1u ? "" : "s",
                local_rev.token,
                disk_rev.token);
            return std::unexpected(make_error(ErrorCode::Conflict, last_error_));
        }

        target_doc = std::move(merge.merged_doc);
        was_merged = true;
    }

    // Phase 1: Stage & validate all prefabs, meshes, 4 PBR texture slots, and subsystem payloads
    // before mutating active doc/world/entity_map.
    auto staged = scene::StagedScene::stage_document(target_doc, assets, base_dir, true);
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

    base_doc_ = *parsed;
    base_revision_ = disk_rev;
    has_base_doc_ = true;
    disk_base_state_ = SyncDiskBaseState::KnownRevision;
    last_loaded_hash_ = file_hash;
    last_failed_hash_ = 0;
    conflict_disk_hash_ = 0;
    conflict_.clear();
    last_error_.clear();
    last_mtime_ = mtime;
    has_mtime_ = true;
    last_poll_merged_ = was_merged;
    dirty_ = was_merged ? (scene::compute_scene_revision(doc) != disk_rev) : false;
    return true;
}

Result<bool> LiveSceneSync::poll_disk_changes(runtime::EngineRuntime& runtime,
                                              const scene::ReconcileOptions& opts) {
    last_poll_merged_ = false;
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
    if (conflict_.active && conflict_disk_hash_ == file_hash) {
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

    const scene::SceneRevision disk_rev = scene::compute_scene_revision(*parsed);
    scene::SceneDocument target_doc = *parsed;
    bool was_merged = false;

    if (dirty_) {
        const scene::SceneDocument& local_doc = runtime.scene_doc();
        const scene::SceneRevision local_rev = scene::compute_scene_revision(local_doc);
        if (local_rev == disk_rev && local_doc.prefab_instances.empty()) {
            base_doc_ = *parsed;
            base_revision_ = disk_rev;
            has_base_doc_ = true;
            disk_base_state_ = SyncDiskBaseState::KnownRevision;
            last_loaded_hash_ = file_hash;
            last_failed_hash_ = 0;
            conflict_disk_hash_ = 0;
            conflict_.clear();
            last_error_.clear();
            last_mtime_ = mtime;
            has_mtime_ = true;
            dirty_ = false;
            return false;
        }

        scene::SceneMergeResult merge{};
        if (has_base_doc_) {
            merge = scene::merge_scene_documents(base_doc_, local_doc, *parsed);
            if (!merge.has_conflicts()) {
                if (auto mv = scene::validate_scene(merge.merged_doc); !mv) {
                    merge.conflicts.push_back(scene::SceneMergeConflict{
                        "<scene>", "validation", "", mv.error().message, disk_rev.token});
                }
            }
        } else {
            merge.merged_doc = local_doc;
            merge.conflicts.push_back(scene::SceneMergeConflict{
                "<scene>", "document", "", local_rev.token, disk_rev.token});
        }

        if (merge.has_conflicts()) {
            conflict_.active = true;
            conflict_.base_revision = (disk_base_state_ == SyncDiskBaseState::Absent)
                ? std::string("<absent>")
                : base_revision_.token;
            conflict_.local_revision = local_rev.token;
            conflict_.disk_revision = disk_rev.token;
            conflict_.disk_doc = *parsed;
            conflict_.merged_doc = std::move(merge.merged_doc);
            conflict_.conflicts = std::move(merge.conflicts);
            conflict_disk_hash_ = file_hash;
            last_mtime_ = mtime;
            has_mtime_ = true;
            last_error_ = std::format(
                "Scene sync conflict ({} conflict{}) between local {} and disk {}",
                conflict_.conflicts.size(),
                conflict_.conflicts.size() == 1u ? "" : "s",
                local_rev.token,
                disk_rev.token);
            return std::unexpected(make_error(ErrorCode::Conflict, last_error_));
        }

        target_doc = std::move(merge.merged_doc);
        was_merged = true;
    }

    // Refresh any already-cached disk-backed meshes/textures modified on disk (e.g. Blender Live Sync
    // overwriting .stmesh / .sttex in place) with full atomic rollback if any reload or reconcile fails.
    struct MeshBackup {
        std::string uri;
        assets::MeshData prev;
        uint64_t id = 0;
    };
    struct TexBackup {
        std::string uri;
        assets::TextureData prev;
        uint64_t id = 0;
    };
    std::vector<MeshBackup> mesh_backups;
    std::vector<TexBackup> tex_backups;

    auto rollback_reloaded_assets = [&]() {
        for (auto& mb : mesh_backups) {
            runtime.assets().register_mesh(mb.uri, std::move(mb.prev));
        }
        for (auto& tb : tex_backups) {
            runtime.assets().register_texture(tb.uri, std::move(tb.prev));
        }
    };

    const std::filesystem::path base_dir = bound_path_.parent_path();
    if (auto resolved = scene::resolve_scene_prefabs(target_doc, base_dir, eff_db)) {
        std::unordered_set<uint64_t> seen_meshes;
        std::unordered_set<uint64_t> seen_tex;

        auto maybe_reload_mesh = [&](const std::string& uri) -> Status {
            if (uri.empty() || uri.starts_with("proc://")) return {};
            auto id_opt = runtime.assets().find_id(uri, base_dir);
            if (!id_opt || !seen_meshes.insert(*id_opt).second) return {};
            const auto* cur_mesh = runtime.assets().get_mesh(*id_opt);
            const auto* cur_uri = runtime.assets().get_uri(*id_opt);
            if (!cur_mesh || !cur_uri) return {};
            MeshBackup backup{*cur_uri, *cur_mesh, *id_opt};
            auto r = runtime.assets().reload_mesh(uri, base_dir);
            if (!r) {
                return std::unexpected(r.error());
            }
            mesh_backups.push_back(std::move(backup));
            return {};
        };

        auto maybe_reload_tex = [&](const std::string& uri, bool srgb) -> Status {
            if (uri.empty() || uri.starts_with("tex://")) return {};
            auto id_opt = runtime.assets().find_texture_id(uri, base_dir, srgb);
            if (!id_opt || !seen_tex.insert(*id_opt).second) return {};
            const auto* cur_tex = runtime.assets().get_texture(*id_opt);
            const auto* cur_uri = runtime.assets().get_texture_uri(*id_opt);
            if (!cur_tex || !cur_uri) return {};
            TexBackup backup{*cur_uri, *cur_tex, *id_opt};
            auto r = runtime.assets().reload_texture(uri, base_dir, srgb);
            if (!r) {
                return std::unexpected(r.error());
            }
            tex_backups.push_back(std::move(backup));
            return {};
        };

        for (const scene::SceneEntity& e : resolved->expanded_doc.entities) {
            if (auto st = maybe_reload_mesh(e.mesh); !st) {
                rollback_reloaded_assets();
                last_failed_hash_ = file_hash;
                last_error_ = st.error().message;
                last_mtime_ = mtime;
                has_mtime_ = true;
                return std::unexpected(st.error());
            }
            if (e.material) {
                if (auto st = maybe_reload_tex(e.material->albedo_tex, true); !st) {
                    rollback_reloaded_assets();
                    last_failed_hash_ = file_hash;
                    last_error_ = st.error().message;
                    last_mtime_ = mtime;
                    has_mtime_ = true;
                    return std::unexpected(st.error());
                }
                if (auto st = maybe_reload_tex(e.material->normal_tex, false); !st) {
                    rollback_reloaded_assets();
                    last_failed_hash_ = file_hash;
                    last_error_ = st.error().message;
                    last_mtime_ = mtime;
                    has_mtime_ = true;
                    return std::unexpected(st.error());
                }
                if (auto st = maybe_reload_tex(e.material->orm_tex, false); !st) {
                    rollback_reloaded_assets();
                    last_failed_hash_ = file_hash;
                    last_error_ = st.error().message;
                    last_mtime_ = mtime;
                    has_mtime_ = true;
                    return std::unexpected(st.error());
                }
                if (auto st = maybe_reload_tex(e.material->emissive_tex, true); !st) {
                    rollback_reloaded_assets();
                    last_failed_hash_ = file_hash;
                    last_error_ = st.error().message;
                    last_mtime_ = mtime;
                    has_mtime_ = true;
                    return std::unexpected(st.error());
                }
            }
        }
    }

    // Full transactional in-place reconciliation through EngineRuntime (stages meshes,
    // all 4 texture slots, skeletons, audio, scripts, and commits preserving surviving
    // entity handles, hierarchies, camera, and VM script state).
    auto st = runtime.load_scene_document_transactional(
        target_doc, base_dir, runtime::SceneTransitionMode::ReconcileInPlace, opts);
    if (!st) {
        rollback_reloaded_assets();
        last_failed_hash_ = file_hash;
        last_error_ = st.error().message;
        last_mtime_ = mtime;
        has_mtime_ = true;
        return std::unexpected(st.error());
    }

    if (runtime.renderer().is_initialized()) {
        for (const auto& mb : mesh_backups) {
            (void)runtime.renderer().invalidate_mesh(mb.id);
        }
        for (const auto& tb : tex_backups) {
            (void)runtime.renderer().invalidate_texture(tb.id);
        }
    }

    base_doc_ = *parsed;
    base_revision_ = disk_rev;
    has_base_doc_ = true;
    disk_base_state_ = SyncDiskBaseState::KnownRevision;
    last_loaded_hash_ = file_hash;
    last_failed_hash_ = 0;
    conflict_disk_hash_ = 0;
    conflict_.clear();
    last_error_.clear();
    last_mtime_ = mtime;
    has_mtime_ = true;
    last_poll_merged_ = was_merged;
    dirty_ = was_merged ? (scene::compute_scene_revision(runtime.scene_doc()) != disk_rev) : false;
    return true;
}

} // namespace stratum::editor
