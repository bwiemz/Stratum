#include "stratum/editor/scene_sync.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <fstream>
#include <sstream>
#include <unistd.h>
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

struct ResolvedEntityAssets {
    bool has_mesh = false;
    uint64_t mesh_id = 0;
    Float3 bounds_min{0.0f, 0.0f, 0.0f};
    Float3 bounds_max{0.0f, 0.0f, 0.0f};

    uint64_t albedo_tex_id = 0;
    uint64_t normal_tex_id = 0;
    uint64_t orm_tex_id = 0;
    uint64_t emissive_tex_id = 0;
};

class AssetRollbackGuard {
public:
    explicit AssetRollbackGuard(assets::AssetRegistry& registry)
        : registry_(&registry) {
        const auto mesh_ids = registry.all_mesh_ids();
        existing_meshes_.reserve(mesh_ids.size());
        for (uint64_t id : mesh_ids) {
            existing_meshes_.insert(id);
        }
        const auto tex_ids = registry.all_texture_ids();
        existing_textures_.reserve(tex_ids.size());
        for (uint64_t id : tex_ids) {
            existing_textures_.insert(id);
        }
    }

    ~AssetRollbackGuard() noexcept {
        rollback();
    }

    AssetRollbackGuard(const AssetRollbackGuard&) = delete;
    AssetRollbackGuard& operator=(const AssetRollbackGuard&) = delete;

    void record_mesh(uint64_t id) {
        if (existing_meshes_.insert(id).second) {
            new_meshes_.push_back(id);
        }
    }

    void record_texture(uint64_t id) {
        if (existing_textures_.insert(id).second) {
            new_textures_.push_back(id);
        }
    }

    void dismiss() noexcept { armed_ = false; }

    void rollback() noexcept {
        if (!armed_ || !registry_) {
            return;
        }
        armed_ = false;
        for (uint64_t id : new_meshes_) {
            (void)registry_->unload_mesh(id);
        }
        for (uint64_t id : new_textures_) {
            (void)registry_->unload_texture(id);
        }
    }

private:
    assets::AssetRegistry* registry_ = nullptr;
    std::unordered_set<uint64_t> existing_meshes_;
    std::unordered_set<uint64_t> existing_textures_;
    std::vector<uint64_t> new_meshes_;
    std::vector<uint64_t> new_textures_;
    bool armed_ = true;
};

Result<ResolvedEntityAssets> resolve_entity_assets(const scene::SceneEntity& doc_entity,
                                                   assets::AssetRegistry& assets,
                                                   const std::filesystem::path& base_dir,
                                                   AssetRollbackGuard& rollback) {
    ResolvedEntityAssets resolved{};

    if (!doc_entity.mesh.empty()) {
        auto asset_res = assets.load_mesh(doc_entity.mesh, base_dir);
        if (!asset_res) {
            return std::unexpected(asset_res.error());
        }
        rollback.record_mesh(*asset_res);
        resolved.has_mesh = true;
        resolved.mesh_id = *asset_res;
        if (const assets::MeshData* md = assets.get_mesh(*asset_res)) {
            resolved.bounds_min = md->aabb_min;
            resolved.bounds_max = md->aabb_max;
        }
    }

    if (doc_entity.material) {
        auto load_tex = [&](const std::string& uri, bool srgb, uint64_t& out_id) -> Status {
            if (uri.empty()) {
                out_id = 0;
                return {};
            }
            auto tex_res = assets.load_texture(uri, base_dir, srgb);
            if (!tex_res) {
                return std::unexpected(tex_res.error());
            }
            rollback.record_texture(*tex_res);
            out_id = *tex_res;
            return {};
        };

        if (auto st = load_tex(doc_entity.material->albedo_tex, true, resolved.albedo_tex_id); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = load_tex(doc_entity.material->normal_tex, false, resolved.normal_tex_id); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = load_tex(doc_entity.material->orm_tex, false, resolved.orm_tex_id); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = load_tex(doc_entity.material->emissive_tex, true, resolved.emissive_tex_id); !st) {
            return std::unexpected(st.error());
        }
    }

    return resolved;
}

void apply_resolved_entity_to_ecs(const scene::SceneEntity& doc_entity,
                                  const ResolvedEntityAssets& resolved,
                                  ecs::World& world,
                                  ecs::Entity entity) {
    if (auto* nc = world.get<ecs::NameComponent>(entity)) {
        nc->set_name(doc_entity.name);
    } else {
        ecs::NameComponent n{};
        n.set_name(doc_entity.name);
        world.add_component(entity, n);
    }

    {
        ecs::TransformComponent tf{};
        tf.position = doc_entity.pos;
        tf.rotation = Quat::from_euler_xyz(
            radians(doc_entity.rot.x), radians(doc_entity.rot.y), radians(doc_entity.rot.z));
        tf.scale = doc_entity.scale;
        tf.dirty = true;
        if (auto* existing = world.get<ecs::TransformComponent>(entity)) {
            existing->position = tf.position;
            existing->rotation = tf.rotation;
            existing->scale = tf.scale;
            existing->dirty = true;
        } else {
            world.add_component(entity, tf);
        }
    }

    if (resolved.has_mesh) {
        ecs::MeshRendererComponent mr{};
        mr.mesh_asset_id = resolved.mesh_id;
        mr.bounds_min = resolved.bounds_min;
        mr.bounds_max = resolved.bounds_max;
        mr.visible = doc_entity.visible;
        if (auto* existing = world.get<ecs::MeshRendererComponent>(entity)) {
            existing->mesh_asset_id = mr.mesh_asset_id;
            existing->bounds_min = mr.bounds_min;
            existing->bounds_max = mr.bounds_max;
            existing->visible = mr.visible;
        } else {
            world.add_component(entity, mr);
        }
    } else if (world.has<ecs::MeshRendererComponent>(entity)) {
        world.remove_component<ecs::MeshRendererComponent>(entity);
    }

    if (doc_entity.material) {
        ecs::MaterialComponent mc{};
        if (const auto* old = world.get<ecs::MaterialComponent>(entity)) {
            mc = *old;
        }
        mc.base_color = doc_entity.material->albedo;
        mc.metallic = doc_entity.material->metallic;
        mc.roughness = doc_entity.material->roughness;
        mc.emissive = doc_entity.material->emissive;
        mc.flags = doc_entity.material->flags;
        mc.albedo_tex_id = resolved.albedo_tex_id;
        mc.normal_tex_id = resolved.normal_tex_id;
        mc.orm_tex_id = resolved.orm_tex_id;
        mc.emissive_tex_id = resolved.emissive_tex_id;
        world.add_component(entity, mc);
    } else if (resolved.has_mesh) {
        if (!world.has<ecs::MaterialComponent>(entity)) {
            world.add_component(entity, ecs::MaterialComponent{});
        }
    } else if (world.has<ecs::MaterialComponent>(entity)) {
        world.remove_component<ecs::MaterialComponent>(entity);
    }

    if (doc_entity.physics) {
        ecs::RigidBodyDescComponent rb{};
        if (const auto* old_rb = world.get<ecs::RigidBodyDescComponent>(entity)) {
            rb = *old_rb;
        }
        rb.type = doc_entity.physics->body;
        rb.mass = doc_entity.physics->mass;
        rb.restitution = doc_entity.physics->restitution;
        rb.friction = doc_entity.physics->friction;
        rb.linear_damping = doc_entity.physics->linear_damping;
        rb.angular_damping = doc_entity.physics->angular_damping;
        world.add_component(entity, rb);

        ecs::ColliderDescComponent col{};
        col.shape = doc_entity.physics->shape;
        col.half_extents = doc_entity.physics->half_extents;
        col.radius = doc_entity.physics->radius;
        col.half_height = doc_entity.physics->half_height;
        col.plane_normal = doc_entity.physics->plane_normal;
        col.plane_offset = doc_entity.physics->plane_offset;
        world.add_component(entity, col);
    } else {
        if (world.has<ecs::RigidBodyDescComponent>(entity)) {
            world.remove_component<ecs::RigidBodyDescComponent>(entity);
        }
        if (world.has<ecs::ColliderDescComponent>(entity)) {
            world.remove_component<ecs::ColliderDescComponent>(entity);
        }
    }
}

Result<std::string> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError, "Unable to open file: " + path.string()));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

} // namespace

void LiveSceneSync::reset() noexcept {
    bound_path_.clear();
    last_mtime_ = {};
    has_mtime_ = false;
    last_written_hash_ = 0;
    last_loaded_hash_ = 0;
    dirty_ = false;
}

Status LiveSceneSync::bind_file(const std::filesystem::path& path) {
    reset();
    bound_path_ = path;
    if (path.empty()) {
        return {};
    }

    std::error_code ec;
    if (std::filesystem::exists(path, ec)) {
        last_mtime_ = std::filesystem::last_write_time(path, ec);
        has_mtime_ = !ec;
        if (auto bytes = read_file_bytes(path)) {
            const uint64_t h = fnv1a_64(*bytes);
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
    const uint64_t hash = fnv1a_64(text);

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

    bound_path_ = path;
    last_written_hash_ = hash;
    last_loaded_hash_ = hash;
    dirty_ = false;
    std::error_code mtime_ec;
    last_mtime_ = std::filesystem::last_write_time(path, mtime_ec);
    has_mtime_ = !mtime_ec;
    return {};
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

    // Phase 1: Resolve all referenced assets before touching ECS components.
    AssetRollbackGuard rollback(assets);
    auto resolved = resolve_entity_assets(doc_entity, assets, base_dir, rollback);
    if (!resolved) {
        return std::unexpected(resolved.error());
    }

    // Phase 2: Infallible ECS component commit.
    apply_resolved_entity_to_ecs(doc_entity, *resolved, world, entity);
    rollback.dismiss();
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

    // Phase 1: Resolve assets before allocating an entity slot or mutating doc/world.
    AssetRollbackGuard rollback(assets);
    auto resolved = resolve_entity_assets(entity_desc, assets, base_dir, rollback);
    if (!resolved) {
        return std::unexpected(resolved.error());
    }

    // Phase 2: Infallible entity creation & hierarchy attachment.
    const ecs::Entity e = world.create_entity();
    apply_resolved_entity_to_ecs(entity_desc, *resolved, world, e);

    doc = std::move(candidate);
    entity_map.entities.emplace(entity_desc.name, e);

    if (!entity_desc.parent.empty()) {
        auto pit = entity_map.entities.find(entity_desc.parent);
        if (pit != entity_map.entities.end() && world.is_alive(pit->second)) {
            ecs::attach_child(world, e, pit->second);
        }
    }

    ecs::propagate_transforms(world);
    rollback.dismiss();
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

    // Detach any children referencing `name` as parent so document remains valid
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
        // Detach only from old parent while keeping child's own subtree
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
    if (auto st = scene::validate_scene(doc); !st) {
        return st;
    }

    // Phase 1: Resolve assets for all target entities before mutating any ECS state.
    AssetRollbackGuard rollback(assets);
    struct StagedMutation {
        const scene::SceneEntity* doc_entity = nullptr;
        ecs::Entity entity = ecs::Entity::null();
        ResolvedEntityAssets resolved{};
    };
    std::vector<StagedMutation> staged;
    staged.reserve(doc.entities.size());

    for (const scene::SceneEntity& se : doc.entities) {
        auto it = entity_map.entities.find(se.name);
        if (it != entity_map.entities.end() && world.is_alive(it->second)) {
            auto res = resolve_entity_assets(se, assets, base_dir, rollback);
            if (!res) {
                return std::unexpected(res.error());
            }
            staged.push_back(StagedMutation{&se, it->second, *res});
        }
    }

    // Phase 2: Infallible ECS commit.
    for (const StagedMutation& item : staged) {
        apply_resolved_entity_to_ecs(*item.doc_entity, item.resolved, world, item.entity);
    }
    ecs::propagate_transforms(world);
    rollback.dismiss();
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

    const uint64_t file_hash = fnv1a_64(*bytes_res);
    if (file_hash == last_written_hash_ || file_hash == last_loaded_hash_) {
        last_mtime_ = mtime;
        has_mtime_ = true;
        return false;
    }

    // Tolerate transient partial writes by ignoring parse/validation errors on disk poll
    auto parsed = scene::parse_stscene(*bytes_res);
    if (!parsed) {
        return false;
    }
    if (auto valid = scene::validate_scene(*parsed); !valid) {
        return false;
    }

    // Phase 1: Stage & validate all referenced assets before touching world/entity_map/doc.
    // On any load failure, AssetRollbackGuard unloads newly loaded assets and leaves the
    // active world, entity handles, hierarchies, doc, and AssetRegistry completely intact.
    AssetRollbackGuard rollback(assets);
    std::vector<ResolvedEntityAssets> resolved_entities;
    resolved_entities.reserve(parsed->entities.size());
    for (const scene::SceneEntity& se : parsed->entities) {
        auto res = resolve_entity_assets(se, assets, base_dir, rollback);
        if (!res) {
            return std::unexpected(res.error());
        }
        resolved_entities.push_back(*res);
    }

    // Phase 2: Infallible commit — hot-reconcile ecs::World while preserving editor camera
    // and existing entity handles for surviving entity names.
    std::unordered_set<std::string> incoming_names;
    incoming_names.reserve(parsed->entities.size());
    for (const scene::SceneEntity& se : parsed->entities) {
        incoming_names.insert(se.name);
    }

    // Detach all current hierarchy links cleanly before re-wiring
    for (const auto& [name, ent] : entity_map.entities) {
        if (world.is_alive(ent) && world.has<ecs::HierarchyComponent>(ent)) {
            world.remove_component<ecs::HierarchyComponent>(ent);
        }
    }

    // Remove entities no longer present in incoming scene
    for (auto it = entity_map.entities.begin(); it != entity_map.entities.end();) {
        if (incoming_names.find(it->first) == incoming_names.end()) {
            if (world.is_alive(it->second)) {
                world.destroy_entity(it->second);
            }
            it = entity_map.entities.erase(it);
        } else {
            ++it;
        }
    }

    // Update or create entities using pre-resolved assets (infallible)
    for (size_t i = 0; i < parsed->entities.size(); ++i) {
        const scene::SceneEntity& se = parsed->entities[i];
        auto it = entity_map.entities.find(se.name);
        ecs::Entity target = ecs::Entity::null();
        if (it != entity_map.entities.end() && world.is_alive(it->second)) {
            target = it->second;
        } else {
            target = world.create_entity();
            entity_map.entities[se.name] = target;
        }
        apply_resolved_entity_to_ecs(se, resolved_entities[i], world, target);
    }

    // Re-wire hierarchy links
    for (const scene::SceneEntity& se : parsed->entities) {
        if (se.parent.empty()) continue;
        auto cit = entity_map.entities.find(se.name);
        auto pit = entity_map.entities.find(se.parent);
        if (cit != entity_map.entities.end() && pit != entity_map.entities.end() &&
            world.is_alive(cit->second) && world.is_alive(pit->second)) {
            ecs::attach_child(world, cit->second, pit->second);
        }
    }

    // Update directional lights to match scene
    for (const auto& [lname, lent] : entity_map.lights) {
        if (world.is_alive(lent)) {
            world.destroy_entity(lent);
        }
    }
    entity_map.lights.clear();
    for (const scene::SceneLight& l : parsed->lights) {
        const ecs::Entity le = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name(l.name);
        world.add_component(le, nc);
        world.add_component(le, ecs::TransformComponent{});
        ecs::DirectionalLightComponent dlc{};
        dlc.direction = normalize(Vec3(l.dir)).to_float3();
        dlc.color = l.color;
        dlc.intensity = l.intensity;
        world.add_component(le, dlc);
        entity_map.lights.emplace(l.name, le);
    }

    ecs::propagate_transforms(world);

    doc = std::move(*parsed);
    last_loaded_hash_ = file_hash;
    last_mtime_ = mtime;
    has_mtime_ = true;
    dirty_ = false;
    rollback.dismiss();
    return true;
}

} // namespace stratum::editor
