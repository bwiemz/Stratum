#include "stratum/runtime/world_streamer.hpp"

#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/terrain/foliage.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <format>
#include <limits>
#include <optional>
#include <unordered_set>
#include <utility>

namespace stratum::runtime {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

bool is_file_based_uri(std::string_view uri) noexcept {
    if (uri.empty()) return false;
    if (uri.starts_with("proc://") || uri.starts_with("tex://") ||
        uri.starts_with("audio://") || uri.starts_with("asset://")) {
        return false;
    }
    if (const size_t scheme = uri.find("://"); scheme != std::string_view::npos) {
        return uri.substr(0, scheme) == "file";
    }
    return true;
}

std::filesystem::path resolve_file_uri(std::string_view uri, const std::filesystem::path& base_dir) {
    std::string_view raw = uri;
    if (raw.starts_with("file://")) {
        raw.remove_prefix(7);
    }
    std::filesystem::path p(raw);
    if (p.is_relative() && !base_dir.empty()) {
        return base_dir / p;
    }
    return p;
}

std::string canonicalize_file_uri(std::string_view uri, const std::filesystem::path& base_dir) {
    const std::filesystem::path resolved = resolve_file_uri(uri, base_dir);
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::weakly_canonical(resolved, ec);
    if (!ec) return canon.generic_string();
    const std::filesystem::path abs_p = std::filesystem::absolute(resolved, ec);
    if (!ec) return abs_p.lexically_normal().generic_string();
    return resolved.lexically_normal().generic_string();
}

Result<assets::MeshData> preload_mesh_off_thread(const std::filesystem::path& path) {
    const std::string ext = to_lower_ascii(path.extension().string());
    Result<assets::MeshData> res = std::unexpected(
        make_error(ErrorCode::Unsupported, "Unsupported mesh extension: " + path.string()));
    if (ext == ".stmesh") {
        res = assets::load_stmesh(path);
    } else if (ext == ".obj") {
        res = assets::load_obj(path);
    } else if (ext == ".gltf" || ext == ".glb") {
        res = assets::load_gltf(path);
    }
    if (res) {
        assets::compute_mesh_bounds(*res);
    }
    return res;
}

Result<assets::TextureData> preload_texture_off_thread(const std::filesystem::path& path, bool srgb) {
    const std::string ext = to_lower_ascii(path.extension().string());
    Result<assets::TextureData> res = std::unexpected(
        make_error(ErrorCode::Unsupported, "Unsupported texture extension: " + path.string()));
    if (ext == ".sttex") {
        res = assets::load_sttex(path);
    } else if (ext == ".png") {
        res = assets::load_png(path, srgb);
    } else if (ext == ".ppm") {
        res = assets::load_ppm(path, srgb);
    } else if (ext == ".tga") {
        res = assets::load_tga(path, srgb);
    }
    if (res) {
        res->srgb = (res->format == assets::TextureFormat::BC5) ? false : srgb;
        if (res->mip_levels == 0u) {
            res->mip_levels = assets::compute_mip_levels(res->width, res->height);
        }
    }
    return res;
}

bool point_in_aabb_3d(Vec3 p, const AABB& b) noexcept {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
    return p.x >= b.min.x && p.x <= b.max.x &&
           p.y >= b.min.y && p.y <= b.max.y &&
           p.z >= b.min.z && p.z <= b.max.z;
}

} // namespace

struct WorldStreamer::AsyncCellPayload {
    struct PreloadedMesh {
        std::string canonical_uri;
        assets::MeshData data;
    };
    struct PreloadedTexture {
        std::string canonical_uri;
        bool srgb = true;
        assets::TextureData data;
    };

    scene::SceneDocument doc{};
    scene::SceneDocument expanded_doc{};
    std::filesystem::path cell_base_dir;
    std::vector<PreloadedMesh> meshes;
    std::vector<PreloadedTexture> textures;
};

struct WorldStreamer::PendingJob {
    scene::GridCoord coord{};
    uint64_t generation = 0u;
    std::filesystem::path abs_scene_path;
    std::filesystem::path cell_base_dir;
    std::atomic<bool> cancel{false};
    std::atomic<bool> done{false};
    JobHandle handle{};
    Result<AsyncCellPayload> result = std::unexpected(make_error(ErrorCode::InvalidArgument, "Pending"));
};

struct WorldStreamer::StagedCellRestoreImpl {
    Vec3 primary_source{0.0f, 0.0f, 0.0f};
    std::vector<scene::GridCoord> target_loaded_cells;
    bool need_replenish = false;
    std::unordered_map<scene::GridCoord, std::shared_ptr<AsyncCellPayload>, scene::GridCoordHash> payloads;
};

Result<WorldStreamer::AsyncCellPayload> WorldStreamer::load_cell_payload_from_disk(
    const std::filesystem::path& abs_scene_path,
    const std::filesystem::path& cell_base_dir,
    const std::atomic<bool>* cancel_flag) {
    auto is_cancelled = [&]() noexcept -> bool {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire);
    };

    if (is_cancelled()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cancelled"));
    }

    auto doc_res = scene::load_stscene(abs_scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    if (is_cancelled()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cancelled"));
    }

    scene::SceneDocument working = std::move(*doc_res);
    if (auto mst = scene::migrate_scene_document(working); !mst) {
        return std::unexpected(mst.error());
    }
    scene::ensure_scene_entity_ids(working);
    if (auto vst = scene::validate_scene(working); !vst) {
        return std::unexpected(vst.error());
    }

    auto exp_res = scene::resolve_scene_prefabs(working, cell_base_dir, nullptr);
    if (!exp_res) {
        return std::unexpected(exp_res.error());
    }

    WorldStreamer::AsyncCellPayload payload{};
    payload.doc = std::move(working);
    payload.expanded_doc = std::move(exp_res->expanded_doc);
    payload.cell_base_dir = cell_base_dir;

    std::unordered_set<std::string> seen_meshes;
    std::unordered_set<std::string> seen_tex;

    auto maybe_preload_tex = [&](const std::string& uri, bool srgb) -> Status {
        if (!is_file_based_uri(uri)) return {};
        const std::string canon = canonicalize_file_uri(uri, cell_base_dir);
        const std::string key = canon + (srgb ? "|srgb" : "|lin");
        if (!seen_tex.insert(key).second) return {};
        auto tr = preload_texture_off_thread(resolve_file_uri(uri, cell_base_dir), srgb);
        if (!tr) return std::unexpected(tr.error());
        payload.textures.push_back(
            WorldStreamer::AsyncCellPayload::PreloadedTexture{canon, srgb, std::move(*tr)});
        return {};
    };

    for (const scene::SceneEntity& se : payload.expanded_doc.entities) {
        if (is_cancelled()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cancelled"));
        }
        if (is_file_based_uri(se.mesh)) {
            const std::string canon = canonicalize_file_uri(se.mesh, cell_base_dir);
            if (seen_meshes.insert(canon).second) {
                auto mr = preload_mesh_off_thread(resolve_file_uri(se.mesh, cell_base_dir));
                if (!mr) {
                    return std::unexpected(mr.error());
                }
                payload.meshes.push_back(
                    WorldStreamer::AsyncCellPayload::PreloadedMesh{canon, std::move(*mr)});
            }
        }
        if (se.material) {
            if (auto st = maybe_preload_tex(se.material->albedo_tex, true); !st) return std::unexpected(st.error());
            if (auto st = maybe_preload_tex(se.material->normal_tex, false); !st) return std::unexpected(st.error());
            if (auto st = maybe_preload_tex(se.material->orm_tex, false); !st) return std::unexpected(st.error());
            if (auto st = maybe_preload_tex(se.material->emissive_tex, true); !st) return std::unexpected(st.error());
        }
        if (se.particle_emitter) {
            if (auto st = maybe_preload_tex(se.particle_emitter->texture_uri, true); !st) return std::unexpected(st.error());
        }
        if (se.terrain) {
            for (const std::string& lu : se.terrain->layer_albedo_uri) {
                if (auto st = maybe_preload_tex(lu, true); !st) return std::unexpected(st.error());
            }
        }
    }

    return payload;
}

WorldStreamer::~WorldStreamer() noexcept {
    shutdown();
}

Status WorldStreamer::init(const scene::WorldPartitionManifest& manifest,
                           const std::filesystem::path& base_dir,
                           ecs::World& world,
                           assets::AssetRegistry& assets,
                           physics::PhysicsWorld* physics,
                           scene::EntityMap* entity_map,
                           JobSystem* jobs,
                           WorldStreamerCallbacks callbacks,
                           const WorldStreamerConfig& config) {
    shutdown();

    if (auto vst = scene::validate_world_partition(manifest); !vst) {
        return vst;
    }

    manifest_ = manifest;
    grid_.set_config(manifest_.grid);
    base_dir_ = base_dir;
    config_ = config;
    callbacks_ = std::move(callbacks);

    world_ = &world;
    assets_ = &assets;
    physics_ = physics;
    entity_map_ = entity_map;

    if (jobs != nullptr) {
        jobs_ = jobs;
    } else {
        owned_jobs_ = std::make_unique<JobSystem>(2u);
        jobs_ = owned_jobs_.get();
    }

    cells_.clear();
    cells_.reserve(manifest_.cells.size());
    sorted_coords_.clear();
    sorted_coords_.reserve(manifest_.cells.size());
    for (const scene::WorldCellDesc& c : manifest_.cells) {
        CellRuntime rt{};
        rt.desc = c;
        rt.state = CellStreamState::Unloaded;
        cells_.emplace(c.coord, std::move(rt));
        sorted_coords_.push_back(c.coord);
    }
    std::sort(sorted_coords_.begin(), sorted_coords_.end());

    sources_.clear();
    dynamic_volumes_.clear();
    entity_owner_cell_.clear();
    live_by_persistent_id_.clear();
    retired_jobs_.clear();
    next_generation_ = 1u;
    update_frame_ = 0ULL;
    stats_ = WorldStreamerStats{};
    stats_.total_cells = static_cast<uint32_t>(cells_.size());
    stats_.unloaded_cells = stats_.total_cells;
    last_error_.clear();
    initialized_ = true;
    return {};
}

Status WorldStreamer::init_from_file(const std::filesystem::path& manifest_path,
                                     ecs::World& world,
                                     assets::AssetRegistry& assets,
                                     physics::PhysicsWorld* physics,
                                     scene::EntityMap* entity_map,
                                     JobSystem* jobs,
                                     WorldStreamerCallbacks callbacks,
                                     const WorldStreamerConfig& config) {
    auto mres = scene::load_world_partition(manifest_path);
    if (!mres) {
        return std::unexpected(mres.error());
    }
    return init(*mres, manifest_path.parent_path(), world, assets, physics, entity_map, jobs,
                std::move(callbacks), config);
}

void WorldStreamer::shutdown() noexcept {
    // 1. Signal cancellation on EVERY active & retired async job, then wait for ALL worker
    //    threads to finish before touching any cell or destroying owned_jobs_ (TSan-clean!).
    for (auto& [_, cell] : cells_) {
        if (cell.inflight_job) {
            cell.inflight_job->cancel.store(true, std::memory_order_release);
        }
    }
    for (auto& rj : retired_jobs_) {
        if (rj) {
            rj->cancel.store(true, std::memory_order_release);
        }
    }
    if (jobs_) {
        for (auto& [_, cell] : cells_) {
            if (cell.inflight_job) {
                jobs_->wait(cell.inflight_job->handle);
                cell.inflight_job.reset();
            }
        }
        for (auto& rj : retired_jobs_) {
            if (rj) {
                jobs_->wait(rj->handle);
            }
        }
    }
    retired_jobs_.clear();

    // 2. Destroy all streamed entities and HLOD proxies cleanly while world_ & physics_ are still valid.
    if (initialized_ && world_) {
        for (const scene::GridCoord& coord : sorted_coords_) {
            auto it = cells_.find(coord);
            if (it == cells_.end()) continue;
            CellRuntime& cell = it->second;
            cell.ready_payload.reset();
            destroy_hlod_proxy(cell);
            unload_cell_entities(cell);
            cell.state = CellStreamState::Unloaded;
        }
        if (config_.auto_evict_on_unload && assets_) {
            (void)evict_unused_assets();
        }
    }

    cells_.clear();
    sorted_coords_.clear();
    entity_owner_cell_.clear();
    live_by_persistent_id_.clear();
    sources_.clear();
    dynamic_volumes_.clear();
    callbacks_ = WorldStreamerCallbacks{};
    manifest_ = scene::WorldPartitionManifest{};
    base_dir_.clear();
    last_error_.clear();
    stats_ = WorldStreamerStats{};

    world_ = nullptr;
    assets_ = nullptr;
    physics_ = nullptr;
    entity_map_ = nullptr;
    jobs_ = nullptr;
    owned_jobs_.reset();
    initialized_ = false;
}

void WorldStreamer::set_sources(std::span<const scene::StreamingSource> sources) {
    sources_.assign(sources.begin(), sources.end());
}

void WorldStreamer::set_primary_source(Vec3 world_pos, float radius_scale) {
    const float rs = (std::isfinite(radius_scale) && radius_scale > 1e-3f) ? radius_scale : 1.0f;
    scene::StreamingSource src{};
    src.name = "Primary";
    src.position = world_pos;
    src.radius_scale = rs;
    src.enabled = true;
    sources_.clear();
    sources_.push_back(std::move(src));
}

void WorldStreamer::add_volume(scene::StreamingVolume volume) {
    if (volume.name.empty() ||
        !std::isfinite(volume.bounds.min.x) || !std::isfinite(volume.bounds.min.y) || !std::isfinite(volume.bounds.min.z) ||
        !std::isfinite(volume.bounds.max.x) || !std::isfinite(volume.bounds.max.y) || !std::isfinite(volume.bounds.max.z) ||
        volume.bounds.min.x > volume.bounds.max.x ||
        volume.bounds.min.y > volume.bounds.max.y ||
        volume.bounds.min.z > volume.bounds.max.z) {
        return;
    }
    for (scene::StreamingVolume& existing : dynamic_volumes_) {
        if (existing.name == volume.name) {
            existing = std::move(volume);
            return;
        }
    }
    dynamic_volumes_.push_back(std::move(volume));
}

bool WorldStreamer::set_volume_enabled(std::string_view name, bool enabled) noexcept {
    bool found = false;
    for (scene::StreamingVolume& v : manifest_.volumes) {
        if (v.name == name) {
            v.enabled = enabled;
            found = true;
        }
    }
    for (scene::StreamingVolume& v : dynamic_volumes_) {
        if (v.name == name) {
            v.enabled = enabled;
            found = true;
        }
    }
    return found;
}

bool WorldStreamer::is_cell_volume_forced(const scene::WorldCellDesc& cell) const noexcept {
    if (cell.always_loaded) return true;
    auto check_list = [&](const std::vector<scene::StreamingVolume>& vols) noexcept -> bool {
        for (const scene::StreamingVolume& v : vols) {
            if (!v.enabled) continue;
            if (!grid_.cell_intersects_aabb_xz(cell.coord, v.bounds)) continue;
            if (v.always_loaded) return true;
            for (const scene::StreamingSource& src : sources_) {
                if (src.enabled && point_in_aabb_3d(src.position, v.bounds)) {
                    return true;
                }
            }
        }
        return false;
    };
    return check_list(manifest_.volumes) || check_list(dynamic_volumes_);
}

float WorldStreamer::compute_cell_effective_distance(scene::GridCoord coord) const noexcept {
    float best = std::numeric_limits<float>::infinity();
    for (const scene::StreamingSource& src : sources_) {
        if (!src.enabled) continue;
        const float rs = (std::isfinite(src.radius_scale) && src.radius_scale > 1e-3f)
            ? src.radius_scale : 1.0f;
        const float d = grid_.distance_to_cell_xz(src.position, coord) / rs;
        if (d < best) best = d;
    }
    return best;
}

void WorldStreamer::collect_subtree_entities(ecs::Entity root, std::vector<ecs::Entity>& out) const {
    if (!world_ || !world_->is_alive(root)) return;
    out.push_back(root);
    if (const auto* hc = world_->get<ecs::HierarchyComponent>(root)) {
        ecs::Entity child = hc->first_child;
        uint32_t guard = 0u;
        while (child.is_valid() && guard < 4096u) {
            const ecs::Entity next = world_->is_alive(child)
                ? (world_->get<ecs::HierarchyComponent>(child)
                       ? world_->get<ecs::HierarchyComponent>(child)->next_sibling
                       : ecs::Entity::null())
                : ecs::Entity::null();
            collect_subtree_entities(child, out);
            child = next;
            ++guard;
        }
    }
}

void WorldStreamer::migrate_moving_entities() {
    if (!world_ || entity_owner_cell_.empty()) return;

    struct PendingMigration {
        ecs::Entity root;
        scene::GridCoord from_coord;
        scene::GridCoord to_coord;
    };
    std::vector<PendingMigration> migrations;

    // Collect dead entities to prune and moving root entities to migrate
    std::vector<uint64_t> dead_keys;
    for (const auto& [packed, cur_coord] : entity_owner_cell_) {
        const ecs::Entity e{static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
                            static_cast<uint32_t>(packed >> 32u)};
        if (!world_->is_alive(e)) {
            dead_keys.push_back(packed);
            continue;
        }
        // Only evaluate migration on root entities (children migrate atomically with their root)
        if (const auto* hc = world_->get<ecs::HierarchyComponent>(e); hc && hc->parent.is_valid()) {
            continue;
        }
        const auto* tf = world_->get<ecs::TransformComponent>(e);
        if (!tf) continue;
        const scene::GridCoord dst = grid_.world_to_cell(Vec3(tf->position));
        if (dst == cur_coord) continue;

        auto dst_it = cells_.find(dst);
        if (dst_it != cells_.end() && dst_it->second.state == CellStreamState::Loaded) {
            migrations.push_back(PendingMigration{e, cur_coord, dst});
        }
    }

    std::sort(dead_keys.begin(), dead_keys.end());
    for (uint64_t packed : dead_keys) {
        auto it = entity_owner_cell_.find(packed);
        if (it == entity_owner_cell_.end()) continue;
        const scene::GridCoord c = it->second;
        entity_owner_cell_.erase(it);
        if (auto cit = cells_.find(c); cit != cells_.end()) {
            auto& vec = cit->second.owned_entities;
            vec.erase(std::remove_if(vec.begin(), vec.end(),
                                     [packed](ecs::Entity x) { return x.packed() == packed; }),
                      vec.end());
        }
    }

    std::sort(migrations.begin(), migrations.end(),
              [this](const PendingMigration& a, const PendingMigration& b) {
                  if (a.from_coord != b.from_coord) return a.from_coord < b.from_coord;
                  if (a.to_coord != b.to_coord) return a.to_coord < b.to_coord;
                  const auto* pa = world_->get<ecs::PersistentIdComponent>(a.root);
                  const auto* pb = world_->get<ecs::PersistentIdComponent>(b.root);
                  const bool ha = pa && (pa->hi != 0ULL || pa->lo != 0ULL);
                  const bool hb = pb && (pb->hi != 0ULL || pb->lo != 0ULL);
                  if (ha != hb) return ha;
                  if (ha && hb) {
                      if (pa->hi != pb->hi) return pa->hi < pb->hi;
                      if (pa->lo != pb->lo) return pa->lo < pb->lo;
                  }
                  return a.root.packed() < b.root.packed();
              });

    for (const PendingMigration& mig : migrations) {
        auto from_it = cells_.find(mig.from_coord);
        auto to_it = cells_.find(mig.to_coord);
        if (from_it == cells_.end() || to_it == cells_.end()) continue;

        std::vector<ecs::Entity> subtree;
        collect_subtree_entities(mig.root, subtree);

        for (ecs::Entity se : subtree) {
            const uint64_t pk = se.packed();
            auto& from_vec = from_it->second.owned_entities;
            from_vec.erase(std::remove(from_vec.begin(), from_vec.end(), se), from_vec.end());
            auto& to_vec = to_it->second.owned_entities;
            if (std::find(to_vec.begin(), to_vec.end(), se) == to_vec.end()) {
                to_vec.push_back(se);
            }
            entity_owner_cell_[pk] = mig.to_coord;
        }
        ++stats_.total_migrations;
    }
}

void WorldStreamer::dispatch_cell_load(CellRuntime& cell) {
    if (!jobs_) return;

    auto job = std::make_shared<PendingJob>();
    job->coord = cell.desc.coord;
    job->generation = next_generation_++;
    job->abs_scene_path = base_dir_.empty()
        ? std::filesystem::path(cell.desc.scene_path)
        : (base_dir_ / cell.desc.scene_path);
    job->cell_base_dir = job->abs_scene_path.parent_path();

    cell.active_generation = job->generation;
    cell.inflight_job = job;
    cell.state = CellStreamState::Loading;
    ++stats_.total_loads_dispatched;

    job->handle = jobs_->dispatch([job]() {
        STRATUM_PROFILE_CAT("WorldStreamer::AsyncLoadCell", "streaming");
        job->result = load_cell_payload_from_disk(
            job->abs_scene_path, job->cell_base_dir, &job->cancel);
        job->done.store(true, std::memory_order_release);
    });
}

void WorldStreamer::cancel_cell_job(CellRuntime& cell) noexcept {
    if (cell.inflight_job) {
        cell.inflight_job->cancel.store(true, std::memory_order_release);
        retired_jobs_.push_back(std::move(cell.inflight_job));
    }
    cell.ready_payload.reset();
    cell.active_generation = next_generation_++;
}

void WorldStreamer::ensure_hlod_proxy(CellRuntime& cell) {
    if (!world_ || !assets_) return;
    if (!cell.desc.hlod.enabled || manifest_.grid.hlod_radius_m <= 0.0f) {
        destroy_hlod_proxy(cell);
        return;
    }
    if (cell.hlod_entity.is_valid() && world_->is_alive(cell.hlod_entity)) {
        return;
    }

    auto mesh_res = assets_->load_mesh(cell.desc.hlod.mesh_uri, base_dir_);
    if (!mesh_res) {
        return;
    }
    const uint64_t mid = *mesh_res;
    const assets::MeshData* md = assets_->get_mesh(mid);

    const ecs::Entity e = world_->create_entity();
    ecs::NameComponent nc{};
    nc.set_name(std::format("__HLOD_{}_{}", cell.desc.coord.x, cell.desc.coord.z));
    world_->add_component(e, nc);

    ecs::TransformComponent tf{};
    tf.position = cell.desc.hlod.center;
    tf.rotation = Quat::identity();
    tf.scale = cell.desc.hlod.scale;
    world_->add_component(e, tf);

    ecs::MeshRendererComponent mr{};
    mr.mesh_asset_id = mid;
    mr.visible = true;
    mr.cast_shadows = false;
    if (md) {
        mr.bounds_min = md->aabb_min;
        mr.bounds_max = md->aabb_max;
    }
    world_->add_component(e, mr);

    ecs::MaterialComponent mat{};
    mat.base_color = cell.desc.hlod.albedo;
    mat.roughness = cell.desc.hlod.roughness;
    mat.metallic = cell.desc.hlod.metallic;
    world_->add_component(e, mat);

    cell.hlod_entity = e;
    ++stats_.total_hlod_swaps;
}

void WorldStreamer::destroy_hlod_proxy(CellRuntime& cell) noexcept {
    if (world_ && cell.hlod_entity.is_valid() && world_->is_alive(cell.hlod_entity)) {
        world_->destroy_entity(cell.hlod_entity);
    }
    cell.hlod_entity = ecs::Entity::null();
}

void WorldStreamer::destroy_entity_fully(ecs::Entity e) noexcept {
    if (!world_ || !world_->is_alive(e)) return;

    if (physics_) {
        if (auto* rb = world_->get<ecs::RigidBodyDescComponent>(e);
            rb && rb->body_handle != physics::kInvalidBody) {
            physics_->destroy_body(rb->body_handle);
            rb->body_handle = physics::kInvalidBody;
        }
        if (auto* tc = world_->get<ecs::TerrainComponent>(e);
            tc && tc->physics_body_handle != physics::kInvalidBody) {
            physics_->destroy_body(tc->physics_body_handle);
            tc->physics_body_handle = physics::kInvalidBody;
        }
    }

    if (const auto* pid = world_->get<ecs::PersistentIdComponent>(e)) {
        const scene::EntityId eid{pid->hi, pid->lo};
        if (auto pit = live_by_persistent_id_.find(eid);
            pit != live_by_persistent_id_.end() && pit->second == e) {
            live_by_persistent_id_.erase(pit);
        }
        if (entity_map_) {
            auto it = entity_map_->by_id.find(eid);
            if (it != entity_map_->by_id.end() && it->second == e) {
                entity_map_->by_id.erase(it);
            }
        }
    }
    if (entity_map_) {
        if (const auto* nc = world_->get<ecs::NameComponent>(e)) {
            auto it = entity_map_->entities.find(std::string(nc->view()));
            if (it != entity_map_->entities.end() && it->second == e) {
                entity_map_->entities.erase(it);
            }
        }
        auto erase_entity_bindings = [e](std::vector<scene::SceneResourceBinding>& vec) {
            vec.erase(std::remove_if(vec.begin(), vec.end(),
                                     [e](const scene::SceneResourceBinding& b) { return b.entity == e; }),
                      vec.end());
        };
        erase_entity_bindings(entity_map_->skeleton_bindings);
        erase_entity_bindings(entity_map_->audio_bindings);
        erase_entity_bindings(entity_map_->script_bindings);
    }

    ecs::unlink_hierarchy(*world_, e);
    world_->destroy_entity(e);
}

void WorldStreamer::unload_cell_entities(CellRuntime& cell) noexcept {
    if (cell.owned_entities.empty()) return;

    // Collect currently alive entities still owned by this cell
    std::vector<ecs::Entity> live_owned;
    live_owned.reserve(cell.owned_entities.size());
    for (ecs::Entity e : cell.owned_entities) {
        entity_owner_cell_.erase(e.packed());
        if (world_ && world_->is_alive(e)) {
            live_owned.push_back(e);
        }
    }
    cell.owned_entities.clear();

    if (!live_owned.empty() && callbacks_.on_cell_unloading) {
        callbacks_.on_cell_unloading(cell.desc.coord, live_owned);
    }

    for (ecs::Entity e : live_owned) {
        destroy_entity_fully(e);
    }
    if (physics_ && world_) {
        physics_->sync_from_ecs(*world_);
    }
    ++stats_.total_cells_unloaded;
}

Status WorldStreamer::commit_cell_payload(CellRuntime& cell,
                                          AsyncCellPayload& payload,
                                          bool replenish_only) {
    STRATUM_PROFILE_CAT("WorldStreamer::CommitCell", "streaming");
    if (!world_ || !assets_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "WorldStreamer not initialized"));
    }

    // Register pre-decoded worker meshes/textures into AssetRegistry with RAII rollback on error
    std::vector<uint64_t> pre_reg_meshes;
    std::vector<uint64_t> pre_reg_tex;
    struct PreRegGuard {
        assets::AssetRegistry* reg = nullptr;
        std::vector<uint64_t>* meshes = nullptr;
        std::vector<uint64_t>* tex = nullptr;
        bool armed = true;
        ~PreRegGuard() noexcept {
            if (!armed || !reg) return;
            for (uint64_t id : *tex) (void)reg->unload_texture(id);
            for (uint64_t id : *meshes) (void)reg->unload_mesh(id);
        }
    } pre_guard{assets_, &pre_reg_meshes, &pre_reg_tex, true};

    for (auto& pm : payload.meshes) {
        if (!assets_->find_id(pm.canonical_uri, {})) {
            const uint64_t id = assets_->register_mesh(pm.canonical_uri, std::move(pm.data));
            pre_reg_meshes.push_back(id);
        }
    }
    for (auto& pt : payload.textures) {
        if (!assets_->find_texture_id(pt.canonical_uri, {}, pt.srgb)) {
            const uint64_t id = assets_->register_texture(pt.canonical_uri, std::move(pt.data));
            pre_reg_tex.push_back(id);
        }
    }

    // Stage cell via Rank 2 transactional StagedScene (hits cache for pre-decoded file assets!)
    auto staged_res = scene::StagedScene::stage_document(
        payload.expanded_doc, *assets_, payload.cell_base_dir, true);
    if (!staged_res) {
        return std::unexpected(staged_res.error());
    }
    scene::StagedScene staged = std::move(*staged_res);

    const scene::SceneDocument& edoc = staged.expanded_document();
    const auto& resolved_list = staged.resolved_entities();

    // Spawn all entities of this cell into world_
    std::vector<ecs::Entity> spawned;
    spawned.reserve(edoc.entities.size());
    std::unordered_map<std::string, ecs::Entity> local_by_name;
    local_by_name.reserve(edoc.entities.size());

    for (size_t i = 0u; i < edoc.entities.size(); ++i) {
        const scene::SceneEntity& se = edoc.entities[i];
        // Avoid duplicating an entity that previously migrated out of this cell into another loaded cell
        // (works regardless of whether entity_map_ is bound!).
        if (se.id.is_valid()) {
            if (auto it = live_by_persistent_id_.find(se.id);
                it != live_by_persistent_id_.end() && world_->is_alive(it->second) &&
                entity_owner_cell_.contains(it->second.packed())) {
                local_by_name.emplace(se.name, it->second);
                continue;
            }
        }
        const ecs::Entity e = world_->create_entity();
        scene::StagedScene::apply_entity_components(se, resolved_list[i], *world_, e, entity_map_);
        spawned.push_back(e);
        local_by_name.emplace(se.name, e);
        if (se.id.is_valid()) {
            live_by_persistent_id_[se.id] = e;
        }
        if (entity_map_) {
            entity_map_->entities[se.name] = e;
            if (se.id.is_valid()) {
                entity_map_->by_id[se.id] = e;
            }
        }
    }

    // Wire intra-cell parent-child hierarchy
    for (const scene::SceneEntity& se : edoc.entities) {
        if (se.parent.empty()) continue;
        auto cit = local_by_name.find(se.name);
        auto pit = local_by_name.find(se.parent);
        if (cit != local_by_name.end() && pit != local_by_name.end()) {
            ecs::attach_child(*world_, cit->second, pit->second);
        }
    }

    ecs::propagate_transforms(*world_);
    if (physics_) {
        physics_->sync_from_ecs(*world_);
    }

    // Ownership transfer succeeded: disarm rollbacks, replace HLOD proxy with detailed entities
    pre_guard.armed = false;
    staged.mark_committed();

    const bool had_hlod = cell.hlod_entity.is_valid();
    destroy_hlod_proxy(cell);
    if (had_hlod) {
        ++stats_.total_hlod_swaps;
    }

    if (replenish_only) {
        cell.owned_entities.insert(cell.owned_entities.end(), spawned.begin(), spawned.end());
    } else {
        cell.owned_entities = std::move(spawned);
    }
    const auto& newly_added = replenish_only ? spawned : cell.owned_entities;
    for (ecs::Entity e : newly_added) {
        entity_owner_cell_[e.packed()] = cell.desc.coord;
    }
    cell.load_failed = false;
    cell.state = CellStreamState::Loaded;
    if (!replenish_only) {
        ++stats_.total_cells_committed;
    }

    if (callbacks_.on_cell_loaded && !newly_added.empty()) {
        callbacks_.on_cell_loaded(cell.desc.coord, newly_added, edoc, payload.cell_base_dir);
    }
    return {};
}

assets::EvictionReport WorldStreamer::evict_unused_assets() noexcept {
    assets::EvictionReport rep{};
    if (!world_ || !assets_) return rep;

    std::unordered_set<uint64_t> keep_meshes;
    std::unordered_set<uint64_t> keep_textures;
    scene::collect_world_asset_refs(*world_, keep_meshes, keep_textures);
    rep = assets_->evict_unused(keep_meshes, keep_textures);
    stats_.evicted_meshes += rep.evicted_meshes;
    stats_.evicted_textures += rep.evicted_textures;
    stats_.evicted_bytes += rep.freed_bytes;

    if (callbacks_.on_post_evict) {
        callbacks_.on_post_evict(*assets_);
    }
    return rep;
}

assets::ResidencyEnforceResult WorldStreamer::enforce_residency_budget() {
    assets::ResidencyEnforceResult res{};
    if (!world_ || !assets_) return res;

    std::unordered_set<uint64_t> keep_meshes;
    std::unordered_set<uint64_t> keep_textures;
    scene::collect_world_asset_refs(*world_, keep_meshes, keep_textures);

    const uint64_t frame = std::max(update_frame_, assets_->residency_manager().current_frame());
    res = assets_->enforce_residency_budget(
        frame, keep_meshes, keep_textures, callbacks_.on_residency_evict);
    stats_.evicted_meshes += res.evicted_meshes;
    stats_.evicted_textures += res.evicted_textures;
    stats_.evicted_bytes += res.freed_cpu_bytes;

    if ((res.evicted_meshes > 0u || res.evicted_textures > 0u) && callbacks_.on_post_evict) {
        callbacks_.on_post_evict(*assets_);
    }
    return res;
}

void WorldStreamer::touch_entity_assets(ecs::Entity e,
                                        uint64_t frame,
                                        float priority,
                                        float distance,
                                        bool visible) noexcept {
    if (!world_ || !assets_ || !world_->is_alive(e)) return;
    if (const auto* mr = world_->get<ecs::MeshRendererComponent>(e); mr && mr->mesh_asset_id != 0ULL) {
        assets_->touch_asset(mr->mesh_asset_id, frame, priority, distance, visible, assets::AssetKind::Mesh);
    }
    if (const auto* mc = world_->get<ecs::MaterialComponent>(e)) {
        if (mc->albedo_tex_id != 0ULL) {
            assets_->touch_asset(mc->albedo_tex_id, frame, priority, distance, visible, assets::AssetKind::Texture);
        }
        if (mc->normal_tex_id != 0ULL) {
            assets_->touch_asset(mc->normal_tex_id, frame, priority, distance, visible, assets::AssetKind::Texture);
        }
        if (mc->orm_tex_id != 0ULL) {
            assets_->touch_asset(mc->orm_tex_id, frame, priority, distance, visible, assets::AssetKind::Texture);
        }
        if (mc->emissive_tex_id != 0ULL) {
            assets_->touch_asset(mc->emissive_tex_id, frame, priority, distance, visible, assets::AssetKind::Texture);
        }
    }
    if (const auto* pe = world_->get<ecs::ParticleEmitterComponent>(e); pe && pe->texture_asset_id != 0ULL) {
        assets_->touch_asset(pe->texture_asset_id, frame, priority, distance, visible, assets::AssetKind::Texture);
    }
    if (const auto* tc = world_->get<ecs::TerrainComponent>(e)) {
        for (uint64_t tid : tc->layer_albedo_tex_id) {
            if (tid != 0ULL) {
                assets_->touch_asset(tid, frame, priority, distance, visible, assets::AssetKind::Texture);
            }
        }
    }
    if (const auto* fc = world_->get<ecs::FoliageComponent>(e)) {
        if (auto fd = terrain::foliage_data_from_component(*fc)) {
            for (const auto& layer : fd->layers()) {
                if (layer.desc.mesh_asset_id != 0ULL) {
                    assets_->touch_asset(layer.desc.mesh_asset_id, frame, priority, distance, visible, assets::AssetKind::Mesh);
                }
                if (layer.desc.albedo_tex_id != 0ULL) {
                    assets_->touch_asset(layer.desc.albedo_tex_id, frame, priority, distance, visible, assets::AssetKind::Texture);
                }
            }
        }
    }
}

void WorldStreamer::touch_cell_assets(const CellRuntime& cell,
                                      uint64_t frame,
                                      float priority,
                                      float distance,
                                      bool visible) noexcept {
    for (ecs::Entity e : cell.owned_entities) {
        touch_entity_assets(e, frame, priority, distance, visible);
    }
    if (cell.hlod_entity.is_valid()) {
        touch_entity_assets(cell.hlod_entity, frame, priority * 0.5f, distance, visible);
    }
}

void WorldStreamer::recompute_state_counts() noexcept {
    uint32_t loaded = 0u, loading = 0u, hlod = 0u, unloaded = 0u;
    for (const auto& [_, cell] : cells_) {
        switch (cell.state) {
            case CellStreamState::Loaded:   ++loaded; break;
            case CellStreamState::Loading:  ++loading; break;
            case CellStreamState::HlodOnly: ++hlod; break;
            case CellStreamState::Unloaded: ++unloaded; break;
        }
    }
    stats_.total_cells = static_cast<uint32_t>(cells_.size());
    stats_.loaded_cells = loaded;
    stats_.loading_cells = loading;
    stats_.hlod_cells = hlod;
    stats_.unloaded_cells = unloaded;
    stats_.active_owned_entities = static_cast<uint32_t>(entity_owner_cell_.size());
}

Status WorldStreamer::update() {
    return update_impl(std::nullopt);
}

Status WorldStreamer::update_deterministic(uint64_t fixed_tick) {
    const bool prev_sync = config_.deterministic_sync;
    config_.deterministic_sync = true;
    const Status st = update_impl(fixed_tick);
    config_.deterministic_sync = prev_sync;
    return st;
}

uint64_t WorldStreamer::compute_state_hash() const {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    uint64_t h = kFnvOffset;
    auto mix_bytes = [&](const void* ptr, size_t n) noexcept {
        const auto* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0u; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= kFnvPrime;
        }
    };
    auto mix_u8 = [&](uint8_t v) noexcept { mix_bytes(&v, sizeof(v)); };
    auto mix_i32 = [&](int32_t v) noexcept { mix_bytes(&v, sizeof(v)); };
    auto mix_u64 = [&](uint64_t v) noexcept { mix_bytes(&v, sizeof(v)); };
    auto mix_f32 = [&](float v) noexcept {
        if (std::isnan(v)) {
            const uint32_t nan_bits = 0x7FC00000u;
            mix_bytes(&nan_bits, sizeof(nan_bits));
            return;
        }
        if (v == 0.0f) v = 0.0f;
        const uint32_t bits = std::bit_cast<uint32_t>(v);
        mix_bytes(&bits, sizeof(bits));
    };
    auto mix_str = [&](std::string_view sv) noexcept {
        mix_u64(static_cast<uint64_t>(sv.size()));
        if (!sv.empty()) mix_bytes(sv.data(), sv.size());
    };

    mix_u8(initialized_ ? 1u : 0u);
    if (!initialized_) {
        return h;
    }

    mix_u64(static_cast<uint64_t>(sorted_coords_.size()));
    for (const scene::GridCoord& coord : sorted_coords_) {
        auto it = cells_.find(coord);
        if (it == cells_.end()) continue;
        const CellRuntime& cell = it->second;
        mix_i32(coord.x);
        mix_i32(coord.z);
        mix_u8(static_cast<uint8_t>(cell.state));
        mix_u8(cell.load_failed ? 1u : 0u);
        mix_u8((cell.hlod_entity.is_valid() && world_ && world_->is_alive(cell.hlod_entity)) ? 1u : 0u);

        struct OwnedKey {
            uint64_t pid_hi = 0ULL;
            uint64_t pid_lo = 0ULL;
            std::string name;
        };
        std::vector<OwnedKey> keys;
        if (world_) {
            keys.reserve(cell.owned_entities.size());
            for (ecs::Entity e : cell.owned_entities) {
                if (!world_->is_alive(e)) continue;
                OwnedKey k{};
                if (const auto* pid = world_->get<ecs::PersistentIdComponent>(e)) {
                    k.pid_hi = pid->hi;
                    k.pid_lo = pid->lo;
                }
                if (const auto* nc = world_->get<ecs::NameComponent>(e)) {
                    k.name = std::string(nc->view());
                }
                keys.push_back(std::move(k));
            }
            std::sort(keys.begin(), keys.end(), [](const OwnedKey& a, const OwnedKey& b) {
                if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
                if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
                return a.name < b.name;
            });
        }
        mix_u64(static_cast<uint64_t>(keys.size()));
        for (const OwnedKey& k : keys) {
            mix_u64(k.pid_hi);
            mix_u64(k.pid_lo);
            mix_str(k.name);
        }
    }

    // Note: transient host-pushed `sources_` (often updated in variable_update) are intentionally
    // excluded so post-fixed-tick checkpoints match regardless of variable-rate source refreshes.

    std::vector<const scene::StreamingVolume*> sorted_vols;
    sorted_vols.reserve(dynamic_volumes_.size());
    for (const scene::StreamingVolume& v : dynamic_volumes_) {
        sorted_vols.push_back(&v);
    }
    std::sort(sorted_vols.begin(), sorted_vols.end(),
              [](const scene::StreamingVolume* a, const scene::StreamingVolume* b) {
                  return a->name < b->name;
              });
    mix_u64(static_cast<uint64_t>(sorted_vols.size()));
    for (const scene::StreamingVolume* v : sorted_vols) {
        mix_str(v->name);
        mix_f32(v->bounds.min.x);
        mix_f32(v->bounds.min.y);
        mix_f32(v->bounds.min.z);
        mix_f32(v->bounds.max.x);
        mix_f32(v->bounds.max.y);
        mix_f32(v->bounds.max.z);
        mix_u8(v->always_loaded ? 1u : 0u);
        mix_u8(v->enabled ? 1u : 0u);
    }

    return h;
}

Status WorldStreamer::update_impl(std::optional<uint64_t> explicit_frame) {
    STRATUM_PROFILE_CAT("WorldStreamer::update", "streaming");
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "WorldStreamer not initialized"));
    }

    stats_.commits_last_update = 0u;
    if (explicit_frame.has_value()) {
        update_frame_ = *explicit_frame;
        if (assets_) {
            assets_->set_residency_frame(update_frame_);
        }
    } else {
        ++update_frame_;
        if (assets_) {
            update_frame_ = std::max(update_frame_, assets_->residency_manager().current_frame());
            assets_->set_residency_frame(update_frame_);
        }
    }

    // 0. Prune finished retired (cancelled) jobs
    retired_jobs_.erase(
        std::remove_if(retired_jobs_.begin(), retired_jobs_.end(),
                       [](const std::shared_ptr<PendingJob>& j) {
                           return !j || j->done.load(std::memory_order_acquire);
                       }),
        retired_jobs_.end());

    // 1. Migrate moving cell-owned entities into loaded neighbor cells BEFORE unloading
    migrate_moving_entities();

    // 2. Harvest any completed async jobs from earlier frames
    for (const scene::GridCoord& coord : sorted_coords_) {
        CellRuntime& cell = cells_.at(coord);
        if (!cell.inflight_job) continue;
        if (config_.deterministic_sync && jobs_) {
            jobs_->wait(cell.inflight_job->handle);
        }
        if (cell.inflight_job->done.load(std::memory_order_acquire)) {
            std::shared_ptr<PendingJob> done_job = std::move(cell.inflight_job);
            if (done_job->generation == cell.active_generation &&
                !done_job->cancel.load(std::memory_order_acquire)) {
                if (done_job->result) {
                    cell.ready_payload = std::make_shared<AsyncCellPayload>(std::move(*done_job->result));
                } else {
                    last_error_ = done_job->result.error().message;
                    ++stats_.total_failed_loads;
                    cell.load_failed = true;
                    cell.state = cell.hlod_entity.is_valid()
                        ? CellStreamState::HlodOnly : CellStreamState::Unloaded;
                }
            }
        }
    }

    // 3. Evaluate desired state per cell with strict hysteresis (`load_radius <= unload_radius <= hlod_radius`)
    const float load_r = manifest_.grid.load_radius_m;
    const float unload_r = manifest_.grid.unload_radius_m;
    const float hlod_r = manifest_.grid.hlod_radius_m;
    bool unloaded_any = false;
    bool hlod_changed = false;
    std::vector<scene::GridCoord> dispatch_candidates;

    for (const scene::GridCoord& coord : sorted_coords_) {
        CellRuntime& cell = cells_.at(coord);
        const bool forced = is_cell_volume_forced(cell.desc);
        const float dist = forced ? 0.0f : compute_cell_effective_distance(coord);
        cell.last_distance = dist;

        const bool want_hlod_band = (hlod_r > 0.0f) && (dist <= hlod_r);

        if (cell.state == CellStreamState::Loaded) {
            if (!forced && dist > unload_r) {
                const float unload_prio = std::clamp(1.0f / (1.0f + std::max(0.0f, dist) * 0.05f), 0.05f, 0.5f);
                touch_cell_assets(cell, update_frame_, unload_prio, std::max(0.0f, dist), false);
                unload_cell_entities(cell);
                unloaded_any = true;
                if (want_hlod_band && cell.desc.hlod.enabled) {
                    ensure_hlod_proxy(cell);
                    cell.state = CellStreamState::HlodOnly;
                    hlod_changed = true;
                } else {
                    destroy_hlod_proxy(cell);
                    cell.state = CellStreamState::Unloaded;
                }
            }
        } else if (cell.state == CellStreamState::Loading) {
            if (!forced && dist > unload_r) {
                cancel_cell_job(cell);
                cell.load_failed = false;
                if (want_hlod_band && cell.desc.hlod.enabled) {
                    ensure_hlod_proxy(cell);
                    cell.state = CellStreamState::HlodOnly;
                    hlod_changed = true;
                } else {
                    destroy_hlod_proxy(cell);
                    cell.state = CellStreamState::Unloaded;
                }
            } else if (want_hlod_band && cell.desc.hlod.enabled && !cell.hlod_entity.is_valid()) {
                // Show HLOD proxy while async load is in flight so there is no visual pop-out gap
                ensure_hlod_proxy(cell);
                hlod_changed = true;
            }
        } else {
            // Currently Unloaded or HlodOnly
            if (!forced && dist > unload_r) {
                // Reset failure latch once the cell exits unload_radius_m so future returns retry cleanly.
                cell.load_failed = false;
            }
            if ((forced || dist <= load_r) && !cell.load_failed) {
                if (want_hlod_band && cell.desc.hlod.enabled && !cell.hlod_entity.is_valid()) {
                    ensure_hlod_proxy(cell);
                    hlod_changed = true;
                }
                dispatch_candidates.push_back(coord);
            } else if (want_hlod_band && cell.desc.hlod.enabled) {
                if (cell.state != CellStreamState::HlodOnly || !cell.hlod_entity.is_valid()) {
                    ensure_hlod_proxy(cell);
                    cell.state = CellStreamState::HlodOnly;
                    hlod_changed = true;
                }
            } else {
                if (cell.hlod_entity.is_valid()) {
                    destroy_hlod_proxy(cell);
                    hlod_changed = true;
                    unloaded_any = true;
                }
                cell.state = CellStreamState::Unloaded;
            }
        }
    }

    // Dispatch closest candidate cells first while respecting optional max_async_loads_in_flight budget
    if (!dispatch_candidates.empty()) {
        std::sort(dispatch_candidates.begin(), dispatch_candidates.end(),
                  [&](const scene::GridCoord& a, const scene::GridCoord& b) {
                      const float da = cells_.at(a).last_distance;
                      const float db = cells_.at(b).last_distance;
                      if (std::abs(da - db) > 1e-4f) return da < db;
                      return a < b;
                  });
        const uint32_t max_in_flight = assets_ ? assets_->residency_budget().max_async_loads_in_flight : 0u;
        uint32_t active_jobs = pending_job_count();
        for (const scene::GridCoord& coord : dispatch_candidates) {
            if (max_in_flight > 0u && active_jobs >= max_in_flight) {
                break;
            }
            dispatch_cell_load(cells_.at(coord));
            ++active_jobs;
        }
    }

    // In deterministic sync mode, wait for newly dispatched loads too so commit timing is 100% frame-exact.
    if (config_.deterministic_sync && jobs_) {
        for (const scene::GridCoord& coord : sorted_coords_) {
            CellRuntime& cell = cells_.at(coord);
            if (cell.inflight_job) {
                jobs_->wait(cell.inflight_job->handle);
                std::shared_ptr<PendingJob> done_job = std::move(cell.inflight_job);
                if (done_job->generation == cell.active_generation &&
                    !done_job->cancel.load(std::memory_order_acquire)) {
                    if (done_job->result) {
                        cell.ready_payload = std::make_shared<AsyncCellPayload>(std::move(*done_job->result));
                    } else {
                        last_error_ = done_job->result.error().message;
                        ++stats_.total_failed_loads;
                        cell.load_failed = true;
                        cell.state = cell.hlod_entity.is_valid()
                            ? CellStreamState::HlodOnly : CellStreamState::Unloaded;
                    }
                }
            }
        }
    }

    // 4. Commit ready cells under bounded per-frame budget (`max_commits_per_frame`), closest first!
    std::vector<scene::GridCoord> ready_coords;
    for (const scene::GridCoord& coord : sorted_coords_) {
        const CellRuntime& cell = cells_.at(coord);
        if (cell.state == CellStreamState::Loading && cell.ready_payload != nullptr) {
            ready_coords.push_back(coord);
        }
    }
    std::sort(ready_coords.begin(), ready_coords.end(), [&](const scene::GridCoord& a, const scene::GridCoord& b) {
        const float da = cells_.at(a).last_distance;
        const float db = cells_.at(b).last_distance;
        if (std::abs(da - db) > 1e-4f) return da < db;
        return a < b;
    });

    const uint32_t commit_budget = (config_.max_commits_per_frame_override > 0u)
        ? config_.max_commits_per_frame_override
        : manifest_.grid.max_commits_per_frame;

    uint32_t committed = 0u;
    for (const scene::GridCoord& coord : ready_coords) {
        if (committed >= commit_budget) break;
        CellRuntime& cell = cells_.at(coord);
        std::shared_ptr<AsyncCellPayload> payload = std::move(cell.ready_payload);
        if (auto st = commit_cell_payload(cell, *payload); !st) {
            last_error_ = st.error().message;
            ++stats_.total_failed_loads;
            cell.load_failed = true;
            cell.state = cell.hlod_entity.is_valid()
                ? CellStreamState::HlodOnly : CellStreamState::Unloaded;
        } else {
            ++committed;
        }
    }
    stats_.commits_last_update = committed;

    if (hlod_changed && world_) {
        ecs::propagate_transforms(*world_);
    }

    // 5. Feed active cell spatial distance & importance into AssetResidencyManager
    if (assets_) {
        const float prio_scale_r = std::max(1.0f, load_r * 1.5f);
        for (const scene::GridCoord& coord : sorted_coords_) {
            const CellRuntime& cell = cells_.at(coord);
            if (cell.state != CellStreamState::Loaded && cell.state != CellStreamState::HlodOnly) {
                continue;
            }
            const bool forced = is_cell_volume_forced(cell.desc);
            const float dist = forced ? 0.0f : std::max(0.0f, cell.last_distance);
            const float prio = forced
                ? 4.0f
                : std::clamp(2.0f - (dist / prio_scale_r), 0.1f, 2.0f);
            const bool visible = forced || (dist <= unload_r);
            touch_cell_assets(cell, update_frame_, prio, dist, visible);
        }
    }

    // 6. Enforce residency budgets (or reclaim unreferenced assets when unlimited budget)
    const bool has_residency_budget = assets_ && assets_->residency_budget().has_any_budget();
    if (has_residency_budget) {
        (void)enforce_residency_budget();
    } else if (unloaded_any && config_.auto_evict_on_unload) {
        (void)evict_unused_assets();
    }

    recompute_state_counts();
    return {};
}

Status WorldStreamer::flush_pending(bool commit_all) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "WorldStreamer not initialized"));
    }
    if (jobs_) {
        for (const scene::GridCoord& coord : sorted_coords_) {
            CellRuntime& cell = cells_.at(coord);
            if (cell.inflight_job) {
                jobs_->wait(cell.inflight_job->handle);
            }
        }
    }
    if (!commit_all) {
        return update();
    }

    const uint32_t prev_override = config_.max_commits_per_frame_override;
    config_.max_commits_per_frame_override = static_cast<uint32_t>(std::max<size_t>(cells_.size(), 1u));
    const Status st = update();
    config_.max_commits_per_frame_override = prev_override;
    return st;
}

CellStreamState WorldStreamer::cell_state(scene::GridCoord coord) const noexcept {
    auto it = cells_.find(coord);
    return (it != cells_.end()) ? it->second.state : CellStreamState::Unloaded;
}

ecs::Entity WorldStreamer::cell_hlod_entity(scene::GridCoord coord) const noexcept {
    auto it = cells_.find(coord);
    return (it != cells_.end()) ? it->second.hlod_entity : ecs::Entity::null();
}

std::vector<ecs::Entity> WorldStreamer::cell_entities(scene::GridCoord coord) const {
    auto it = cells_.find(coord);
    if (it == cells_.end()) return {};
    return it->second.owned_entities;
}

std::vector<scene::GridCoord> WorldStreamer::loaded_cell_coords() const {
    std::vector<scene::GridCoord> out;
    for (const scene::GridCoord& coord : sorted_coords_) {
        auto it = cells_.find(coord);
        if (it != cells_.end() && it->second.state == CellStreamState::Loaded) {
            out.push_back(coord);
        }
    }
    return out;
}

void WorldStreamer::notify_entity_destroyed(ecs::Entity entity) noexcept {
    if (!initialized_ || !entity.is_valid()) {
        return;
    }
    const uint64_t packed = entity.packed();
    auto oit = entity_owner_cell_.find(packed);
    if (oit != entity_owner_cell_.end()) {
        if (auto cit = cells_.find(oit->second); cit != cells_.end()) {
            auto& vec = cit->second.owned_entities;
            vec.erase(std::remove(vec.begin(), vec.end(), entity), vec.end());
        }
        entity_owner_cell_.erase(oit);
    }
    for (auto pit = live_by_persistent_id_.begin(); pit != live_by_persistent_id_.end();) {
        if (pit->second == entity) {
            pit = live_by_persistent_id_.erase(pit);
        } else {
            ++pit;
        }
    }
    recompute_state_counts();
}

void WorldStreamer::prune_dead_entities() noexcept {
    if (!initialized_ || !world_) {
        return;
    }
    for (auto oit = entity_owner_cell_.begin(); oit != entity_owner_cell_.end();) {
        const ecs::Entity e{
            static_cast<uint32_t>(oit->first & 0xFFFFFFFFULL),
            static_cast<uint32_t>(oit->first >> 32u)
        };
        if (!world_->is_alive(e)) {
            oit = entity_owner_cell_.erase(oit);
        } else {
            ++oit;
        }
    }
    for (const scene::GridCoord& coord : sorted_coords_) {
        auto& vec = cells_.at(coord).owned_entities;
        vec.erase(std::remove_if(vec.begin(), vec.end(),
                                 [this](ecs::Entity e) noexcept {
                                     return !world_->is_alive(e) ||
                                            !entity_owner_cell_.contains(e.packed());
                                 }),
                  vec.end());
    }
    for (auto pit = live_by_persistent_id_.begin(); pit != live_by_persistent_id_.end();) {
        if (!world_->is_alive(pit->second)) {
            pit = live_by_persistent_id_.erase(pit);
        } else {
            ++pit;
        }
    }
    recompute_state_counts();
}

Result<WorldStreamer::StagedCellRestore> WorldStreamer::stage_restore_cell_states(
    Vec3 primary_source,
    std::span<const scene::GridCoord> loaded_cells,
    std::span<const scene::EntityId> missing_saved_ids) const {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "WorldStreamer not initialized"));
    }
    if (!std::isfinite(primary_source.x) || !std::isfinite(primary_source.y) || !std::isfinite(primary_source.z)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Non-finite streaming primary source"));
    }

    auto impl = std::make_shared<StagedCellRestoreImpl>();
    impl->primary_source = primary_source;
    impl->need_replenish = !missing_saved_ids.empty();

    std::unordered_set<scene::GridCoord, scene::GridCoordHash> seen_coords;
    seen_coords.reserve(loaded_cells.size());
    for (const scene::GridCoord& coord : loaded_cells) {
        if (!seen_coords.insert(coord).second) {
            continue;
        }
        auto cit = cells_.find(coord);
        if (cit == cells_.end()) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                std::format("Saved streamed cell ({}, {}) does not exist in active world partition",
                            coord.x, coord.z)));
        }
        const CellRuntime& cell = cit->second;
        const std::filesystem::path abs_scene_path = base_dir_.empty()
            ? std::filesystem::path(cell.desc.scene_path)
            : (base_dir_ / cell.desc.scene_path);
        const std::filesystem::path cell_base_dir = abs_scene_path.parent_path();

        auto payload_res = load_cell_payload_from_disk(abs_scene_path, cell_base_dir, nullptr);
        if (!payload_res) {
            return std::unexpected(payload_res.error());
        }
        // Also dry-validate non-file URIs (proc://, tex://, asset://, external deps) via StagedScene
        // with immediate RAII rollback so zero live assets or cells are mutated on any cell error!
        if (assets_ != nullptr) {
            auto dry_staged = scene::StagedScene::stage_document(
                payload_res->expanded_doc, *assets_, payload_res->cell_base_dir, true);
            if (!dry_staged) {
                return std::unexpected(dry_staged.error());
            }
            dry_staged->rollback();
        }
        impl->target_loaded_cells.push_back(coord);
        impl->payloads.emplace(coord, std::make_shared<AsyncCellPayload>(std::move(*payload_res)));
    }
    std::sort(impl->target_loaded_cells.begin(), impl->target_loaded_cells.end());

    return StagedCellRestore{std::move(impl)};
}

Status WorldStreamer::commit_staged_cell_states(StagedCellRestore&& staged) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "WorldStreamer not initialized"));
    }
    if (!staged.valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid StagedCellRestore"));
    }

    StagedCellRestoreImpl& impl = *staged.impl;

    for (const scene::GridCoord& coord : sorted_coords_) {
        cancel_cell_job(cells_.at(coord));
    }

    // Prune any entities that were destroyed directly in World so live_by_persistent_id_ is accurate!
    prune_dead_entities();

    set_primary_source(impl.primary_source);

    std::unordered_set<scene::GridCoord, scene::GridCoordHash> want_loaded(
        impl.target_loaded_cells.begin(), impl.target_loaded_cells.end());

    const float hlod_r = manifest_.grid.hlod_radius_m;
    bool unloaded_any = false;

    for (const scene::GridCoord& coord : sorted_coords_) {
        CellRuntime& cell = cells_.at(coord);
        if (want_loaded.contains(coord)) {
            continue;
        }
        if (cell.state == CellStreamState::Loaded) {
            unload_cell_entities(cell);
            unloaded_any = true;
        }
        const float dist = compute_cell_effective_distance(coord);
        cell.last_distance = dist;
        if (hlod_r > 0.0f && dist <= hlod_r && cell.desc.hlod.enabled) {
            ensure_hlod_proxy(cell);
            cell.state = CellStreamState::HlodOnly;
        } else {
            if (cell.hlod_entity.is_valid()) {
                destroy_hlod_proxy(cell);
                unloaded_any = true;
            }
            cell.state = CellStreamState::Unloaded;
        }
    }

    for (const scene::GridCoord& coord : sorted_coords_) {
        if (!want_loaded.contains(coord)) {
            continue;
        }
        CellRuntime& cell = cells_.at(coord);
        cell.load_failed = false;
        const bool already_loaded = (cell.state == CellStreamState::Loaded);
        if (already_loaded && !impl.need_replenish) {
            continue;
        }
        auto pit = impl.payloads.find(coord);
        if (pit == impl.payloads.end() || !pit->second) {
            return std::unexpected(make_error(
                ErrorCode::Internal,
                std::format("Missing staged payload for cell ({}, {})", coord.x, coord.z)));
        }
        if (auto st = commit_cell_payload(cell, *pit->second, already_loaded); !st) {
            last_error_ = st.error().message;
            ++stats_.total_failed_loads;
            cell.load_failed = true;
            return st;
        }
    }

    if (world_) {
        ecs::propagate_transforms(*world_);
    }
    if (unloaded_any && config_.auto_evict_on_unload) {
        (void)evict_unused_assets();
    }
    recompute_state_counts();
    return {};
}

Status WorldStreamer::restore_cell_states(Vec3 primary_source,
                                          std::span<const scene::GridCoord> loaded_cells,
                                          std::span<const scene::EntityId> missing_saved_ids) {
    auto staged = stage_restore_cell_states(primary_source, loaded_cells, missing_saved_ids);
    if (!staged) {
        last_error_ = staged.error().message;
        return std::unexpected(staged.error());
    }
    return commit_staged_cell_states(std::move(*staged));
}

bool WorldStreamer::entity_owning_cell(ecs::Entity entity, scene::GridCoord& out_coord) const noexcept {
    auto it = entity_owner_cell_.find(entity.packed());
    if (it == entity_owner_cell_.end()) return false;
    out_coord = it->second;
    return true;
}

uint32_t WorldStreamer::pending_job_count() const noexcept {
    uint32_t cnt = 0u;
    for (const auto& [_, cell] : cells_) {
        if (cell.inflight_job && !cell.inflight_job->done.load(std::memory_order_acquire)) {
            ++cnt;
        }
    }
    return cnt;
}

WorldStreamerStats WorldStreamer::stats() const noexcept {
    return stats_;
}

} // namespace stratum::runtime
