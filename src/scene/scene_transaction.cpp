#include "stratum/scene/scene_transaction.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/prefab.hpp"

#include <cmath>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace stratum::scene {

namespace {

Quat quat_from_basis(Vec3 col0, Vec3 col1, Vec3 col2) noexcept {
    const float m00 = col0.x, m01 = col1.x, m02 = col2.x;
    const float m10 = col0.y, m11 = col1.y, m12 = col2.y;
    const float m20 = col0.z, m21 = col1.z, m22 = col2.z;

    const float trace = m00 + m11 + m22;
    Quat q;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    return q.normalized();
}

Quat look_at_rotation(Float3 pos, Float3 target) noexcept {
    Vec3 fwd = Vec3(target) - Vec3(pos);
    if (length_sq(fwd) <= 1e-12f) {
        return Quat::identity();
    }
    fwd = normalize(fwd);
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.999f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_up = cross(right, fwd);
    return quat_from_basis(right, cam_up, -fwd);
}

class WorldRollbackGuard {
public:
    explicit WorldRollbackGuard(ecs::World& w, size_t reserve_count) : world_(&w) {
        created_.reserve(reserve_count);
    }

    ~WorldRollbackGuard() noexcept {
        rollback();
    }

    WorldRollbackGuard(const WorldRollbackGuard&) = delete;
    WorldRollbackGuard& operator=(const WorldRollbackGuard&) = delete;

    void track(ecs::Entity e) {
        created_.push_back(e);
    }

    void dismiss() noexcept { armed_ = false; }

    void rollback() noexcept {
        if (!armed_ || !world_) {
            return;
        }
        armed_ = false;
        for (auto it = created_.rbegin(); it != created_.rend(); ++it) {
            if (world_->is_alive(*it)) {
                world_->destroy_entity(*it);
            }
        }
    }

private:
    ecs::World* world_ = nullptr;
    std::vector<ecs::Entity> created_;
    bool armed_ = true;
};

class ScopedAssetTracker {
public:
    explicit ScopedAssetTracker(assets::AssetRegistry& registry) : registry_(&registry) {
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

    ~ScopedAssetTracker() noexcept {
        rollback();
    }

    ScopedAssetTracker(const ScopedAssetTracker&) = delete;
    ScopedAssetTracker& operator=(const ScopedAssetTracker&) = delete;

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

    void transfer_to(std::vector<uint64_t>& out_meshes,
                     std::vector<uint64_t>& out_textures) noexcept {
        out_meshes = std::move(new_meshes_);
        out_textures = std::move(new_textures_);
        armed_ = false;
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

Status verify_readable_file(std::string_view uri,
                            const std::filesystem::path& base_dir,
                            std::string_view dep_kind,
                            const assets::AssetDatabase* db) {
    if (uri.empty()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::string("Empty ") + std::string(dep_kind) + " URI"));
    }

    std::filesystem::path p;
    if (uri.starts_with("asset://")) {
        if (!db) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                std::string("Cannot resolve asset:// ") + std::string(dep_kind) + " URI without AssetDatabase: " + std::string(uri)));
        }
        auto resolved = db->resolve_uri(uri, base_dir);
        if (!resolved) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                std::string("Missing ") + std::string(dep_kind) + " asset UUID: " + std::string(uri)));
        }
        p = *resolved;
    } else {
        std::string_view raw = uri;
        if (raw.starts_with("file://")) {
            raw.remove_prefix(7);
        } else if (raw.find("://") != std::string_view::npos) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::string("Unsupported ") + std::string(dep_kind) + " URI scheme: " + std::string(uri)));
        }

        if (raw.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::string("Empty ") + std::string(dep_kind) + " file path"));
        }

        p = std::filesystem::path(raw);
        if (p.is_relative() && !base_dir.empty()) {
            p = base_dir / p;
        }
    }

    std::error_code ec;
    if (!std::filesystem::exists(p, ec) || ec ||
        !std::filesystem::is_regular_file(p, ec) || ec) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            std::string("Missing ") + std::string(dep_kind) + " dependency: " + p.string()));
    }

    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            std::string("Unreadable ") + std::string(dep_kind) + " dependency: " + p.string()));
    }
    return {};
}

Status verify_entity_external_deps(const SceneEntity& se,
                                   const std::filesystem::path& base_dir,
                                   const assets::AssetDatabase* db) {
    if (se.skeleton) {
        if (auto st = verify_readable_file(se.skeleton->uri, base_dir, "skeleton", db); !st) {
            return st;
        }
        if (!se.skeleton->anim_graph_uri.empty()) {
            if (auto st = verify_readable_file(se.skeleton->anim_graph_uri, base_dir, "anim_graph", db); !st) {
                return st;
            }
        }
    }

    if (se.audio) {
        if (se.audio->uri.starts_with("audio://")) {
            if (se.audio->streamed) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Procedural audio:// URI cannot be streamed: " + se.audio->uri));
            }
            const std::string_view spec = std::string_view(se.audio->uri).substr(8);
            const bool valid_proc =
                spec == "sine" || spec.starts_with("sine/") ||
                spec == "pulse" || spec.starts_with("pulse/") ||
                spec == "noise";
            if (!valid_proc) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Unknown procedural audio URI: " + se.audio->uri));
            }
        } else {
            if (auto st = verify_readable_file(se.audio->uri, base_dir, "audio", db); !st) {
                return st;
            }
        }
    }

    if (se.script) {
        if (auto st = verify_readable_file(se.script->uri, base_dir, "script", db); !st) {
            return st;
        }
    }

    if (se.terrain && !se.terrain->heightmap_uri.empty()) {
        if (auto st = verify_readable_file(se.terrain->heightmap_uri, base_dir, "terrain_heightmap", db); !st) {
            return st;
        }
    }

    if (se.foliage && !se.foliage->foliage_uri.empty()) {
        if (auto st = verify_readable_file(se.foliage->foliage_uri, base_dir, "foliage_data", db); !st) {
            return st;
        }
    }

    if (!se.material_graph_uri.empty()) {
        if (auto st = verify_readable_file(se.material_graph_uri, base_dir, "material_graph", db); !st) {
            return st;
        }
    }

    if (se.ai_agent && !se.ai_agent->behavior_tree_uri.empty()) {
        if (auto st = verify_readable_file(se.ai_agent->behavior_tree_uri, base_dir, "behavior_tree", db); !st) {
            return st;
        }
    }

    if (se.particle_emitter && !se.particle_emitter->vfx_uri.empty()) {
        if (auto st = verify_readable_file(se.particle_emitter->vfx_uri, base_dir, "vfx_graph", db); !st) {
            return st;
        }
    }

    return {};
}

Result<ResolvedEntityAssets> resolve_entity_assets_tracked(const SceneEntity& se,
                                                           assets::AssetRegistry& assets,
                                                           const std::filesystem::path& base_dir,
                                                           ScopedAssetTracker& tracker) {
    ResolvedEntityAssets resolved{};

    if (!se.mesh.empty()) {
        auto asset_res = assets.load_mesh(se.mesh, base_dir);
        if (!asset_res) {
            return std::unexpected(asset_res.error());
        }
        tracker.record_mesh(*asset_res);
        resolved.has_mesh = true;
        resolved.mesh_id = *asset_res;
        if (const assets::MeshData* md = assets.get_mesh(*asset_res)) {
            resolved.bounds_min = md->aabb_min;
            resolved.bounds_max = md->aabb_max;
        }
    }

    auto load_tex = [&](const std::string& uri, bool srgb, const std::filesystem::path& tex_base, uint64_t& out_id) -> Status {
        if (uri.empty()) {
            out_id = 0;
            return {};
        }
        auto tex_res = assets.load_texture(uri, tex_base, srgb);
        if (!tex_res) {
            return std::unexpected(tex_res.error());
        }
        tracker.record_texture(*tex_res);
        out_id = *tex_res;
        return {};
    };

    if (se.material) {
        if (auto st = load_tex(se.material->albedo_tex, true, base_dir, resolved.albedo_tex_id); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = load_tex(se.material->normal_tex, false, base_dir, resolved.normal_tex_id); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = load_tex(se.material->orm_tex, false, base_dir, resolved.orm_tex_id); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = load_tex(se.material->emissive_tex, true, base_dir, resolved.emissive_tex_id); !st) {
            return std::unexpected(st.error());
        }
        if (!se.material->virtual_tex.empty()) {
            resolved.virtual_tex_id = assets::AssetRegistry::compute_asset_id(se.material->virtual_tex);
        }
    }

    if (!se.material_graph_uri.empty()) {
        std::filesystem::path mat_path;
        if (se.material_graph_uri.starts_with("asset://")) {
            if (!assets.asset_database()) {
                return std::unexpected(make_error(
                    ErrorCode::NotFound,
                    "Cannot resolve asset:// material_graph URI without AssetDatabase: " + se.material_graph_uri));
            }
            auto r = assets.asset_database()->resolve_uri(se.material_graph_uri, base_dir);
            if (!r) {
                return std::unexpected(make_error(
                    ErrorCode::NotFound,
                    "Missing material_graph asset UUID: " + se.material_graph_uri));
            }
            mat_path = *r;
        } else {
            std::string_view raw = se.material_graph_uri;
            if (raw.starts_with("file://")) raw.remove_prefix(7);
            mat_path = std::filesystem::path(raw);
            if (mat_path.is_relative() && !base_dir.empty()) {
                mat_path = base_dir / mat_path;
            }
        }

        auto graph_res = load_stmat(mat_path);
        if (!graph_res) {
            return std::unexpected(graph_res.error());
        }
        auto comp_res = compile_material_graph(*graph_res);
        if (!comp_res) {
            return std::unexpected(comp_res.error());
        }

        const std::filesystem::path mat_dir = mat_path.parent_path();
        const SceneMaterial& bm = comp_res->baked_material;
        auto load_mat_slot = [&](const std::string& uri, bool srgb, uint64_t& out_id) -> Status {
            if (uri.empty()) {
                out_id = 0u;
                return {};
            }
            return load_tex(uri, srgb, mat_dir, out_id);
        };
        if (auto st = load_mat_slot(bm.albedo_tex, comp_res->texture_slot_srgb[0], resolved.albedo_tex_id); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = load_mat_slot(bm.normal_tex, comp_res->texture_slot_srgb[1], resolved.normal_tex_id); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = load_mat_slot(bm.orm_tex, comp_res->texture_slot_srgb[2], resolved.orm_tex_id); !st) {
            return std::unexpected(st.error());
        }
        if (auto st = load_mat_slot(bm.emissive_tex, comp_res->texture_slot_srgb[3], resolved.emissive_tex_id); !st) {
            return std::unexpected(st.error());
        }

        resolved.custom_material_id = comp_res->graph_hash;
        resolved.baked_material_graph = bm;
    }

    if (se.particle_emitter && !se.particle_emitter->texture_uri.empty()) {
        auto tex_res = assets.load_texture(se.particle_emitter->texture_uri, base_dir, true);
        if (!tex_res) {
            return std::unexpected(tex_res.error());
        }
        tracker.record_texture(*tex_res);
        resolved.particle_tex_id = *tex_res;
    }

    if (se.terrain) {
        const SceneTerrain& tr = *se.terrain;
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (!tr.layer_albedo_uri[i].empty()) {
                auto tex_res = assets.load_texture(tr.layer_albedo_uri[i], base_dir, true);
                if (!tex_res) {
                    return std::unexpected(tex_res.error());
                }
                tracker.record_texture(*tex_res);
                resolved.terrain_layer_tex_ids[i] = *tex_res;
            }
        }

        terrain::TerrainAutoSplatParams sp{};
        sp.rock_slope_deg = tr.rock_slope_deg;
        sp.snow_height_frac = tr.snow_height_frac;
        sp.dirt_height_frac = tr.dirt_height_frac;

        auto td = std::make_shared<terrain::TerrainData>();
        if (!tr.heightmap_uri.empty()) {
            std::filesystem::path hm_path;
            if (tr.heightmap_uri.starts_with("asset://") && assets.asset_database()) {
                auto r = assets.asset_database()->resolve_uri(tr.heightmap_uri, base_dir);
                if (!r) {
                    return std::unexpected(make_error(
                        ErrorCode::NotFound, "Unresolved terrain heightmap URI: " + tr.heightmap_uri));
                }
                hm_path = *r;
            } else {
                std::string_view raw = tr.heightmap_uri;
                if (raw.starts_with("file://")) raw = raw.substr(7);
                hm_path = std::filesystem::path(raw);
                if (hm_path.is_relative() && !base_dir.empty()) {
                    hm_path = base_dir / hm_path;
                }
            }
            auto loaded = terrain::TerrainData::load_heightmap_image(
                hm_path, tr.world_size_x, tr.world_size_z, tr.height_scale, sp);
            if (!loaded) {
                return std::unexpected(loaded.error());
            }
            *td = std::move(*loaded);
        } else {
            terrain::TerrainProceduralParams pp{};
            pp.seed = tr.procedural_seed;
            pp.octaves = tr.procedural_octaves;
            pp.frequency = tr.procedural_frequency;
            pp.lacunarity = tr.procedural_lacunarity;
            pp.gain = tr.procedural_gain;
            pp.ridge_weight = tr.procedural_ridge;
            pp.flat_center_radius = tr.flat_center_radius;
            pp.flat_center_blend = tr.flat_center_blend;
            pp.flat_center_height = tr.flat_center_height;
            pp.flat_center_xz = tr.flat_center_xz;
            if (auto st = td->generate_procedural(tr.width, tr.depth, tr.world_size_x, tr.world_size_z,
                                                  tr.height_scale, pp, sp); !st) {
                return std::unexpected(st.error());
            }
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            td->layers()[i].albedo = tr.layer_albedo[i];
            td->layers()[i].roughness = tr.layer_roughness[i];
            td->layers()[i].metallic = tr.layer_metallic[i];
            td->layers()[i].tiling = tr.layer_tiling[i];
            td->layers()[i].albedo_tex = tr.layer_albedo_uri[i];
            td->layers()[i].albedo_tex_id = resolved.terrain_layer_tex_ids[i];
        }
        resolved.terrain_data = std::move(td);
    }

    if (se.foliage) {
        const SceneFoliage& fl = *se.foliage;
        auto fd = std::make_shared<terrain::FoliageData>();
        uint64_t dh = 14695981039346656037ULL;
        auto mix_u64 = [&](uint64_t v) noexcept {
            dh ^= v;
            dh *= 1099511628211ULL;
        };
        auto mix_f32 = [&](float f) noexcept {
            uint32_t bits = 0u;
            std::memcpy(&bits, &f, sizeof(bits));
            mix_u64(bits);
        };
        auto mix_str = [&](std::string_view sv) noexcept {
            mix_u64(fnv1a_64(sv));
        };
        mix_str(fl.foliage_uri);
        mix_str(fl.terrain_entity);
        mix_u64(fl.visible ? 1u : 0u);
        mix_u64(fl.cast_shadows ? 1u : 0u);
        mix_f32(fl.global_wind_strength);
        mix_f32(fl.global_cull_scale);

        if (!fl.foliage_uri.empty()) {
            std::filesystem::path fl_path;
            if (fl.foliage_uri.starts_with("asset://") && assets.asset_database()) {
                auto r = assets.asset_database()->resolve_uri(fl.foliage_uri, base_dir);
                if (!r) {
                    return std::unexpected(make_error(
                        ErrorCode::NotFound, "Unresolved foliage URI: " + fl.foliage_uri));
                }
                fl_path = *r;
            } else {
                std::string_view raw = fl.foliage_uri;
                if (raw.starts_with("file://")) raw = raw.substr(7);
                fl_path = std::filesystem::path(raw);
                if (fl_path.is_relative() && !base_dir.empty()) {
                    fl_path = base_dir / fl_path;
                }
            }
            auto loaded = terrain::FoliageData::load_stfoliage(fl_path);
            if (!loaded) {
                return std::unexpected(loaded.error());
            }
            *fd = std::move(*loaded);
            resolved.foliage_layer_mesh_ids.reserve(fd->layers().size());
            resolved.foliage_layer_tex_ids.reserve(fd->layers().size());
            for (auto& layer : fd->layers()) {
                uint64_t mid = 0u;
                if (!layer.desc.mesh_uri.empty()) {
                    auto mesh_res = assets.load_mesh(layer.desc.mesh_uri, base_dir);
                    if (!mesh_res) {
                        return std::unexpected(mesh_res.error());
                    }
                    tracker.record_mesh(*mesh_res);
                    mid = *mesh_res;
                }
                uint64_t tid = 0u;
                if (!layer.desc.albedo_tex_uri.empty()) {
                    auto tex_res = assets.load_texture(layer.desc.albedo_tex_uri, base_dir, true);
                    if (!tex_res) {
                        return std::unexpected(tex_res.error());
                    }
                    tracker.record_texture(*tex_res);
                    tid = *tex_res;
                }
                layer.desc.mesh_asset_id = mid;
                layer.desc.albedo_tex_id = tid;
                resolved.foliage_layer_mesh_ids.push_back(mid);
                resolved.foliage_layer_tex_ids.push_back(tid);
                mix_u64(mid);
                mix_u64(tid);
            }
            mix_u64(fd->compute_checksum());
            resolved.foliage_desc_hash = (dh == 0u) ? 1u : dh;
            resolved.foliage_data = std::move(fd);
        } else {
        resolved.foliage_layer_mesh_ids.reserve(fl.layers.size());
        resolved.foliage_layer_tex_ids.reserve(fl.layers.size());
        for (const SceneFoliageLayer& layer : fl.layers) {
            uint64_t mid = 0u;
            if (!layer.mesh.empty()) {
                auto mesh_res = assets.load_mesh(layer.mesh, base_dir);
                if (!mesh_res) {
                    return std::unexpected(mesh_res.error());
                }
                tracker.record_mesh(*mesh_res);
                mid = *mesh_res;
            }
            uint64_t tid = 0u;
            if (!layer.albedo_tex.empty()) {
                auto tex_res = assets.load_texture(layer.albedo_tex, base_dir, true);
                if (!tex_res) {
                    return std::unexpected(tex_res.error());
                }
                tracker.record_texture(*tex_res);
                tid = *tex_res;
            }
            resolved.foliage_layer_mesh_ids.push_back(mid);
            resolved.foliage_layer_tex_ids.push_back(tid);
        }

        // Build base FoliageData + deterministic descriptor hash; final terrain scatter runs in
        // stage_document once all entities' terrains are staged (or immediately if own terrain exists).
        for (size_t li = 0u; li < fl.layers.size(); ++li) {
            const SceneFoliageLayer& sl = fl.layers[li];
            terrain::FoliageLayerDesc desc{};
            desc.name = sl.name;
            desc.mesh_uri = sl.mesh;
            desc.mesh_asset_id = resolved.foliage_layer_mesh_ids[li];
            desc.albedo = sl.albedo;
            desc.roughness = sl.roughness;
            desc.metallic = sl.metallic;
            desc.alpha_cutoff = sl.alpha_cutoff;
            desc.albedo_tex_uri = sl.albedo_tex;
            desc.albedo_tex_id = resolved.foliage_layer_tex_ids[li];
            desc.placement_mode = (sl.placement_mode == 1u)
                ? terrain::FoliagePlacementMode::JitteredGrid
                : terrain::FoliagePlacementMode::PoissonDisk;
            desc.min_spacing_m = sl.min_spacing;
            desc.density_scale = sl.density_scale;
            desc.min_height = sl.min_height;
            desc.max_height = sl.max_height;
            desc.max_slope_deg = sl.max_slope_deg;
            desc.splat_layer_index = sl.splat_layer;
            desc.min_splat_weight = sl.min_splat_weight;
            desc.min_scale = sl.min_scale;
            desc.max_scale = sl.max_scale;
            desc.align_to_normal_weight = sl.align_to_normal;
            desc.wind_strength = sl.wind_strength;
            desc.wind_frequency = sl.wind_frequency;
            desc.cull_distance_m = sl.cull_distance;
            desc.seed = sl.seed;
            desc.max_instances = sl.max_instances;
            desc.cast_shadows = sl.cast_shadows;
            desc.double_sided = sl.double_sided;
            desc.visible = sl.visible;
            desc.exclusion_boxes.reserve(sl.exclusion_boxes.size());
            for (const auto& b : sl.exclusion_boxes) {
                desc.exclusion_boxes.push_back(terrain::FoliageExclusionBox{b.min, b.max});
            }
            if (sl.density_map_width > 0u && sl.density_map_height > 0u &&
                sl.density_map_values.size() ==
                    static_cast<size_t>(sl.density_map_width) * static_cast<size_t>(sl.density_map_height)) {
                desc.density_map.width = sl.density_map_width;
                desc.density_map.height = sl.density_map_height;
                desc.density_map.values.assign(sl.density_map_values.begin(), sl.density_map_values.end());
            }

            mix_str(desc.name);
            mix_str(desc.mesh_uri);
            mix_u64(desc.mesh_asset_id);
            mix_u64(desc.albedo_tex_id);
            mix_f32(desc.albedo.x); mix_f32(desc.albedo.y); mix_f32(desc.albedo.z); mix_f32(desc.albedo.w);
            mix_f32(desc.roughness); mix_f32(desc.metallic); mix_f32(desc.alpha_cutoff);
            mix_u64(static_cast<uint64_t>(desc.placement_mode));
            mix_f32(desc.min_spacing_m); mix_f32(desc.density_scale);
            mix_f32(desc.min_height); mix_f32(desc.max_height); mix_f32(desc.max_slope_deg);
            mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(desc.splat_layer_index)));
            mix_f32(desc.min_splat_weight);
            mix_f32(desc.min_scale); mix_f32(desc.max_scale); mix_f32(desc.align_to_normal_weight);
            mix_f32(desc.wind_strength); mix_f32(desc.wind_frequency); mix_f32(desc.cull_distance_m);
            mix_u64(desc.seed); mix_u64(desc.max_instances);
            mix_u64((desc.cast_shadows ? 1u : 0u) | (desc.double_sided ? 2u : 0u) | (desc.visible ? 4u : 0u));
            mix_u64(static_cast<uint64_t>(desc.exclusion_boxes.size()));
            for (const auto& b : desc.exclusion_boxes) {
                mix_f32(b.min.x); mix_f32(b.min.y); mix_f32(b.min.z);
                mix_f32(b.max.x); mix_f32(b.max.y); mix_f32(b.max.z);
            }
            mix_u64(desc.density_map.width);
            mix_u64(desc.density_map.height);
            for (float dv : desc.density_map.values) {
                mix_f32(dv);
            }
            (void)fd->add_layer(std::move(desc));
        }

        if (resolved.terrain_data && resolved.terrain_data->is_valid()) {
            mix_u64(resolved.terrain_data->compute_checksum());
            mix_f32(se.pos.x);
            mix_f32(se.pos.y);
            mix_f32(se.pos.z);
            terrain::regenerate_foliage(*fd, *resolved.terrain_data, Vec3(se.pos));
        }
        resolved.foliage_desc_hash = (dh == 0u) ? 1u : dh;
        resolved.foliage_data = std::move(fd);
        }
    }

    return resolved;
}

void ensure_audio_listener_on_primary_camera(ecs::World& world, const EntityMap& emap) {
    if (emap.audio_bindings.empty() || emap.cameras.empty()) {
        return;
    }
    ecs::Entity listener_cam = ecs::Entity::null();
    for (const auto& [cname, ce] : emap.cameras) {
        (void)cname;
        if (!world.is_alive(ce)) continue;
        if (const auto* cc = world.get<ecs::CameraComponent>(ce); cc && cc->primary) {
            listener_cam = ce;
            break;
        }
    }
    if (!listener_cam.is_valid()) {
        for (const auto& [cname, ce] : emap.cameras) {
            (void)cname;
            if (world.is_alive(ce)) {
                listener_cam = ce;
                break;
            }
        }
    }
    if (listener_cam.is_valid() && !world.get<ecs::AudioListenerComponent>(listener_cam)) {
        world.add_component(listener_cam, ecs::AudioListenerComponent{});
    }
}

} // namespace

StagedScene::~StagedScene() noexcept {
    rollback();
}

StagedScene::StagedScene(StagedScene&& other) noexcept
    : assets_(std::exchange(other.assets_, nullptr)),
      doc_(std::move(other.doc_)),
      expanded_doc_(std::move(other.expanded_doc_)),
      prefab_files_(std::move(other.prefab_files_)),
      source_path_(std::move(other.source_path_)),
      base_dir_(std::move(other.base_dir_)),
      resolved_entities_(std::move(other.resolved_entities_)),
      newly_loaded_meshes_(std::move(other.newly_loaded_meshes_)),
      newly_loaded_textures_(std::move(other.newly_loaded_textures_)),
      committed_(std::exchange(other.committed_, true)) {}

StagedScene& StagedScene::operator=(StagedScene&& other) noexcept {
    if (this != &other) {
        rollback();
        assets_ = std::exchange(other.assets_, nullptr);
        doc_ = std::move(other.doc_);
        expanded_doc_ = std::move(other.expanded_doc_);
        prefab_files_ = std::move(other.prefab_files_);
        source_path_ = std::move(other.source_path_);
        base_dir_ = std::move(other.base_dir_);
        resolved_entities_ = std::move(other.resolved_entities_);
        newly_loaded_meshes_ = std::move(other.newly_loaded_meshes_);
        newly_loaded_textures_ = std::move(other.newly_loaded_textures_);
        committed_ = std::exchange(other.committed_, true);
    }
    return *this;
}

void StagedScene::rollback() noexcept {
    if (committed_ || !assets_) {
        newly_loaded_meshes_.clear();
        newly_loaded_textures_.clear();
        assets_ = nullptr;
        committed_ = true;
        return;
    }
    for (uint64_t id : newly_loaded_meshes_) {
        (void)assets_->unload_mesh(id);
    }
    for (uint64_t id : newly_loaded_textures_) {
        (void)assets_->unload_texture(id);
    }
    newly_loaded_meshes_.clear();
    newly_loaded_textures_.clear();
    assets_ = nullptr;
    committed_ = true;
}

Result<ResolvedEntityAssets> StagedScene::resolve_single_entity_assets(
    const SceneEntity& entity_desc,
    assets::AssetRegistry& assets,
    const std::filesystem::path& base_dir,
    std::vector<uint64_t>* out_new_meshes,
    std::vector<uint64_t>* out_new_textures) {
    ScopedAssetTracker tracker(assets);
    auto res = resolve_entity_assets_tracked(entity_desc, assets, base_dir, tracker);
    if (!res) {
        return std::unexpected(res.error());
    }
    if (out_new_meshes && out_new_textures) {
        tracker.transfer_to(*out_new_meshes, *out_new_textures);
    } else {
        tracker.dismiss();
    }
    return *res;
}

void StagedScene::apply_entity_components(const SceneEntity& se,
                                          const ResolvedEntityAssets& resolved,
                                          ecs::World& world,
                                          ecs::Entity target,
                                          EntityMap* out_bindings) {
    if (se.id.is_valid()) {
        world.add_component(target, ecs::PersistentIdComponent{se.id.hi, se.id.lo});
    } else if (world.has<ecs::PersistentIdComponent>(target)) {
        world.remove_component<ecs::PersistentIdComponent>(target);
    }

    if (auto* nc = world.get<ecs::NameComponent>(target)) {
        nc->set_name(se.name);
    } else {
        ecs::NameComponent n{};
        n.set_name(se.name);
        world.add_component(target, n);
    }

    {
        const Quat rot = Quat::from_euler_xyz(
            radians(se.rot.x), radians(se.rot.y), radians(se.rot.z));
        if (auto* existing = world.get<ecs::TransformComponent>(target)) {
            existing->position = se.pos;
            existing->rotation = rot;
            existing->scale = se.scale;
            existing->dirty = true;
        } else {
            ecs::TransformComponent tf{};
            tf.position = se.pos;
            tf.rotation = rot;
            tf.scale = se.scale;
            tf.dirty = true;
            world.add_component(target, tf);
        }
    }

    if (resolved.has_mesh) {
        if (auto* existing = world.get<ecs::MeshRendererComponent>(target)) {
            existing->mesh_asset_id = resolved.mesh_id;
            existing->bounds_min = resolved.bounds_min;
            existing->bounds_max = resolved.bounds_max;
            existing->visible = se.visible;
        } else {
            ecs::MeshRendererComponent mr{};
            mr.mesh_asset_id = resolved.mesh_id;
            mr.bounds_min = resolved.bounds_min;
            mr.bounds_max = resolved.bounds_max;
            mr.visible = se.visible;
            world.add_component(target, mr);
        }
    } else if (!se.skeleton.has_value() && world.has<ecs::MeshRendererComponent>(target)) {
        world.remove_component<ecs::MeshRendererComponent>(target);
    }

    if (resolved.baked_material_graph.has_value()) {
        const SceneMaterial& bm = *resolved.baked_material_graph;
        ecs::MaterialComponent mc{};
        if (const auto* old = world.get<ecs::MaterialComponent>(target)) {
            mc = *old;
        }
        mc.base_color = bm.albedo;
        mc.metallic = bm.metallic;
        mc.roughness = bm.roughness;
        mc.emissive = bm.emissive;
        mc.flags = bm.flags;
        mc.albedo_tex_id = resolved.albedo_tex_id;
        mc.normal_tex_id = resolved.normal_tex_id;
        mc.orm_tex_id = resolved.orm_tex_id;
        mc.emissive_tex_id = resolved.emissive_tex_id;
        mc.virtual_tex_id = resolved.virtual_tex_id;
        mc.clearcoat = bm.clearcoat;
        mc.clearcoat_roughness = bm.clearcoat_roughness;
        mc.sheen = bm.sheen;
        mc.sheen_color = bm.sheen_color;
        mc.subsurface = bm.subsurface;
        mc.subsurface_color = bm.subsurface_color;
        mc.alpha_mode = bm.alpha_mode;
        mc.alpha_cutoff = bm.alpha_cutoff;
        mc.emissive_color = bm.emissive_color;
        mc.custom_material_id = resolved.custom_material_id;
        world.add_component(target, mc);

        if (out_bindings && !se.material_graph_uri.empty()) {
            out_bindings->material_graph_bindings.push_back(SceneResourceBinding{
                target,
                se.material_graph_uri,
                std::format("{:016x}", resolved.custom_material_id),
                0.0f,
                bm.alpha_mode == 2u
            });
        }
    } else if (se.material) {
        ecs::MaterialComponent mc{};
        if (const auto* old = world.get<ecs::MaterialComponent>(target)) {
            mc = *old;
        }
        mc.base_color = se.material->albedo;
        mc.metallic = se.material->metallic;
        mc.roughness = se.material->roughness;
        mc.emissive = se.material->emissive;
        mc.flags = se.material->flags;
        mc.albedo_tex_id = resolved.albedo_tex_id;
        mc.normal_tex_id = resolved.normal_tex_id;
        mc.orm_tex_id = resolved.orm_tex_id;
        mc.emissive_tex_id = resolved.emissive_tex_id;
        mc.virtual_tex_id = resolved.virtual_tex_id;
        mc.clearcoat = se.material->clearcoat;
        mc.clearcoat_roughness = se.material->clearcoat_roughness;
        mc.sheen = se.material->sheen;
        mc.sheen_color = se.material->sheen_color;
        mc.subsurface = se.material->subsurface;
        mc.subsurface_color = se.material->subsurface_color;
        mc.alpha_mode = se.material->alpha_mode;
        mc.alpha_cutoff = se.material->alpha_cutoff;
        mc.emissive_color = se.material->emissive_color;
        mc.custom_material_id = 0u;
        world.add_component(target, mc);
    } else if (resolved.has_mesh || se.skeleton.has_value()) {
        world.add_component(target, ecs::MaterialComponent{});
    } else if (world.has<ecs::MaterialComponent>(target)) {
        world.remove_component<ecs::MaterialComponent>(target);
    }

    if (se.skeleton) {
        const uint64_t skel_id = assets::AssetRegistry::compute_asset_id(se.skeleton->uri);
        ecs::SkinnedMeshComponent sk{};
        sk.skeleton_asset_id = skel_id;
        sk.active_clip_index = se.skeleton->clip;
        sk.speed = se.skeleton->speed;
        sk.playing = se.skeleton->playing;
        sk.looping = se.skeleton->looping;
        world.add_component(target, sk);

        if (!resolved.has_mesh) {
            if (auto* existing = world.get<ecs::MeshRendererComponent>(target)) {
                existing->mesh_asset_id = skel_id;
                existing->visible = se.visible;
            } else {
                ecs::MeshRendererComponent mr{};
                mr.mesh_asset_id = skel_id;
                mr.visible = se.visible;
                world.add_component(target, mr);
            }
        }

        if (out_bindings) {
            out_bindings->skeleton_bindings.push_back(SceneResourceBinding{
                target,
                se.skeleton->uri,
                std::to_string(se.skeleton->clip),
                se.skeleton->speed,
                se.skeleton->playing
            });
            if (!se.skeleton->anim_graph_uri.empty()) {
                out_bindings->anim_graph_bindings.push_back(SceneResourceBinding{
                    target,
                    se.skeleton->anim_graph_uri,
                    se.skeleton->uri,
                    se.skeleton->speed,
                    se.skeleton->playing
                });
            }
        }
    } else if (world.has<ecs::SkinnedMeshComponent>(target)) {
        world.remove_component<ecs::SkinnedMeshComponent>(target);
    }

    if (se.audio) {
        ecs::AudioSourceComponent ac{};
        const auto* old_ac = world.get<ecs::AudioSourceComponent>(target);
        if (old_ac) {
            ac = *old_ac;
        }
        const uint64_t next_clip = fnv1a_64(se.audio->uri);
        if (!old_ac || ac.clip_id != next_clip || ac.streamed != se.audio->streamed) {
            ac.voice_handle = UINT32_MAX;
        }
        ac.clip_id = next_clip;
        ac.volume = se.audio->volume;
        ac.pitch = se.audio->pitch;
        ac.min_distance = se.audio->min_distance;
        ac.max_distance = se.audio->max_distance;
        ac.looping = se.audio->looping;
        ac.spatial = se.audio->spatial;
        ac.playing = se.audio->playing;
        ac.streamed = se.audio->streamed;
        world.add_component(target, ac);

        if (out_bindings) {
            out_bindings->audio_bindings.push_back(SceneResourceBinding{
                target,
                se.audio->uri,
                se.audio->streamed ? "stream" : "clip",
                se.audio->volume,
                se.audio->playing
            });
        }
    } else if (world.has<ecs::AudioSourceComponent>(target)) {
        world.remove_component<ecs::AudioSourceComponent>(target);
    }

    if (se.script) {
        ecs::ScriptComponent sc{};
        const uint64_t next_script_id = fnv1a_64(se.script->uri);
        if (const auto* old_sc = world.get<ecs::ScriptComponent>(target)) {
            if (old_sc->script_id == next_script_id) {
                sc = *old_sc;
            }
        }
        sc.script_id = next_script_id;
        sc.enabled = se.script->enabled;
        world.add_component(target, sc);

        if (out_bindings) {
            out_bindings->script_bindings.push_back(SceneResourceBinding{
                target,
                se.script->uri,
                se.script->kind,
                0.0f,
                se.script->enabled
            });
        }
    } else if (world.has<ecs::ScriptComponent>(target)) {
        world.remove_component<ecs::ScriptComponent>(target);
    }

    if (se.network) {
        ecs::NetworkIdentityComponent net{};
        net.net_id = se.network->net_id;
        net.owner_client_id = se.network->owner_client_id;
        net.interest_radius = se.network->interest_radius;
        net.authority = se.network->authority;
        net.replicated = se.network->replicated;
        world.add_component(target, net);
    } else if (world.has<ecs::NetworkIdentityComponent>(target)) {
        world.remove_component<ecs::NetworkIdentityComponent>(target);
    }

    if (se.physics) {
        ecs::RigidBodyDescComponent rb{};
        if (const auto* old_rb = world.get<ecs::RigidBodyDescComponent>(target)) {
            rb = *old_rb;
        }
        rb.type = se.physics->body;
        rb.mass = se.physics->mass;
        rb.restitution = se.physics->restitution;
        rb.friction = se.physics->friction;
        rb.linear_damping = se.physics->linear_damping;
        rb.angular_damping = se.physics->angular_damping;
        world.add_component(target, rb);

        ecs::ColliderDescComponent col{};
        col.shape = se.physics->shape;
        col.half_extents = se.physics->half_extents;
        col.radius = se.physics->radius;
        col.half_height = se.physics->half_height;
        col.plane_normal = se.physics->plane_normal;
        col.plane_offset = se.physics->plane_offset;
        col.collision_layer = se.physics->collision_layer;
        col.collision_mask = se.physics->collision_mask;
        col.is_trigger = se.physics->is_trigger;
        col.enable_ccd = se.physics->enable_ccd;
        world.add_component(target, col);
    } else {
        if (world.has<ecs::RigidBodyDescComponent>(target)) {
            world.remove_component<ecs::RigidBodyDescComponent>(target);
        }
        if (world.has<ecs::ColliderDescComponent>(target)) {
            world.remove_component<ecs::ColliderDescComponent>(target);
        }
    }

    if (se.character_controller) {
        ecs::CharacterControllerComponent cc{};
        if (const auto* old_cc = world.get<ecs::CharacterControllerComponent>(target)) {
            cc = *old_cc;
        }
        cc.radius = se.character_controller->radius;
        cc.half_height = se.character_controller->half_height;
        cc.max_slope_deg = se.character_controller->max_slope_deg;
        cc.step_height = se.character_controller->step_height;
        cc.skin_width = se.character_controller->skin_width;
        cc.collision_layer = se.character_controller->collision_layer;
        cc.collision_mask = se.character_controller->collision_mask;
        world.add_component(target, cc);
    } else if (world.has<ecs::CharacterControllerComponent>(target)) {
        world.remove_component<ecs::CharacterControllerComponent>(target);
    }

    if (se.nav_agent) {
        ecs::NavAgentComponent na{};
        if (const auto* old_na = world.get<ecs::NavAgentComponent>(target)) {
            na = *old_na;
        }
        na.radius = se.nav_agent->radius;
        na.height = se.nav_agent->height;
        na.max_speed = se.nav_agent->max_speed;
        na.max_acceleration = se.nav_agent->max_acceleration;
        na.target = se.nav_agent->target;
        na.has_target = se.nav_agent->has_target;
        na.enabled = se.nav_agent->enabled;
        world.add_component(target, na);
    } else if (world.has<ecs::NavAgentComponent>(target)) {
        world.remove_component<ecs::NavAgentComponent>(target);
    }

    if (se.ai_agent) {
        ecs::AiAgentComponent ai{};
        if (const auto* old_ai = world.get<ecs::AiAgentComponent>(target)) {
            ai = *old_ai;
        }
        ai.bt_asset_id = se.ai_agent->behavior_tree_uri.empty()
            ? 0u
            : assets::AssetRegistry::compute_asset_id(se.ai_agent->behavior_tree_uri);
        ai.sight_range = se.ai_agent->sight_range;
        ai.fov_deg = se.ai_agent->fov_deg;
        ai.eye_height = se.ai_agent->eye_height;
        ai.hearing_range = se.ai_agent->hearing_range;
        ai.hearing_threshold = se.ai_agent->hearing_threshold;
        ai.memory_duration_sec = se.ai_agent->memory_duration_sec;
        ai.los_collision_mask = se.ai_agent->los_collision_mask;
        ai.team_id = se.ai_agent->team_id;
        ai.patrol_a = se.ai_agent->patrol_a;
        ai.patrol_b = se.ai_agent->patrol_b;
        ai.has_patrol = se.ai_agent->has_patrol;
        ai.enabled = se.ai_agent->enabled;
        world.add_component(target, ai);

        if (out_bindings) {
            out_bindings->ai_agent_bindings.push_back(SceneResourceBinding{
                target,
                se.ai_agent->behavior_tree_uri,
                se.name,
                se.ai_agent->sight_range,
                se.ai_agent->enabled
            });
        }
    } else if (world.has<ecs::AiAgentComponent>(target)) {
        world.remove_component<ecs::AiAgentComponent>(target);
    }

    if (se.cloth) {
        const SceneCloth& sc = *se.cloth;
        ecs::ClothComponent cl{};
        if (const auto* old_cl = world.get<ecs::ClothComponent>(target)) {
            cl = *old_cl;
        }
        const bool topology_changed =
            (cl.cols != sc.cols) || (cl.rows != sc.rows) ||
            (std::abs(cl.width - sc.width) > 1e-5f) ||
            (std::abs(cl.height - sc.height) > 1e-5f) ||
            (std::abs(cl.bottom_width - sc.bottom_width) > 1e-5f) ||
            (cl.pin_mode != sc.pin_mode);
        cl.cols = sc.cols;
        cl.rows = sc.rows;
        cl.width = sc.width;
        cl.height = sc.height;
        cl.bottom_width = sc.bottom_width;
        cl.pin_mode = sc.pin_mode;
        cl.stretch_compliance = sc.stretch_compliance;
        cl.shear_compliance = sc.shear_compliance;
        cl.bend_compliance = sc.bend_compliance;
        cl.tether_max_stretch = sc.tether_max_stretch;
        cl.damping = sc.damping;
        cl.drag_coeff = sc.drag_coeff;
        cl.lift_coeff = sc.lift_coeff;
        cl.wind_velocity = sc.wind_velocity;
        cl.wind_turbulence = sc.wind_turbulence;
        cl.gravity_scale = sc.gravity_scale;
        cl.friction = sc.friction;
        cl.half_thickness = sc.half_thickness;
        cl.substeps = sc.substeps;
        cl.solver_iterations = sc.solver_iterations;
        cl.enable_self_collision = sc.enable_self_collision;
        cl.self_collision_thickness = sc.self_collision_thickness;
        cl.enable_tearing = sc.enable_tearing;
        cl.tear_strain_threshold = sc.tear_strain_threshold;
        cl.skeleton_entity_name = sc.skeleton_entity;
        cl.attach_bone_name = sc.attach_bone;
        cl.attach_offset = sc.attach_offset;
        cl.collide_with_physics_world = sc.collide_with_physics_world;
        cl.collide_with_ground = sc.collide_with_ground;
        cl.ground_y = sc.ground_y;
        cl.has_body_capsule = sc.has_body_capsule;
        cl.capsule_entity_name = sc.capsule_entity;
        cl.capsule_a = sc.capsule_a;
        cl.capsule_b = sc.capsule_b;
        cl.capsule_radius = sc.capsule_radius;
        cl.use_gpu_compute = sc.use_gpu_compute;
        cl.visible = sc.visible;
        cl.cast_shadows = sc.cast_shadows;
        cl.enabled = sc.enabled;
        if (topology_changed) {
            cl.cloth_sim.reset();
            ++cl.config_revision;
        }
        world.add_component(target, std::move(cl));
    } else if (world.has<ecs::ClothComponent>(target)) {
        world.remove_component<ecs::ClothComponent>(target);
    }

    if (se.hair) {
        const SceneHair& sh = *se.hair;
        ecs::HairComponent hr{};
        if (const auto* old_hr = world.get<ecs::HairComponent>(target)) {
            hr = *old_hr;
        }
        const bool topology_changed =
            (hr.guide_strand_count != sh.guide_strand_count) ||
            (hr.points_per_strand != sh.points_per_strand) ||
            (hr.child_strands_per_guide != sh.child_strands_per_guide) ||
            (hr.spline_subdivisions != sh.spline_subdivisions) ||
            (std::abs(hr.strand_length - sh.strand_length) > 1e-5f) ||
            (std::abs(hr.scalp_radius - sh.scalp_radius) > 1e-5f) ||
            (hr.seed != sh.seed);
        hr.guide_strand_count = sh.guide_strand_count;
        hr.points_per_strand = sh.points_per_strand;
        hr.child_strands_per_guide = sh.child_strands_per_guide;
        hr.spline_subdivisions = sh.spline_subdivisions;
        hr.strand_length = sh.strand_length;
        hr.root_width = sh.root_width;
        hr.tip_width = sh.tip_width;
        hr.scalp_radius = sh.scalp_radius;
        hr.clump_radius = sh.clump_radius;
        hr.frizz_amplitude = sh.frizz_amplitude;
        hr.stretch_compliance = sh.stretch_compliance;
        hr.bend_compliance = sh.bend_compliance;
        hr.lra_max_stretch = sh.lra_max_stretch;
        hr.damping = sh.damping;
        hr.friction = sh.friction;
        hr.wind_velocity = sh.wind_velocity;
        hr.wind_turbulence = sh.wind_turbulence;
        hr.gravity_scale = sh.gravity_scale;
        hr.substeps = sh.substeps;
        hr.solver_iterations = sh.solver_iterations;
        hr.seed = sh.seed;
        hr.root_color = sh.root_color;
        hr.tip_color = sh.tip_color;
        hr.roughness = sh.roughness;
        hr.azimuthal_roughness = sh.azimuthal_roughness;
        hr.shift_deg = sh.shift_deg;
        hr.specular_intensity = sh.specular_intensity;
        hr.secondary_specular_intensity = sh.secondary_specular_intensity;
        hr.transmission_intensity = sh.transmission_intensity;
        hr.root_ao = sh.root_ao;
        hr.skeleton_entity_name = sh.skeleton_entity;
        hr.scalp_bone_name = sh.scalp_bone;
        hr.scalp_offset = sh.scalp_offset;
        hr.has_head_capsule = sh.has_head_capsule;
        hr.head_capsule_a = sh.head_capsule_a;
        hr.head_capsule_b = sh.head_capsule_b;
        hr.head_capsule_radius = sh.head_capsule_radius;
        hr.has_shoulder_capsule = sh.has_shoulder_capsule;
        hr.shoulder_capsule_a = sh.shoulder_capsule_a;
        hr.shoulder_capsule_b = sh.shoulder_capsule_b;
        hr.shoulder_capsule_radius = sh.shoulder_capsule_radius;
        hr.use_gpu_compute = sh.use_gpu_compute;
        hr.visible = sh.visible;
        hr.cast_shadows = sh.cast_shadows;
        hr.enabled = sh.enabled;
        if (topology_changed) {
            hr.hair_sim.reset();
            ++hr.config_revision;
        }
        world.add_component(target, std::move(hr));
    } else if (world.has<ecs::HairComponent>(target)) {
        world.remove_component<ecs::HairComponent>(target);
    }

    if (se.atmosphere) {
        const SceneAtmosphere& sa = *se.atmosphere;
        ecs::AtmosphereComponent at{};
        at.planet_radius_km = sa.planet_radius_km;
        at.atmosphere_height_km = sa.atmosphere_height_km;
        at.rayleigh_scattering_km = sa.rayleigh_scattering_km;
        at.rayleigh_scale_height_km = sa.rayleigh_scale_height_km;
        at.mie_scattering_km = sa.mie_scattering_km;
        at.mie_absorption_km = sa.mie_absorption_km;
        at.mie_scale_height_km = sa.mie_scale_height_km;
        at.mie_anisotropy = sa.mie_anisotropy;
        at.ozone_absorption_km = sa.ozone_absorption_km;
        at.ozone_center_altitude_km = sa.ozone_center_altitude_km;
        at.ozone_half_width_km = sa.ozone_half_width_km;
        at.ground_albedo = sa.ground_albedo;
        at.sun_angular_radius_deg = sa.sun_angular_radius_deg;
        at.sun_illuminance = sa.sun_illuminance;
        at.aerial_perspective_strength = sa.aerial_perspective_strength;
        at.multi_scattering_factor = sa.multi_scattering_factor;
        at.aerial_max_distance_km = sa.aerial_max_distance_km;
        at.sun_elevation_deg = sa.sun_elevation_deg;
        at.sun_azimuth_deg = sa.sun_azimuth_deg;
        at.drive_directional_sun = sa.drive_directional_sun;
        at.enabled = sa.enabled;
        world.add_component(target, at);
    } else if (world.has<ecs::AtmosphereComponent>(target)) {
        world.remove_component<ecs::AtmosphereComponent>(target);
    }

    if (se.volumetric_clouds) {
        const SceneVolumetricClouds& sv = *se.volumetric_clouds;
        ecs::VolumetricCloudComponent vc{};
        vc.altitude_bottom_m = sv.altitude_bottom_m;
        vc.altitude_top_m = sv.altitude_top_m;
        vc.coverage = sv.coverage;
        vc.density = sv.density;
        vc.silver_lining_g0 = sv.silver_lining_g0;
        vc.silver_lining_g1 = sv.silver_lining_g1;
        vc.phase_blend = sv.phase_blend;
        vc.powder_strength = sv.powder_strength;
        vc.multi_scatter_atten = sv.multi_scatter_atten;
        vc.multi_scatter_contrib = sv.multi_scatter_contrib;
        vc.multi_scatter_eccen = sv.multi_scatter_eccen;
        vc.wind_velocity = sv.wind_velocity;
        vc.shadow_strength = sv.shadow_strength;
        vc.shape_scale = sv.shape_scale;
        vc.detail_scale = sv.detail_scale;
        vc.weather_scale = sv.weather_scale;
        vc.temporal_blend = sv.temporal_blend;
        vc.noise_seed = sv.noise_seed;
        vc.enabled = sv.enabled;
        world.add_component(target, vc);
    } else if (world.has<ecs::VolumetricCloudComponent>(target)) {
        world.remove_component<ecs::VolumetricCloudComponent>(target);
    }

    if (se.nav_obstacle) {
        ecs::NavObstacleComponent no{};
        if (const auto* old_no = world.get<ecs::NavObstacleComponent>(target)) {
            no = *old_no;
        }
        no.shape = se.nav_obstacle->shape;
        no.half_extents = se.nav_obstacle->half_extents;
        no.radius = se.nav_obstacle->radius;
        no.height = se.nav_obstacle->height;
        no.carve = se.nav_obstacle->carve;
        world.add_component(target, no);
    } else if (world.has<ecs::NavObstacleComponent>(target)) {
        world.remove_component<ecs::NavObstacleComponent>(target);
    }

    if (se.particle_emitter) {
        const SceneParticleEmitter& sp = *se.particle_emitter;
        ecs::ParticleEmitterComponent pe{};
        pe.seed = sp.seed;
        pe.max_particles = sp.max_particles;
        pe.spawn_rate = sp.spawn_rate;
        pe.burst_count = sp.burst_count;
        pe.burst_interval = sp.burst_interval;
        pe.lifetime_min = sp.lifetime_min;
        pe.lifetime_max = sp.lifetime_max;
        pe.shape = sp.shape;
        pe.shape_radius = sp.shape_radius;
        pe.cone_angle_deg = sp.cone_angle_deg;
        pe.box_extents = sp.box_extents;
        pe.emit_direction = sp.emit_direction;
        pe.speed_min = sp.speed_min;
        pe.speed_max = sp.speed_max;
        pe.spread_deg = sp.spread_deg;
        pe.gravity_scale = sp.gravity_scale;
        pe.drag = sp.drag;
        pe.angular_vel_min = sp.angular_vel_min;
        pe.angular_vel_max = sp.angular_vel_max;
        pe.space = sp.space;
        pe.blend_mode = sp.blend_mode;
        pe.soft_fade_dist = sp.soft_fade_dist;
        for (size_t i = 0; i < 4u; ++i) {
            pe.color_keys[i] = sp.color_keys[i];
            pe.color_times[i] = sp.color_times[i];
            pe.size_keys[i] = sp.size_keys[i];
            pe.size_times[i] = sp.size_times[i];
        }
        pe.color_key_count = sp.color_key_count;
        pe.size_key_count = sp.size_key_count;
        pe.sub_emitter_trigger = sp.sub_emitter_trigger;
        pe.sub_emitter_count = sp.sub_emitter_count;
        pe.sub_emitter_speed_min = sp.sub_emitter_speed_min;
        pe.sub_emitter_speed_max = sp.sub_emitter_speed_max;
        pe.sub_emitter_lifetime_min = sp.sub_emitter_lifetime_min;
        pe.sub_emitter_lifetime_max = sp.sub_emitter_lifetime_max;
        pe.sub_emitter_size_start = sp.sub_emitter_size_start;
        pe.sub_emitter_size_end = sp.sub_emitter_size_end;
        pe.sub_emitter_color_start = sp.sub_emitter_color_start;
        pe.sub_emitter_color_end = sp.sub_emitter_color_end;
        pe.sub_emitter_gravity_scale = sp.sub_emitter_gravity_scale;
        pe.sub_emitter_drag = sp.sub_emitter_drag;
        pe.sub_emitter_target = sp.sub_emitter_target;
        pe.ribbon_enabled = sp.ribbon_enabled;
        pe.ribbon_max_points = sp.ribbon_max_points;
        pe.ribbon_lifetime = sp.ribbon_lifetime;
        pe.ribbon_min_dist = sp.ribbon_min_dist;
        pe.ribbon_width_start = sp.ribbon_width_start;
        pe.ribbon_width_end = sp.ribbon_width_end;
        pe.ribbon_color_start = sp.ribbon_color_start;
        pe.ribbon_color_end = sp.ribbon_color_end;
        pe.texture_uri = sp.texture_uri;
        pe.vfx_uri = sp.vfx_uri;
        pe.texture_asset_id = resolved.particle_tex_id;
        pe.looping = sp.looping;
        pe.enabled = sp.enabled;
        pe.use_gpu_compute = sp.use_gpu_compute;
        world.add_component(target, std::move(pe));
    } else if (world.has<ecs::ParticleEmitterComponent>(target)) {
        world.remove_component<ecs::ParticleEmitterComponent>(target);
    }

    if (se.terrain) {
        const SceneTerrain& tr = *se.terrain;
        const uint32_t target_w = resolved.terrain_data ? resolved.terrain_data->width() : tr.width;
        const uint32_t target_d = resolved.terrain_data ? resolved.terrain_data->depth() : tr.depth;

        const ecs::TerrainComponent* existing_tc = world.get<ecs::TerrainComponent>(target);
        const bool preserve_existing_data =
            existing_tc != nullptr &&
            existing_tc->terrain_data != nullptr &&
            existing_tc->heightmap_uri == tr.heightmap_uri &&
            existing_tc->width == target_w &&
            existing_tc->depth == target_d &&
            existing_tc->world_size_x == tr.world_size_x &&
            existing_tc->world_size_z == tr.world_size_z &&
            existing_tc->height_scale == tr.height_scale &&
            existing_tc->procedural_seed == tr.procedural_seed &&
            existing_tc->procedural_octaves == tr.procedural_octaves &&
            existing_tc->procedural_frequency == tr.procedural_frequency &&
            existing_tc->procedural_lacunarity == tr.procedural_lacunarity &&
            existing_tc->procedural_gain == tr.procedural_gain &&
            existing_tc->procedural_ridge == tr.procedural_ridge &&
            existing_tc->flat_center_radius == tr.flat_center_radius &&
            existing_tc->flat_center_blend == tr.flat_center_blend &&
            existing_tc->flat_center_height == tr.flat_center_height &&
            existing_tc->flat_center_xz == tr.flat_center_xz &&
            existing_tc->rock_slope_deg == tr.rock_slope_deg &&
            existing_tc->snow_height_frac == tr.snow_height_frac &&
            existing_tc->dirt_height_frac == tr.dirt_height_frac;

        ecs::TerrainComponent tc{};
        tc.heightmap_uri = tr.heightmap_uri;
        tc.width = target_w;
        tc.depth = target_d;
        tc.world_size_x = tr.world_size_x;
        tc.world_size_z = tr.world_size_z;
        tc.height_scale = tr.height_scale;
        tc.procedural_seed = tr.procedural_seed;
        tc.procedural_octaves = tr.procedural_octaves;
        tc.procedural_frequency = tr.procedural_frequency;
        tc.procedural_lacunarity = tr.procedural_lacunarity;
        tc.procedural_gain = tr.procedural_gain;
        tc.procedural_ridge = tr.procedural_ridge;
        tc.flat_center_radius = tr.flat_center_radius;
        tc.flat_center_blend = tr.flat_center_blend;
        tc.flat_center_height = tr.flat_center_height;
        tc.flat_center_xz = tr.flat_center_xz;
        tc.rock_slope_deg = tr.rock_slope_deg;
        tc.snow_height_frac = tr.snow_height_frac;
        tc.dirt_height_frac = tr.dirt_height_frac;
        tc.layer_albedo = tr.layer_albedo;
        tc.layer_roughness = tr.layer_roughness;
        tc.layer_metallic = tr.layer_metallic;
        tc.layer_tiling = tr.layer_tiling;
        tc.layer_albedo_uri = tr.layer_albedo_uri;
        tc.layer_albedo_tex_id = resolved.terrain_layer_tex_ids;
        tc.lod_max_depth = tr.lod_max_depth;
        tc.leaf_grid_cells = tr.leaf_grid_cells;
        tc.lod_distance_scale = tr.lod_distance_scale;
        tc.geometric_error_threshold = tr.geometric_error_threshold;
        tc.skirt_depth = tr.skirt_depth;
        tc.visible = tr.visible;
        tc.cast_shadows = tr.cast_shadows;
        tc.enable_collider = tr.enable_collider;
        if (preserve_existing_data) {
            // Preserve live sculpted/painted TerrainData and synced heightfield collider handle
            // across unrelated scene reconciles (e.g. adding/editing sibling entities).
            tc.terrain_data = existing_tc->terrain_data;
            tc.physics_body_handle = existing_tc->physics_body_handle;
            tc.synced_physics_revision = existing_tc->synced_physics_revision;
        } else if (resolved.terrain_data) {
            // Deep clone per instantiation so Play/Stop or multiple worlds never alias mutable heights
            tc.terrain_data = resolved.terrain_data->clone();
        }
        world.add_component(target, std::move(tc));
    } else if (world.has<ecs::TerrainComponent>(target)) {
        world.remove_component<ecs::TerrainComponent>(target);
    }

    if (se.foliage) {
        const SceneFoliage& fl = *se.foliage;
        const ecs::FoliageComponent* existing_fc = world.get<ecs::FoliageComponent>(target);
        const bool preserve_existing =
            existing_fc != nullptr &&
            existing_fc->foliage_data != nullptr &&
            existing_fc->foliage_uri == fl.foliage_uri &&
            existing_fc->source_desc_hash != 0u &&
            existing_fc->source_desc_hash == resolved.foliage_desc_hash;

        ecs::FoliageComponent fc{};
        fc.foliage_uri = fl.foliage_uri;
        fc.terrain_entity_name = fl.terrain_entity;
        fc.visible = fl.visible;
        fc.cast_shadows = fl.cast_shadows;
        fc.global_wind_strength = fl.global_wind_strength;
        fc.global_cull_scale = fl.global_cull_scale;
        fc.source_desc_hash = resolved.foliage_desc_hash;
        if (preserve_existing) {
            fc.foliage_data = existing_fc->foliage_data;
        } else if (resolved.foliage_data) {
            fc.foliage_data = resolved.foliage_data->clone();
        }
        world.add_component(target, std::move(fc));
    } else if (world.has<ecs::FoliageComponent>(target)) {
        world.remove_component<ecs::FoliageComponent>(target);
    }
}

Result<StagedScene> StagedScene::stage_document(const SceneDocument& doc,
                                                assets::AssetRegistry& assets,
                                                const std::filesystem::path& base_dir,
                                                bool verify_external_deps) {
    // Migrate v1 -> v2 and ensure persistent EntityIds on working authoring copy
    SceneDocument authoring_doc = doc;
    if (auto mst = migrate_scene_document(authoring_doc); !mst) {
        return std::unexpected(mst.error());
    }
    ensure_scene_entity_ids(authoring_doc);

    if (auto st = validate_scene(authoring_doc); !st) {
        return std::unexpected(st.error());
    }

    // Expand all prefab_instances (inheritance, nesting, cycle check, deterministic derived IDs, overrides)
    auto resolved_prefabs = resolve_scene_prefabs(authoring_doc, base_dir, assets.asset_database());
    if (!resolved_prefabs) {
        return std::unexpected(resolved_prefabs.error());
    }
    const SceneDocument& expanded = resolved_prefabs->expanded_doc;

    // Phase 1: Validate external subsystem file deps and resolve all meshes & 4 PBR textures
    // under RAII rollback tracking so ANY failure unloads only newly added assets.
    ScopedAssetTracker tracker(assets);
    std::vector<ResolvedEntityAssets> resolved_entities;
    resolved_entities.reserve(expanded.entities.size());

    for (const SceneEntity& se : expanded.entities) {
        if (verify_external_deps) {
            if (auto dep_st = verify_entity_external_deps(se, base_dir, assets.asset_database()); !dep_st) {
                return std::unexpected(dep_st.error());
            }
        }
        auto res = resolve_entity_assets_tracked(se, assets, base_dir, tracker);
        if (!res) {
            return std::unexpected(res.error());
        }
        resolved_entities.push_back(*res);
    }

    // Second pass: scatter FoliageData for entities referencing another terrain entity (or fallback first terrain)
    for (size_t i = 0u; i < expanded.entities.size(); ++i) {
        const SceneEntity& se = expanded.entities[i];
        if (!se.foliage || !resolved_entities[i].foliage_data) continue;
        // Pre-baked .stfoliage preserves exact saved instances without regenerating!
        if (!se.foliage->foliage_uri.empty()) {
            continue;
        }
        // Already scattered if foliage is attached directly to a terrain entity with no override target
        if (resolved_entities[i].terrain_data && se.foliage->terrain_entity.empty()) {
            continue;
        }

        const terrain::TerrainData* target_td = nullptr;
        Vec3 target_origin = Vec3(se.pos);
        if (!se.foliage->terrain_entity.empty()) {
            for (size_t j = 0u; j < expanded.entities.size(); ++j) {
                if (expanded.entities[j].name == se.foliage->terrain_entity &&
                    resolved_entities[j].terrain_data && resolved_entities[j].terrain_data->is_valid()) {
                    target_td = resolved_entities[j].terrain_data.get();
                    target_origin = Vec3(expanded.entities[j].pos);
                    break;
                }
            }
        }
        if (!target_td) {
            for (size_t j = 0u; j < expanded.entities.size(); ++j) {
                if (resolved_entities[j].terrain_data && resolved_entities[j].terrain_data->is_valid()) {
                    target_td = resolved_entities[j].terrain_data.get();
                    target_origin = Vec3(expanded.entities[j].pos);
                    break;
                }
            }
        }
        if (target_td != nullptr) {
            auto mix_u64_h = [&](uint64_t v) noexcept {
                resolved_entities[i].foliage_desc_hash ^= v;
                resolved_entities[i].foliage_desc_hash *= 1099511628211ULL;
            };
            auto mix_f32_h = [&](float f) noexcept {
                uint32_t bits = 0u;
                std::memcpy(&bits, &f, sizeof(bits));
                mix_u64_h(bits);
            };
            mix_u64_h(target_td->compute_checksum());
            mix_f32_h(target_origin.x);
            mix_f32_h(target_origin.y);
            mix_f32_h(target_origin.z);
            if (resolved_entities[i].foliage_desc_hash == 0u) resolved_entities[i].foliage_desc_hash = 1u;
            terrain::regenerate_foliage(*resolved_entities[i].foliage_data, *target_td, target_origin);
        }
    }

    StagedScene staged;
    staged.assets_ = &assets;
    staged.doc_ = std::move(authoring_doc);
    staged.expanded_doc_ = std::move(resolved_prefabs->expanded_doc);
    staged.prefab_files_ = std::move(resolved_prefabs->prefab_files);
    staged.base_dir_ = base_dir;
    staged.resolved_entities_ = std::move(resolved_entities);
    tracker.transfer_to(staged.newly_loaded_meshes_, staged.newly_loaded_textures_);
    staged.committed_ = false;
    return staged;
}

Result<StagedScene> StagedScene::stage_file(const std::filesystem::path& path,
                                            assets::AssetRegistry& assets,
                                            bool verify_external_deps) {
    auto doc_res = load_stscene(path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    auto staged = stage_document(*doc_res, assets, path.parent_path(), verify_external_deps);
    if (!staged) {
        return std::unexpected(staged.error());
    }
    staged->source_path_ = path;
    return staged;
}

Result<EntityMap> StagedScene::commit_instantiate(ecs::World& world) {
    if (!assets_ || committed_) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "StagedScene is empty or already committed"));
    }

    WorldRollbackGuard world_rollback(
        world, expanded_doc_.cameras.size() + expanded_doc_.lights.size() + expanded_doc_.entities.size());
    EntityMap out;

    for (const SceneCamera& cam : expanded_doc_.cameras) {
        const ecs::Entity e = world.create_entity();
        world_rollback.track(e);

        ecs::NameComponent nc{};
        nc.set_name(cam.name);
        world.add_component(e, nc);

        ecs::TransformComponent tf{};
        tf.position = cam.pos;
        tf.rotation = look_at_rotation(cam.pos, cam.look_at);
        tf.scale = {1.0f, 1.0f, 1.0f};
        tf.dirty = true;
        world.add_component(e, tf);

        ecs::CameraComponent cc{};
        cc.fov_y_deg = cam.fov;
        cc.near_z = cam.near_z;
        cc.far_z = cam.far_z;
        cc.primary = cam.primary;
        world.add_component(e, cc);

        out.cameras.emplace(cam.name, e);
    }

    auto apply_light_components = [&](ecs::Entity le, const SceneLight& l) {
        ecs::NameComponent nc{};
        nc.set_name(l.name);
        world.add_component(le, nc);

        ecs::TransformComponent tf{};
        tf.position = l.pos;
        tf.dirty = true;
        world.add_component(le, tf);

        if (l.type == "point") {
            ecs::PointLightComponent pl{};
            pl.color = l.color;
            pl.intensity = l.intensity;
            pl.range = (l.range > 0.0f) ? l.range : 12.0f;
            pl.cast_shadows = l.cast_shadows;
            world.add_component(le, pl);
        } else if (l.type == "spot") {
            ecs::SpotLightComponent sl{};
            sl.direction = normalize(Vec3(l.dir)).to_float3();
            sl.color = l.color;
            sl.intensity = l.intensity;
            sl.range = (l.range > 0.0f) ? l.range : 16.0f;
            sl.inner_cone_deg = l.inner_cone_deg;
            sl.outer_cone_deg = l.outer_cone_deg;
            sl.cast_shadows = l.cast_shadows;
            world.add_component(le, sl);
        } else if (l.type == "area") {
            ecs::AreaLightComponent al{};
            al.color = l.color;
            Vec3 n = normalize(Vec3(l.dir));
            Vec3 r = Vec3(l.right);
            r = r - n * dot(r, n);
            if (length_sq(r) <= 1e-8f) {
                const Vec3 fb = (std::abs(n.y) > 0.95f) ? Vec3(1.0f, 0.0f, 0.0f) : Vec3(0.0f, 1.0f, 0.0f);
                r = cross(fb, n);
            }
            r = normalize(r);
            Vec3 u = normalize(cross(n, r));
            if (dot(u, Vec3(l.up)) < 0.0f && length_sq(Vec3(l.up)) > 1e-8f) {
                u = -u;
                r = -r;
            }
            al.right = r.to_float3();
            al.up = u.to_float3();
            al.intensity = l.intensity;
            al.width = (l.size.x > 0.0f) ? l.size.x : 2.0f;
            al.height = (l.size.y > 0.0f) ? l.size.y : 1.0f;
            al.range = (l.range > 0.0f) ? l.range : 14.0f;
            world.add_component(le, al);
        } else {
            ecs::DirectionalLightComponent dlc{};
            dlc.direction = normalize(Vec3(l.dir)).to_float3();
            dlc.color = l.color;
            dlc.intensity = l.intensity;
            dlc.cast_shadows = l.cast_shadows;
            world.add_component(le, dlc);
        }
    };

    for (const SceneLight& l : expanded_doc_.lights) {
        const ecs::Entity e = world.create_entity();
        world_rollback.track(e);
        apply_light_components(e, l);
        out.lights.emplace(l.name, e);
    }

    auto has_custom_environment = [](const SceneSettings& s) noexcept {
        return !s.sky_hdr.empty() ||
               std::abs(s.ibl_intensity - 1.0f) > 1e-6f ||
               s.fog_density > 0.0f ||
               std::abs(s.fog_height_falloff - 0.15f) > 1e-6f ||
               s.fog_start > 0.0f ||
               s.fog_color != Float3{0.55f, 0.65f, 0.78f};
    };

    if (has_custom_environment(expanded_doc_.settings)) {
        const ecs::Entity env_e = world.create_entity();
        world_rollback.track(env_e);
        ecs::NameComponent nc{};
        nc.set_name("__SceneEnvironment");
        world.add_component(env_e, nc);
        ecs::EnvironmentComponent ec{};
        ec.sky_hdr_uri = expanded_doc_.settings.sky_hdr;
        ec.ibl_intensity = expanded_doc_.settings.ibl_intensity;
        ec.fog_density = expanded_doc_.settings.fog_density;
        ec.fog_height_falloff = expanded_doc_.settings.fog_height_falloff;
        ec.fog_start = expanded_doc_.settings.fog_start;
        ec.fog_color = expanded_doc_.settings.fog_color;
        world.add_component(env_e, ec);
        out.environment = env_e;
    }

    for (size_t i = 0; i < expanded_doc_.entities.size(); ++i) {
        const SceneEntity& se = expanded_doc_.entities[i];
        const ecs::Entity e = world.create_entity();
        world_rollback.track(e);
        apply_entity_components(se, resolved_entities_[i], world, e, &out);
        out.entities.emplace(se.name, e);
        if (se.id.is_valid()) {
            out.by_id.emplace(se.id, e);
        }
    }

    // Wire parent-child hierarchy after all entities exist
    for (const SceneEntity& se : expanded_doc_.entities) {
        if (se.parent.empty()) continue;
        auto child_it = out.entities.find(se.name);
        auto parent_it = out.entities.find(se.parent);
        if (child_it != out.entities.end() && parent_it != out.entities.end()) {
            ecs::attach_child(world, child_it->second, parent_it->second);
        }
    }

    ensure_audio_listener_on_primary_camera(world, out);
    ecs::propagate_transforms(world);

    world_rollback.dismiss();
    committed_ = true;
    return out;
}

Status StagedScene::commit_reconcile(SceneDocument& out_doc,
                                     ecs::World& world,
                                     EntityMap& entity_map,
                                     const ReconcileOptions& opts) {
    if (!assets_ || committed_) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "StagedScene is empty or already committed"));
    }

    const size_t n_incoming = expanded_doc_.entities.size();
    std::vector<ecs::Entity> matched_entities(n_incoming, ecs::Entity::null());
    std::unordered_set<uint64_t> claimed_packed;
    claimed_packed.reserve(n_incoming);

    auto is_protected = [&](ecs::Entity ent) noexcept -> bool {
        return opts.protected_entities != nullptr &&
               opts.protected_entities->contains(ent.packed());
    };

    // Pass 1: Match surviving entities by persistent EntityId FIRST (preserves live
    // ecs::Entity handles across renames, reparents, and prefab edits!).
    for (size_t i = 0; i < n_incoming; ++i) {
        const SceneEntity& se = expanded_doc_.entities[i];
        if (!se.id.is_valid()) continue;
        auto id_it = entity_map.by_id.find(se.id);
        if (id_it != entity_map.by_id.end() && world.is_alive(id_it->second) &&
            !is_protected(id_it->second)) {
            if (claimed_packed.insert(id_it->second.packed()).second) {
                matched_entities[i] = id_it->second;
            }
        }
    }

    // Pass 2: Fallback match by name for legacy/unmatched entities whose handle wasn't claimed.
    // Never steal a handle belonging to a distinct explicit PersistentId!
    for (size_t i = 0; i < n_incoming; ++i) {
        if (matched_entities[i].is_valid()) continue;
        const SceneEntity& se = expanded_doc_.entities[i];
        auto name_it = entity_map.entities.find(se.name);
        if (name_it != entity_map.entities.end() && world.is_alive(name_it->second) &&
            !is_protected(name_it->second)) {
            if (se.id.is_valid()) {
                if (const auto* existing_pid = world.get<ecs::PersistentIdComponent>(name_it->second);
                    existing_pid && existing_pid->is_valid() &&
                    (existing_pid->hi != se.id.hi || existing_pid->lo != se.id.lo)) {
                    continue;
                }
            }
            if (claimed_packed.insert(name_it->second.packed()).second) {
                matched_entities[i] = name_it->second;
            }
        }
    }

    // Preserve externally-owned (e.g. WorldStreamer) entity map entries and resource bindings
    std::vector<std::pair<std::string, ecs::Entity>> preserved_named_entities;
    std::vector<std::pair<EntityId, ecs::Entity>> preserved_id_entities;
    std::vector<SceneResourceBinding> preserved_skeleton_bindings;
    std::vector<SceneResourceBinding> preserved_audio_bindings;
    std::vector<SceneResourceBinding> preserved_script_bindings;
    std::vector<SceneResourceBinding> preserved_material_graph_bindings;
    std::vector<SceneResourceBinding> preserved_anim_graph_bindings;
    std::vector<SceneResourceBinding> preserved_ai_agent_bindings;

    if (opts.protected_entities && !opts.protected_entities->empty()) {
        for (const auto& [name, ent] : entity_map.entities) {
            if (world.is_alive(ent) && is_protected(ent)) {
                preserved_named_entities.emplace_back(name, ent);
            }
        }
        for (const auto& [eid, ent] : entity_map.by_id) {
            if (world.is_alive(ent) && is_protected(ent)) {
                preserved_id_entities.emplace_back(eid, ent);
            }
        }
        auto save_bindings = [&](const std::vector<SceneResourceBinding>& src,
                                 std::vector<SceneResourceBinding>& dst) {
            for (const SceneResourceBinding& b : src) {
                if (world.is_alive(b.entity) && is_protected(b.entity)) {
                    dst.push_back(b);
                }
            }
        };
        save_bindings(entity_map.skeleton_bindings, preserved_skeleton_bindings);
        save_bindings(entity_map.audio_bindings, preserved_audio_bindings);
        save_bindings(entity_map.script_bindings, preserved_script_bindings);
        save_bindings(entity_map.material_graph_bindings, preserved_material_graph_bindings);
        save_bindings(entity_map.anim_graph_bindings, preserved_anim_graph_bindings);
        save_bindings(entity_map.ai_agent_bindings, preserved_ai_agent_bindings);
    }

    // Collect all existing scene entities before tearing down unclaimed ones
    std::unordered_set<uint64_t> seen_old;
    std::vector<ecs::Entity> old_entities;
    old_entities.reserve(entity_map.entities.size() + entity_map.by_id.size());
    for (const auto& [name, ent] : entity_map.entities) {
        (void)name;
        if (world.is_alive(ent) && !is_protected(ent) && seen_old.insert(ent.packed()).second) {
            old_entities.push_back(ent);
        }
    }
    for (const auto& [eid, ent] : entity_map.by_id) {
        (void)eid;
        if (world.is_alive(ent) && !is_protected(ent) && seen_old.insert(ent.packed()).second) {
            old_entities.push_back(ent);
        }
    }

    // Detach existing hierarchy links cleanly (preserving protected entities' links from
    // dangling parent/child/sibling pointers) and destroy unclaimed removed entities
    for (ecs::Entity ent : old_entities) {
        if (!world.is_alive(ent)) continue;
        if (world.has<ecs::HierarchyComponent>(ent)) {
            ecs::unlink_hierarchy(world, ent);
            world.remove_component<ecs::HierarchyComponent>(ent);
        }
        if (!claimed_packed.contains(ent.packed())) {
            world.destroy_entity(ent);
        }
    }

    // Rebuild entity maps & resource binding vectors cleanly from reconciled expanded entities
    entity_map.entities.clear();
    entity_map.by_id.clear();
    entity_map.skeleton_bindings.clear();
    entity_map.audio_bindings.clear();
    entity_map.script_bindings.clear();
    entity_map.material_graph_bindings.clear();
    entity_map.anim_graph_bindings.clear();
    entity_map.ai_agent_bindings.clear();

    for (size_t i = 0; i < n_incoming; ++i) {
        const SceneEntity& se = expanded_doc_.entities[i];
        ecs::Entity target = matched_entities[i].is_valid()
            ? matched_entities[i]
            : world.create_entity();
        apply_entity_components(se, resolved_entities_[i], world, target, &entity_map);
        entity_map.entities.emplace(se.name, target);
        if (se.id.is_valid()) {
            entity_map.by_id.emplace(se.id, target);
        }
    }

    // Re-attach preserved externally-owned (e.g. WorldStreamer) entries into EntityMap
    for (auto& [name, ent] : preserved_named_entities) {
        entity_map.entities.emplace(std::move(name), ent);
    }
    for (const auto& [eid, ent] : preserved_id_entities) {
        entity_map.by_id.emplace(eid, ent);
    }
    auto restore_bindings = [](std::vector<SceneResourceBinding>& src,
                               std::vector<SceneResourceBinding>& dst) {
        for (SceneResourceBinding& b : src) {
            dst.push_back(std::move(b));
        }
    };
    restore_bindings(preserved_skeleton_bindings, entity_map.skeleton_bindings);
    restore_bindings(preserved_audio_bindings, entity_map.audio_bindings);
    restore_bindings(preserved_script_bindings, entity_map.script_bindings);
    restore_bindings(preserved_material_graph_bindings, entity_map.material_graph_bindings);
    restore_bindings(preserved_anim_graph_bindings, entity_map.anim_graph_bindings);
    restore_bindings(preserved_ai_agent_bindings, entity_map.ai_agent_bindings);

    // Re-wire parent-child hierarchy links
    for (const SceneEntity& se : expanded_doc_.entities) {
        if (se.parent.empty()) continue;
        auto cit = entity_map.entities.find(se.name);
        auto pit = entity_map.entities.find(se.parent);
        if (cit != entity_map.entities.end() && pit != entity_map.entities.end() &&
            world.is_alive(cit->second) && world.is_alive(pit->second)) {
            ecs::attach_child(world, cit->second, pit->second);
        }
    }

    if (!opts.preserve_cameras) {
        for (const auto& [cname, cent] : entity_map.cameras) {
            (void)cname;
            if (world.is_alive(cent)) {
                world.destroy_entity(cent);
            }
        }
        entity_map.cameras.clear();
        for (const SceneCamera& cam : expanded_doc_.cameras) {
            const ecs::Entity ce = world.create_entity();
            ecs::NameComponent nc{};
            nc.set_name(cam.name);
            world.add_component(ce, nc);

            ecs::TransformComponent tf{};
            tf.position = cam.pos;
            tf.rotation = look_at_rotation(cam.pos, cam.look_at);
            tf.scale = {1.0f, 1.0f, 1.0f};
            tf.dirty = true;
            world.add_component(ce, tf);

            ecs::CameraComponent cc{};
            cc.fov_y_deg = cam.fov;
            cc.near_z = cam.near_z;
            cc.far_z = cam.far_z;
            cc.primary = cam.primary;
            world.add_component(ce, cc);

            entity_map.cameras.emplace(cam.name, ce);
        }
    }

    if (opts.update_lights) {
        for (const auto& [lname, lent] : entity_map.lights) {
            (void)lname;
            if (world.is_alive(lent)) {
                world.destroy_entity(lent);
            }
        }
        entity_map.lights.clear();
        for (const SceneLight& l : expanded_doc_.lights) {
            const ecs::Entity le = world.create_entity();
            ecs::NameComponent nc{};
            nc.set_name(l.name);
            world.add_component(le, nc);
            ecs::TransformComponent tf{};
            tf.position = l.pos;
            tf.dirty = true;
            world.add_component(le, tf);

            if (l.type == "point") {
                ecs::PointLightComponent pl{};
                pl.color = l.color;
                pl.intensity = l.intensity;
                pl.range = (l.range > 0.0f) ? l.range : 12.0f;
                pl.cast_shadows = l.cast_shadows;
                world.add_component(le, pl);
            } else if (l.type == "spot") {
                ecs::SpotLightComponent sl{};
                sl.direction = normalize(Vec3(l.dir)).to_float3();
                sl.color = l.color;
                sl.intensity = l.intensity;
                sl.range = (l.range > 0.0f) ? l.range : 16.0f;
                sl.inner_cone_deg = l.inner_cone_deg;
                sl.outer_cone_deg = l.outer_cone_deg;
                sl.cast_shadows = l.cast_shadows;
                world.add_component(le, sl);
            } else if (l.type == "area") {
                ecs::AreaLightComponent al{};
                al.color = l.color;
                Vec3 n = normalize(Vec3(l.dir));
                Vec3 r = Vec3(l.right);
                r = r - n * dot(r, n);
                if (length_sq(r) <= 1e-8f) {
                    const Vec3 fb = (std::abs(n.y) > 0.95f) ? Vec3(1.0f, 0.0f, 0.0f) : Vec3(0.0f, 1.0f, 0.0f);
                    r = cross(fb, n);
                }
                r = normalize(r);
                Vec3 u = normalize(cross(n, r));
                if (dot(u, Vec3(l.up)) < 0.0f && length_sq(Vec3(l.up)) > 1e-8f) {
                    u = -u;
                    r = -r;
                }
                al.right = r.to_float3();
                al.up = u.to_float3();
                al.intensity = l.intensity;
                al.width = (l.size.x > 0.0f) ? l.size.x : 2.0f;
                al.height = (l.size.y > 0.0f) ? l.size.y : 1.0f;
                al.range = (l.range > 0.0f) ? l.range : 14.0f;
                world.add_component(le, al);
            } else {
                ecs::DirectionalLightComponent dlc{};
                dlc.direction = normalize(Vec3(l.dir)).to_float3();
                dlc.color = l.color;
                dlc.intensity = l.intensity;
                dlc.cast_shadows = l.cast_shadows;
                world.add_component(le, dlc);
            }
            entity_map.lights.emplace(l.name, le);
        }
    }

    {
        const SceneSettings& s = expanded_doc_.settings;
        const bool custom_env = !s.sky_hdr.empty() ||
                                std::abs(s.ibl_intensity - 1.0f) > 1e-6f ||
                                s.fog_density > 0.0f ||
                                std::abs(s.fog_height_falloff - 0.15f) > 1e-6f ||
                                s.fog_start > 0.0f ||
                                s.fog_color != Float3{0.55f, 0.65f, 0.78f};
        if (custom_env) {
            if (!entity_map.environment.is_valid() || !world.is_alive(entity_map.environment)) {
                entity_map.environment = world.create_entity();
                ecs::NameComponent nc{};
                nc.set_name("__SceneEnvironment");
                world.add_component(entity_map.environment, nc);
            }
            ecs::EnvironmentComponent ec{};
            ec.sky_hdr_uri = s.sky_hdr;
            ec.ibl_intensity = s.ibl_intensity;
            ec.fog_density = s.fog_density;
            ec.fog_height_falloff = s.fog_height_falloff;
            ec.fog_start = s.fog_start;
            ec.fog_color = s.fog_color;
            world.add_component(entity_map.environment, ec);
        } else if (entity_map.environment.is_valid()) {
            if (world.is_alive(entity_map.environment)) {
                world.destroy_entity(entity_map.environment);
            }
            entity_map.environment = ecs::Entity::null();
        }
    }

    ensure_audio_listener_on_primary_camera(world, entity_map);
    ecs::propagate_transforms(world);

    out_doc = doc_;
    committed_ = true;
    return {};
}

} // namespace stratum::scene
