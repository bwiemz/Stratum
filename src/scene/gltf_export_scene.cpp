#include "stratum/assets/gltf_export.hpp"

#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <unordered_map>
#include <unordered_set>

namespace stratum::assets {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

Quat quat_from_basis(Vec3 c0, Vec3 c1, Vec3 c2) noexcept {
    const float m00 = c0.x, m01 = c1.x, m02 = c2.x;
    const float m10 = c0.y, m11 = c1.y, m12 = c2.y;
    const float m20 = c0.z, m21 = c1.z, m22 = c2.z;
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

// Returns a rotation quaternion whose local -Z axis points along `forward_dir` (glTF camera & light convention).
Quat rotation_looking_along(Vec3 forward_dir) noexcept {
    if (length_sq(forward_dir) <= 1e-12f) {
        return Quat::identity();
    }
    const Vec3 fwd = normalize(forward_dir);
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.999f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_up = cross(right, fwd);
    return quat_from_basis(right, cam_up, -fwd);
}

Quat euler_deg_to_quat(Float3 deg) noexcept {
    return Quat::from_euler_xyz(radians(deg.x), radians(deg.y), radians(deg.z)).normalized();
}

std::filesystem::path resolve_asset_path(std::string_view uri,
                                         const std::filesystem::path& base_dir,
                                         const AssetDatabase* db) {
    if (uri.starts_with("asset://") && db) {
        if (auto p = db->resolve_uri(uri, base_dir)) {
            return *p;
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
    return p.lexically_normal();
}

Result<MeshData> load_mesh_for_export(std::string_view uri,
                                      const std::filesystem::path& base_dir,
                                      const AssetDatabase* db) {
    if (uri.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty mesh URI"));
    }
    if (uri.starts_with("proc://")) {
        return generate_procedural_mesh(uri);
    }
    const std::filesystem::path p = resolve_asset_path(uri, base_dir, db);
    const std::string ext = to_lower_ascii(p.extension().string());
    if (ext == ".stmesh") return load_stmesh(p);
    if (ext == ".obj")    return load_obj(p);
    if (ext == ".gltf" || ext == ".glb") return load_gltf(p);
    return std::unexpected(make_error(ErrorCode::Unsupported,
                                      "Unsupported mesh format for GLB export: " + p.string()));
}

Result<TextureData> load_texture_rgba8_for_export(std::string_view uri,
                                                  bool srgb,
                                                  bool is_normal_map,
                                                  const std::filesystem::path& base_dir,
                                                  const AssetDatabase* db) {
    Result<TextureData> loaded = std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported texture URI"));
    if (uri.starts_with("tex://")) {
        loaded = generate_procedural_texture(uri);
    } else {
        const std::filesystem::path p = resolve_asset_path(uri, base_dir, db);
        const std::string ext = to_lower_ascii(p.extension().string());
        if (ext == ".sttex")      loaded = load_sttex(p);
        else if (ext == ".png")   loaded = load_png(p, srgb);
        else if (ext == ".tga")   loaded = load_tga(p, srgb);
        else if (ext == ".ppm")   loaded = load_ppm(p, srgb);
        else {
            return std::unexpected(make_error(ErrorCode::Unsupported,
                                              "Unsupported texture format for GLB export: " + p.string()));
        }
    }
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    if (loaded->is_block_compressed() || loaded->rgba8.empty()) {
        auto decomp = decompress_texture_to_rgba8(*loaded, is_normal_map);
        if (!decomp) {
            return std::unexpected(decomp.error());
        }
        loaded = std::move(*decomp);
    }
    return loaded;
}

std::string body_type_str(ecs::BodyType b) {
    switch (b) {
        case ecs::BodyType::Static:    return "static";
        case ecs::BodyType::Dynamic:   return "dynamic";
        case ecs::BodyType::Kinematic: return "kinematic";
    }
    return "static";
}

Mat4 compute_entity_world_matrix(
    const scene::SceneEntity& ent,
    const std::unordered_map<std::string_view, const scene::SceneEntity*>& by_name) noexcept {
    std::vector<const scene::SceneEntity*> chain;
    const scene::SceneEntity* cur = &ent;
    std::unordered_set<std::string_view> guard;
    while (cur && guard.insert(cur->name).second) {
        chain.push_back(cur);
        if (cur->parent.empty()) break;
        auto it = by_name.find(cur->parent);
        cur = (it != by_name.end()) ? it->second : nullptr;
    }
    Mat4 world = Mat4::identity();
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const scene::SceneEntity* e = *it;
        world = world * Mat4::trs(Vec3(e->pos), euler_deg_to_quat(e->rot), Vec3(e->scale));
    }
    return world;
}

// Compute entity world-basis column lengths (accounts for rotations under non-uniformly scaled parents)
Float3 compute_entity_world_scale(
    const scene::SceneEntity& ent,
    const std::unordered_map<std::string_view, const scene::SceneEntity*>& by_name) noexcept {
    const Mat4 wm = compute_entity_world_matrix(ent, by_name);
    const Vec3 c0(wm.cols[0].x, wm.cols[0].y, wm.cols[0].z);
    const Vec3 c1(wm.cols[1].x, wm.cols[1].y, wm.cols[1].z);
    const Vec3 c2(wm.cols[2].x, wm.cols[2].y, wm.cols[2].z);
    return Float3{
        std::max(length(c0), 1e-4f),
        std::max(length(c1), 1e-4f),
        std::max(length(c2), 1e-4f)
    };
}

void decompose_trs(const Mat4& m, Float3& out_t, Quat& out_r, Float3& out_s) noexcept {
    out_t = {m.cols[3].x, m.cols[3].y, m.cols[3].z};
    Vec3 c0(m.cols[0].x, m.cols[0].y, m.cols[0].z);
    Vec3 c1(m.cols[1].x, m.cols[1].y, m.cols[1].z);
    Vec3 c2(m.cols[2].x, m.cols[2].y, m.cols[2].z);
    const float sx = std::max(length(c0), 1e-4f);
    const float sy = std::max(length(c1), 1e-4f);
    const float sz = std::max(length(c2), 1e-4f);
    Vec3 r0 = c0 * (1.0f / sx);
    Vec3 r1 = c1 * (1.0f / sy);
    Vec3 r2 = c2 * (1.0f / sz);
    if (dot(cross(r0, r1), r2) < 0.0f) r2 = -r2;
    r1 = normalize(r1 - r0 * dot(r0, r1));
    r2 = normalize(cross(r0, r1));
    out_r = quat_from_basis(r0, r1, r2);
    out_s = {sx, sy, sz};
}

} // namespace

Result<GltfExportResult> export_scene_to_glb(const scene::SceneDocument& input_doc,
                                             const std::filesystem::path& output_path,
                                             const GltfExportOptions& options) {
    if (output_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "GLB output path cannot be empty"));
    }

    // Optional AssetDatabase for resolving asset:// UUID URIs
    AssetDatabase db;
    const AssetDatabase* db_ptr = nullptr;
    if (!options.base_dir.empty()) {
        std::error_code ec;
        std::filesystem::path scan_root = options.base_dir;
        if (scan_root.filename() == "scenes" && scan_root.has_parent_path()) {
            scan_root = scan_root.parent_path();
        }
        if (std::filesystem::is_directory(scan_root, ec) && !ec) {
            if (db.scan(scan_root, false)) {
                db_ptr = &db;
            }
        }
    }

    scene::SceneDocument work_doc = input_doc;
    if (options.resolve_prefabs && !work_doc.prefab_instances.empty()) {
        auto resolved = scene::resolve_scene_prefabs(work_doc, options.base_dir, db_ptr);
        if (!resolved) {
            return std::unexpected(resolved.error());
        }
        work_doc = std::move(resolved->expanded_doc);
    }

    const std::string scene_rev = !options.scene_revision.empty()
        ? options.scene_revision
        : scene::compute_scene_revision(work_doc).token;

    // 1. Determine entity export subset (full scene vs selected subtrees)
    const bool is_selection = !options.entity_filter.empty();
    std::unordered_map<std::string_view, const scene::SceneEntity*> all_by_name;
    all_by_name.reserve(work_doc.entities.size());
    for (const scene::SceneEntity& e : work_doc.entities) {
        all_by_name.emplace(e.name, &e);
    }

    std::unordered_set<std::string> included_entities;
    if (is_selection) {
        for (const std::string& req : options.entity_filter) {
            if (all_by_name.contains(req)) {
                included_entities.insert(req);
            }
        }
        if (included_entities.empty()) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "None of the requested --entities exist in scene '" + work_doc.name + "'"));
        }
        // Expand descendants
        bool grew = true;
        while (grew) {
            grew = false;
            for (const scene::SceneEntity& e : work_doc.entities) {
                if (!e.parent.empty() && included_entities.contains(e.parent) &&
                    included_entities.insert(e.name).second) {
                    grew = true;
                }
            }
        }
    } else {
        for (const scene::SceneEntity& e : work_doc.entities) {
            included_entities.insert(e.name);
        }
    }

    GltfSceneDocument gltf{};
    gltf.name = work_doc.name.empty() ? "StratumScene" : work_doc.name;
    gltf.is_glb = true;
    if (options.include_stratum_extras) {
        gltf.stratum_extras.scene_revision = scene_rev;
        gltf.stratum_extras.export_scope = is_selection ? "selection" : "full";
    }

    // 2. Deduplicated texture embedding helper
    std::unordered_map<std::string, int32_t> image_cache;
    // `least_metallic` raises the blue channel of an ORM texture to at least this value.
    auto embed_texture_slot = [&](std::string_view uri, bool srgb, bool is_normal, float least_metallic = 0.0f) -> int32_t {
        if (!options.embed_textures || uri.empty() || uri.starts_with("vt://")) {
            return -1;
        }
        const auto least_blue = static_cast<uint8_t>(std::lround(std::clamp(least_metallic, 0.0f, 1.0f) * 255.0f));
        const std::string key = std::format("{}|{}|{}|{}", uri, srgb ? 1 : 0, is_normal ? 1 : 0, least_blue);
        if (auto it = image_cache.find(key); it != image_cache.end()) {
            return it->second;
        }
        auto tex_res = load_texture_rgba8_for_export(uri, srgb, is_normal, options.base_dir, db_ptr);
        if (!tex_res || tex_res->width == 0u || tex_res->height == 0u || tex_res->rgba8.empty()) {
            image_cache.emplace(key, -1);
            return -1;
        }
        if (least_blue > 0u) {
            for (size_t i = 2; i < tex_res->rgba8.size(); i += 4u) {
                tex_res->rgba8[i] = std::max(tex_res->rgba8[i], least_blue);
            }
        }
        auto png_res = encode_png_rgba8(tex_res->rgba8, tex_res->width, tex_res->height);
        if (!png_res) {
            image_cache.emplace(key, -1);
            return -1;
        }
        GltfImage img{};
        img.name = std::filesystem::path(uri).stem().string();
        img.mime_type = "image/png";
        img.encoded_bytes = std::move(*png_res);
        img.embedded = true;
        const int32_t idx = static_cast<int32_t>(gltf.images.size());
        gltf.images.push_back(std::move(img));
        image_cache.emplace(key, idx);
        return idx;
    };

    // 3. Deduplicated material creation helper
    std::unordered_map<std::string, int32_t> material_cache;
    auto get_or_add_material = [&](const scene::SceneMaterial& sm,
                                   std::string_view mat_name,
                                   std::string_view material_graph_uri) -> int32_t {
        const std::string key = std::format(
            "{:.5f},{:.5f},{:.5f},{:.5f}|{:.5f}|{:.5f}|{:.5f}|{:.5f},{:.5f},{:.5f}|{}|{:.5f}|{:.5f}|{:.5f}|{:.5f},{:.5f},{:.5f}|{}|{:.5f}|{}|{}|{}|{}|{}",
            sm.albedo.x, sm.albedo.y, sm.albedo.z, sm.albedo.w,
            sm.metallic, sm.roughness, sm.emissive,
            sm.emissive_color.x, sm.emissive_color.y, sm.emissive_color.z,
            sm.flags, sm.clearcoat, sm.clearcoat_roughness, sm.sheen,
            sm.sheen_color.x, sm.sheen_color.y, sm.sheen_color.z,
            sm.alpha_mode, sm.alpha_cutoff,
            sm.albedo_tex, sm.normal_tex, sm.orm_tex, sm.emissive_tex,
            material_graph_uri);
        if (auto it = material_cache.find(key); it != material_cache.end()) {
            return it->second;
        }

        GltfMaterial gm{};
        gm.name = std::string(mat_name);
        gm.base_color_factor = sm.albedo;
        gm.metallic_factor = std::clamp(sm.metallic, 0.0f, 1.0f);
        gm.roughness_factor = std::clamp(sm.roughness, 0.0f, 1.0f);

        // Preserve full RGB HDR emissive (explicit emissive_color if set, otherwise legacy albedo * emissive)
        if (sm.emissive > 0.0f) {
            const bool has_explicit_col = (sm.emissive_color.x > 0.0f ||
                                           sm.emissive_color.y > 0.0f ||
                                           sm.emissive_color.z > 0.0f);
            if (has_explicit_col) {
                gm.emissive_factor = {
                    sm.emissive_color.x * sm.emissive,
                    sm.emissive_color.y * sm.emissive,
                    sm.emissive_color.z * sm.emissive
                };
            } else {
                gm.emissive_factor = {
                    std::max(0.0f, sm.albedo.x) * sm.emissive,
                    std::max(0.0f, sm.albedo.y) * sm.emissive,
                    std::max(0.0f, sm.albedo.z) * sm.emissive
                };
            }
        }

        // Alpha mode & double-sided
        if (sm.alpha_mode == 1u || (sm.flags & kMaterialFlagAlphaMask) != 0u) {
            gm.alpha_mode = GltfAlphaMode::Mask;
        } else if (sm.alpha_mode == 2u || (sm.flags & kMaterialFlagAlphaBlend) != 0u) {
            gm.alpha_mode = GltfAlphaMode::Blend;
        } else {
            gm.alpha_mode = GltfAlphaMode::Opaque;
        }
        gm.alpha_cutoff = std::clamp(sm.alpha_cutoff, 0.0f, 1.0f);
        gm.double_sided = (sm.flags & kMaterialFlagDoubleSided) != 0u;

        // KHR_materials_clearcoat
        if (sm.clearcoat > 0.0f) {
            gm.has_clearcoat = true;
            gm.clearcoat_factor = std::clamp(sm.clearcoat, 0.0f, 1.0f);
            gm.clearcoat_roughness_factor = std::clamp(sm.clearcoat_roughness, 0.0f, 1.0f);
        }

        // KHR_materials_sheen
        if (sm.sheen > 0.0f) {
            gm.has_sheen = true;
            gm.sheen_color_factor = {
                std::clamp(sm.sheen_color.x * sm.sheen, 0.0f, 1.0f),
                std::clamp(sm.sheen_color.y * sm.sheen, 0.0f, 1.0f),
                std::clamp(sm.sheen_color.z * sm.sheen, 0.0f, 1.0f)
            };
            gm.sheen_roughness_factor = 0.5f;
        }

        // Embedded textures (ORM shares one PNG across both metallicRoughnessTexture and occlusionTexture)
        if (!sm.albedo_tex.empty()) {
            gm.base_color_texture.image_index = embed_texture_slot(sm.albedo_tex, true, false);
        }
        if (!sm.normal_tex.empty()) {
            gm.normal_texture.image_index = embed_texture_slot(sm.normal_tex, false, true);
        }
        if (!sm.orm_tex.empty()) {
            const int32_t orm_idx = embed_texture_slot(sm.orm_tex, false, false, sm.metallic);
            // Stratum takes the larger of the material's metallic value and the texture, glTF their product. So the texture
            // gets the larger value and the factor becomes 1.
            if (orm_idx >= 0) gm.metallic_factor = 1.0f;
            gm.metallic_roughness_texture.image_index = orm_idx;
            gm.occlusion_texture.image_index = orm_idx;
            gm.occlusion_texture.strength = 1.0f;
        }
        if (!sm.emissive_tex.empty()) {
            gm.emissive_texture.image_index = embed_texture_slot(sm.emissive_tex, true, false);
        }

        if (options.include_stratum_extras && !material_graph_uri.empty()) {
            gm.stratum_extras.material_graph_uri = std::string(material_graph_uri);
        }

        const int32_t mat_idx = static_cast<int32_t>(gltf.materials.size());
        gltf.materials.push_back(std::move(gm));
        material_cache.emplace(key, mat_idx);
        return mat_idx;
    };

    // 4. Deduplicated mesh + material pair cache (glTF attaches material to mesh primitive)
    std::unordered_map<std::string, MeshData> loaded_mesh_cache;
    auto resolve_mesh_data = [&](std::string_view uri) -> const MeshData* {
        if (uri.empty()) return nullptr;
        const std::string key(uri);
        if (auto it = loaded_mesh_cache.find(key); it != loaded_mesh_cache.end()) {
            return &it->second;
        }
        auto mres = load_mesh_for_export(uri, options.base_dir, db_ptr);
        if (!mres || mres->vertices.empty() || mres->indices.size() < 3u) {
            return nullptr;
        }
        auto [it, _] = loaded_mesh_cache.emplace(key, std::move(*mres));
        return &it->second;
    };

    std::unordered_map<std::string, int32_t> gltf_mesh_cache;
    auto get_or_add_gltf_mesh = [&](std::string_view uri, int32_t mat_idx) -> int32_t {
        const std::string key = std::format("{}|{}", uri, mat_idx);
        if (auto it = gltf_mesh_cache.find(key); it != gltf_mesh_cache.end()) {
            return it->second;
        }
        const MeshData* md = resolve_mesh_data(uri);
        if (!md) return -1;

        GltfMesh gm{};
        gm.name = std::filesystem::path(uri).stem().string();
        if (gm.name.empty()) gm.name = std::string(uri);
        GltfPrimitive prim{};
        prim.mesh = *md;
        prim.material_index = mat_idx;
        gm.primitives.push_back(std::move(prim));
        const int32_t idx = static_cast<int32_t>(gltf.meshes.size());
        gltf.meshes.push_back(std::move(gm));
        gltf_mesh_cache.emplace(key, idx);
        return idx;
    };

    // Shared collider proxy unit meshes (unit cube [-0.5..0.5]^3, unit sphere r=1.0)
    int32_t collider_box_mesh_idx = -1;
    int32_t collider_sphere_mesh_idx = -1;
    auto get_collider_box_mesh = [&]() -> int32_t {
        if (collider_box_mesh_idx >= 0) return collider_box_mesh_idx;
        GltfMesh gm{};
        gm.name = "StratumColliderBox";
        GltfPrimitive prim{};
        prim.mesh = make_cube_mesh();
        gm.primitives.push_back(std::move(prim));
        collider_box_mesh_idx = static_cast<int32_t>(gltf.meshes.size());
        gltf.meshes.push_back(std::move(gm));
        return collider_box_mesh_idx;
    };
    auto get_collider_sphere_mesh = [&]() -> int32_t {
        if (collider_sphere_mesh_idx >= 0) return collider_sphere_mesh_idx;
        GltfMesh gm{};
        gm.name = "StratumColliderSphere";
        GltfPrimitive prim{};
        // make_sphere_mesh generates radius 0.5; scale vertices by 2.0 so radius == 1.0
        MeshData sp = make_sphere_mesh(12u, 20u);
        for (PackedVertex& v : sp.vertices) {
            v.pos[0] *= 2.0f;
            v.pos[1] *= 2.0f;
            v.pos[2] *= 2.0f;
        }
        compute_mesh_bounds(sp);
        prim.mesh = std::move(sp);
        gm.primitives.push_back(std::move(prim));
        collider_sphere_mesh_idx = static_cast<int32_t>(gltf.meshes.size());
        gltf.meshes.push_back(std::move(gm));
        return collider_sphere_mesh_idx;
    };

    // 5. Emit entity nodes
    std::unordered_map<std::string, int32_t> entity_to_node;
    entity_to_node.reserve(included_entities.size());
    uint32_t collider_nodes_emitted = 0u;

    for (const scene::SceneEntity& e : work_doc.entities) {
        if (!included_entities.contains(e.name)) continue;

        GltfNode node{};
        node.name = e.name;

        const bool parent_included = !e.parent.empty() && included_entities.contains(e.parent);
        if (is_selection && !e.parent.empty() && !parent_included) {
            // Detached selection root: preserve world transform in exported GLB
            const Mat4 wm = compute_entity_world_matrix(e, all_by_name);
            decompose_trs(wm, node.translation, node.rotation, node.scale);
        } else {
            node.translation = e.pos;
            node.rotation = euler_deg_to_quat(e.rot);
            node.scale = e.scale;
        }

        // Mesh + Material (also fall back to skeleton URI geometry if entity has skeleton with empty mesh)
        const std::string_view effective_mesh_uri = !e.mesh.empty()
            ? std::string_view(e.mesh)
            : (e.skeleton ? std::string_view(e.skeleton->uri) : std::string_view{});
        if (!effective_mesh_uri.empty()) {
            int32_t mat_idx = -1;
            if (e.material) {
                mat_idx = get_or_add_material(*e.material, e.name + "_Mat", e.material_graph_uri);
            } else if (!e.material_graph_uri.empty()) {
                mat_idx = get_or_add_material(scene::SceneMaterial{}, e.name + "_Mat", e.material_graph_uri);
            }
            node.mesh_index = get_or_add_gltf_mesh(effective_mesh_uri, mat_idx);
        }

        if (options.include_stratum_extras) {
            if (e.id.is_valid()) {
                node.stratum_extras.entity_id = e.id.to_string();
            }
            if (!e.material_graph_uri.empty()) {
                node.stratum_extras.material_graph_uri = e.material_graph_uri;
            }
            if (e.skeleton && !e.skeleton->anim_graph_uri.empty()) {
                node.stratum_extras.anim_graph_uri = e.skeleton->anim_graph_uri;
            }
        }

        const int32_t node_idx = static_cast<int32_t>(gltf.nodes.size());
        gltf.nodes.push_back(std::move(node));
        entity_to_node.emplace(e.name, node_idx);

        // Emit optional collider proxy child node (UBX_ / USP_ / UCP_) for finite shapes
        if (options.include_colliders && e.physics) {
            const scene::ScenePhysics& ph = *e.physics;
            if (ph.shape == ecs::ShapeType::Box ||
                ph.shape == ecs::ShapeType::Sphere ||
                ph.shape == ecs::ShapeType::Capsule) {
                const Float3 ws = compute_entity_world_scale(e, all_by_name);
                const float inv_sx = 1.0f / std::max(ws.x, 1e-4f);
                const float inv_sy = 1.0f / std::max(ws.y, 1e-4f);
                const float inv_sz = 1.0f / std::max(ws.z, 1e-4f);

                GltfNode col_node{};
                if (ph.shape == ecs::ShapeType::Box) {
                    col_node.name = "UBX_" + e.name;
                    col_node.mesh_index = get_collider_box_mesh();
                    col_node.scale = {
                        std::max(ph.half_extents.x * 2.0f * inv_sx, 1e-4f),
                        std::max(ph.half_extents.y * 2.0f * inv_sy, 1e-4f),
                        std::max(ph.half_extents.z * 2.0f * inv_sz, 1e-4f)
                    };
                } else if (ph.shape == ecs::ShapeType::Sphere) {
                    col_node.name = "USP_" + e.name;
                    col_node.mesh_index = get_collider_sphere_mesh();
                    const float r = std::max(ph.radius, 1e-3f);
                    col_node.scale = {
                        std::max(r * inv_sx, 1e-4f),
                        std::max(r * inv_sy, 1e-4f),
                        std::max(r * inv_sz, 1e-4f)
                    };
                } else { // Capsule
                    col_node.name = "UCP_" + e.name;
                    GltfMesh cap_m{};
                    cap_m.name = "StratumColliderCapsule_" + e.name;
                    GltfPrimitive cap_p{};
                    cap_p.mesh = make_capsule_mesh(std::max(ph.radius, 1e-3f),
                                                   std::max(ph.half_height, 1e-3f), 16u, 6u);
                    cap_m.primitives.push_back(std::move(cap_p));
                    col_node.mesh_index = static_cast<int32_t>(gltf.meshes.size());
                    gltf.meshes.push_back(std::move(cap_m));
                    col_node.scale = {inv_sx, inv_sy, inv_sz};
                }

                if (options.include_stratum_extras) {
                    col_node.stratum_extras.physics_body = body_type_str(ph.body);
                    col_node.stratum_extras.physics_mass = ph.mass;
                    col_node.stratum_extras.physics_restitution = ph.restitution;
                    col_node.stratum_extras.physics_friction = ph.friction;
                    col_node.stratum_extras.physics_collision_layer = ph.collision_layer;
                    col_node.stratum_extras.physics_collision_mask = ph.collision_mask;
                    col_node.stratum_extras.has_physics_trigger = true;
                    col_node.stratum_extras.physics_is_trigger = ph.is_trigger;
                    col_node.stratum_extras.has_physics_ccd = true;
                    col_node.stratum_extras.physics_enable_ccd = ph.enable_ccd;
                }

                col_node.parent_index = node_idx;
                const int32_t col_idx = static_cast<int32_t>(gltf.nodes.size());
                gltf.nodes.push_back(std::move(col_node));
                gltf.nodes[static_cast<size_t>(node_idx)].children.push_back(col_idx);
                ++collider_nodes_emitted;
            }
        }
    }

    // 6. Emit unresolved prefab instances as transform nodes carrying extras.stratum.prefab_uri
    if (!options.resolve_prefabs && !is_selection) {
        for (const scene::ScenePrefabInstance& pi : work_doc.prefab_instances) {
            GltfNode pnode{};
            pnode.name = pi.name;
            pnode.translation = pi.pos;
            pnode.rotation = euler_deg_to_quat(pi.rot);
            pnode.scale = pi.scale;
            if (options.include_stratum_extras) {
                if (pi.instance_id.is_valid()) {
                    pnode.stratum_extras.entity_id = pi.instance_id.to_string();
                }
                pnode.stratum_extras.prefab_uri = pi.prefab_uri;
            }
            const int32_t pidx = static_cast<int32_t>(gltf.nodes.size());
            gltf.nodes.push_back(std::move(pnode));
            entity_to_node.emplace(pi.name, pidx);
        }
    }

    // 7. Wire parent-child node hierarchy
    for (const scene::SceneEntity& e : work_doc.entities) {
        if (!included_entities.contains(e.name)) continue;
        const int32_t child_idx = entity_to_node.at(e.name);
        if (!e.parent.empty()) {
            auto pit = entity_to_node.find(e.parent);
            if (pit != entity_to_node.end() && pit->second != child_idx) {
                gltf.nodes[static_cast<size_t>(child_idx)].parent_index = pit->second;
                gltf.nodes[static_cast<size_t>(pit->second)].children.push_back(child_idx);
                continue;
            }
        }
        gltf.root_nodes.push_back(child_idx);
    }
    if (!options.resolve_prefabs && !is_selection) {
        for (const scene::ScenePrefabInstance& pi : work_doc.prefab_instances) {
            auto it = entity_to_node.find(pi.name);
            if (it == entity_to_node.end()) continue;
            const int32_t child_idx = it->second;
            if (!pi.parent.empty()) {
                auto pit = entity_to_node.find(pi.parent);
                if (pit != entity_to_node.end() && pit->second != child_idx) {
                    gltf.nodes[static_cast<size_t>(child_idx)].parent_index = pit->second;
                    gltf.nodes[static_cast<size_t>(pit->second)].children.push_back(child_idx);
                    continue;
                }
            }
            gltf.root_nodes.push_back(child_idx);
        }
    }

    // 8. Emit Cameras
    if (options.include_cameras && !is_selection) {
        for (const scene::SceneCamera& cam : work_doc.cameras) {
            GltfCamera gc{};
            gc.name = cam.name;
            gc.is_perspective = true;
            gc.fov_y_deg = cam.fov;
            gc.near_z = cam.near_z;
            gc.far_z = cam.far_z;
            const int32_t cam_idx = static_cast<int32_t>(gltf.cameras.size());
            gltf.cameras.push_back(std::move(gc));

            GltfNode cnode{};
            cnode.name = cam.name;
            cnode.translation = cam.pos;
            cnode.rotation = rotation_looking_along(Vec3(cam.look_at) - Vec3(cam.pos));
            cnode.camera_index = cam_idx;
            const int32_t n_idx = static_cast<int32_t>(gltf.nodes.size());
            gltf.nodes.push_back(std::move(cnode));
            gltf.root_nodes.push_back(n_idx);
        }
    }

    // 9. Emit KHR_lights_punctual Lights
    if (options.include_lights && !is_selection) {
        for (const scene::SceneLight& lt : work_doc.lights) {
            GltfLight gl{};
            gl.name = lt.name;
            gl.color = lt.color;
            gl.intensity = lt.intensity;
            gl.range = lt.range;
            if (lt.type == "point") {
                gl.type = GltfLightType::Point;
            } else if (lt.type == "spot") {
                gl.type = GltfLightType::Spot;
                gl.inner_cone_angle = radians(lt.inner_cone_deg);
                gl.outer_cone_angle = radians(lt.outer_cone_deg);
            } else if (lt.type == "area") {
                // glTF KHR_lights_punctual lacks native area lights; approximate as point + tag in extras
                gl.type = GltfLightType::Point;
            } else {
                gl.type = GltfLightType::Directional;
            }
            const int32_t light_idx = static_cast<int32_t>(gltf.lights.size());
            gltf.lights.push_back(std::move(gl));

            GltfNode lnode{};
            lnode.name = lt.name;
            lnode.translation = lt.pos;
            lnode.rotation = rotation_looking_along(Vec3(lt.dir));
            lnode.light_index = light_idx;
            if (options.include_stratum_extras && lt.type == "area") {
                lnode.stratum_extras.custom_props.emplace_back("light_type", "area");
            }
            const int32_t n_idx = static_cast<int32_t>(gltf.nodes.size());
            gltf.nodes.push_back(std::move(lnode));
            gltf.root_nodes.push_back(n_idx);
        }
    }

    GltfGlbWriteOptions write_opts{};
    write_opts.include_tangents = options.include_tangents;
    write_opts.include_stratum_extras = options.include_stratum_extras;

    auto res = save_gltf_to_glb(gltf, output_path, write_opts);
    if (!res) {
        return std::unexpected(res.error());
    }
    res->collider_count = collider_nodes_emitted;
    res->scene_revision = scene_rev;
    res->is_selection_export = is_selection;
    return res;
}

Result<GltfExportResult> export_scene_to_glb(const std::filesystem::path& scene_path,
                                             const std::filesystem::path& output_path,
                                             const GltfExportOptions& options) {
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    GltfExportOptions eff = options;
    if (eff.base_dir.empty() && scene_path.has_parent_path()) {
        eff.base_dir = scene_path.parent_path();
    }
    return export_scene_to_glb(*doc_res, output_path, eff);
}

} // namespace stratum::assets
