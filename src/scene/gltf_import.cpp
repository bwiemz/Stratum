#include "stratum/scene/gltf_import.hpp"

#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/os.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <format>
#include <fstream>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace stratum::scene {

namespace {

std::string sanitize_identifier(std::string_view raw, std::string_view fallback) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        return std::string(fallback);
    }
    return out;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

Status atomic_write_text(const std::filesystem::path& path, std::string_view content) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating output directory: " + ec.message()));
        }
    }

    static std::atomic<uint64_t> s_seq{0};
    const uint64_t seq = s_seq.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path tmp = path;
    tmp += std::format(".{}.{}.tmp", core::os_pid(), seq);

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed opening temporary output file: " + tmp.string()));
        }
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        if (!ofs.good()) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp, rm_ec);
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed writing temporary output file: " + tmp.string()));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp, path); !st) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Atomic rename failed for '" + path.string() + "': " + st.error().message));
    }
    return {};
}

Status copy_file_atomic(const std::filesystem::path& src, const std::filesystem::path& dst) {
    std::error_code ec;
    if (dst.has_parent_path()) {
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating rig directory: " + ec.message()));
        }
    }
    if (std::filesystem::exists(dst, ec) && std::filesystem::equivalent(src, dst, ec)) {
        return {};
    }
    static std::atomic<uint64_t> s_copy_seq{0};
    const uint64_t seq = s_copy_seq.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path tmp = dst;
    tmp += std::format(".{}.{}.tmp", core::os_pid(), seq);

    std::filesystem::copy_file(src, tmp, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed copying '" + src.string() + "': " + ec.message()));
    }
    if (auto st = core::os_atomic_replace_file(tmp, dst); !st) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed renaming copied file '" + dst.string() + "': " + st.error().message));
    }
    return {};
}

assets::TextureCompression slot_compression(assets::TextureCompression requested,
                                            bool is_normal_map) noexcept {
    if (requested == assets::TextureCompression::None) {
        return assets::TextureCompression::None;
    }
    if (is_normal_map) {
        return assets::TextureCompression::BC5;
    }
    if (requested == assets::TextureCompression::BC5) {
        return assets::TextureCompression::BC3;
    }
    return requested;
}

std::string build_entity_path(const std::vector<SceneEntity>& entities, size_t idx) {
    std::unordered_map<std::string_view, size_t> by_name;
    by_name.reserve(entities.size());
    for (size_t i = 0; i < entities.size(); ++i) {
        by_name.emplace(entities[i].name, i);
    }

    std::vector<std::string_view> chain;
    size_t cur = idx;
    std::unordered_set<size_t> guard;
    while (guard.insert(cur).second) {
        chain.push_back(entities[cur].name);
        if (entities[cur].parent.empty()) break;
        auto it = by_name.find(entities[cur].parent);
        if (it == by_name.end()) break;
        cur = it->second;
    }
    std::string path;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        if (!path.empty()) path.push_back('/');
        path.append(*it);
    }
    return path;
}

std::string make_unique_name(std::string base, std::unordered_set<std::string>& used) {
    if (used.insert(base).second) {
        return base;
    }
    for (uint32_t suffix = 2u;; ++suffix) {
        std::string candidate = std::format("{}_{}", base, suffix);
        if (used.insert(candidate).second) {
            return candidate;
        }
    }
}

enum class ColliderProxyKind : uint8_t {
    None = 0,
    Box = 1,     // UBX_
    Sphere = 2,  // USP_
    Capsule = 3, // UCP_
    Convex = 4,  // UCX_
};

struct ColliderProxyInfo {
    ColliderProxyKind kind = ColliderProxyKind::None;
    std::string target_raw_name;  // Exact suffix after UBX_/USP_/UCP_/UCX_ (e.g. "Pillar_01")
    std::string target_base_name; // Fallback with trailing _<digits> / .<digits> stripped (e.g. "Pillar")
};

ColliderProxyInfo parse_collider_proxy_name(std::string_view node_name) {
    ColliderProxyInfo out{};
    if (node_name.size() <= 4u) return out;
    if (node_name.starts_with("UBX_"))      out.kind = ColliderProxyKind::Box;
    else if (node_name.starts_with("USP_")) out.kind = ColliderProxyKind::Sphere;
    else if (node_name.starts_with("UCP_")) out.kind = ColliderProxyKind::Capsule;
    else if (node_name.starts_with("UCX_")) out.kind = ColliderProxyKind::Convex;
    else return out;

    std::string_view rest = node_name.substr(4u);
    out.target_raw_name = sanitize_identifier(rest, "");
    // Strip optional Blender/Unreal trailing numeric suffixes such as "_01", "_001", or ".001"
    if (const size_t dot = rest.rfind('.'); dot != std::string_view::npos && dot + 1u < rest.size()) {
        bool all_digits = true;
        for (size_t i = dot + 1u; i < rest.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(rest[i]))) {
                all_digits = false;
                break;
            }
        }
        if (all_digits) {
            rest = rest.substr(0u, dot);
        }
    }
    if (const size_t us = rest.rfind('_'); us != std::string_view::npos && us > 0u && us + 1u < rest.size()) {
        bool all_digits = true;
        for (size_t i = us + 1u; i < rest.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(rest[i]))) {
                all_digits = false;
                break;
            }
        }
        if (all_digits) {
            rest = rest.substr(0u, us);
        }
    }
    out.target_base_name = sanitize_identifier(rest, "");
    return out;
}

Quat quat_from_ortho_basis(Vec3 c0, Vec3 c1, Vec3 c2) noexcept {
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

void decompose_trs_matrix(const Mat4& m, Float3& out_pos, Float3& out_rot_deg, Float3& out_scale) noexcept {
    out_pos = {m.cols[3].x, m.cols[3].y, m.cols[3].z};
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
    out_rot_deg = assets::quat_to_euler_xyz_deg(quat_from_ortho_basis(r0, r1, r2));
    out_scale = {sx, sy, sz};
}

Quat euler_xyz_deg_to_quat(Float3 deg) noexcept {
    return Quat::from_euler_xyz(radians(deg.x), radians(deg.y), radians(deg.z)).normalized();
}

Mat4 compute_existing_entity_world_matrix(
    const std::string& entity_name,
    const std::vector<SceneEntity>& entities,
    const std::unordered_map<std::string, size_t>& by_name) noexcept {
    std::vector<const SceneEntity*> chain;
    std::unordered_set<std::string_view> guard;
    std::string cur_name = entity_name;
    while (!cur_name.empty() && guard.insert(cur_name).second) {
        auto it = by_name.find(cur_name);
        if (it == by_name.end()) break;
        const SceneEntity& e = entities[it->second];
        chain.push_back(&e);
        cur_name = e.parent;
    }
    Mat4 world = Mat4::identity();
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const SceneEntity* e = *it;
        world = world * Mat4::trs(Vec3(e->pos), euler_xyz_deg_to_quat(e->rot), Vec3(e->scale));
    }
    return world;
}

ScenePhysics build_physics_from_proxy(const assets::GltfSceneDocument& gltf,
                                      const assets::GltfNode& node,
                                      ColliderProxyKind kind,
                                      const Mat4& world_mat,
                                      bool& out_has_stratum_phys_meta) {
    out_has_stratum_phys_meta = false;

    // Local bounding box half-extents from mesh primitives (or unit [-0.5, 0.5]^3 fallback)
    Float3 local_min{-0.5f, -0.5f, -0.5f};
    Float3 local_max{0.5f, 0.5f, 0.5f};
    if (node.mesh_index >= 0 && static_cast<size_t>(node.mesh_index) < gltf.meshes.size()) {
        const assets::GltfMesh& gm = gltf.meshes[static_cast<size_t>(node.mesh_index)];
        bool initialized = false;
        for (const assets::GltfPrimitive& prim : gm.primitives) {
            if (prim.mesh.vertices.empty()) continue;
            if (!initialized) {
                local_min = prim.mesh.aabb_min;
                local_max = prim.mesh.aabb_max;
                initialized = true;
            } else {
                local_min.x = std::min(local_min.x, prim.mesh.aabb_min.x);
                local_min.y = std::min(local_min.y, prim.mesh.aabb_min.y);
                local_min.z = std::min(local_min.z, prim.mesh.aabb_min.z);
                local_max.x = std::max(local_max.x, prim.mesh.aabb_max.x);
                local_max.y = std::max(local_max.y, prim.mesh.aabb_max.y);
                local_max.z = std::max(local_max.z, prim.mesh.aabb_max.z);
            }
        }
    }

    const Vec3 col0(world_mat.cols[0].x, world_mat.cols[0].y, world_mat.cols[0].z);
    const Vec3 col1(world_mat.cols[1].x, world_mat.cols[1].y, world_mat.cols[1].z);
    const Vec3 col2(world_mat.cols[2].x, world_mat.cols[2].y, world_mat.cols[2].z);
    const float ws_x = std::max(length(col0), 1e-4f);
    const float ws_y = std::max(length(col1), 1e-4f);
    const float ws_z = std::max(length(col2), 1e-4f);

    const Float3 half_ext{
        std::max((local_max.x - local_min.x) * 0.5f * ws_x, 1e-3f),
        std::max((local_max.y - local_min.y) * 0.5f * ws_y, 1e-3f),
        std::max((local_max.z - local_min.z) * 0.5f * ws_z, 1e-3f)
    };

    ScenePhysics ph{};
    ph.body = ecs::BodyType::Static;
    ph.mass = 0.0f;

    switch (kind) {
        case ColliderProxyKind::Box:
        case ColliderProxyKind::Convex:
            ph.shape = ecs::ShapeType::Box;
            ph.half_extents = half_ext;
            break;
        case ColliderProxyKind::Sphere:
            ph.shape = ecs::ShapeType::Sphere;
            ph.radius = std::max({half_ext.x, half_ext.y, half_ext.z, 1e-3f});
            break;
        case ColliderProxyKind::Capsule: {
            ph.shape = ecs::ShapeType::Capsule;
            ph.radius = std::max({half_ext.x, half_ext.z, 1e-3f});
            ph.half_height = std::max(half_ext.y - ph.radius, 0.01f);
            break;
        }
        case ColliderProxyKind::None:
        default:
            break;
    }

    // Restore Stratum physics dynamics metadata when exported by Stratum's GLB writer
    const assets::GltfStratumExtras& ex = node.stratum_extras;
    if (!ex.physics_body.empty()) {
        out_has_stratum_phys_meta = true;
        if (ex.physics_body == "dynamic") ph.body = ecs::BodyType::Dynamic;
        else if (ex.physics_body == "kinematic") ph.body = ecs::BodyType::Kinematic;
        else ph.body = ecs::BodyType::Static;
    }
    if (ex.physics_mass >= 0.0f) {
        out_has_stratum_phys_meta = true;
        ph.mass = ex.physics_mass;
    }
    if (ex.physics_restitution >= 0.0f) {
        out_has_stratum_phys_meta = true;
        ph.restitution = ex.physics_restitution;
    }
    if (ex.physics_friction >= 0.0f) {
        out_has_stratum_phys_meta = true;
        ph.friction = ex.physics_friction;
    }
    if (ex.physics_collision_layer != 0u) {
        out_has_stratum_phys_meta = true;
        ph.collision_layer = ex.physics_collision_layer;
    }
    if (ex.physics_collision_mask != 0u) {
        out_has_stratum_phys_meta = true;
        ph.collision_mask = ex.physics_collision_mask;
    }
    if (ex.has_physics_trigger) {
        out_has_stratum_phys_meta = true;
        ph.is_trigger = ex.physics_is_trigger;
    }
    if (ex.has_physics_ccd) {
        out_has_stratum_phys_meta = true;
        ph.enable_ccd = ex.physics_enable_ccd;
    }
    if (ph.body == ecs::BodyType::Dynamic && ph.mass <= 0.0f) {
        ph.mass = 1.0f;
    }
    return ph;
}

bool subtree_has_renderable_content(const assets::GltfSceneDocument& gltf,
                                    int32_t node_idx,
                                    bool extract_colliders,
                                    std::unordered_set<int32_t>& guard) {
    if (node_idx < 0 || static_cast<size_t>(node_idx) >= gltf.nodes.size()) return false;
    if (!guard.insert(node_idx).second) return false;
    const assets::GltfNode& n = gltf.nodes[static_cast<size_t>(node_idx)];
    if (extract_colliders && parse_collider_proxy_name(n.name).kind != ColliderProxyKind::None) {
        return false;
    }
    if (n.mesh_index >= 0 && !gltf.meshes[static_cast<size_t>(n.mesh_index)].primitives.empty()) {
        return true;
    }
    for (int32_t c : n.children) {
        if (subtree_has_renderable_content(gltf, c, extract_colliders, guard)) {
            return true;
        }
    }
    return false;
}

assets::MeshData bake_default_morph_weights(const assets::GltfPrimitive& prim,
                                            std::span<const float> weights) {
    if (prim.morph_targets.empty() || weights.empty()) {
        return prim.mesh;
    }
    const size_t n_targets = std::min(prim.morph_targets.size(), weights.size());
    bool any_nonzero = false;
    for (size_t t = 0; t < n_targets; ++t) {
        if (std::isfinite(weights[t]) && std::abs(weights[t]) > 1e-6f) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero) {
        return prim.mesh;
    }

    assets::MeshData morphed = prim.mesh;
    const size_t n_verts = morphed.vertices.size();
    for (size_t v = 0; v < n_verts; ++v) {
        assets::PackedVertex& pv = morphed.vertices[v];
        Float3 pos{pv.pos[0], pv.pos[1], pv.pos[2]};
        Float3 nrm = assets::decode_oct_snorm16x2(pv.normal_oct);
        Float3 tan = assets::decode_oct_snorm16x2(pv.tangent_oct);
        Float2 uv{assets::f16_to_float(pv.uv[0]), assets::f16_to_float(pv.uv[1])};

        for (size_t t = 0; t < n_targets; ++t) {
            const float w = weights[t];
            if (!std::isfinite(w) || std::abs(w) <= 1e-6f) continue;
            const assets::GltfMorphTarget& mt = prim.morph_targets[t];
            if (v < mt.position_deltas.size()) {
                pos.x += w * mt.position_deltas[v].x;
                pos.y += w * mt.position_deltas[v].y;
                pos.z += w * mt.position_deltas[v].z;
            }
            if (v < mt.normal_deltas.size()) {
                nrm.x += w * mt.normal_deltas[v].x;
                nrm.y += w * mt.normal_deltas[v].y;
                nrm.z += w * mt.normal_deltas[v].z;
            }
        }
        const Vec3 nv(nrm);
        const Float3 unit_n = (length_sq(nv) > 1e-12f) ? normalize(nv).to_float3() : Float3{0.0f, 1.0f, 0.0f};
        const Vec3 tv = Vec3(tan) - Vec3(unit_n) * dot(Vec3(unit_n), Vec3(tan));
        Float3 unit_t = {1.0f, 0.0f, 0.0f};
        if (length_sq(tv) > 1e-12f) {
            unit_t = normalize(tv).to_float3();
        } else {
            const Vec3 up = (std::abs(unit_n.y) < 0.99f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
            unit_t = normalize(cross(up, Vec3(unit_n))).to_float3();
        }
        pv = assets::pack_vertex(pos, unit_n, unit_t, uv);
    }
    assets::compute_mesh_bounds(morphed);
    return morphed;
}

bool float_differs(float a, float b, float eps = 1e-4f) noexcept {
    return std::abs(a - b) > eps;
}

bool f3_differs(Float3 a, Float3 b, float eps = 1e-4f) noexcept {
    return float_differs(a.x, b.x, eps) || float_differs(a.y, b.y, eps) || float_differs(a.z, b.z, eps);
}

bool f4_differs(Float4 a, Float4 b, float eps = 1e-4f) noexcept {
    return float_differs(a.x, b.x, eps) || float_differs(a.y, b.y, eps) ||
           float_differs(a.z, b.z, eps) || float_differs(a.w, b.w, eps);
}

bool material_differs(const std::optional<SceneMaterial>& a,
                      const std::optional<SceneMaterial>& b) noexcept {
    if (a.has_value() != b.has_value()) return true;
    if (!a.has_value()) return false;
    return f4_differs(a->albedo, b->albedo) ||
           float_differs(a->metallic, b->metallic) ||
           float_differs(a->roughness, b->roughness) ||
           float_differs(a->emissive, b->emissive) ||
           f3_differs(a->emissive_color, b->emissive_color) ||
           float_differs(a->clearcoat, b->clearcoat) ||
           float_differs(a->clearcoat_roughness, b->clearcoat_roughness) ||
           float_differs(a->sheen, b->sheen) ||
           f3_differs(a->sheen_color, b->sheen_color) ||
           a->alpha_mode != b->alpha_mode ||
           float_differs(a->alpha_cutoff, b->alpha_cutoff) ||
           a->flags != b->flags ||
           a->albedo_tex != b->albedo_tex ||
           a->normal_tex != b->normal_tex ||
           a->orm_tex != b->orm_tex ||
           a->emissive_tex != b->emissive_tex;
}

bool collider_shape_differs(const ScenePhysics& a, const ScenePhysics& b) noexcept {
    if (a.shape != b.shape) return true;
    switch (a.shape) {
        case ecs::ShapeType::Box:
            return f3_differs(a.half_extents, b.half_extents, 1e-3f);
        case ecs::ShapeType::Sphere:
            return float_differs(a.radius, b.radius, 1e-3f);
        case ecs::ShapeType::Capsule:
            return float_differs(a.radius, b.radius, 1e-3f) ||
                   float_differs(a.half_height, b.half_height, 1e-3f);
        case ecs::ShapeType::Plane:
            return f3_differs(a.plane_normal, b.plane_normal, 1e-3f) ||
                   float_differs(a.plane_offset, b.plane_offset, 1e-3f);
        case ecs::ShapeType::Heightfield:
            return false;
    }
    return false;
}

bool entity_has_stratum_authored_components(const SceneEntity& e) noexcept {
    return e.physics.has_value() ||
           e.character_controller.has_value() ||
           e.nav_agent.has_value() ||
           e.nav_obstacle.has_value() ||
           e.particle_emitter.has_value() ||
           e.terrain.has_value() ||
           e.foliage.has_value() ||
           e.audio.has_value() ||
           e.script.has_value() ||
           e.network.has_value() ||
           e.ai_agent.has_value() ||
           e.cloth.has_value() ||
           e.hair.has_value() ||
           e.atmosphere.has_value() ||
           e.volumetric_clouds.has_value() ||
           !e.material_graph_uri.empty() ||
           (e.skeleton && !e.skeleton->anim_graph_uri.empty()) ||
           !e.custom_components.empty();
}

struct PreparedImport {
    GltfImportResult result{};
    SceneDocument scene_doc{};
    PrefabDocument prefab_doc{};
    struct EmittedTexMeta {
        std::filesystem::path abs_path;
        assets::TextureImportSettings settings{};
    };
    std::vector<EmittedTexMeta> emitted_tex_metas;
    bool has_existing_doc = false;
    bool target_existed_before_import = false;
    std::optional<SceneRevision> existing_scene_rev;
};

Result<PreparedImport> run_gltf_import_pipeline(
    const std::filesystem::path& input_path,
    const GltfImportOptions& options,
    const SceneDocument* override_existing_scene,
    bool dry_run) {
    auto gltf_res = assets::load_gltf_scene(input_path);
    if (!gltf_res) {
        return std::unexpected(gltf_res.error());
    }
    const assets::GltfSceneDocument& gltf = *gltf_res;

    const uint64_t source_hash = assets::hash_file_fnv1a(input_path).value_or(0ULL);

    const std::filesystem::path out_dir = !options.out_dir.empty()
        ? options.out_dir
        : (!options.target_document_path.empty() && options.target_document_path.has_parent_path()
               ? options.target_document_path.parent_path()
               : (input_path.has_parent_path() ? input_path.parent_path() : std::filesystem::path(".")));

    const std::string raw_name = !options.asset_name.empty()
        ? options.asset_name
        : (!options.target_document_path.empty()
               ? options.target_document_path.stem().string()
               : (!input_path.stem().empty() ? input_path.stem().string() : gltf.name));
    const std::string safe_name = sanitize_identifier(raw_name, "ImportedAsset");

    const std::filesystem::path meshes_dir = out_dir / "assets" / "meshes";
    const std::filesystem::path textures_dir = out_dir / "assets" / "textures";
    const std::filesystem::path rigs_dir = out_dir / "assets" / "rigs";

    PreparedImport prep{};
    GltfImportResult& result = prep.result;
    result.target = options.target;
    result.asset_name = safe_name;
    result.skin_count = gltf.skin_count;
    result.animation_count = gltf.animation_count;
    result.morph_target_count = gltf.morph_target_count;
    result.source_path = input_path;
    result.source_hash = source_hash;
    result.output_path = !options.target_document_path.empty()
        ? options.target_document_path
        : (out_dir / (safe_name + (options.target == GltfImportTarget::Scene ? ".stscene" : ".stprefab")));

    // 1. Load existing document (either in-memory override or from disk) + previous .stmeta source hash
    std::optional<SceneDocument> existing_scene;
    std::optional<PrefabDocument> existing_prefab;
    uint64_t prev_source_hash = 0ULL;

    if (override_existing_scene != nullptr) {
        existing_scene = *override_existing_scene;
        prep.has_existing_doc = true;
        result.was_reimport = true;
    } else {
        std::error_code ec;
        const auto sym_st = std::filesystem::symlink_status(result.output_path, ec);
        const bool is_enoent =
            (ec == std::errc::no_such_file_or_directory) ||
            (!ec && sym_st.type() == std::filesystem::file_type::not_found);
        if (ec && !is_enoent) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed inspecting glTF import target '" + result.output_path.string() + "': " + ec.message()));
        }
        if (!is_enoent) {
            result.was_reimport = true;
            prep.has_existing_doc = true;
            prep.target_existed_before_import = true;
            if (options.target == GltfImportTarget::Scene) {
                if (auto prev = load_stscene(result.output_path)) {
                    prep.existing_scene_rev = compute_scene_revision(*prev);
                    existing_scene = std::move(*prev);
                }
            } else {
                if (auto prev = load_stprefab(result.output_path)) {
                    existing_prefab = std::move(*prev);
                }
            }
        }
    }

    {
        const std::filesystem::path out_meta_path = assets::meta_path_for(result.output_path);
        if (auto prev_meta = assets::load_asset_meta(out_meta_path)) {
            prev_source_hash = prev_meta->import_source_hash;
        }
    }

    // 2. Identify collider proxy nodes & which mesh indices are used by renderable nodes
    std::vector<ColliderProxyInfo> node_collider_info(gltf.nodes.size());
    std::unordered_set<int32_t> render_mesh_indices;
    bool has_any_render_nodes = false;
    for (size_t ni = 0; ni < gltf.nodes.size(); ++ni) {
        const assets::GltfNode& n = gltf.nodes[ni];
        if (options.extract_colliders) {
            node_collider_info[ni] = parse_collider_proxy_name(n.name);
        }
        if (node_collider_info[ni].kind == ColliderProxyKind::None && n.mesh_index >= 0) {
            render_mesh_indices.insert(n.mesh_index);
            has_any_render_nodes = true;
        }
    }
    if (!has_any_render_nodes && gltf.nodes.empty()) {
        for (size_t mi = 0; mi < gltf.meshes.size(); ++mi) {
            render_mesh_indices.insert(static_cast<int32_t>(mi));
        }
    }

    // Collect non-skinned morph default weights per mesh (if any node specifies weights, prefer first non-empty)
    std::vector<std::vector<float>> mesh_effective_morph_weights(gltf.meshes.size());
    for (size_t mi = 0; mi < gltf.meshes.size(); ++mi) {
        mesh_effective_morph_weights[mi] = gltf.meshes[mi].morph_weights;
    }
    for (size_t ni = 0; ni < gltf.nodes.size(); ++ni) {
        const assets::GltfNode& n = gltf.nodes[ni];
        if (n.mesh_index >= 0 && static_cast<size_t>(n.mesh_index) < gltf.meshes.size() &&
            n.skin_index < 0 && !n.morph_weights.empty()) {
            mesh_effective_morph_weights[static_cast<size_t>(n.mesh_index)] = n.morph_weights;
        }
    }

    // 3. Cook .stmesh files for renderable primitives (skipped in dry_run, URI still computed)
    std::vector<std::vector<std::string>> prim_mesh_uris(gltf.meshes.size());
    for (size_t mi = 0; mi < gltf.meshes.size(); ++mi) {
        const assets::GltfMesh& gm = gltf.meshes[mi];
        prim_mesh_uris[mi].resize(gm.primitives.size());
        if (!render_mesh_indices.contains(static_cast<int32_t>(mi))) {
            continue; // Collider-only mesh: never cooked as a renderable .stmesh
        }
        for (size_t pi = 0; pi < gm.primitives.size(); ++pi) {
            const std::string filename = std::format("{}_m{}_p{}.stmesh", safe_name, mi, pi);
            const std::filesystem::path dst = meshes_dir / filename;
            if (!dry_run) {
                const assets::GltfPrimitive& prim = gm.primitives[pi];
                const assets::MeshData cooked_mesh = (!prim.has_skin_weights && !prim.morph_targets.empty())
                    ? bake_default_morph_weights(prim, mesh_effective_morph_weights[mi])
                    : prim.mesh;
                if (auto st = assets::save_stmesh(dst, cooked_mesh); !st) {
                    return std::unexpected(st.error());
                }
            }
            prim_mesh_uris[mi][pi] = "assets/meshes/" + filename;
            result.mesh_files.push_back(dst);
            ++result.mesh_count;
        }
    }

    // 4. Decode, pack ORM, optionally compress, and write .sttex files for materials
    std::unordered_map<uint64_t, assets::TextureData> decoded_cache;
    auto get_decoded_image = [&](int32_t img_idx, bool srgb) -> Result<const assets::TextureData*> {
        if (img_idx < 0 || static_cast<size_t>(img_idx) >= gltf.images.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF image index out of range"));
        }
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(img_idx)) << 1u) | (srgb ? 1ULL : 0ULL);
        auto it = decoded_cache.find(key);
        if (it == decoded_cache.end()) {
            auto dec = assets::decode_gltf_image(gltf.images[static_cast<size_t>(img_idx)], srgb);
            if (!dec) {
                return std::unexpected(dec.error());
            }
            it = decoded_cache.emplace(key, std::move(*dec)).first;
        }
        return &it->second;
    };

    auto save_cooked_texture = [&](const assets::TextureData& src_rgba,
                                   const std::string& filename,
                                   bool srgb,
                                   bool is_normal_map) -> Result<std::string> {
        assets::TextureImportSettings tset{};
        tset.srgb = is_normal_map ? false : srgb;
        tset.generate_mipmaps = options.generate_mipmaps;
        tset.flip_y = false;
        tset.is_normal_map = is_normal_map;
        tset.compression = slot_compression(options.compression, is_normal_map);
        tset.max_size = options.max_texture_size;

        const std::filesystem::path dst = textures_dir / filename;
        if (!dry_run) {
            assets::TextureData cooked{};
            if (tset.compression != assets::TextureCompression::None || tset.max_size > 0u) {
                auto comp = assets::compress_texture_mipchain(src_rgba, tset);
                if (!comp) {
                    return std::unexpected(comp.error());
                }
                cooked = std::move(*comp);
            } else {
                cooked = src_rgba;
                cooked.srgb = tset.srgb;
                cooked.mip_levels = tset.generate_mipmaps
                    ? assets::compute_mip_levels(cooked.width, cooked.height)
                    : 1u;
            }
            if (auto st = assets::save_sttex(dst, cooked); !st) {
                return std::unexpected(st.error());
            }
        }
        result.texture_files.push_back(dst);
        prep.emitted_tex_metas.push_back(PreparedImport::EmittedTexMeta{dst, tset});
        ++result.texture_count;
        return std::string("assets/textures/") + filename;
    };

    std::unordered_map<std::string, std::string> single_tex_uri_cache;
    auto emit_image_slot = [&](int32_t img_idx,
                               std::string_view slot_tag,
                               bool srgb,
                               bool is_normal) -> Result<std::string> {
        const std::string cache_key = std::format("{}_{}_{}", slot_tag, img_idx, srgb ? 1 : 0);
        auto it = single_tex_uri_cache.find(cache_key);
        if (it != single_tex_uri_cache.end()) {
            return it->second;
        }
        const std::string filename = std::format("{}_{}_img{}.sttex", safe_name, slot_tag, img_idx);
        if (dry_run) {
            const std::string rel = "assets/textures/" + filename;
            single_tex_uri_cache.emplace(cache_key, rel);
            ++result.texture_count;
            return rel;
        }
        auto dec = get_decoded_image(img_idx, srgb);
        if (!dec) {
            return std::unexpected(dec.error());
        }
        auto uri = save_cooked_texture(**dec, filename, srgb, is_normal);
        if (!uri) {
            return std::unexpected(uri.error());
        }
        single_tex_uri_cache.emplace(cache_key, *uri);
        return *uri;
    };

    std::vector<SceneMaterial> scene_materials(gltf.materials.size());
    std::vector<std::string> material_graph_uris(gltf.materials.size());
    for (size_t mi = 0; mi < gltf.materials.size(); ++mi) {
        const assets::GltfMaterial& gm = gltf.materials[mi];
        SceneMaterial sm{};
        sm.albedo = gm.base_color_factor;
        sm.metallic = std::clamp(gm.metallic_factor, 0.0f, 1.0f);
        sm.roughness = std::clamp(gm.roughness_factor, 0.0f, 1.0f);

        // Full RGB HDR emissive preservation (emissive = peak scalar, emissive_color = normalized RGB factor)
        const float em_peak = std::max({gm.emissive_factor.x, gm.emissive_factor.y, gm.emissive_factor.z, 0.0f});
        sm.emissive = em_peak;
        if (em_peak > 1e-6f) {
            sm.emissive_color = {
                std::clamp(gm.emissive_factor.x / em_peak, 0.0f, 1.0f),
                std::clamp(gm.emissive_factor.y / em_peak, 0.0f, 1.0f),
                std::clamp(gm.emissive_factor.z / em_peak, 0.0f, 1.0f)
            };
        }

        // KHR_materials_clearcoat
        if (gm.has_clearcoat) {
            sm.clearcoat = std::clamp(gm.clearcoat_factor, 0.0f, 1.0f);
            sm.clearcoat_roughness = std::clamp(gm.clearcoat_roughness_factor, 0.0f, 1.0f);
        }

        // KHR_materials_sheen
        if (gm.has_sheen) {
            const float sh_peak = std::max({gm.sheen_color_factor.x, gm.sheen_color_factor.y, gm.sheen_color_factor.z, 0.0f});
            sm.sheen = std::clamp(sh_peak, 0.0f, 1.0f);
            if (sh_peak > 1e-6f) {
                sm.sheen_color = {
                    std::clamp(gm.sheen_color_factor.x / sh_peak, 0.0f, 1.0f),
                    std::clamp(gm.sheen_color_factor.y / sh_peak, 0.0f, 1.0f),
                    std::clamp(gm.sheen_color_factor.z / sh_peak, 0.0f, 1.0f)
                };
            }
        }

        sm.flags = assets::encode_gltf_material_flags(gm.alpha_mode, gm.alpha_cutoff, gm.double_sided);
        sm.alpha_mode = static_cast<uint8_t>(gm.alpha_mode);
        sm.alpha_cutoff = std::clamp(gm.alpha_cutoff, 0.0f, 1.0f);

        if (gm.base_color_texture.valid()) {
            auto uri = emit_image_slot(gm.base_color_texture.image_index, "albedo", true, false);
            if (!uri) return std::unexpected(uri.error());
            sm.albedo_tex = std::move(*uri);
        }
        if (gm.normal_texture.valid()) {
            auto uri = emit_image_slot(gm.normal_texture.image_index, "normal", false, true);
            if (!uri) return std::unexpected(uri.error());
            sm.normal_tex = std::move(*uri);
        }
        if (gm.emissive_texture.valid()) {
            auto uri = emit_image_slot(gm.emissive_texture.image_index, "emissive", true, false);
            if (!uri) return std::unexpected(uri.error());
            sm.emissive_tex = std::move(*uri);
        }
        if (gm.occlusion_texture.valid() || gm.metallic_roughness_texture.valid()) {
            const std::string orm_file = std::format("{}_orm_mat{}.sttex", safe_name, mi);
            // Materials that differ only in colour share one packed texture, named after the first of them
            const std::string orm_key = std::format("orm_{}_{}_{}_{}",
                gm.occlusion_texture.valid() ? static_cast<int64_t>(gm.occlusion_texture.image_index) : int64_t{-1},
                gm.occlusion_texture.valid() ? gm.occlusion_texture.strength : 1.0f,
                gm.metallic_roughness_texture.valid() ? static_cast<int64_t>(gm.metallic_roughness_texture.image_index)
                                                      : int64_t{-1},
                gm.metallic_roughness_texture.valid() ? gm.metallic_factor : 1.0f);
            // The factor is part of the packed texture, see pack_orm_texture
            if (gm.metallic_roughness_texture.valid()) sm.metallic = 0.0f;
            if (const auto known = single_tex_uri_cache.find(orm_key); known != single_tex_uri_cache.end()) {
                sm.orm_tex = known->second;
            } else if (dry_run) {
                sm.orm_tex = "assets/textures/" + orm_file;
                single_tex_uri_cache.emplace(orm_key, sm.orm_tex);
                ++result.texture_count;
            } else {
                const assets::TextureData* occ_ptr = nullptr;
                const assets::TextureData* mr_ptr = nullptr;
                if (gm.occlusion_texture.valid()) {
                    auto dec = get_decoded_image(gm.occlusion_texture.image_index, false);
                    if (!dec) return std::unexpected(dec.error());
                    occ_ptr = *dec;
                }
                if (gm.metallic_roughness_texture.valid()) {
                    auto dec = get_decoded_image(gm.metallic_roughness_texture.image_index, false);
                    if (!dec) return std::unexpected(dec.error());
                    mr_ptr = *dec;
                }
                auto orm_res = assets::pack_orm_texture(occ_ptr, gm.occlusion_texture.strength, mr_ptr, gm.metallic_factor);
                if (!orm_res) {
                    return std::unexpected(orm_res.error());
                }
                auto uri = save_cooked_texture(*orm_res, orm_file, false, false);
                if (!uri) return std::unexpected(uri.error());
                sm.orm_tex = std::move(*uri);
                single_tex_uri_cache.emplace(orm_key, sm.orm_tex);
            }
        }

        material_graph_uris[mi] = gm.stratum_extras.material_graph_uri;
        scene_materials[mi] = std::move(sm);
    }

    // 5. Copy skeleton / morph rig container (.glb or .gltf + external .bin) when skins OR morph targets exist
    std::string rig_rel_uri;
    const bool need_rig_container = (gltf.skin_count > 0u || gltf.morph_target_count > 0u);
    if (need_rig_container) {
        std::string ext = to_lower_ascii(input_path.extension().string());
        if (ext != ".glb" && ext != ".gltf") {
            ext = gltf.is_glb ? ".glb" : ".gltf";
        }
        const std::string rig_file = safe_name + ext;
        const std::filesystem::path rig_dst = rigs_dir / rig_file;
        if (!dry_run) {
            if (auto st = copy_file_atomic(input_path, rig_dst); !st) {
                return std::unexpected(st.error());
            }
        }
        rig_rel_uri = "assets/rigs/" + rig_file;
        result.skeleton_files.push_back(rig_dst);

        if (!dry_run && ext == ".gltf" && !gltf.external_buffer_uris.empty()) {
            const std::filesystem::path src_base = input_path.parent_path();
            for (const std::string& buf_uri : gltf.external_buffer_uris) {
                std::string decoded;
                decoded.reserve(buf_uri.size());
                auto hex_nib = [](char ch) noexcept -> int {
                    if (ch >= '0' && ch <= '9') return ch - '0';
                    if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
                    if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
                    return -1;
                };
                for (size_t i = 0; i < buf_uri.size(); ++i) {
                    if (buf_uri[i] == '%' && i + 2 < buf_uri.size()) {
                        const int hi = hex_nib(buf_uri[i + 1]);
                        const int lo = hex_nib(buf_uri[i + 2]);
                        if (hi >= 0 && lo >= 0) {
                            decoded.push_back(static_cast<char>((hi << 4) | lo));
                            i += 2;
                            continue;
                        }
                    }
                    decoded.push_back(buf_uri[i]);
                }
                const std::filesystem::path rel_buf(decoded);
                if (rel_buf.is_absolute() || rel_buf.has_root_path() || rel_buf.has_root_name()) {
                    continue;
                }
                bool escapes = false;
                for (const auto& part : rel_buf.lexically_normal()) {
                    if (part == "..") {
                        escapes = true;
                        break;
                    }
                }
                if (escapes) continue;
                const std::filesystem::path src_buf = src_base / rel_buf.lexically_normal();
                const std::filesystem::path dst_buf = rigs_dir / rel_buf.lexically_normal();
                std::error_code ec;
                if (std::filesystem::exists(src_buf, ec) && std::filesystem::is_regular_file(src_buf, ec)) {
                    if (auto st = copy_file_atomic(src_buf, dst_buf); !st) {
                        return std::unexpected(st.error());
                    }
                    result.skeleton_files.push_back(dst_buf);
                }
            }
        }
    }

    // 6. Traverse glTF node hierarchy -> emit incoming SceneEntities, SceneCameras, SceneLights, and extract colliders
    std::vector<SceneEntity> incoming_entities;
    std::unordered_map<std::string, Quat> incoming_local_quats;
    std::vector<SceneCamera> incoming_cameras;
    std::vector<SceneLight> incoming_lights;
    std::unordered_set<std::string> used_entity_names;
    std::unordered_set<std::string> used_cam_names;
    std::unordered_set<std::string> used_light_names;
    std::unordered_set<int32_t> visited_nodes;

    struct PendingCollider {
        std::string owner_entity_name;  // non-empty if child of a specific entity
        std::string target_raw_name;    // exact match first (e.g. "Pillar_01" for UBX_Pillar_01)
        std::string target_base_name;   // stripped fallback (e.g. "Pillar" for UBX_Pillar_01)
        ScenePhysics physics{};
        bool has_stratum_phys_meta = false;
    };
    std::vector<PendingCollider> pending_colliders;

    // Track prefab instance names in existing doc so prefab marker nodes aren't duplicated as plain entities
    std::unordered_set<std::string> existing_prefab_inst_names;
    if (existing_scene) {
        for (const auto& pi : existing_scene->prefab_instances) {
            existing_prefab_inst_names.insert(pi.name);
        }
    } else if (existing_prefab) {
        for (const auto& pi : existing_prefab->prefab_instances) {
            existing_prefab_inst_names.insert(pi.name);
        }
    }

    auto traverse = [&](auto& self,
                        int32_t node_idx,
                        const std::string& parent_entity_name,
                        const Mat4& parent_world_mat,
                        const Quat& parent_world_rot) -> void {
        if (node_idx < 0 || static_cast<size_t>(node_idx) >= gltf.nodes.size()) return;
        if (!visited_nodes.insert(node_idx).second) return;

        const assets::GltfNode& node = gltf.nodes[static_cast<size_t>(node_idx)];
        const Mat4 local_mat = Mat4::trs(Vec3(node.translation), node.rotation, Vec3(node.scale));
        const Mat4 world_mat = parent_world_mat * local_mat;
        const Quat world_rot = (parent_world_rot * node.rotation).normalized();
        const Float3 world_pos = world_mat.transform_point(Vec3::zero()).to_float3();

        // Collider proxy node: convert into ScenePhysics and DO NOT emit as a rendered SceneEntity!
        const ColliderProxyInfo& cinfo = node_collider_info[static_cast<size_t>(node_idx)];
        if (options.extract_colliders && cinfo.kind != ColliderProxyKind::None) {
            bool has_meta = false;
            ScenePhysics ph = build_physics_from_proxy(gltf, node, cinfo.kind, world_mat, has_meta);
            pending_colliders.push_back(PendingCollider{
                .owner_entity_name = parent_entity_name,
                .target_raw_name = cinfo.target_raw_name,
                .target_base_name = cinfo.target_base_name,
                .physics = ph,
                .has_stratum_phys_meta = has_meta
            });
            return;
        }

        // Skip unresolved prefab instance placeholder nodes during preserve_authored_overrides merge
        if (options.preserve_authored_overrides &&
            !node.stratum_extras.prefab_uri.empty() &&
            node.mesh_index < 0 &&
            existing_prefab_inst_names.contains(node.name)) {
            return;
        }

        // Extract Camera
        if (node.camera_index >= 0 && static_cast<size_t>(node.camera_index) < gltf.cameras.size()) {
            const assets::GltfCamera& gc = gltf.cameras[static_cast<size_t>(node.camera_index)];
            const std::string raw_cam = !gc.name.empty() ? gc.name
                : (!node.name.empty() ? node.name : std::format("Camera_{}", node.camera_index));
            SceneCamera sc{};
            sc.name = make_unique_name(sanitize_identifier(raw_cam, "Camera"), used_cam_names);
            sc.pos = world_pos;
            const Vec3 fwd = normalize(world_rot.rotate(Vec3(0.0f, 0.0f, -1.0f)));
            sc.look_at = (Vec3(world_pos) + fwd * 5.0f).to_float3();
            sc.fov = gc.fov_y_deg;
            sc.near_z = gc.near_z;
            sc.far_z = gc.far_z;
            sc.primary = incoming_cameras.empty();
            incoming_cameras.push_back(std::move(sc));
        }

        // Extract KHR_lights_punctual Light
        if (node.light_index >= 0 && static_cast<size_t>(node.light_index) < gltf.lights.size()) {
            const assets::GltfLight& gl = gltf.lights[static_cast<size_t>(node.light_index)];
            const std::string raw_lt = !gl.name.empty() ? gl.name
                : (!node.name.empty() ? node.name : std::format("Light_{}", node.light_index));
            SceneLight sl{};
            sl.name = make_unique_name(sanitize_identifier(raw_lt, "Light"), used_light_names);
            if (gl.type == assets::GltfLightType::Point) sl.type = "point";
            else if (gl.type == assets::GltfLightType::Spot) sl.type = "spot";
            else sl.type = "directional";
            sl.cast_shadows = (sl.type == "directional");

            Vec3 light_dir = world_rot.rotate(Vec3(0.0f, 0.0f, -1.0f));
            if (length_sq(light_dir) <= 1e-12f) {
                light_dir = Vec3(0.0f, -1.0f, 0.0f);
            } else {
                light_dir = normalize(light_dir);
            }
            sl.dir = light_dir.to_float3();
            sl.pos = world_pos;
            sl.color = gl.color;
            sl.intensity = gl.intensity;
            sl.range = gl.range;
            sl.inner_cone_deg = degrees(gl.inner_cone_angle);
            sl.outer_cone_deg = degrees(gl.outer_cone_angle);
            incoming_lights.push_back(std::move(sl));
        }

        const bool has_mesh = (node.mesh_index >= 0 &&
                               static_cast<size_t>(node.mesh_index) < gltf.meshes.size() &&
                               !gltf.meshes[static_cast<size_t>(node.mesh_index)].primitives.empty());
        bool has_renderable_child = false;
        for (int32_t cidx : node.children) {
            std::unordered_set<int32_t> probe;
            if (subtree_has_renderable_content(gltf, cidx, options.extract_colliders, probe)) {
                has_renderable_child = true;
                break;
            }
        }
        const bool has_stratum_id = !node.stratum_extras.entity_id.empty();
        const bool is_cam_or_light_only = !has_mesh && !has_renderable_child && !has_stratum_id &&
                                          (node.camera_index >= 0 || node.light_index >= 0);

        std::string next_parent = parent_entity_name;
        if (has_mesh || has_renderable_child || has_stratum_id || (!is_cam_or_light_only && gltf.skin_count == 0)) {
            const std::string base_nm = !node.name.empty()
                ? sanitize_identifier(node.name, std::format("Node_{}", node_idx))
                : std::format("Node_{}", node_idx);
            const std::string ent_name = make_unique_name(base_nm, used_entity_names);

            SceneEntity ent{};
            ent.name = ent_name;
            ent.parent = parent_entity_name;
            ent.pos = node.translation;
            ent.rot = assets::quat_to_euler_xyz_deg(node.rotation);
            ent.scale = node.scale;
            ent.visible = true;
            incoming_local_quats.emplace(ent_name, node.rotation.normalized());

            // Restore extras.stratum.entity_id & graph URIs on node
            if (!node.stratum_extras.entity_id.empty()) {
                if (auto parsed_id = EntityId::parse(node.stratum_extras.entity_id)) {
                    ent.id = *parsed_id;
                }
            }
            if (!node.stratum_extras.material_graph_uri.empty()) {
                ent.material_graph_uri = node.stratum_extras.material_graph_uri;
            }

            if (has_mesh) {
                const assets::GltfMesh& gm = gltf.meshes[static_cast<size_t>(node.mesh_index)];
                if (gm.primitives.size() == 1u) {
                    const assets::GltfPrimitive& prim = gm.primitives[0];
                    ent.mesh = prim_mesh_uris[static_cast<size_t>(node.mesh_index)][0];
                    if (prim.material_index >= 0 &&
                        static_cast<size_t>(prim.material_index) < scene_materials.size()) {
                        ent.material = scene_materials[static_cast<size_t>(prim.material_index)];
                        if (ent.material_graph_uri.empty() &&
                            !material_graph_uris[static_cast<size_t>(prim.material_index)].empty()) {
                            ent.material_graph_uri = material_graph_uris[static_cast<size_t>(prim.material_index)];
                        }
                    } else {
                        ent.material = SceneMaterial{};
                    }
                    const bool attach_rig = !rig_rel_uri.empty() &&
                                            (node.skin_index >= 0 || prim.morph_target_count > 0u);
                    if (attach_rig) {
                        ent.skeleton = SceneSkeleton{
                            .uri = rig_rel_uri,
                            .clip = 0u,
                            .speed = 1.0f,
                            .playing = true,
                            .looping = true,
                            .anim_graph_uri = node.stratum_extras.anim_graph_uri
                        };
                    }
                    incoming_entities.push_back(std::move(ent));
                } else {
                    incoming_entities.push_back(std::move(ent));
                    for (size_t pi = 0; pi < gm.primitives.size(); ++pi) {
                        const assets::GltfPrimitive& prim = gm.primitives[pi];
                        SceneEntity sub{};
                        sub.name = make_unique_name(std::format("{}_prim{}", ent_name, pi), used_entity_names);
                        sub.parent = ent_name;
                        sub.pos = {0.0f, 0.0f, 0.0f};
                        sub.rot = {0.0f, 0.0f, 0.0f};
                        sub.scale = {1.0f, 1.0f, 1.0f};
                        sub.visible = true;
                        sub.mesh = prim_mesh_uris[static_cast<size_t>(node.mesh_index)][pi];
                        if (prim.material_index >= 0 &&
                            static_cast<size_t>(prim.material_index) < scene_materials.size()) {
                            sub.material = scene_materials[static_cast<size_t>(prim.material_index)];
                            if (!material_graph_uris[static_cast<size_t>(prim.material_index)].empty()) {
                                sub.material_graph_uri = material_graph_uris[static_cast<size_t>(prim.material_index)];
                            }
                        } else {
                            sub.material = SceneMaterial{};
                        }
                        const bool attach_rig = !rig_rel_uri.empty() &&
                                                (node.skin_index >= 0 || prim.morph_target_count > 0u);
                        if (attach_rig) {
                            sub.skeleton = SceneSkeleton{
                                .uri = rig_rel_uri,
                                .clip = 0u,
                                .speed = 1.0f,
                                .playing = true,
                                .looping = true,
                                .anim_graph_uri = node.stratum_extras.anim_graph_uri
                            };
                        }
                        incoming_entities.push_back(std::move(sub));
                    }
                }
            } else {
                incoming_entities.push_back(std::move(ent));
            }
            next_parent = ent_name;
        }

        for (int32_t cidx : node.children) {
            self(self, cidx, next_parent, world_mat, world_rot);
        }
    };

    for (int32_t root_idx : gltf.root_nodes) {
        traverse(traverse, root_idx, {}, Mat4::identity(), Quat::identity());
    }

    // Fallback: glTF with meshes[] but empty nodes[]/scenes[]
    if (incoming_entities.empty() && !gltf.meshes.empty()) {
        for (size_t mi = 0; mi < gltf.meshes.size(); ++mi) {
            if (!render_mesh_indices.contains(static_cast<int32_t>(mi))) continue;
            const assets::GltfMesh& gm = gltf.meshes[mi];
            const std::string base_nm = !gm.name.empty()
                ? sanitize_identifier(gm.name, std::format("Mesh_{}", mi))
                : std::format("Mesh_{}", mi);
            for (size_t pi = 0; pi < gm.primitives.size(); ++pi) {
                SceneEntity ent{};
                ent.name = make_unique_name(
                    gm.primitives.size() == 1u ? base_nm : std::format("{}_prim{}", base_nm, pi),
                    used_entity_names);
                ent.mesh = prim_mesh_uris[mi][pi];
                const int32_t mat_idx = gm.primitives[pi].material_index;
                if (mat_idx >= 0 && static_cast<size_t>(mat_idx) < scene_materials.size()) {
                    ent.material = scene_materials[static_cast<size_t>(mat_idx)];
                    if (!material_graph_uris[static_cast<size_t>(mat_idx)].empty()) {
                        ent.material_graph_uri = material_graph_uris[static_cast<size_t>(mat_idx)];
                    }
                } else {
                    ent.material = SceneMaterial{};
                }
                if (!rig_rel_uri.empty() && gm.primitives[pi].morph_target_count > 0u) {
                    ent.skeleton = SceneSkeleton{
                        .uri = rig_rel_uri,
                        .clip = 0u,
                        .speed = 1.0f,
                        .playing = true,
                        .looping = true,
                        .anim_graph_uri = {}
                    };
                }
                incoming_entities.push_back(std::move(ent));
            }
        }
    }

    // 7. Attach extracted UBX_/USP_/UCP_/UCX_ colliders to their owner entities
    std::unordered_map<std::string, size_t> inc_idx_by_name;
    std::unordered_map<std::string, size_t> inc_idx_by_lower;
    inc_idx_by_name.reserve(incoming_entities.size());
    inc_idx_by_lower.reserve(incoming_entities.size());
    for (size_t i = 0; i < incoming_entities.size(); ++i) {
        inc_idx_by_name.emplace(incoming_entities[i].name, i);
        inc_idx_by_lower.emplace(to_lower_ascii(incoming_entities[i].name), i);
    }

    std::unordered_map<std::string, bool> incoming_collider_has_stratum_meta;
    for (const PendingCollider& pc : pending_colliders) {
        size_t target_idx = incoming_entities.size();
        if (!pc.owner_entity_name.empty()) {
            if (auto it = inc_idx_by_name.find(pc.owner_entity_name); it != inc_idx_by_name.end()) {
                target_idx = it->second;
            }
        }
        if (target_idx >= incoming_entities.size() && !pc.target_raw_name.empty()) {
            if (auto it = inc_idx_by_name.find(pc.target_raw_name); it != inc_idx_by_name.end()) {
                target_idx = it->second;
            } else if (auto it2 = inc_idx_by_lower.find(to_lower_ascii(pc.target_raw_name));
                       it2 != inc_idx_by_lower.end()) {
                target_idx = it2->second;
            }
        }
        if (target_idx >= incoming_entities.size() && !pc.target_base_name.empty()) {
            if (auto it = inc_idx_by_name.find(pc.target_base_name); it != inc_idx_by_name.end()) {
                target_idx = it->second;
            } else if (auto it2 = inc_idx_by_lower.find(to_lower_ascii(pc.target_base_name));
                       it2 != inc_idx_by_lower.end()) {
                target_idx = it2->second;
            }
        }
        if (target_idx < incoming_entities.size()) {
            incoming_entities[target_idx].physics = pc.physics;
            incoming_collider_has_stratum_meta[incoming_entities[target_idx].name] = pc.has_stratum_phys_meta;
            ++result.collider_count;
        }
    }

    // 8. 3-Way Override-Preserving Reimport Merge & Structured GltfReimportDiff
    GltfReimportDiff& diff = result.diff;
    diff.is_reimport = prep.has_existing_doc;
    diff.preserve_authored_overrides = options.preserve_authored_overrides;
    diff.source_path = input_path;
    diff.target_path = result.output_path;
    diff.previous_source_hash = prev_source_hash;
    diff.incoming_source_hash = source_hash;
    diff.source_hash_changed = (prev_source_hash == 0ULL) || (prev_source_hash != source_hash);

    const std::vector<SceneEntity>* existing_entities_ptr = nullptr;
    if (existing_scene) existing_entities_ptr = &existing_scene->entities;
    else if (existing_prefab) existing_entities_ptr = &existing_prefab->entities;

    std::vector<SceneEntity> final_entities;
    std::unordered_set<EntityId> claimed_ids;
    std::unordered_set<std::string> final_names;

    if (existing_entities_ptr != nullptr && !existing_entities_ptr->empty()) {
        const std::vector<SceneEntity>& existing_entities = *existing_entities_ptr;
        std::unordered_map<EntityId, size_t> ex_by_id;
        std::unordered_map<std::string, size_t> ex_by_path;
        std::unordered_map<std::string, size_t> ex_by_name;
        for (size_t i = 0; i < existing_entities.size(); ++i) {
            if (existing_entities[i].id.is_valid()) {
                ex_by_id.emplace(existing_entities[i].id, i);
            }
            ex_by_path.emplace(build_entity_path(existing_entities, i), i);
            ex_by_name.emplace(existing_entities[i].name, i);
        }

        std::vector<bool> ex_matched(existing_entities.size(), false);
        std::unordered_map<std::string, std::string> renamed_existing_to_new;
        const bool is_selection_glb = (gltf.stratum_extras.export_scope == "selection");

        // Pre-pass: match incoming entities to existing entities
        std::vector<int64_t> inc_match_idx(incoming_entities.size(), -1);
        for (size_t i = 0; i < incoming_entities.size(); ++i) {
            const SceneEntity& inc = incoming_entities[i];
            int64_t m = -1;
            if (inc.id.is_valid()) {
                if (auto it = ex_by_id.find(inc.id); it != ex_by_id.end() && !ex_matched[it->second]) {
                    m = static_cast<int64_t>(it->second);
                }
            }
            if (m < 0 && options.preserve_existing_ids) {
                const std::string inc_path = build_entity_path(incoming_entities, i);
                if (auto it = ex_by_path.find(inc_path); it != ex_by_path.end() && !ex_matched[it->second]) {
                    m = static_cast<int64_t>(it->second);
                } else if (auto it2 = ex_by_name.find(inc.name); it2 != ex_by_name.end() && !ex_matched[it2->second]) {
                    m = static_cast<int64_t>(it2->second);
                }
            }
            if (m >= 0) {
                ex_matched[static_cast<size_t>(m)] = true;
                inc_match_idx[i] = m;
                if (existing_entities[static_cast<size_t>(m)].name != inc.name) {
                    renamed_existing_to_new.emplace(existing_entities[static_cast<size_t>(m)].name, inc.name);
                }
            }
        }

        // Determine which unmatched existing entities are preserved (Stratum-only or outside selection scope)
        std::unordered_set<std::string> preserved_unmatched_names;
        std::vector<SceneEntity> preserved_unmatched;
        for (size_t ei = 0; ei < existing_entities.size(); ++ei) {
            if (ex_matched[ei]) continue;
            const SceneEntity& ex = existing_entities[ei];
            const bool keep = options.preserve_authored_overrides &&
                              (is_selection_glb || ex.mesh.empty() || entity_has_stratum_authored_components(ex));
            if (keep) {
                preserved_unmatched_names.insert(ex.name);
                preserved_unmatched.push_back(ex);
                diff.preserved_stratum_only_entities.push_back(ex.name);
            } else {
                diff.removed_entities.push_back(ex.name);
            }
        }

        final_entities.reserve(incoming_entities.size() + preserved_unmatched.size());

        // Merge matched + added incoming entities
        for (size_t i = 0; i < incoming_entities.size(); ++i) {
            SceneEntity merged = incoming_entities[i];
            const int64_t m = inc_match_idx[i];

            if (m < 0) {
                // Newly added entity in incoming GLB
                if (!merged.id.is_valid() || claimed_ids.contains(merged.id)) {
                    const std::string lpath = build_entity_path(incoming_entities, i);
                    merged.id = EntityId::from_path(safe_name, lpath);
                    uint32_t salt = 1u;
                    while (claimed_ids.contains(merged.id)) {
                        merged.id = EntityId::from_path(safe_name, std::format("{}#{}", lpath, salt++));
                    }
                }
                claimed_ids.insert(merged.id);
                final_names.insert(merged.name);
                diff.added_entities.push_back(merged.name);
                if (merged.physics.has_value()) {
                    ++diff.collider_changes;
                }
                final_entities.push_back(std::move(merged));
                continue;
            }

            const SceneEntity& ex = existing_entities[static_cast<size_t>(m)];
            GltfEntityDiffEntry entry{};
            entry.entity_name = merged.name;

            // 1) Persistent EntityId preservation
            if (options.preserve_existing_ids && ex.id.is_valid() && !claimed_ids.contains(ex.id)) {
                merged.id = ex.id;
                if (options.preserve_authored_overrides) {
                    entry.preserved_overrides.push_back("entity_id");
                }
            } else if (!merged.id.is_valid() || claimed_ids.contains(merged.id)) {
                const std::string lpath = build_entity_path(incoming_entities, i);
                merged.id = EntityId::from_path(safe_name, lpath);
                uint32_t salt = 1u;
                while (claimed_ids.contains(merged.id)) {
                    merged.id = EntityId::from_path(safe_name, std::format("{}#{}", lpath, salt++));
                }
            }
            entry.entity_id = merged.id;
            claimed_ids.insert(merged.id);

            // 2) Hierarchy parent preservation ONLY for selection-scoped reimports
            //    (Detached selection roots are exported in world space; convert back into parent's local space!)
            if (options.preserve_authored_overrides && is_selection_glb &&
                merged.parent.empty() && !ex.parent.empty()) {
                std::string restored_parent;
                if (preserved_unmatched_names.contains(ex.parent)) {
                    restored_parent = ex.parent;
                } else if (auto rit = renamed_existing_to_new.find(ex.parent); rit != renamed_existing_to_new.end()) {
                    restored_parent = rit->second;
                }
                if (!restored_parent.empty()) {
                    const Mat4 parent_world = compute_existing_entity_world_matrix(
                        ex.parent, existing_entities, ex_by_name);
                    Quat merged_q = euler_xyz_deg_to_quat(merged.rot);
                    if (auto qit = incoming_local_quats.find(merged.name); qit != incoming_local_quats.end()) {
                        merged_q = qit->second;
                    }
                    const Mat4 merged_world = Mat4::trs(
                        Vec3(merged.pos), merged_q, Vec3(merged.scale));
                    const Mat4 local_mat = parent_world.inverse() * merged_world;
                    decompose_trs_matrix(local_mat, merged.pos, merged.rot, merged.scale);
                    merged.parent = std::move(restored_parent);
                    entry.preserved_overrides.push_back("hierarchy");
                }
            }
            if (merged.parent != ex.parent) {
                entry.changed_fields.push_back("parent");
            }
            if (f3_differs(merged.pos, ex.pos) || f3_differs(merged.rot, ex.rot, 1e-2f) ||
                f3_differs(merged.scale, ex.scale)) {
                entry.changed_fields.push_back("transform");
            }

            // 3) Mesh & Skeleton / AnimGraph merge
            if (options.preserve_authored_overrides) {
                if (ex.skeleton.has_value()) {
                    if (merged.skeleton.has_value()) {
                        if (merged.skeleton->anim_graph_uri.empty() && !ex.skeleton->anim_graph_uri.empty()) {
                            merged.skeleton->anim_graph_uri = ex.skeleton->anim_graph_uri;
                            entry.preserved_overrides.push_back("anim_graph_uri");
                        }
                        merged.skeleton->clip = ex.skeleton->clip;
                        merged.skeleton->speed = ex.skeleton->speed;
                        merged.skeleton->playing = ex.skeleton->playing;
                        merged.skeleton->looping = ex.skeleton->looping;
                    } else {
                        merged.skeleton = ex.skeleton;
                        if (ex.mesh.empty()) {
                            // Entity rendered via SkinnedMeshComponent (e.g. Player in Aether Citadel): keep mesh empty
                            merged.mesh.clear();
                        }
                        entry.preserved_overrides.push_back("skeleton");
                        if (!ex.skeleton->anim_graph_uri.empty()) {
                            entry.preserved_overrides.push_back("anim_graph_uri");
                        }
                    }
                }
            }
            if (merged.mesh != ex.mesh) {
                entry.changed_fields.push_back("mesh");
            }

            // 4) Material + MaterialGraph merge
            if (options.preserve_authored_overrides) {
                if (merged.material_graph_uri.empty() && !ex.material_graph_uri.empty()) {
                    merged.material_graph_uri = ex.material_graph_uri;
                    entry.preserved_overrides.push_back("material_graph_uri");
                } else if (!merged.material_graph_uri.empty() && merged.material_graph_uri == ex.material_graph_uri) {
                    entry.preserved_overrides.push_back("material_graph_uri");
                }
                if (merged.material && ex.material) {
                    if (merged.material->virtual_tex.empty() && !ex.material->virtual_tex.empty()) {
                        merged.material->virtual_tex = ex.material->virtual_tex;
                    }
                    if (merged.material->subsurface == 0.0f && ex.material->subsurface > 0.0f) {
                        merged.material->subsurface = ex.material->subsurface;
                        merged.material->subsurface_color = ex.material->subsurface_color;
                    }
                } else if (!merged.material && ex.material) {
                    merged.material = ex.material;
                }
            }
            if (material_differs(ex.material, merged.material)) {
                entry.material_changed = true;
                entry.changed_fields.push_back("material");
                ++diff.material_changes;
            }

            // 5) Collider / Physics 3-way merge
            const auto col_it = incoming_collider_has_stratum_meta.find(merged.name);
            const bool has_incoming_collider = (col_it != incoming_collider_has_stratum_meta.end());
            const bool incoming_col_has_meta = has_incoming_collider && col_it->second;

            if (has_incoming_collider) {
                if (ex.physics.has_value()) {
                    if (options.preserve_authored_overrides && !incoming_col_has_meta) {
                        // Keep Stratum physics dynamics (body, mass, friction, restitution, layers, trigger, ccd)
                        // while accepting the new collider shape & extents from Blender's UBX_/USP_/UCP_/UCX_ proxy!
                        ScenePhysics combined = *ex.physics;
                        combined.shape = merged.physics->shape;
                        combined.half_extents = merged.physics->half_extents;
                        combined.radius = merged.physics->radius;
                        combined.half_height = merged.physics->half_height;
                        merged.physics = combined;
                        entry.preserved_overrides.push_back("physics");
                    } else if (options.preserve_authored_overrides) {
                        entry.preserved_overrides.push_back("physics");
                    }
                    if (collider_shape_differs(*ex.physics, *merged.physics) || *ex.physics != *merged.physics) {
                        entry.collider_updated = true;
                        entry.changed_fields.push_back("collider");
                        ++diff.collider_changes;
                    }
                } else {
                    entry.collider_added = true;
                    entry.changed_fields.push_back("collider");
                    ++diff.collider_changes;
                }
            } else if (options.preserve_authored_overrides && ex.physics.has_value()) {
                merged.physics = ex.physics;
                entry.preserved_overrides.push_back("physics");
            } else if (!options.preserve_authored_overrides && ex.physics.has_value()) {
                entry.collider_removed = true;
                entry.changed_fields.push_back("collider");
                ++diff.collider_changes;
            }

            // 6) Preserve ALL Stratum-authored gameplay/sim/audio/AI/VFX/plugin components
            if (options.preserve_authored_overrides) {
                if (ex.script.has_value()) {
                    merged.script = ex.script;
                    entry.preserved_overrides.push_back("script");
                }
                if (ex.audio.has_value()) {
                    merged.audio = ex.audio;
                    entry.preserved_overrides.push_back("audio");
                }
                if (ex.ai_agent.has_value()) {
                    merged.ai_agent = ex.ai_agent;
                    entry.preserved_overrides.push_back("ai_agent");
                }
                if (ex.particle_emitter.has_value()) {
                    merged.particle_emitter = ex.particle_emitter;
                    entry.preserved_overrides.push_back("particle_emitter");
                }
                if (ex.character_controller.has_value()) {
                    merged.character_controller = ex.character_controller;
                    entry.preserved_overrides.push_back("character_controller");
                }
                if (ex.nav_agent.has_value()) {
                    merged.nav_agent = ex.nav_agent;
                    entry.preserved_overrides.push_back("nav_agent");
                }
                if (ex.nav_obstacle.has_value()) {
                    merged.nav_obstacle = ex.nav_obstacle;
                    entry.preserved_overrides.push_back("nav_obstacle");
                }
                if (ex.terrain.has_value()) {
                    merged.terrain = ex.terrain;
                    entry.preserved_overrides.push_back("terrain");
                }
                if (ex.foliage.has_value()) {
                    merged.foliage = ex.foliage;
                    entry.preserved_overrides.push_back("foliage");
                }
                if (ex.network.has_value()) {
                    merged.network = ex.network;
                    entry.preserved_overrides.push_back("network");
                }
                if (ex.cloth.has_value()) {
                    merged.cloth = ex.cloth;
                    entry.preserved_overrides.push_back("cloth");
                }
                if (ex.hair.has_value()) {
                    merged.hair = ex.hair;
                    entry.preserved_overrides.push_back("hair");
                }
                if (ex.atmosphere.has_value()) {
                    merged.atmosphere = ex.atmosphere;
                    entry.preserved_overrides.push_back("atmosphere");
                }
                if (ex.volumetric_clouds.has_value()) {
                    merged.volumetric_clouds = ex.volumetric_clouds;
                    entry.preserved_overrides.push_back("volumetric_clouds");
                }
                if (!ex.custom_components.empty()) {
                    merged.custom_components = ex.custom_components;
                    entry.preserved_overrides.push_back("custom_components");
                }
                merged.visible = ex.visible;
            }

            diff.preserved_override_count += static_cast<uint32_t>(entry.preserved_overrides.size());

            // Also count geometry update if source file hash changed on a mesh entity
            if (entry.changed_fields.empty() && diff.source_hash_changed && !merged.mesh.empty()) {
                entry.changed_fields.push_back("geometry");
            }
            if (!entry.changed_fields.empty() || !entry.preserved_overrides.empty()) {
                diff.updated_entities.push_back(std::move(entry));
            }

            final_names.insert(merged.name);
            final_entities.push_back(std::move(merged));
        }

        // Append preserved Stratum-only / out-of-selection entities
        for (SceneEntity& keep_ent : preserved_unmatched) {
            if (!keep_ent.parent.empty()) {
                if (auto rit = renamed_existing_to_new.find(keep_ent.parent); rit != renamed_existing_to_new.end()) {
                    keep_ent.parent = rit->second;
                }
            }
            if (keep_ent.id.is_valid()) {
                claimed_ids.insert(keep_ent.id);
            }
            final_names.insert(keep_ent.name);
            final_entities.push_back(std::move(keep_ent));
        }
    } else {
        // Fresh import (no existing target document)
        final_entities = std::move(incoming_entities);
        claimed_ids.reserve(final_entities.size());
        for (size_t i = 0; i < final_entities.size(); ++i) {
            EntityId assigned = final_entities[i].id;
            if (!assigned.is_valid() || claimed_ids.contains(assigned)) {
                const std::string lpath = build_entity_path(final_entities, i);
                assigned = EntityId::from_path(safe_name, lpath);
                uint32_t salt = 1u;
                while (claimed_ids.contains(assigned)) {
                    assigned = EntityId::from_path(safe_name, std::format("{}#{}", lpath, salt++));
                }
            }
            claimed_ids.insert(assigned);
            final_entities[i].id = assigned;
            final_names.insert(final_entities[i].name);
            diff.added_entities.push_back(final_entities[i].name);
        }
    }

    // Clear any dangling parent links (e.g., if a parent entity was removed in Blender)
    for (SceneEntity& e : final_entities) {
        if (!e.parent.empty() && !final_names.contains(e.parent)) {
            e.parent.clear();
        }
    }

    // 9. Merge document-level settings, cameras, lights, prefab_instances
    if (options.target == GltfImportTarget::Scene) {
        SceneDocument sdoc{};
        sdoc.schema_version = kCurrentSceneSchemaVersion;
        sdoc.name = (existing_scene && options.preserve_authored_overrides && !existing_scene->name.empty())
            ? existing_scene->name
            : safe_name;

        if (existing_scene && options.preserve_authored_overrides) {
            sdoc.settings = existing_scene->settings;
            sdoc.prefab_instances = existing_scene->prefab_instances;

            // Merge cameras (preserve existing cameras absent from partial/selection GLB; preserve primary look_at when unchanged)
            if (incoming_cameras.empty()) {
                sdoc.cameras = existing_scene->cameras;
            } else {
                sdoc.cameras = incoming_cameras;
                std::unordered_set<std::string> inc_cam_names;
                for (const auto& c : sdoc.cameras) inc_cam_names.insert(c.name);
                for (const auto& old_c : existing_scene->cameras) {
                    if (!inc_cam_names.contains(old_c.name)) {
                        SceneCamera copy = old_c;
                        copy.primary = false;
                        sdoc.cameras.push_back(std::move(copy));
                    }
                }
            }

            // Merge lights (preserve Stratum area lights & shadow flags on matching lights!)
            if (incoming_lights.empty()) {
                sdoc.lights = existing_scene->lights;
            } else {
                std::unordered_map<std::string, const SceneLight*> old_lights;
                for (const auto& ol : existing_scene->lights) old_lights.emplace(ol.name, &ol);
                std::unordered_set<std::string> inc_lt_names;
                for (SceneLight& il : incoming_lights) {
                    inc_lt_names.insert(il.name);
                    if (auto it = old_lights.find(il.name); it != old_lights.end()) {
                        if (it->second->type == "area") {
                            // Preserve exact Stratum area light parameters (glTF approximates area as point)
                            il = *it->second;
                        } else {
                            il.cast_shadows = it->second->cast_shadows;
                        }
                    }
                }
                sdoc.lights = incoming_lights;
                for (const auto& ol : existing_scene->lights) {
                    if (!inc_lt_names.contains(ol.name)) {
                        sdoc.lights.push_back(ol);
                    }
                }
            }
        } else {
            sdoc.cameras = std::move(incoming_cameras);
            sdoc.lights = std::move(incoming_lights);
        }

        sdoc.entities = std::move(final_entities);
        ensure_scene_entity_ids(sdoc);
        if (auto vst = validate_scene(sdoc); !vst) {
            return std::unexpected(vst.error());
        }

        result.entity_count = static_cast<uint32_t>(sdoc.entities.size());
        result.camera_count = static_cast<uint32_t>(sdoc.cameras.size());
        result.light_count = static_cast<uint32_t>(sdoc.lights.size());
        prep.scene_doc = std::move(sdoc);
    } else {
        PrefabDocument pdoc{};
        pdoc.schema_version = kCurrentSceneSchemaVersion;
        pdoc.name = (existing_prefab && options.preserve_authored_overrides && !existing_prefab->name.empty())
            ? existing_prefab->name
            : safe_name;
        if (existing_prefab && options.preserve_authored_overrides) {
            pdoc.base_uri = existing_prefab->base_uri;
            pdoc.prefab_instances = existing_prefab->prefab_instances;
            pdoc.base_overrides = existing_prefab->base_overrides;
        }
        pdoc.entities = std::move(final_entities);
        ensure_prefab_entity_ids(pdoc);
        if (auto vst = validate_prefab(pdoc); !vst) {
            return std::unexpected(vst.error());
        }

        result.entity_count = static_cast<uint32_t>(pdoc.entities.size());
        result.camera_count = static_cast<uint32_t>(incoming_cameras.size());
        result.light_count = static_cast<uint32_t>(incoming_lights.size());
        prep.prefab_doc = std::move(pdoc);
    }

    return prep;
}

// With `remember_source` the document can be imported again from its source with one click.
Status sync_output_metadata(const std::filesystem::path& input_path,
                            const std::filesystem::path& out_dir,
                            const GltfImportOptions& options,
                            PreparedImport& prep,
                            bool remember_source = true) {
    if (!options.write_meta) {
        return {};
    }
    assets::AssetDatabase db;
    db.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
        return extract_scene_dependencies(sp);
    });
    db.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
        return extract_prefab_dependencies(pp);
    });
    if (auto sst = db.scan(out_dir, true); !sst) {
        return sst;
    }

    for (const auto& tm : prep.emitted_tex_metas) {
        if (const assets::AssetRecord* rec = db.find_by_path(tm.abs_path)) {
            if (rec->meta.texture != tm.settings) {
                if (auto rst = db.reimport(rec->uuid.to_string(), tm.settings, std::nullopt); !rst) {
                    return std::unexpected(rst.error());
                }
            }
        }
    }

    if (const assets::AssetRecord* out_rec = db.find_by_path(prep.result.output_path)) {
        prep.result.output_uuid = out_rec->uuid;

        // Persist source .glb/.gltf path + FNV-1a content hash in output .stmeta for one-click reimport & diffing
        assets::AssetMeta updated_meta = out_rec->meta;
        std::error_code ec;
        const std::filesystem::path canon_in = std::filesystem::weakly_canonical(input_path, ec);
        const std::filesystem::path abs_in = !ec ? canon_in : input_path.lexically_normal();
        const std::filesystem::path canon_out = std::filesystem::weakly_canonical(out_dir, ec);
        if (!remember_source) {
            updated_meta.import_source_path.clear();
        } else if (!ec) {
            const std::filesystem::path rel_in = abs_in.lexically_relative(canon_out);
            if (!rel_in.empty() && *rel_in.begin() != "..") {
                updated_meta.import_source_path = rel_in.generic_string();
            } else {
                updated_meta.import_source_path = abs_in.generic_string();
            }
        } else {
            updated_meta.import_source_path = abs_in.generic_string();
        }
        updated_meta.import_source_hash = remember_source ? prep.result.source_hash : 0u;
        if (auto mst = assets::save_asset_meta(out_rec->meta_path, updated_meta); !mst) {
            return mst;
        }
    }
    return {};
}

} // namespace

JsonValue gltf_reimport_diff_to_json(const GltfReimportDiff& diff) {
    JsonValue root = JsonValue::make_object();
    root.set("is_reimport", diff.is_reimport);
    root.set("preserve_authored_overrides", diff.preserve_authored_overrides);
    root.set("source_path", diff.source_path.generic_string());
    root.set("target_path", diff.target_path.generic_string());
    root.set("previous_source_hash", std::format("{:016x}", diff.previous_source_hash));
    root.set("incoming_source_hash", std::format("{:016x}", diff.incoming_source_hash));
    root.set("source_hash_changed", diff.source_hash_changed);
    root.set("has_changes", diff.has_changes());
    root.set("collider_changes", static_cast<uint64_t>(diff.collider_changes));
    root.set("material_changes", static_cast<uint64_t>(diff.material_changes));
    root.set("preserved_override_count", static_cast<uint64_t>(diff.preserved_override_count));

    JsonValue added = JsonValue::make_array();
    for (const auto& s : diff.added_entities) added.push_back(s);
    root.set("added_entities", std::move(added));

    JsonValue removed = JsonValue::make_array();
    for (const auto& s : diff.removed_entities) removed.push_back(s);
    root.set("removed_entities", std::move(removed));

    JsonValue kept = JsonValue::make_array();
    for (const auto& s : diff.preserved_stratum_only_entities) kept.push_back(s);
    root.set("preserved_stratum_only_entities", std::move(kept));

    JsonValue updated = JsonValue::make_array();
    for (const GltfEntityDiffEntry& u : diff.updated_entities) {
        JsonValue uj = JsonValue::make_object();
        uj.set("entity_name", u.entity_name);
        if (u.entity_id.is_valid()) {
            uj.set("entity_id", u.entity_id.to_string());
        }
        JsonValue cf = JsonValue::make_array();
        for (const auto& f : u.changed_fields) cf.push_back(f);
        uj.set("changed_fields", std::move(cf));

        JsonValue po = JsonValue::make_array();
        for (const auto& p : u.preserved_overrides) po.push_back(p);
        uj.set("preserved_overrides", std::move(po));

        uj.set("collider_added", u.collider_added);
        uj.set("collider_updated", u.collider_updated);
        uj.set("collider_removed", u.collider_removed);
        uj.set("material_changed", u.material_changed);
        updated.push_back(std::move(uj));
    }
    root.set("updated_entities", std::move(updated));
    return root;
}

Result<GltfReimportDiff> preview_gltf_reimport_diff(const std::filesystem::path& input_path,
                                                    const GltfImportOptions& options) {
    auto prep = run_gltf_import_pipeline(input_path, options, nullptr, /*dry_run=*/true);
    if (!prep) {
        return std::unexpected(prep.error());
    }
    return std::move(prep->result.diff);
}

Result<GltfReimportDiff> preview_gltf_reimport_diff(const std::filesystem::path& input_path,
                                                    const SceneDocument& existing_doc,
                                                    const GltfImportOptions& options) {
    GltfImportOptions eff = options;
    eff.target = GltfImportTarget::Scene;
    auto prep = run_gltf_import_pipeline(input_path, eff, &existing_doc, /*dry_run=*/true);
    if (!prep) {
        return std::unexpected(prep.error());
    }
    return std::move(prep->result.diff);
}

Result<GltfImportResult> import_gltf_asset(const std::filesystem::path& input_path,
                                           const GltfImportOptions& options) {
    auto prep = run_gltf_import_pipeline(input_path, options, nullptr, /*dry_run=*/false);
    if (!prep) {
        return std::unexpected(prep.error());
    }

    if (options.target == GltfImportTarget::Scene) {
        if (prep->target_existed_before_import && !prep->existing_scene_rev.has_value()) {
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                "Refusing to overwrite existing unparseable scene file during glTF import: " +
                    prep->result.output_path.string()));
        }
        const SceneWriteCondition write_cond = !prep->target_existed_before_import
            ? SceneWriteCondition::must_be_absent()
            : SceneWriteCondition::expected(prep->existing_scene_rev->token);
        if (auto wst = save_stscene_atomic(prep->result.output_path, prep->scene_doc, write_cond); !wst) {
            return std::unexpected(wst.error());
        }
    } else {
        if (auto wst = atomic_write_text(prep->result.output_path, format_stprefab(prep->prefab_doc)); !wst) {
            return std::unexpected(wst.error());
        }
    }

    const std::filesystem::path out_dir = prep->result.output_path.has_parent_path()
        ? prep->result.output_path.parent_path()
        : std::filesystem::path(".");
    if (auto mst = sync_output_metadata(input_path, out_dir, options, *prep); !mst) {
        return std::unexpected(mst.error());
    }

    return std::move(prep->result);
}

Result<GltfKitImportResult> import_gltf_kit(const std::filesystem::path& input_path,
                                            const GltfImportOptions& options) {
    if (options.preserve_authored_overrides || !options.target_document_path.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "A kit import writes several prefabs; it cannot merge into an existing document"));
    }
    GltfImportOptions eff = options;
    eff.target = GltfImportTarget::Prefab;
    auto prep = run_gltf_import_pipeline(input_path, eff, nullptr, /*dry_run=*/false);
    if (!prep) {
        return std::unexpected(prep.error());
    }
    const std::filesystem::path out_dir = prep->result.output_path.has_parent_path()
        ? prep->result.output_path.parent_path()
        : std::filesystem::path(".");

    // Sort the entities by the top-level object they belong to
    const std::vector<SceneEntity>& all = prep->prefab_doc.entities;
    std::unordered_map<std::string, size_t> by_name;
    for (size_t i = 0; i < all.size(); ++i) by_name.emplace(all[i].name, i);
    std::vector<size_t> roots;
    std::unordered_map<size_t, PrefabDocument> docs;
    for (size_t i = 0; i < all.size(); ++i) {
        size_t root = i;
        for (size_t steps = 0; !all[root].parent.empty() && steps < all.size(); ++steps) {
            const auto up = by_name.find(all[root].parent);
            if (up == by_name.end()) break;
            root = up->second;
        }
        PrefabDocument& doc = docs[root];
        if (doc.entities.empty()) {
            doc.schema_version = kCurrentSceneSchemaVersion;
            doc.name = sanitize_identifier(all[root].name, "Piece");
            roots.push_back(root);
        }
        doc.entities.push_back(all[i]);
        if (i == root) {
            doc.entities.back().pos = Float3{0.0f, 0.0f, 0.0f};
        }
    }
    if (roots.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "The kit has no objects: " + input_path.string()));
    }

    GltfKitImportResult kit{};
    std::unordered_map<std::string, AABB> mesh_bounds;
    std::unordered_set<std::string> file_names;
    for (const size_t root : roots) {
        PrefabDocument& doc = docs[root];
        // Two names that differ only in case would be one file on Windows and macOS.
        if (!file_names.insert(to_lower_ascii(doc.name)).second) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "Two pieces of the kit have the same name: " + doc.name));
        }
        if (auto vst = validate_prefab(doc); !vst) {
            return std::unexpected(vst.error());
        }

        GltfKitPiece piece{};
        piece.name = doc.name;
        piece.prefab_path = out_dir / (doc.name + ".stprefab");
        piece.entity_count = static_cast<uint32_t>(doc.entities.size());
        std::unordered_map<std::string, size_t> in_piece;
        for (size_t i = 0; i < doc.entities.size(); ++i) in_piece.emplace(doc.entities[i].name, i);
        bool any = false;
        for (const SceneEntity& e : doc.entities) {
            if (e.mesh.empty() || e.mesh.starts_with("proc://")) continue;
            auto known = mesh_bounds.find(e.mesh);
            if (known == mesh_bounds.end()) {
                auto mesh = assets::load_stmesh(out_dir / e.mesh);
                if (!mesh) return std::unexpected(mesh.error());
                known = mesh_bounds.emplace(e.mesh, AABB{Vec3(mesh->aabb_min), Vec3(mesh->aabb_max)}).first;
            }
            const Mat4 to_piece = compute_existing_entity_world_matrix(e.name, doc.entities, in_piece);
            const AABB& b = known->second;
            for (uint32_t corner = 0; corner < 8u; ++corner) {
                const Vec3 p = to_piece.transform_point(Vec3((corner & 1u) ? b.max.x : b.min.x,
                                                             (corner & 2u) ? b.max.y : b.min.y,
                                                             (corner & 4u) ? b.max.z : b.min.z));
                if (!any) {
                    piece.bounds_min = piece.bounds_max = Float3{p.x, p.y, p.z};
                    any = true;
                }
                piece.bounds_min = Float3{std::min(piece.bounds_min.x, p.x), std::min(piece.bounds_min.y, p.y),
                                          std::min(piece.bounds_min.z, p.z)};
                piece.bounds_max = Float3{std::max(piece.bounds_max.x, p.x), std::max(piece.bounds_max.y, p.y),
                                          std::max(piece.bounds_max.z, p.z)};
            }
        }
        kit.pieces.push_back(std::move(piece));
    }

    // Everything is valid: write the prefabs. They do not remember the source file, because importing that again for one
    // piece would bring in the whole kit.
    for (size_t i = 0; i < roots.size(); ++i) {
        if (auto wst = atomic_write_text(kit.pieces[i].prefab_path, format_stprefab(docs[roots[i]])); !wst) {
            return std::unexpected(wst.error());
        }
        prep->result.output_path = kit.pieces[i].prefab_path;
        if (auto mst = sync_output_metadata(input_path, out_dir, options, *prep, /*remember_source=*/false); !mst) {
            return std::unexpected(mst.error());
        }
    }
    kit.files = std::move(prep->result);
    return kit;
}

Result<GltfImportResult> import_gltf_scene(const std::filesystem::path& input_path,
                                           const GltfImportOptions& options) {
    GltfImportOptions eff = options;
    eff.target = GltfImportTarget::Scene;
    return import_gltf_asset(input_path, eff);
}

Result<GltfSceneMergeResult> import_gltf_into_scene_document(const std::filesystem::path& input_path,
                                                             const SceneDocument& existing_doc,
                                                             const GltfImportOptions& options) {
    GltfImportOptions eff = options;
    eff.target = GltfImportTarget::Scene;
    auto prep = run_gltf_import_pipeline(input_path, eff, &existing_doc, /*dry_run=*/false);
    if (!prep) {
        return std::unexpected(prep.error());
    }

    GltfSceneMergeResult out{};
    out.import_result = std::move(prep->result);
    out.merged_doc = std::move(prep->scene_doc);
    return out;
}

} // namespace stratum::scene
