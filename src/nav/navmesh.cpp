#include "stratum/nav/navmesh.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <utility>

namespace stratum::nav {

namespace {

constexpr char kStNavMagic[4] = {'S', 'T', 'N', 'V'};
constexpr uint32_t kStNavVersion = 1u;
constexpr float kPortalEps = 1e-3f;

[[nodiscard]] bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] Status validate_navmesh_config(const NavMeshConfig& cfg) {
    if (!std::isfinite(cfg.cell_size) || !std::isfinite(cfg.cell_height) ||
        cfg.cell_size <= 1e-3f || cfg.cell_height <= 1e-3f) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "NavMeshConfig cell_size/cell_height must be finite and > 0.001"));
    }
    if (!std::isfinite(cfg.agent_radius) || !std::isfinite(cfg.agent_height) ||
        cfg.agent_radius < 0.0f || cfg.agent_height <= 0.0f) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "NavMeshConfig agent dimensions invalid"));
    }
    if (!std::isfinite(cfg.max_slope_deg) || cfg.max_slope_deg <= 0.0f || cfg.max_slope_deg >= 89.5f) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "NavMeshConfig max_slope_deg out of range (0, 89.5)"));
    }
    if (!std::isfinite(cfg.max_climb_height) || cfg.max_climb_height < 0.0f) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "NavMeshConfig max_climb_height must be finite and >= 0"));
    }
    if (cfg.tile_size_cells < 2 || cfg.tile_size_cells > 256) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "NavMeshConfig tile_size_cells must be in [2, 256]"));
    }
    return {};
}

// Exact 2D triangle-vs-AABB intersection in XZ via Separating Axis Theorem.
[[nodiscard]] bool tri_overlaps_cell_xz(Vec3 v0, Vec3 v1, Vec3 v2,
                                        float cx0, float cz0, float cx1, float cz1) noexcept {
    const float min_tx = std::min({v0.x, v1.x, v2.x});
    const float max_tx = std::max({v0.x, v1.x, v2.x});
    if (max_tx < cx0 || min_tx > cx1) return false;

    const float min_tz = std::min({v0.z, v1.z, v2.z});
    const float max_tz = std::max({v0.z, v1.z, v2.z});
    if (max_tz < cz0 || min_tz > cz1) return false;

    const float half_x = 0.5f * (cx1 - cx0);
    const float half_z = 0.5f * (cz1 - cz0);
    const float mid_x = 0.5f * (cx0 + cx1);
    const float mid_z = 0.5f * (cz0 + cz1);

    const float px[3] = {v0.x - mid_x, v1.x - mid_x, v2.x - mid_x};
    const float pz[3] = {v0.z - mid_z, v1.z - mid_z, v2.z - mid_z};

    for (int edge = 0; edge < 3; ++edge) {
        const int next = (edge + 1) % 3;
        const float ex = px[next] - px[edge];
        const float ez = pz[next] - pz[edge];
        // Edge perpendicular in XZ: (-ez, ex)
        const float nx = -ez;
        const float nz = ex;
        const float r = half_x * std::abs(nx) + half_z * std::abs(nz);
        const float p0 = nx * px[0] + nz * pz[0];
        const float p1 = nx * px[1] + nz * pz[1];
        const float p2 = nx * px[2] + nz * pz[2];
        const float lo = std::min({p0, p1, p2});
        const float hi = std::max({p0, p1, p2});
        if (hi < -r - 1e-5f || lo > r + 1e-5f) {
            return false;
        }
    }
    return true;
}

void write_bytes(std::vector<uint8_t>& buf, const void* src, size_t len) {
    const auto* b = static_cast<const uint8_t*>(src);
    buf.insert(buf.end(), b, b + len);
}

template <typename T>
void write_pod(std::vector<uint8_t>& buf, const T& val) {
    static_assert(std::is_trivially_copyable_v<T>);
    write_bytes(buf, &val, sizeof(T));
}

template <typename T>
bool read_pod(const uint8_t* data, size_t total_size, size_t& cursor, T& out) noexcept {
    static_assert(std::is_trivially_copyable_v<T>);
    if (cursor > total_size || sizeof(T) > total_size - cursor) {
        return false;
    }
    std::memcpy(&out, data + cursor, sizeof(T));
    cursor += sizeof(T);
    return true;
}

[[nodiscard]] bool read_vec3_json(const scene::JsonValue* j, Vec3& out) noexcept {
    if (!j || !j->is_array() || j->array_val.size() < 3u) return false;
    if (!j->array_val[0].is_number() || !j->array_val[1].is_number() || !j->array_val[2].is_number()) {
        return false;
    }
    out = Vec3(static_cast<float>(j->array_val[0].number_val),
               static_cast<float>(j->array_val[1].number_val),
               static_cast<float>(j->array_val[2].number_val));
    return true;
}

[[nodiscard]] scene::JsonValue vec3_to_json(Vec3 v) {
    scene::JsonValue arr = scene::JsonValue::make_array();
    arr.push_back(static_cast<double>(v.x));
    arr.push_back(static_cast<double>(v.y));
    arr.push_back(static_cast<double>(v.z));
    return arr;
}

struct CellSpanList {
    std::vector<NavSpan> spans;

    void add_span(float y_min, float y_max, uint8_t walkable, uint8_t area, float merge_eps) {
        if (y_min > y_max) {
            std::swap(y_min, y_max);
        }
        NavSpan incoming{};
        incoming.y_min = y_min;
        incoming.y_max = y_max;
        incoming.walkable = walkable;
        incoming.area = area;

        size_t i = 0u;
        while (i < spans.size()) {
            NavSpan& cur = spans[i];
            if (cur.y_max + 1e-4f < incoming.y_min) {
                ++i;
                continue;
            }
            if (incoming.y_max + 1e-4f < cur.y_min) {
                spans.insert(spans.begin() + static_cast<std::ptrdiff_t>(i), incoming);
                return;
            }
            // Overlapping vertically: merge into `incoming` and erase `cur`
            const float new_min = std::min(cur.y_min, incoming.y_min);
            float new_max = cur.y_max;
            uint8_t new_walk = cur.walkable;
            uint8_t new_area = cur.area;

            if (incoming.y_max > cur.y_max + merge_eps) {
                new_max = incoming.y_max;
                new_walk = incoming.walkable;
                new_area = incoming.area;
            } else if (cur.y_max > incoming.y_max + merge_eps) {
                new_max = cur.y_max;
                new_walk = cur.walkable;
                new_area = cur.area;
            } else {
                // Nearly equal top height (e.g. box top meeting box side walls):
                // prefer walkable surface if either span is walkable.
                new_max = std::max(cur.y_max, incoming.y_max);
                if (incoming.walkable && !cur.walkable) {
                    new_walk = 1u;
                    new_area = incoming.area;
                } else if (cur.walkable && !incoming.walkable) {
                    new_walk = 1u;
                    new_area = cur.area;
                } else {
                    new_walk = static_cast<uint8_t>(cur.walkable | incoming.walkable);
                    new_area = (incoming.y_max >= cur.y_max) ? incoming.area : cur.area;
                }
            }
            incoming.y_min = new_min;
            incoming.y_max = new_max;
            incoming.walkable = new_walk;
            incoming.area = new_area;
            spans.erase(spans.begin() + static_cast<std::ptrdiff_t>(i));
        }
        spans.push_back(incoming);
    }
};

} // namespace

// --- NavGeometryInput ---

void NavGeometryInput::add_triangle(Vec3 a, Vec3 b, Vec3 c) {
    const uint32_t base = static_cast<uint32_t>(vertices.size());
    vertices.push_back(a);
    vertices.push_back(b);
    vertices.push_back(c);
    indices.push_back(base + 0u);
    indices.push_back(base + 1u);
    indices.push_back(base + 2u);
}

void NavGeometryInput::add_quad(Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
    const uint32_t base = static_cast<uint32_t>(vertices.size());
    vertices.push_back(a);
    vertices.push_back(b);
    vertices.push_back(c);
    vertices.push_back(d);
    indices.push_back(base + 0u);
    indices.push_back(base + 1u);
    indices.push_back(base + 2u);
    indices.push_back(base + 0u);
    indices.push_back(base + 2u);
    indices.push_back(base + 3u);
}

void NavGeometryInput::add_plane(Vec3 center, float half_x, float half_z) {
    // CCW when viewed from +Y -> normal points +Y: cross(b-a, c-a) = cross((0,0,2hz), (2hx,0,2hz)) = (0, +4hx*hz, 0)
    const Vec3 a(center.x - half_x, center.y, center.z - half_z);
    const Vec3 b(center.x - half_x, center.y, center.z + half_z);
    const Vec3 c(center.x + half_x, center.y, center.z + half_z);
    const Vec3 d(center.x + half_x, center.y, center.z - half_z);
    add_quad(a, b, c, d);
}

void NavGeometryInput::add_box(Vec3 center, Vec3 half_extents, Quat rotation) {
    const Mat4 xf = Mat4::trs(center, rotation, Vec3(1.0f, 1.0f, 1.0f));
    const float hx = half_extents.x;
    const float hy = half_extents.y;
    const float hz = half_extents.z;

    const Vec3 p000 = xf.transform_point(Vec3(-hx, -hy, -hz));
    const Vec3 p001 = xf.transform_point(Vec3(-hx, -hy, +hz));
    const Vec3 p010 = xf.transform_point(Vec3(-hx, +hy, -hz));
    const Vec3 p011 = xf.transform_point(Vec3(-hx, +hy, +hz));
    const Vec3 p100 = xf.transform_point(Vec3(+hx, -hy, -hz));
    const Vec3 p101 = xf.transform_point(Vec3(+hx, -hy, +hz));
    const Vec3 p110 = xf.transform_point(Vec3(+hx, +hy, -hz));
    const Vec3 p111 = xf.transform_point(Vec3(+hx, +hy, +hz));

    // Outward-facing CCW quads
    add_quad(p010, p011, p111, p110); // +Y top
    add_quad(p000, p100, p101, p001); // -Y bottom
    add_quad(p101, p100, p110, p111); // +X
    add_quad(p000, p001, p011, p010); // -X
    add_quad(p001, p101, p111, p011); // +Z
    add_quad(p100, p000, p010, p110); // -Z
}

void NavGeometryInput::add_cylinder(Vec3 base_center, float radius, float height, uint32_t segments) {
    const uint32_t segs = std::max(segments, 6u);
    const Vec3 top_center(base_center.x, base_center.y + height, base_center.z);
    for (uint32_t i = 0u; i < segs; ++i) {
        const float a0 = (static_cast<float>(i) / static_cast<float>(segs)) * kTwoPi;
        const float a1 = (static_cast<float>(i + 1u) / static_cast<float>(segs)) * kTwoPi;
        const Vec3 b0(base_center.x + radius * std::cos(a0), base_center.y, base_center.z + radius * std::sin(a0));
        const Vec3 b1(base_center.x + radius * std::cos(a1), base_center.y, base_center.z + radius * std::sin(a1));
        const Vec3 t0(b0.x, top_center.y, b0.z);
        const Vec3 t1(b1.x, top_center.y, b1.z);
        // Side wall (outward)
        add_quad(b0, t0, t1, b1);
        // Top cap (+Y normal)
        add_triangle(top_center, t1, t0);
        // Bottom cap (-Y normal)
        add_triangle(base_center, b0, b1);
    }
}

void NavGeometryInput::add_mesh(const assets::MeshData& mesh, const Mat4& world_matrix) {
    if (mesh.vertices.empty() || mesh.indices.size() < 3u) {
        return;
    }
    // Check handedness of upper 3x3 so mirrored meshes preserve outward normals
    const Vec3 c0 = world_matrix.cols[0].xyz();
    const Vec3 c1 = world_matrix.cols[1].xyz();
    const Vec3 c2 = world_matrix.cols[2].xyz();
    const bool flip = dot(cross(c0, c1), c2) < 0.0f;

    const uint32_t base = static_cast<uint32_t>(vertices.size());
    vertices.reserve(vertices.size() + mesh.vertices.size());
    for (const auto& v : mesh.vertices) {
        vertices.push_back(world_matrix.transform_point(Vec3(v.pos[0], v.pos[1], v.pos[2])));
    }
    const size_t tri_count = mesh.indices.size() / 3u;
    indices.reserve(indices.size() + tri_count * 3u);
    for (size_t t = 0u; t < tri_count; ++t) {
        const uint32_t i0 = mesh.indices[t * 3u + 0u];
        const uint32_t i1 = mesh.indices[t * 3u + 1u];
        const uint32_t i2 = mesh.indices[t * 3u + 2u];
        if (i0 >= mesh.vertices.size() || i1 >= mesh.vertices.size() || i2 >= mesh.vertices.size()) {
            continue;
        }
        indices.push_back(base + i0);
        if (flip) {
            indices.push_back(base + i2);
            indices.push_back(base + i1);
        } else {
            indices.push_back(base + i1);
            indices.push_back(base + i2);
        }
    }
}

void NavGeometryInput::add_terrain(const terrain::TerrainData& terrain,
                                   Vec3 world_offset,
                                   uint32_t stride) {
    if (!terrain.is_valid()) return;
    const uint32_t step = std::max(1u, stride);
    const uint32_t w = terrain.width();
    const uint32_t d = terrain.depth();

    std::vector<uint32_t> xs;
    std::vector<uint32_t> zs;
    for (uint32_t x = 0u; x + 1u < w; x += step) xs.push_back(x);
    xs.push_back(w - 1u);
    for (uint32_t z = 0u; z + 1u < d; z += step) zs.push_back(z);
    zs.push_back(d - 1u);

    const uint32_t nx = static_cast<uint32_t>(xs.size());
    const uint32_t nz = static_cast<uint32_t>(zs.size());
    if (nx < 2u || nz < 2u) return;

    const uint32_t base = static_cast<uint32_t>(vertices.size());
    vertices.reserve(vertices.size() + static_cast<size_t>(nx) * nz);
    for (uint32_t gz = 0u; gz < nz; ++gz) {
        for (uint32_t gx = 0u; gx < nx; ++gx) {
            vertices.push_back(terrain.vertex_world_pos(xs[gx], zs[gz], world_offset));
        }
    }
    indices.reserve(indices.size() + static_cast<size_t>(nx - 1u) * (nz - 1u) * 6u);
    for (uint32_t gz = 0u; gz + 1u < nz; ++gz) {
        for (uint32_t gx = 0u; gx + 1u < nx; ++gx) {
            const uint32_t i00 = base + gz * nx + gx;
            const uint32_t i10 = i00 + 1u;
            const uint32_t i01 = base + (gz + 1u) * nx + gx;
            const uint32_t i11 = i01 + 1u;
            // Exact CCW +Y winding matching TerrainData
            indices.push_back(i00);
            indices.push_back(i01);
            indices.push_back(i11);
            indices.push_back(i00);
            indices.push_back(i11);
            indices.push_back(i10);
        }
    }
}

NavGeometryInput collect_nav_geometry(const ecs::World& world,
                                      const assets::AssetRegistry& registry,
                                      bool include_colliders) {
    NavGeometryInput out;
    world.each<ecs::TransformComponent>([&](ecs::Entity ent, const ecs::TransformComponent& tf) {
        // Skip agents, character controllers, dynamic nav obstacles, dynamic rigid bodies, and triggers
        if (world.has<ecs::CharacterControllerComponent>(ent) ||
            world.has<ecs::NavAgentComponent>(ent) ||
            world.has<ecs::NavObstacleComponent>(ent)) {
            return;
        }
        if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(ent)) {
            if (rb->type != ecs::BodyType::Static) {
                return;
            }
        }
        if (const auto* col = world.get<ecs::ColliderDescComponent>(ent)) {
            if (col->is_trigger) {
                return;
            }
        }
        if (const auto* mat = world.get<ecs::MaterialComponent>(ent)) {
            // Skip alpha-blended decorative panes (e.g. translucent stained glass) unless they have a static collider
            if (mat->alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Blend) &&
                !world.has<ecs::ColliderDescComponent>(ent)) {
                return;
            }
        }

        if (const auto* tc = world.get<ecs::TerrainComponent>(ent)) {
            if (tc->visible || (include_colliders && tc->enable_collider)) {
                auto td = terrain::terrain_data_from_component(*tc);
                if (td && td->is_valid()) {
                    out.add_terrain(*td, Vec3(tf.position), 1u);
                }
            }
        }

        const Mat4 xf = tf.dirty
            ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(tf.scale))
            : tf.world_matrix;

        bool added_mesh = false;
        if (const auto* mr = world.get<ecs::MeshRendererComponent>(ent)) {
            if (!mr->visible) {
                return;
            }
            if (mr->mesh_asset_id != 0ULL) {
                if (const assets::MeshData* mesh = registry.get_mesh(mr->mesh_asset_id)) {
                    out.add_mesh(*mesh, xf);
                    added_mesh = true;
                }
            }
        }

        if (!added_mesh && include_colliders) {
            if (const auto* col = world.get<ecs::ColliderDescComponent>(ent)) {
                if (col->shape == ecs::ShapeType::Box) {
                    out.add_box(Vec3(tf.position), Vec3(col->half_extents), tf.rotation);
                } else if (col->shape == ecs::ShapeType::Plane) {
                    const float half_x = std::max(std::abs(tf.scale.x) * 0.5f, 10.0f);
                    const float half_z = std::max(std::abs(tf.scale.z) * 0.5f, 10.0f);
                    out.add_plane(Vec3(tf.position.x, col->plane_offset, tf.position.z), half_x, half_z);
                } else if (col->shape == ecs::ShapeType::Capsule) {
                    out.add_cylinder(
                        Vec3(tf.position.x, tf.position.y - col->half_height - col->radius, tf.position.z),
                        col->radius, 2.0f * (col->half_height + col->radius));
                }
            }
        }
    });
    return out;
}

// --- NavObstacleVolume ---

AABB NavObstacleVolume::world_bounds(float pad_xz, float pad_y) const noexcept {
    if (shape == NavObstacleShape::Cylinder) {
        const float r = std::max(radius, 0.0f) + pad_xz;
        const float h = std::max(height, 0.0f);
        return AABB{
            Vec3(position.x - r, position.y - pad_y, position.z - r),
            Vec3(position.x + r, position.y + h + pad_y, position.z + r)
        };
    }
    const Mat4 rot_m = rotation.normalized().to_mat4();
    const Vec3 ax = rot_m.cols[0].xyz();
    const Vec3 ay = rot_m.cols[1].xyz();
    const Vec3 az = rot_m.cols[2].xyz();
    const Vec3 ext(
        std::abs(ax.x) * half_extents.x + std::abs(ay.x) * half_extents.y + std::abs(az.x) * half_extents.z + pad_xz,
        std::abs(ax.y) * half_extents.x + std::abs(ay.y) * half_extents.y + std::abs(az.y) * half_extents.z + pad_y,
        std::abs(ax.z) * half_extents.x + std::abs(ay.z) * half_extents.y + std::abs(az.z) * half_extents.z + pad_xz
    );
    return AABB{position - ext, position + ext};
}

bool NavObstacleVolume::contains_cell(float cx, float cz,
                                      float /*span_y_min*/, float span_y_max,
                                      float cell_half, float agent_height) const noexcept {
    if (!enabled) return false;

    // A walkable span at surface height span_y_max requires vertical clearance (span_y_max, span_y_max + agent_height).
    // Obstacles strictly beneath the floor surface (obs_y_max <= span_y_max) or above head clearance do not carve it.
    if (shape == NavObstacleShape::Cylinder) {
        const float obs_y_min = position.y;
        const float obs_y_max = position.y + std::max(height, 0.0f);
        if (obs_y_max <= span_y_max + 1e-3f || obs_y_min >= span_y_max + agent_height) {
            return false;
        }
        const float dx = cx - position.x;
        const float dz = cz - position.z;
        const float eff_r = radius + cell_half;
        return (dx * dx + dz * dz) <= (eff_r * eff_r);
    }

    // Oriented box test with conservative cell-half overlap so thin walls never slip between cell centers
    const AABB wb = world_bounds(cell_half, 0.0f);
    if (wb.max.y <= span_y_max + 1e-3f || wb.min.y >= span_y_max + agent_height) {
        return false;
    }
    const float overlap_lo = std::max(wb.min.y, span_y_max);
    const float overlap_hi = std::min(wb.max.y, span_y_max + agent_height);
    const float sample_y = 0.5f * (overlap_lo + overlap_hi);
    const Quat inv_rot = rotation.normalized().conjugate();
    const Vec3 local = inv_rot.rotate(Vec3(cx - position.x, sample_y - position.y, cz - position.z));
    return std::abs(local.x) <= (half_extents.x + cell_half) &&
           std::abs(local.z) <= (half_extents.z + cell_half) &&
           std::abs(local.y) <= (half_extents.y + 0.5f * (overlap_hi - overlap_lo) + 1e-3f);
}

// --- NavPoly ---

float NavPoly::sample_y(float x, float z) const noexcept {
    const float dx = max_x - min_x;
    const float dz = max_z - min_z;
    const float u = (dx > 1e-6f) ? std::clamp((x - min_x) / dx, 0.0f, 1.0f) : 0.5f;
    const float v = (dz > 1e-6f) ? std::clamp((z - min_z) / dz, 0.0f, 1.0f) : 0.5f;
    // verts: 0=(min_x, min_z), 1=(min_x, max_z), 2=(max_x, max_z), 3=(max_x, min_z)
    const float y0 = verts[0].y * (1.0f - u) + verts[3].y * u;
    const float y1 = verts[1].y * (1.0f - u) + verts[2].y * u;
    return y0 * (1.0f - v) + y1 * v;
}

Vec3 NavPoly::closest_point(Vec3 p) const noexcept {
    const float cx = std::clamp(p.x, min_x, max_x);
    const float cz = std::clamp(p.z, min_z, max_z);
    return Vec3(cx, sample_y(cx, cz), cz);
}

bool NavPoly::contains_xz(float x, float z, float eps) const noexcept {
    return x >= (min_x - eps) && x <= (max_x + eps) &&
           z >= (min_z - eps) && z <= (max_z + eps);
}

// --- NavMesh ---

void NavMesh::clear() noexcept {
    tiles_.clear();
    off_mesh_links_.clear();
    active_obstacles_.clear();
    build_origin_world_m_ = WorldCoord3::zero();
    query_origin_world_m_ = WorldCoord3::zero();
    world_min_ = Vec3::zero();
    world_max_ = Vec3::zero();
    grid_w_ = 0;
    grid_d_ = 0;
    tiles_x_ = 0;
    tiles_z_ = 0;
    built_ = false;
    next_link_id_ = 1u;
    ++version_;
}

Status NavMesh::build(const NavGeometryInput& geom, const NavMeshConfig& cfg) {
    if (auto st = validate_navmesh_config(cfg); !st) {
        return st;
    }
    if (geom.vertices.empty() || geom.indices.size() < 3u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "NavMesh::build requires at least one triangle"));
    }

    // Preserve any existing off-mesh links & obstacles? Clean rebuild resets mesh tiles and rebinds links.
    const auto saved_links = off_mesh_links_;
    const auto saved_obstacles = active_obstacles_;
    tiles_.clear();
    config_ = cfg;

    // 1. Determine world bounds
    Vec3 bmin(cfg.bounds_min);
    Vec3 bmax(cfg.bounds_max);
    if (bmin.x >= bmax.x || bmin.z >= bmax.z) {
        bmin = Vec3(std::numeric_limits<float>::max());
        bmax = Vec3(std::numeric_limits<float>::lowest());
        for (const Vec3& v : geom.vertices) {
            bmin = min(bmin, v);
            bmax = max(bmax, v);
        }
        // Pad slightly so boundary edges align cleanly
        bmin.y -= cfg.cell_height;
        bmax.y += cfg.agent_height + cfg.cell_height;
    }

    const float span_x = std::max(bmax.x - bmin.x, cfg.cell_size);
    const float span_z = std::max(bmax.z - bmin.z, cfg.cell_size);
    const int32_t gw = std::max(1, static_cast<int32_t>(std::ceil(span_x / cfg.cell_size)));
    const int32_t gd = std::max(1, static_cast<int32_t>(std::ceil(span_z / cfg.cell_size)));
    if (static_cast<int64_t>(gw) * static_cast<int64_t>(gd) > 4000000LL) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "NavMesh voxel grid exceeds 4M cells limit"));
    }

    world_min_ = bmin;
    world_max_ = Vec3(bmin.x + static_cast<float>(gw) * cfg.cell_size,
                      bmax.y,
                      bmin.z + static_cast<float>(gd) * cfg.cell_size);
    grid_w_ = gw;
    grid_d_ = gd;
    tiles_x_ = (grid_w_ + cfg.tile_size_cells - 1) / cfg.tile_size_cells;
    tiles_z_ = (grid_d_ + cfg.tile_size_cells - 1) / cfg.tile_size_cells;

    // 2. Rasterize all triangles into multi-layer CellSpanList grid
    std::vector<CellSpanList> grid(static_cast<size_t>(grid_w_) * static_cast<size_t>(grid_d_));
    const float min_walkable_ny = std::cos(radians(cfg.max_slope_deg));
    const float inv_cell = 1.0f / cfg.cell_size;
    const size_t tri_count = geom.indices.size() / 3u;

    for (size_t t = 0u; t < tri_count; ++t) {
        const uint32_t i0 = geom.indices[t * 3u + 0u];
        const uint32_t i1 = geom.indices[t * 3u + 1u];
        const uint32_t i2 = geom.indices[t * 3u + 2u];
        if (i0 >= geom.vertices.size() || i1 >= geom.vertices.size() || i2 >= geom.vertices.size()) {
            continue;
        }
        const Vec3 v0 = geom.vertices[i0];
        const Vec3 v1 = geom.vertices[i1];
        const Vec3 v2 = geom.vertices[i2];

        const Vec3 raw_n = cross(v1 - v0, v2 - v0);
        const float n_len_sq = length_sq(raw_n);
        if (n_len_sq <= 1e-12f) {
            continue;
        }
        const Vec3 n = raw_n * (1.0f / std::sqrt(n_len_sq));
        const uint8_t walkable = (n.y >= min_walkable_ny) ? 1u : 0u;

        const float min_tx = std::min({v0.x, v1.x, v2.x});
        const float max_tx = std::max({v0.x, v1.x, v2.x});
        const float min_tz = std::min({v0.z, v1.z, v2.z});
        const float max_tz = std::max({v0.z, v1.z, v2.z});
        const float min_ty = std::min({v0.y, v1.y, v2.y});
        const float max_ty = std::max({v0.y, v1.y, v2.y});

        const int32_t gx0 = std::clamp(static_cast<int32_t>(std::floor((min_tx - world_min_.x) * inv_cell)), 0, grid_w_ - 1);
        const int32_t gx1 = std::clamp(static_cast<int32_t>(std::floor((max_tx - world_min_.x) * inv_cell)), 0, grid_w_ - 1);
        const int32_t gz0 = std::clamp(static_cast<int32_t>(std::floor((min_tz - world_min_.z) * inv_cell)), 0, grid_d_ - 1);
        const int32_t gz1 = std::clamp(static_cast<int32_t>(std::floor((max_tz - world_min_.z) * inv_cell)), 0, grid_d_ - 1);

        const float plane_d = dot(n, v0);
        const bool nearly_vertical = std::abs(n.y) < 1e-3f;

        for (int32_t gz = gz0; gz <= gz1; ++gz) {
            const float cz0 = world_min_.z + static_cast<float>(gz) * cfg.cell_size;
            const float cz1 = cz0 + cfg.cell_size;
            const float cz_mid = 0.5f * (cz0 + cz1);
            for (int32_t gx = gx0; gx <= gx1; ++gx) {
                const float cx0 = world_min_.x + static_cast<float>(gx) * cfg.cell_size;
                const float cx1 = cx0 + cfg.cell_size;
                if (!tri_overlaps_cell_xz(v0, v1, v2, cx0, cz0, cx1, cz1)) {
                    continue;
                }
                const float cx_mid = 0.5f * (cx0 + cx1);
                float span_lo = min_ty;
                float span_hi = max_ty;
                if (!nearly_vertical) {
                    const float y_eval = std::clamp((plane_d - n.x * cx_mid - n.z * cz_mid) / n.y, min_ty, max_ty);
                    span_hi = y_eval;
                    span_lo = y_eval - cfg.cell_height;
                } else {
                    span_lo = min_ty;
                    span_hi = max_ty;
                }
                const size_t idx = static_cast<size_t>(gz) * static_cast<size_t>(grid_w_) + static_cast<size_t>(gx);
                grid[idx].add_span(span_lo, span_hi, walkable, kNavAreaWalkable, cfg.cell_height * 0.5f);
            }
        }
    }

    // 3. Partition rasterized spans into tiled storage
    tiles_.resize(static_cast<size_t>(tiles_x_) * static_cast<size_t>(tiles_z_));
    for (int32_t tz = 0; tz < tiles_z_; ++tz) {
        for (int32_t tx = 0; tx < tiles_x_; ++tx) {
            const uint32_t tidx = static_cast<uint32_t>(tz * tiles_x_ + tx);
            NavTile& tile = tiles_[tidx];
            tile.tx = tx;
            tile.tz = tz;
            tile.cell_x0 = tx * cfg.tile_size_cells;
            tile.cell_z0 = tz * cfg.tile_size_cells;
            tile.width_cells = std::min(cfg.tile_size_cells, grid_w_ - tile.cell_x0);
            tile.depth_cells = std::min(cfg.tile_size_cells, grid_d_ - tile.cell_z0);
            tile.bounds_min = Vec3(world_min_.x + static_cast<float>(tile.cell_x0) * cfg.cell_size,
                                   world_min_.y,
                                   world_min_.z + static_cast<float>(tile.cell_z0) * cfg.cell_size);
            tile.bounds_max = Vec3(tile.bounds_min.x + static_cast<float>(tile.width_cells) * cfg.cell_size,
                                   world_max_.y,
                                   tile.bounds_min.z + static_cast<float>(tile.depth_cells) * cfg.cell_size);

            const size_t ncells = static_cast<size_t>(tile.width_cells) * static_cast<size_t>(tile.depth_cells);
            tile.cell_span_offset.resize(ncells, 0u);
            tile.cell_span_count.resize(ncells, 0u);
            tile.base_spans.clear();

            for (int32_t lz = 0; lz < tile.depth_cells; ++lz) {
                for (int32_t lx = 0; lx < tile.width_cells; ++lx) {
                    const size_t local_idx = static_cast<size_t>(lz) * static_cast<size_t>(tile.width_cells) +
                                             static_cast<size_t>(lx);
                    const size_t global_idx = static_cast<size_t>(tile.cell_z0 + lz) * static_cast<size_t>(grid_w_) +
                                              static_cast<size_t>(tile.cell_x0 + lx);
                    const auto& cell_spans = grid[global_idx].spans;
                    tile.cell_span_offset[local_idx] = static_cast<uint32_t>(tile.base_spans.size());
                    tile.cell_span_count[local_idx] = static_cast<uint32_t>(cell_spans.size());
                    for (const NavSpan& sp : cell_spans) {
                        tile.base_spans.push_back(sp);
                    }
                }
            }
        }
    }

    off_mesh_links_ = saved_links;
    active_obstacles_ = saved_obstacles;
    built_ = true;

    // 4. Build convex quads & intra-tile portals for every tile, then stitch cross-tile portals
    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(tiles_.size()); ++ti) {
        build_tile_polys(ti);
        stitch_tile_portals(ti);
    }
    for (int32_t tz = 0; tz < tiles_z_; ++tz) {
        for (int32_t tx = 0; tx < tiles_x_; ++tx) {
            const uint32_t ta = static_cast<uint32_t>(tz * tiles_x_ + tx);
            if (tx + 1 < tiles_x_) {
                const uint32_t tb = static_cast<uint32_t>(tz * tiles_x_ + (tx + 1));
                stitch_tile_pair(ta, tb, 1u);
            }
            if (tz + 1 < tiles_z_) {
                const uint32_t tb = static_cast<uint32_t>((tz + 1) * tiles_x_ + tx);
                stitch_tile_pair(ta, tb, 3u);
            }
        }
    }

    rebind_off_mesh_links();
    ++version_;
    return {};
}

int32_t NavMesh::find_tile_index(int32_t tx, int32_t tz) const noexcept {
    if (tx < 0 || tx >= tiles_x_ || tz < 0 || tz >= tiles_z_) {
        return -1;
    }
    return tz * tiles_x_ + tx;
}

void NavMesh::build_tile_polys(uint32_t tile_idx) {
    NavTile& tile = tiles_[tile_idx];
    tile.polys.clear();

    const int32_t erode_cells = (config_.agent_radius > 1e-4f)
        ? std::max(1, static_cast<int32_t>(std::ceil(config_.agent_radius / config_.cell_size - 1e-4f)))
        : 0;
    const int32_t halo = erode_cells + 1;
    const int32_t ext_w = tile.width_cells + 2 * halo;
    const int32_t ext_d = tile.depth_cells + 2 * halo;

    struct WorkSpan {
        float y_min = 0.0f;
        float y_max = 0.0f;
        float ceil_y = std::numeric_limits<float>::max();
        uint8_t walkable = 0u;
        uint8_t area = kNavAreaWalkable;
        int32_t dist_to_border = -1;
        bool merged = false;
    };

    const size_t ext_cells = static_cast<size_t>(ext_w) * static_cast<size_t>(ext_d);
    std::vector<std::vector<WorkSpan>> ext_grid(ext_cells);

    // Filter active obstacles intersecting this tile + halo
    const float pad_m = static_cast<float>(halo) * config_.cell_size + config_.agent_radius;
    const Vec3 tile_pad_min(tile.bounds_min.x - pad_m, tile.bounds_min.y - config_.agent_height, tile.bounds_min.z - pad_m);
    const Vec3 tile_pad_max(tile.bounds_max.x + pad_m, tile.bounds_max.y + config_.agent_height, tile.bounds_max.z + pad_m);
    std::vector<const NavObstacleVolume*> local_obs;
    for (const NavObstacleVolume& obs : active_obstacles_) {
        if (!obs.enabled) continue;
        const AABB ob = obs.world_bounds(config_.cell_size, config_.agent_height);
        if (ob.max.x >= tile_pad_min.x && ob.min.x <= tile_pad_max.x &&
            ob.max.z >= tile_pad_min.z && ob.min.z <= tile_pad_max.z) {
            local_obs.push_back(&obs);
        }
    }

    // 1. Populate extended tile + halo grid from base spans, apply headroom & dynamic obstacle carving
    for (int32_t ez = 0; ez < ext_d; ++ez) {
        const int32_t gz = tile.cell_z0 - halo + ez;
        if (gz < 0 || gz >= grid_d_) continue;
        const int32_t ntz = gz / config_.tile_size_cells;
        const int32_t nlz = gz - ntz * config_.tile_size_cells;
        const float cz_mid = world_min_.z + (static_cast<float>(gz) + 0.5f) * config_.cell_size;

        for (int32_t ex = 0; ex < ext_w; ++ex) {
            const int32_t gx = tile.cell_x0 - halo + ex;
            if (gx < 0 || gx >= grid_w_) continue;
            const int32_t ntx = gx / config_.tile_size_cells;
            const int32_t nlx = gx - ntx * config_.tile_size_cells;
            const int32_t src_ti = find_tile_index(ntx, ntz);
            if (src_ti < 0) continue;

            const NavTile& src_tile = tiles_[static_cast<size_t>(src_ti)];
            const size_t src_cell = static_cast<size_t>(nlz) * static_cast<size_t>(src_tile.width_cells) +
                                    static_cast<size_t>(nlx);
            const uint32_t off = src_tile.cell_span_offset[src_cell];
            const uint32_t cnt = src_tile.cell_span_count[src_cell];
            if (cnt == 0u) continue;

            const float cx_mid = world_min_.x + (static_cast<float>(gx) + 0.5f) * config_.cell_size;
            auto& dst_list = ext_grid[static_cast<size_t>(ez) * static_cast<size_t>(ext_w) + static_cast<size_t>(ex)];
            dst_list.resize(cnt);

            for (uint32_t k = 0u; k < cnt; ++k) {
                const NavSpan& sp = src_tile.base_spans[off + k];
                WorkSpan ws{};
                ws.y_min = sp.y_min;
                ws.y_max = sp.y_max;
                ws.walkable = sp.walkable;
                ws.area = sp.area;
                ws.ceil_y = (k + 1u < cnt) ? src_tile.base_spans[off + k + 1u].y_min
                                           : std::numeric_limits<float>::max();

                // Headroom clearance check
                if (ws.walkable != 0u && (ws.ceil_y - ws.y_max) < config_.agent_height) {
                    ws.walkable = 0u;
                }
                // Dynamic obstacle carving check (exact footprint; radius erosion runs next!)
                if (ws.walkable != 0u && !local_obs.empty()) {
                    for (const NavObstacleVolume* obs : local_obs) {
                        if (obs->contains_cell(cx_mid, cz_mid, ws.y_min, ws.y_max,
                                               config_.cell_size * 0.5f, config_.agent_height)) {
                            ws.walkable = 0u;
                            break;
                        }
                    }
                }
                dst_list[k] = ws;
            }
        }
    }

    auto find_connected_span = [&](int32_t ex, int32_t ez, const WorkSpan& from) -> int32_t {
        if (ex < 0 || ex >= ext_w || ez < 0 || ez >= ext_d) return -1;
        const auto& list = ext_grid[static_cast<size_t>(ez) * static_cast<size_t>(ext_w) + static_cast<size_t>(ex)];
        int32_t best = -1;
        float best_dy = config_.max_climb_height + 1e-4f;
        for (size_t k = 0u; k < list.size(); ++k) {
            const WorkSpan& cand = list[k];
            if (cand.walkable == 0u) continue;
            const float dy = std::abs(cand.y_max - from.y_max);
            if (dy > best_dy) continue;
            const float shared_floor = std::max(from.y_max, cand.y_max);
            const float shared_ceil = std::min(from.ceil_y, cand.ceil_y);
            if ((shared_ceil - shared_floor) < config_.agent_height) continue;
            best_dy = dy;
            best = static_cast<int32_t>(k);
        }
        return best;
    };

    // 2. Agent-radius erosion via multi-source BFS distance from non-traversable borders
    if (erode_cells > 0) {
        struct QNode {
            int32_t ex;
            int32_t ez;
            int32_t si;
        };
        std::queue<QNode> q;
        constexpr int32_t kDx4[4] = {-1, 1, 0, 0};
        constexpr int32_t kDz4[4] = {0, 0, -1, 1};
        constexpr int32_t kDx8[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
        constexpr int32_t kDz8[8] = {0, 0, -1, 1, -1, 1, -1, 1};

        for (int32_t ez = 0; ez < ext_d; ++ez) {
            for (int32_t ex = 0; ex < ext_w; ++ex) {
                auto& list = ext_grid[static_cast<size_t>(ez) * static_cast<size_t>(ext_w) + static_cast<size_t>(ex)];
                for (size_t k = 0u; k < list.size(); ++k) {
                    if (list[k].walkable == 0u) continue;
                    bool is_border = false;
                    // Check 8-neighbors so rectangular wall corners get true Chebyshev clearance
                    for (int dir = 0; dir < 8; ++dir) {
                        if (find_connected_span(ex + kDx8[dir], ez + kDz8[dir], list[k]) < 0) {
                            is_border = true;
                            break;
                        }
                    }
                    if (is_border) {
                        list[k].dist_to_border = 0;
                        q.push(QNode{ex, ez, static_cast<int32_t>(k)});
                    }
                }
            }
        }

        while (!q.empty()) {
            const QNode cur = q.front();
            q.pop();
            const WorkSpan& cur_sp =
                ext_grid[static_cast<size_t>(cur.ez) * static_cast<size_t>(ext_w) + static_cast<size_t>(cur.ex)]
                        [static_cast<size_t>(cur.si)];
            if (cur_sp.dist_to_border >= erode_cells) continue;

            for (int dir = 0; dir < 4; ++dir) {
                const int32_t nx = cur.ex + kDx4[dir];
                const int32_t nz = cur.ez + kDz4[dir];
                const int32_t nsi = find_connected_span(nx, nz, cur_sp);
                if (nsi < 0) continue;
                WorkSpan& nsp =
                    ext_grid[static_cast<size_t>(nz) * static_cast<size_t>(ext_w) + static_cast<size_t>(nx)]
                            [static_cast<size_t>(nsi)];
                const int32_t nd = cur_sp.dist_to_border + 1;
                if (nsp.dist_to_border < 0 || nd < nsp.dist_to_border) {
                    nsp.dist_to_border = nd;
                    q.push(QNode{nx, nz, nsi});
                }
            }
        }

        for (int32_t lz = 0; lz < tile.depth_cells; ++lz) {
            const int32_t ez = lz + halo;
            for (int32_t lx = 0; lx < tile.width_cells; ++lx) {
                const int32_t ex = lx + halo;
                auto& list = ext_grid[static_cast<size_t>(ez) * static_cast<size_t>(ext_w) + static_cast<size_t>(ex)];
                for (WorkSpan& ws : list) {
                    if (ws.walkable != 0u && ws.dist_to_border >= 0 && ws.dist_to_border < erode_cells) {
                        ws.walkable = 0u;
                    }
                }
            }
        }
    }

    // 3. Greedy maximal-rectangle convex quad merging inside [0..width_cells) x [0..depth_cells)
    const float flat_merge_tol = config_.cell_height * 0.5f;
    auto find_mergeable = [&](int32_t lx, int32_t lz, float ref_y, uint8_t ref_area) -> int32_t {
        const auto& list = ext_grid[static_cast<size_t>(lz + halo) * static_cast<size_t>(ext_w) +
                                    static_cast<size_t>(lx + halo)];
        for (size_t k = 0u; k < list.size(); ++k) {
            const WorkSpan& cand = list[k];
            if (cand.walkable == 0u || cand.merged || cand.area != ref_area) continue;
            if (std::abs(cand.y_max - ref_y) <= flat_merge_tol) {
                return static_cast<int32_t>(k);
            }
        }
        return -1;
    };

    for (int32_t lz = 0; lz < tile.depth_cells; ++lz) {
        for (int32_t lx = 0; lx < tile.width_cells; ++lx) {
            auto& start_list = ext_grid[static_cast<size_t>(lz + halo) * static_cast<size_t>(ext_w) +
                                        static_cast<size_t>(lx + halo)];
            for (size_t sk = 0u; sk < start_list.size(); ++sk) {
                if (start_list[sk].walkable == 0u || start_list[sk].merged) continue;
                if (tile.polys.size() >= config_.max_polys_per_tile) break;

                const float ref_y = start_list[sk].y_max;
                const uint8_t ref_area = start_list[sk].area;

                // Expand width along +X
                int32_t rw = 1;
                while (lx + rw < tile.width_cells &&
                       find_mergeable(lx + rw, lz, ref_y, ref_area) >= 0) {
                    ++rw;
                }

                // Expand depth along +Z keeping full width `rw`
                int32_t rd = 1;
                while (lz + rd < tile.depth_cells) {
                    bool row_ok = true;
                    for (int32_t dx = 0; dx < rw; ++dx) {
                        if (find_mergeable(lx + dx, lz + rd, ref_y, ref_area) < 0) {
                            row_ok = false;
                            break;
                        }
                    }
                    if (!row_ok) break;
                    ++rd;
                }

                // Mark cells merged & average exact surface height
                double y_sum = 0.0;
                uint32_t y_cnt = 0u;
                for (int32_t dz = 0; dz < rd; ++dz) {
                    for (int32_t dx = 0; dx < rw; ++dx) {
                        const int32_t mi = find_mergeable(lx + dx, lz + dz, ref_y, ref_area);
                        if (mi >= 0) {
                            WorkSpan& wsp = ext_grid[static_cast<size_t>(lz + dz + halo) * static_cast<size_t>(ext_w) +
                                                     static_cast<size_t>(lx + dx + halo)]
                                                    [static_cast<size_t>(mi)];
                            wsp.merged = true;
                            y_sum += static_cast<double>(wsp.y_max);
                            ++y_cnt;
                        }
                    }
                }

                const float poly_y = (y_cnt > 0u) ? static_cast<float>(y_sum / static_cast<double>(y_cnt)) : ref_y;
                const float x0 = world_min_.x + static_cast<float>(tile.cell_x0 + lx) * config_.cell_size;
                const float x1 = x0 + static_cast<float>(rw) * config_.cell_size;
                const float z0 = world_min_.z + static_cast<float>(tile.cell_z0 + lz) * config_.cell_size;
                const float z1 = z0 + static_cast<float>(rd) * config_.cell_size;

                NavPoly poly{};
                poly.verts[0] = Vec3(x0, poly_y, z0);
                poly.verts[1] = Vec3(x0, poly_y, z1);
                poly.verts[2] = Vec3(x1, poly_y, z1);
                poly.verts[3] = Vec3(x1, poly_y, z0);
                poly.min_x = x0;
                poly.max_x = x1;
                poly.min_z = z0;
                poly.max_z = z1;
                poly.min_y = poly_y;
                poly.max_y = poly_y;
                poly.centroid = Vec3(0.5f * (x0 + x1), poly_y, 0.5f * (z0 + z1));
                poly.area = ref_area;
                poly.flags = kNavFlagWalkable;
                tile.polys.push_back(std::move(poly));
            }
        }
    }
}

void NavMesh::stitch_tile_portals(uint32_t tile_idx) {
    NavTile& tile = tiles_[tile_idx];
    const uint32_t n = static_cast<uint32_t>(tile.polys.size());
    for (uint32_t i = 0u; i < n; ++i) {
        tile.polys[i].portals.clear();
    }

    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = i + 1u; j < n; ++j) {
            NavPoly& pa = tile.polys[i];
            NavPoly& pb = tile.polys[j];
            if (std::abs(pa.centroid.y - pb.centroid.y) > config_.max_climb_height + 1e-4f) {
                continue;
            }
            const NavPolyRef ref_a = make_poly_ref(tile_idx, i);
            const NavPolyRef ref_b = make_poly_ref(tile_idx, j);
            const float portal_y = 0.5f * (pa.centroid.y + pb.centroid.y);

            // Check shared X edge (+X on A == -X on B, or -X on A == +X on B)
            const float z_lo = std::max(pa.min_z, pb.min_z);
            const float z_hi = std::min(pa.max_z, pb.max_z);
            if ((z_hi - z_lo) > kPortalEps) {
                if (std::abs(pa.max_x - pb.min_x) < kPortalEps) {
                    const float x_edge = 0.5f * (pa.max_x + pb.min_x);
                    // A -> B is +X: Left = z_lo, Right = z_hi
                    pa.portals.push_back(NavPortalEdge{ref_b, Vec3(x_edge, portal_y, z_lo), Vec3(x_edge, portal_y, z_hi), 1u});
                    // B -> A is -X: Left = z_hi, Right = z_lo
                    pb.portals.push_back(NavPortalEdge{ref_a, Vec3(x_edge, portal_y, z_hi), Vec3(x_edge, portal_y, z_lo), 0u});
                } else if (std::abs(pa.min_x - pb.max_x) < kPortalEps) {
                    const float x_edge = 0.5f * (pa.min_x + pb.max_x);
                    pa.portals.push_back(NavPortalEdge{ref_b, Vec3(x_edge, portal_y, z_hi), Vec3(x_edge, portal_y, z_lo), 0u});
                    pb.portals.push_back(NavPortalEdge{ref_a, Vec3(x_edge, portal_y, z_lo), Vec3(x_edge, portal_y, z_hi), 1u});
                }
            }

            // Check shared Z edge (+Z on A == -Z on B, or -Z on A == +Z on B)
            const float x_lo = std::max(pa.min_x, pb.min_x);
            const float x_hi = std::min(pa.max_x, pb.max_x);
            if ((x_hi - x_lo) > kPortalEps) {
                if (std::abs(pa.max_z - pb.min_z) < kPortalEps) {
                    const float z_edge = 0.5f * (pa.max_z + pb.min_z);
                    // A -> B is +Z: Left = x_hi, Right = x_lo
                    pa.portals.push_back(NavPortalEdge{ref_b, Vec3(x_hi, portal_y, z_edge), Vec3(x_lo, portal_y, z_edge), 3u});
                    // B -> A is -Z: Left = x_lo, Right = x_hi
                    pb.portals.push_back(NavPortalEdge{ref_a, Vec3(x_lo, portal_y, z_edge), Vec3(x_hi, portal_y, z_edge), 2u});
                } else if (std::abs(pa.min_z - pb.max_z) < kPortalEps) {
                    const float z_edge = 0.5f * (pa.min_z + pb.max_z);
                    pa.portals.push_back(NavPortalEdge{ref_b, Vec3(x_lo, portal_y, z_edge), Vec3(x_hi, portal_y, z_edge), 2u});
                    pb.portals.push_back(NavPortalEdge{ref_a, Vec3(x_hi, portal_y, z_edge), Vec3(x_lo, portal_y, z_edge), 3u});
                }
            }
        }
    }
}

void NavMesh::stitch_tile_pair(uint32_t tile_a_idx, uint32_t tile_b_idx, uint8_t side_from_a) {
    NavTile& ta = tiles_[tile_a_idx];
    NavTile& tb = tiles_[tile_b_idx];

    for (uint32_t ia = 0u; ia < static_cast<uint32_t>(ta.polys.size()); ++ia) {
        NavPoly& pa = ta.polys[ia];
        // Quick boundary cull on A
        if (side_from_a == 1u && std::abs(pa.max_x - ta.bounds_max.x) > kPortalEps) continue;
        if (side_from_a == 0u && std::abs(pa.min_x - ta.bounds_min.x) > kPortalEps) continue;
        if (side_from_a == 3u && std::abs(pa.max_z - ta.bounds_max.z) > kPortalEps) continue;
        if (side_from_a == 2u && std::abs(pa.min_z - ta.bounds_min.z) > kPortalEps) continue;

        const NavPolyRef ref_a = make_poly_ref(tile_a_idx, ia);
        for (uint32_t ib = 0u; ib < static_cast<uint32_t>(tb.polys.size()); ++ib) {
            NavPoly& pb = tb.polys[ib];
            if (std::abs(pa.centroid.y - pb.centroid.y) > config_.max_climb_height + 1e-4f) {
                continue;
            }
            const NavPolyRef ref_b = make_poly_ref(tile_b_idx, ib);
            const float portal_y = 0.5f * (pa.centroid.y + pb.centroid.y);

            if (side_from_a == 1u && std::abs(pa.max_x - pb.min_x) < kPortalEps) {
                const float z_lo = std::max(pa.min_z, pb.min_z);
                const float z_hi = std::min(pa.max_z, pb.max_z);
                if ((z_hi - z_lo) > kPortalEps) {
                    const float xe = 0.5f * (pa.max_x + pb.min_x);
                    pa.portals.push_back(NavPortalEdge{ref_b, Vec3(xe, portal_y, z_lo), Vec3(xe, portal_y, z_hi), 1u});
                    pb.portals.push_back(NavPortalEdge{ref_a, Vec3(xe, portal_y, z_hi), Vec3(xe, portal_y, z_lo), 0u});
                }
            } else if (side_from_a == 0u && std::abs(pa.min_x - pb.max_x) < kPortalEps) {
                const float z_lo = std::max(pa.min_z, pb.min_z);
                const float z_hi = std::min(pa.max_z, pb.max_z);
                if ((z_hi - z_lo) > kPortalEps) {
                    const float xe = 0.5f * (pa.min_x + pb.max_x);
                    pa.portals.push_back(NavPortalEdge{ref_b, Vec3(xe, portal_y, z_hi), Vec3(xe, portal_y, z_lo), 0u});
                    pb.portals.push_back(NavPortalEdge{ref_a, Vec3(xe, portal_y, z_lo), Vec3(xe, portal_y, z_hi), 1u});
                }
            } else if (side_from_a == 3u && std::abs(pa.max_z - pb.min_z) < kPortalEps) {
                const float x_lo = std::max(pa.min_x, pb.min_x);
                const float x_hi = std::min(pa.max_x, pb.max_x);
                if ((x_hi - x_lo) > kPortalEps) {
                    const float ze = 0.5f * (pa.max_z + pb.min_z);
                    pa.portals.push_back(NavPortalEdge{ref_b, Vec3(x_hi, portal_y, ze), Vec3(x_lo, portal_y, ze), 3u});
                    pb.portals.push_back(NavPortalEdge{ref_a, Vec3(x_lo, portal_y, ze), Vec3(x_hi, portal_y, ze), 2u});
                }
            } else if (side_from_a == 2u && std::abs(pa.min_z - pb.max_z) < kPortalEps) {
                const float x_lo = std::max(pa.min_x, pb.min_x);
                const float x_hi = std::min(pa.max_x, pb.max_x);
                if ((x_hi - x_lo) > kPortalEps) {
                    const float ze = 0.5f * (pa.min_z + pb.max_z);
                    pa.portals.push_back(NavPortalEdge{ref_b, Vec3(x_lo, portal_y, ze), Vec3(x_hi, portal_y, ze), 2u});
                    pb.portals.push_back(NavPortalEdge{ref_a, Vec3(x_hi, portal_y, ze), Vec3(x_lo, portal_y, ze), 3u});
                }
            }
        }
    }
}

void NavMesh::rebind_off_mesh_links() noexcept {
    for (OffMeshLink& link : off_mesh_links_) {
        const float r = std::max(link.radius, config_.cell_size * 1.5f);
        const Vec3 ext(r, std::max(config_.max_climb_height + 1.0f, 1.5f), r);
        const NavPolyPoint sp = find_nearest_poly_navspace(link.start, ext);
        const NavPolyPoint ep = find_nearest_poly_navspace(link.end, ext);
        link.start_poly = sp.valid ? sp.ref : kInvalidNavPoly;
        link.end_poly = ep.valid ? ep.ref : kInvalidNavPoly;
    }
}

uint32_t NavMesh::add_off_mesh_link(const OffMeshLink& link) {
    OffMeshLink copy = link;
    copy.id = next_link_id_++;
    if (copy.cost_multiplier <= 0.0f) {
        copy.cost_multiplier = 1.0f;
    }
    if (copy.radius <= 0.0f) {
        copy.radius = std::max(config_.agent_radius * 1.5f, 0.5f);
    }
    off_mesh_links_.push_back(copy);
    if (built_) {
        rebind_off_mesh_links();
        ++version_;
    }
    return copy.id;
}

Status NavMesh::remove_off_mesh_link(uint32_t link_id) {
    const auto it = std::find_if(off_mesh_links_.begin(), off_mesh_links_.end(),
                                 [link_id](const OffMeshLink& l) { return l.id == link_id; });
    if (it == off_mesh_links_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "OffMeshLink not found"));
    }
    off_mesh_links_.erase(it);
    ++version_;
    return {};
}

Status NavMesh::set_off_mesh_link_enabled(uint32_t link_id, bool enabled) {
    for (OffMeshLink& l : off_mesh_links_) {
        if (l.id == link_id) {
            l.enabled = enabled;
            ++version_;
            return {};
        }
    }
    return std::unexpected(make_error(ErrorCode::NotFound, "OffMeshLink not found"));
}

void NavMesh::set_active_obstacles(const detail::NavVector<NavObstacleVolume>& obstacles) {
    active_obstacles_ = obstacles;
}

uint32_t NavMesh::rebuild_tiles_in_bounds(Vec3 min_b, Vec3 max_b) {
    if (!built_ || tiles_.empty()) {
        return 0u;
    }
    if (max_b.y < world_min_.y - config_.agent_height || min_b.y > world_max_.y + config_.agent_height) {
        return 0u;
    }
    const float tile_span = static_cast<float>(config_.tile_size_cells) * config_.cell_size;
    const float pad = config_.agent_radius + config_.cell_size * 2.0f;
    const int32_t raw_tx0 = static_cast<int32_t>(std::floor((min_b.x - pad - world_min_.x) / tile_span));
    const int32_t raw_tx1 = static_cast<int32_t>(std::floor((max_b.x + pad - world_min_.x) / tile_span));
    const int32_t raw_tz0 = static_cast<int32_t>(std::floor((min_b.z - pad - world_min_.z) / tile_span));
    const int32_t raw_tz1 = static_cast<int32_t>(std::floor((max_b.z + pad - world_min_.z) / tile_span));
    if (raw_tx1 < 0 || raw_tx0 >= tiles_x_ || raw_tz1 < 0 || raw_tz0 >= tiles_z_) {
        return 0u;
    }
    const int32_t tx0 = std::clamp(raw_tx0, 0, tiles_x_ - 1);
    const int32_t tx1 = std::clamp(raw_tx1, 0, tiles_x_ - 1);
    const int32_t tz0 = std::clamp(raw_tz0, 0, tiles_z_ - 1);
    const int32_t tz1 = std::clamp(raw_tz1, 0, tiles_z_ - 1);

    std::vector<uint8_t> dirty_mask(tiles_.size(), 0u);
    std::vector<uint32_t> dirty_list;
    for (int32_t tz = tz0; tz <= tz1; ++tz) {
        for (int32_t tx = tx0; tx <= tx1; ++tx) {
            const uint32_t ti = static_cast<uint32_t>(tz * tiles_x_ + tx);
            dirty_mask[ti] = 1u;
            dirty_list.push_back(ti);
        }
    }
    if (dirty_list.empty()) {
        return 0u;
    }

    // 1. Rebuild polygons & intra-tile portals for dirty tiles only
    for (uint32_t ti : dirty_list) {
        build_tile_polys(ti);
        stitch_tile_portals(ti);
    }

    // 2. Strip stale incoming portals on non-dirty neighbor tiles that pointed into a dirty tile
    constexpr int32_t kDx[4] = {-1, 1, 0, 0};
    constexpr int32_t kDz[4] = {0, 0, -1, 1};
    std::vector<uint8_t> cleaned_neighbor(tiles_.size(), 0u);
    for (uint32_t ti : dirty_list) {
        const NavTile& t = tiles_[ti];
        for (int d = 0; d < 4; ++d) {
            const int32_t nti = find_tile_index(t.tx + kDx[d], t.tz + kDz[d]);
            if (nti < 0 || dirty_mask[static_cast<size_t>(nti)] != 0u || cleaned_neighbor[static_cast<size_t>(nti)] != 0u) {
                continue;
            }
            cleaned_neighbor[static_cast<size_t>(nti)] = 1u;
            NavTile& nt = tiles_[static_cast<size_t>(nti)];
            for (NavPoly& poly : nt.polys) {
                std::erase_if(poly.portals, [&](const NavPortalEdge& pe) {
                    const uint32_t nb_tile = poly_ref_tile(pe.neighbor);
                    return nb_tile < dirty_mask.size() && dirty_mask[nb_tile] != 0u;
                });
            }
        }
    }

    // 3. Re-stitch every boundary edge touching at least one dirty tile (avoiding duplicates)
    for (uint32_t ti : dirty_list) {
        const NavTile& t = tiles_[ti];
        // +X neighbor
        if (const int32_t nx = find_tile_index(t.tx + 1, t.tz); nx >= 0) {
            stitch_tile_pair(ti, static_cast<uint32_t>(nx), 1u);
        }
        // -X neighbor (only if neighbor is NOT dirty, otherwise neighbor's +X pass stitches it)
        if (const int32_t px = find_tile_index(t.tx - 1, t.tz); px >= 0 && dirty_mask[static_cast<size_t>(px)] == 0u) {
            stitch_tile_pair(static_cast<uint32_t>(px), ti, 1u);
        }
        // +Z neighbor
        if (const int32_t nz = find_tile_index(t.tx, t.tz + 1); nz >= 0) {
            stitch_tile_pair(ti, static_cast<uint32_t>(nz), 3u);
        }
        // -Z neighbor (only if neighbor is NOT dirty)
        if (const int32_t pz = find_tile_index(t.tx, t.tz - 1); pz >= 0 && dirty_mask[static_cast<size_t>(pz)] == 0u) {
            stitch_tile_pair(static_cast<uint32_t>(pz), ti, 3u);
        }
    }

    rebind_off_mesh_links();
    ++version_;
    return static_cast<uint32_t>(dirty_list.size());
}

NavPolyPoint NavMesh::find_nearest_poly_navspace(Vec3 pos, Vec3 half_extents) const noexcept {
    NavPolyPoint best{};
    if (!built_ || tiles_.empty()) {
        return best;
    }

    const float tile_span = static_cast<float>(config_.tile_size_cells) * config_.cell_size;
    const int32_t tx0 = std::clamp(static_cast<int32_t>(std::floor((pos.x - half_extents.x - world_min_.x) / tile_span)), 0, tiles_x_ - 1);
    const int32_t tx1 = std::clamp(static_cast<int32_t>(std::floor((pos.x + half_extents.x - world_min_.x) / tile_span)), 0, tiles_x_ - 1);
    const int32_t tz0 = std::clamp(static_cast<int32_t>(std::floor((pos.z - half_extents.z - world_min_.z) / tile_span)), 0, tiles_z_ - 1);
    const int32_t tz1 = std::clamp(static_cast<int32_t>(std::floor((pos.z + half_extents.z - world_min_.z) / tile_span)), 0, tiles_z_ - 1);

    float best_score = std::numeric_limits<float>::max();
    for (int32_t tz = tz0; tz <= tz1; ++tz) {
        for (int32_t tx = tx0; tx <= tx1; ++tx) {
            const uint32_t ti = static_cast<uint32_t>(tz * tiles_x_ + tx);
            const NavTile& tile = tiles_[ti];
            for (uint32_t pi = 0u; pi < static_cast<uint32_t>(tile.polys.size()); ++pi) {
                const NavPoly& poly = tile.polys[pi];
                if (poly.max_x < pos.x - half_extents.x || poly.min_x > pos.x + half_extents.x ||
                    poly.max_z < pos.z - half_extents.z || poly.min_z > pos.z + half_extents.z) {
                    continue;
                }
                const Vec3 cp = poly.closest_point(pos);
                const float dx = cp.x - pos.x;
                const float dy = cp.y - pos.y;
                const float dz = cp.z - pos.z;
                if (std::abs(dx) > half_extents.x + 1e-4f ||
                    std::abs(dy) > half_extents.y + 1e-4f ||
                    std::abs(dz) > half_extents.z + 1e-4f) {
                    continue;
                }
                // Strongly prefer XZ containment on the closest vertical layer
                const float xz_sq = dx * dx + dz * dz;
                const float score = xz_sq + dy * dy * (xz_sq <= 1e-6f ? 0.5f : 1.0f);
                if (score < best_score) {
                    best_score = score;
                    best.ref = make_poly_ref(ti, pi);
                    best.point = cp;
                    best.valid = true;
                }
            }
        }
    }
    return best;
}

NavPolyPoint NavMesh::find_nearest_poly(Vec3 pos, Vec3 half_extents) const noexcept {
    const Vec3 off = query_origin_offset();
    NavPolyPoint best = find_nearest_poly_navspace(pos + off, half_extents);
    if (best.valid) {
        best.point -= off;
    }
    return best;
}

bool NavMesh::sample_height(Vec3 pos, float& out_y, float max_vertical_dist) const noexcept {
    const Vec3 off = query_origin_offset();
    const Vec3 nav_pos = pos + off;
    const NavPolyPoint pt = find_nearest_poly_navspace(
        nav_pos, Vec3(config_.cell_size * 0.5f, max_vertical_dist, config_.cell_size * 0.5f));
    if (!pt.valid) return false;
    const NavPoly* poly = get_poly(pt.ref);
    if (!poly || !poly->contains_xz(nav_pos.x, nav_pos.z, 1e-3f)) {
        return false;
    }
    const float nav_y = poly->sample_y(nav_pos.x, nav_pos.z);
    if (std::abs(nav_y - nav_pos.y) > max_vertical_dist) {
        return false;
    }
    out_y = nav_y - off.y;
    return true;
}

bool NavMesh::is_point_walkable(Vec3 pos, float vertical_tolerance) const noexcept {
    float y = 0.0f;
    return sample_height(pos, y, vertical_tolerance);
}

const NavPoly* NavMesh::get_poly(NavPolyRef ref) const noexcept {
    if (ref == kInvalidNavPoly) return nullptr;
    const uint32_t ti = poly_ref_tile(ref);
    const uint32_t pi = poly_ref_index(ref);
    if (ti >= tiles_.size()) return nullptr;
    const NavTile& t = tiles_[ti];
    if (pi >= t.polys.size()) return nullptr;
    return &t.polys[pi];
}

Status NavMesh::set_poly_area(NavPolyRef ref, uint8_t area) noexcept {
    if (ref == kInvalidNavPoly || area >= kNavAreaMax) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid NavPolyRef or area index"));
    }
    const uint32_t ti = poly_ref_tile(ref);
    const uint32_t pi = poly_ref_index(ref);
    if (ti >= tiles_.size() || pi >= tiles_[ti].polys.size()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "NavPolyRef not found"));
    }
    tiles_[ti].polys[pi].area = area;
    ++version_;
    return {};
}

Status NavMesh::set_poly_flags(NavPolyRef ref, uint32_t flags) noexcept {
    if (ref == kInvalidNavPoly) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid NavPolyRef"));
    }
    const uint32_t ti = poly_ref_tile(ref);
    const uint32_t pi = poly_ref_index(ref);
    if (ti >= tiles_.size() || pi >= tiles_[ti].polys.size()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "NavPolyRef not found"));
    }
    tiles_[ti].polys[pi].flags = flags;
    ++version_;
    return {};
}

uint32_t NavMesh::total_poly_count() const noexcept {
    uint32_t sum = 0u;
    for (const NavTile& t : tiles_) {
        sum += static_cast<uint32_t>(t.polys.size());
    }
    return sum;
}

// --- Binary .stnav Serialization ---

Status NavMesh::save_binary(const std::filesystem::path& path) const {
    if (!built_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cannot save unbuilt NavMesh"));
    }

    std::vector<uint8_t> payload;
    write_pod(payload, config_);
    write_pod(payload, world_min_);
    write_pod(payload, world_max_);
    write_pod(payload, grid_w_);
    write_pod(payload, grid_d_);
    write_pod(payload, tiles_x_);
    write_pod(payload, tiles_z_);
    write_pod(payload, next_link_id_);

    const uint32_t num_tiles = static_cast<uint32_t>(tiles_.size());
    write_pod(payload, num_tiles);
    for (const NavTile& tile : tiles_) {
        write_pod(payload, tile.tx);
        write_pod(payload, tile.tz);
        write_pod(payload, tile.cell_x0);
        write_pod(payload, tile.cell_z0);
        write_pod(payload, tile.width_cells);
        write_pod(payload, tile.depth_cells);
        write_pod(payload, tile.bounds_min);
        write_pod(payload, tile.bounds_max);

        const uint32_t num_polys = static_cast<uint32_t>(tile.polys.size());
        write_pod(payload, num_polys);
        for (const NavPoly& poly : tile.polys) {
            write_bytes(payload, poly.verts, sizeof(poly.verts));
            write_pod(payload, poly.centroid);
            write_pod(payload, poly.min_x);
            write_pod(payload, poly.max_x);
            write_pod(payload, poly.min_z);
            write_pod(payload, poly.max_z);
            write_pod(payload, poly.min_y);
            write_pod(payload, poly.max_y);
            write_pod(payload, poly.area);
            write_pod(payload, poly.flags);
            const uint32_t num_portals = static_cast<uint32_t>(poly.portals.size());
            write_pod(payload, num_portals);
            for (const NavPortalEdge& pe : poly.portals) {
                write_pod(payload, pe);
            }
        }

        const uint32_t num_spans = static_cast<uint32_t>(tile.base_spans.size());
        write_pod(payload, num_spans);
        if (num_spans > 0u) {
            write_bytes(payload, tile.base_spans.data(), num_spans * sizeof(NavSpan));
        }
        const uint32_t num_cells = static_cast<uint32_t>(tile.cell_span_offset.size());
        write_pod(payload, num_cells);
        if (num_cells > 0u) {
            write_bytes(payload, tile.cell_span_offset.data(), num_cells * sizeof(uint32_t));
            write_bytes(payload, tile.cell_span_count.data(), num_cells * sizeof(uint32_t));
        }
    }

    const uint32_t num_links = static_cast<uint32_t>(off_mesh_links_.size());
    write_pod(payload, num_links);
    for (const OffMeshLink& link : off_mesh_links_) {
        write_pod(payload, link);
    }

    const uint64_t checksum = hash_bytes(payload.data(), payload.size());
    std::vector<uint8_t> file_bytes;
    file_bytes.reserve(24u + payload.size());
    write_bytes(file_bytes, kStNavMagic, 4u);
    write_pod(file_bytes, kStNavVersion);
    const uint64_t payload_size = static_cast<uint64_t>(payload.size());
    write_pod(file_bytes, payload_size);
    write_pod(file_bytes, checksum);
    write_bytes(file_bytes, payload.data(), payload.size());

    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    const std::filesystem::path tmp_path = path.string() + ".tmp." + std::to_string(core::os_pid());
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to open navmesh temp file: " + tmp_path.string()));
        }
        ofs.write(reinterpret_cast<const char*>(file_bytes.data()), static_cast<std::streamsize>(file_bytes.size()));
        ofs.flush();
        if (!ofs.good()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed writing navmesh temp file: " + tmp_path.string()));
        }
    }
    return core::os_atomic_replace_file(tmp_path, path);
}

Status NavMesh::load_binary(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Failed to open navmesh file: " + path.string()));
    }
    const std::vector<uint8_t> file_bytes((std::istreambuf_iterator<char>(ifs)),
                                          std::istreambuf_iterator<char>());
    if (file_bytes.size() < 24u) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated .stnav file header"));
    }
    if (std::memcmp(file_bytes.data(), kStNavMagic, 4u) != 0) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stnav magic"));
    }

    size_t cursor = 4u;
    uint32_t ver = 0u;
    uint64_t payload_size = 0ULL;
    uint64_t expected_hash = 0ULL;
    if (!read_pod(file_bytes.data(), file_bytes.size(), cursor, ver) ||
        !read_pod(file_bytes.data(), file_bytes.size(), cursor, payload_size) ||
        !read_pod(file_bytes.data(), file_bytes.size(), cursor, expected_hash)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav header"));
    }
    if (ver != kStNavVersion) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Unsupported .stnav version"));
    }
    if (payload_size != static_cast<uint64_t>(file_bytes.size() - cursor)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated or mismatched .stnav payload length"));
    }
    const uint64_t actual_hash = hash_bytes(file_bytes.data() + cursor, static_cast<size_t>(payload_size));
    if (actual_hash != expected_hash) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Checksum mismatch in .stnav file"));
    }

    // Parse into a temporary NavMesh so corrupt inputs never clobber live state
    NavMesh loaded;
    const uint8_t* p = file_bytes.data() + cursor;
    const size_t n = static_cast<size_t>(payload_size);
    size_t c = 0u;

    uint32_t num_tiles = 0u;
    if (!read_pod(p, n, c, loaded.config_) ||
        !read_pod(p, n, c, loaded.world_min_) ||
        !read_pod(p, n, c, loaded.world_max_) ||
        !read_pod(p, n, c, loaded.grid_w_) ||
        !read_pod(p, n, c, loaded.grid_d_) ||
        !read_pod(p, n, c, loaded.tiles_x_) ||
        !read_pod(p, n, c, loaded.tiles_z_) ||
        !read_pod(p, n, c, loaded.next_link_id_) ||
        !read_pod(p, n, c, num_tiles)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav metadata"));
    }
    if (auto cfg_st = validate_navmesh_config(loaded.config_); !cfg_st) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stnav config: " + cfg_st.error().message));
    }
    if (!is_finite_vec3(loaded.world_min_) || !is_finite_vec3(loaded.world_max_) ||
        loaded.world_max_.x <= loaded.world_min_.x || loaded.world_max_.z <= loaded.world_min_.z) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stnav world bounds"));
    }
    if (loaded.grid_w_ <= 0 || loaded.grid_d_ <= 0 ||
        static_cast<int64_t>(loaded.grid_w_) * static_cast<int64_t>(loaded.grid_d_) > 4000000LL ||
        loaded.tiles_x_ <= 0 || loaded.tiles_z_ <= 0) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stnav grid dimensions"));
    }
    const int32_t expected_tx = (loaded.grid_w_ + loaded.config_.tile_size_cells - 1) / loaded.config_.tile_size_cells;
    const int32_t expected_tz = (loaded.grid_d_ + loaded.config_.tile_size_cells - 1) / loaded.config_.tile_size_cells;
    if (loaded.tiles_x_ != expected_tx || loaded.tiles_z_ != expected_tz ||
        static_cast<uint64_t>(num_tiles) != static_cast<uint64_t>(loaded.tiles_x_) * static_cast<uint64_t>(loaded.tiles_z_)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stnav tile grid dimensions"));
    }

    loaded.tiles_.resize(num_tiles);
    for (uint32_t ti = 0u; ti < num_tiles; ++ti) {
        NavTile& tile = loaded.tiles_[ti];
        uint32_t num_polys = 0u;
        if (!read_pod(p, n, c, tile.tx) ||
            !read_pod(p, n, c, tile.tz) ||
            !read_pod(p, n, c, tile.cell_x0) ||
            !read_pod(p, n, c, tile.cell_z0) ||
            !read_pod(p, n, c, tile.width_cells) ||
            !read_pod(p, n, c, tile.depth_cells) ||
            !read_pod(p, n, c, tile.bounds_min) ||
            !read_pod(p, n, c, tile.bounds_max) ||
            !read_pod(p, n, c, num_polys)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav tile header"));
        }
        if (tile.tx < 0 || tile.tx >= loaded.tiles_x_ || tile.tz < 0 || tile.tz >= loaded.tiles_z_ ||
            tile.width_cells <= 0 || tile.width_cells > loaded.config_.tile_size_cells ||
            tile.depth_cells <= 0 || tile.depth_cells > loaded.config_.tile_size_cells ||
            tile.cell_x0 < 0 || tile.cell_z0 < 0 ||
            tile.cell_x0 + tile.width_cells > loaded.grid_w_ ||
            tile.cell_z0 + tile.depth_cells > loaded.grid_d_) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stnav tile cell dimensions"));
        }
        if (num_polys > 100000u) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Excessive polygon count in .stnav tile"));
        }
        tile.polys.resize(num_polys);
        for (uint32_t pi = 0u; pi < num_polys; ++pi) {
            NavPoly& poly = tile.polys[pi];
            uint32_t num_portals = 0u;
            if (sizeof(poly.verts) > n - c) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav polygon vertices"));
            }
            std::memcpy(poly.verts, p + c, sizeof(poly.verts));
            c += sizeof(poly.verts);
            if (!read_pod(p, n, c, poly.centroid) ||
                !read_pod(p, n, c, poly.min_x) ||
                !read_pod(p, n, c, poly.max_x) ||
                !read_pod(p, n, c, poly.min_z) ||
                !read_pod(p, n, c, poly.max_z) ||
                !read_pod(p, n, c, poly.min_y) ||
                !read_pod(p, n, c, poly.max_y) ||
                !read_pod(p, n, c, poly.area) ||
                !read_pod(p, n, c, poly.flags) ||
                !read_pod(p, n, c, num_portals)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav polygon record"));
            }
            if (poly.area >= kNavAreaMax || !is_finite_vec3(poly.centroid)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stnav polygon fields"));
            }
            if (num_portals > 65536u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Excessive portal count in .stnav"));
            }
            poly.portals.resize(num_portals);
            for (uint32_t ki = 0u; ki < num_portals; ++ki) {
                if (!read_pod(p, n, c, poly.portals[ki])) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav portal record"));
                }
            }
        }

        uint32_t num_spans = 0u;
        if (!read_pod(p, n, c, num_spans)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav span count"));
        }
        size_t span_bytes = 0u;
        if (!core::checked_mul<size_t>(num_spans, sizeof(NavSpan), span_bytes) || span_bytes > n - c) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav base spans"));
        }
        tile.base_spans.resize(num_spans);
        if (span_bytes > 0u) {
            std::memcpy(tile.base_spans.data(), p + c, span_bytes);
            c += span_bytes;
        }

        uint32_t num_cells = 0u;
        if (!read_pod(p, n, c, num_cells)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav cell table count"));
        }
        const uint64_t expected_cells = static_cast<uint64_t>(tile.width_cells) * static_cast<uint64_t>(tile.depth_cells);
        if (static_cast<uint64_t>(num_cells) != expected_cells) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Mismatched .stnav cell table count"));
        }
        size_t cell_bytes = 0u;
        if (!core::checked_mul<size_t>(num_cells, sizeof(uint32_t), cell_bytes) ||
            cell_bytes > n - c || cell_bytes > (n - c) - cell_bytes) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav cell offset/count arrays"));
        }
        tile.cell_span_offset.resize(num_cells);
        tile.cell_span_count.resize(num_cells);
        if (cell_bytes > 0u) {
            std::memcpy(tile.cell_span_offset.data(), p + c, cell_bytes);
            c += cell_bytes;
            std::memcpy(tile.cell_span_count.data(), p + c, cell_bytes);
            c += cell_bytes;
        }
        for (uint32_t ci = 0u; ci < num_cells; ++ci) {
            if (tile.cell_span_offset[ci] > tile.base_spans.size() ||
                tile.cell_span_count[ci] > tile.base_spans.size() - tile.cell_span_offset[ci]) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Out-of-bounds .stnav cell span range"));
            }
        }
    }

    // Validate all portal references across loaded tiles
    for (const NavTile& tile : loaded.tiles_) {
        for (const NavPoly& poly : tile.polys) {
            for (const NavPortalEdge& pe : poly.portals) {
                const uint32_t nt = poly_ref_tile(pe.neighbor);
                const uint32_t np = poly_ref_index(pe.neighbor);
                if (nt >= loaded.tiles_.size() || np >= loaded.tiles_[nt].polys.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Out-of-bounds .stnav portal reference"));
                }
            }
        }
    }

    uint32_t num_links = 0u;
    if (!read_pod(p, n, c, num_links) || num_links > 65536u) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav off-mesh link count"));
    }
    loaded.off_mesh_links_.resize(num_links);
    for (uint32_t li = 0u; li < num_links; ++li) {
        if (!read_pod(p, n, c, loaded.off_mesh_links_[li])) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stnav off-mesh link record"));
        }
    }

    loaded.built_ = true;
    loaded.version_ = version_ + 1ULL;
    *this = std::move(loaded);
    return {};
}

// --- JSON Serialization ---

scene::JsonValue NavMesh::to_json() const {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("format", "stnav");
    root.set("version", static_cast<uint64_t>(kStNavVersion));

    scene::JsonValue cfg_j = scene::JsonValue::make_object();
    cfg_j.set("cell_size", static_cast<double>(config_.cell_size));
    cfg_j.set("cell_height", static_cast<double>(config_.cell_height));
    cfg_j.set("agent_radius", static_cast<double>(config_.agent_radius));
    cfg_j.set("agent_height", static_cast<double>(config_.agent_height));
    cfg_j.set("max_slope_deg", static_cast<double>(config_.max_slope_deg));
    cfg_j.set("max_climb_height", static_cast<double>(config_.max_climb_height));
    cfg_j.set("tile_size_cells", static_cast<int64_t>(config_.tile_size_cells));
    root.set("config", std::move(cfg_j));

    root.set("bounds_min", vec3_to_json(world_min_));
    root.set("bounds_max", vec3_to_json(world_max_));
    root.set("grid_w", static_cast<int64_t>(grid_w_));
    root.set("grid_d", static_cast<int64_t>(grid_d_));
    root.set("tiles_x", static_cast<int64_t>(tiles_x_));
    root.set("tiles_z", static_cast<int64_t>(tiles_z_));

    scene::JsonValue tiles_arr = scene::JsonValue::make_array();
    for (const NavTile& tile : tiles_) {
        scene::JsonValue tj = scene::JsonValue::make_object();
        tj.set("tx", static_cast<int64_t>(tile.tx));
        tj.set("tz", static_cast<int64_t>(tile.tz));
        tj.set("cell_x0", static_cast<int64_t>(tile.cell_x0));
        tj.set("cell_z0", static_cast<int64_t>(tile.cell_z0));
        tj.set("width_cells", static_cast<int64_t>(tile.width_cells));
        tj.set("depth_cells", static_cast<int64_t>(tile.depth_cells));
        tj.set("bounds_min", vec3_to_json(tile.bounds_min));
        tj.set("bounds_max", vec3_to_json(tile.bounds_max));

        scene::JsonValue polys_arr = scene::JsonValue::make_array();
        for (const NavPoly& poly : tile.polys) {
            scene::JsonValue pj = scene::JsonValue::make_object();
            scene::JsonValue va = scene::JsonValue::make_array();
            for (int vi = 0; vi < 4; ++vi) {
                va.push_back(vec3_to_json(poly.verts[vi]));
            }
            pj.set("verts", std::move(va));
            pj.set("area", static_cast<uint64_t>(poly.area));
            pj.set("flags", static_cast<uint64_t>(poly.flags));

            scene::JsonValue pa = scene::JsonValue::make_array();
            for (const NavPortalEdge& pe : poly.portals) {
                scene::JsonValue pej = scene::JsonValue::make_object();
                pej.set("neighbor_tile", static_cast<uint64_t>(poly_ref_tile(pe.neighbor)));
                pej.set("neighbor_poly", static_cast<uint64_t>(poly_ref_index(pe.neighbor)));
                pej.set("left", vec3_to_json(pe.left));
                pej.set("right", vec3_to_json(pe.right));
                pej.set("side", static_cast<uint64_t>(pe.side));
                pa.push_back(std::move(pej));
            }
            pj.set("portals", std::move(pa));
            polys_arr.push_back(std::move(pj));
        }
        tj.set("polys", std::move(polys_arr));
        tiles_arr.push_back(std::move(tj));
    }
    root.set("tiles", std::move(tiles_arr));

    scene::JsonValue links_arr = scene::JsonValue::make_array();
    for (const OffMeshLink& link : off_mesh_links_) {
        scene::JsonValue lj = scene::JsonValue::make_object();
        lj.set("id", static_cast<uint64_t>(link.id));
        lj.set("start", vec3_to_json(link.start));
        lj.set("end", vec3_to_json(link.end));
        lj.set("radius", static_cast<double>(link.radius));
        lj.set("cost_multiplier", static_cast<double>(link.cost_multiplier));
        lj.set("area", static_cast<uint64_t>(link.area));
        lj.set("flags", static_cast<uint64_t>(link.flags));
        lj.set("bidirectional", link.bidirectional);
        lj.set("enabled", link.enabled);
        links_arr.push_back(std::move(lj));
    }
    root.set("off_mesh_links", std::move(links_arr));
    return root;
}

Status NavMesh::from_json(const scene::JsonValue& json) {
    if (!json.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "NavMesh JSON root must be an object"));
    }
    const auto* fmt = json.find("format");
    if (!fmt || !fmt->is_string() || fmt->string_val != "stnav") {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid NavMesh JSON format field"));
    }

    NavMesh loaded;
    if (const auto* cfg_j = json.find("config"); cfg_j && cfg_j->is_object()) {
        if (const auto* v = cfg_j->find("cell_size"); v && v->is_number()) loaded.config_.cell_size = static_cast<float>(v->number_val);
        if (const auto* v = cfg_j->find("cell_height"); v && v->is_number()) loaded.config_.cell_height = static_cast<float>(v->number_val);
        if (const auto* v = cfg_j->find("agent_radius"); v && v->is_number()) loaded.config_.agent_radius = static_cast<float>(v->number_val);
        if (const auto* v = cfg_j->find("agent_height"); v && v->is_number()) loaded.config_.agent_height = static_cast<float>(v->number_val);
        if (const auto* v = cfg_j->find("max_slope_deg"); v && v->is_number()) loaded.config_.max_slope_deg = static_cast<float>(v->number_val);
        if (const auto* v = cfg_j->find("max_climb_height"); v && v->is_number()) loaded.config_.max_climb_height = static_cast<float>(v->number_val);
        if (const auto* v = cfg_j->find("tile_size_cells"); v && v->is_number()) loaded.config_.tile_size_cells = static_cast<int32_t>(v->number_val);
    }

    if (auto cfg_st = validate_navmesh_config(loaded.config_); !cfg_st) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid NavMesh JSON config: " + cfg_st.error().message));
    }

    if (!read_vec3_json(json.find("bounds_min"), loaded.world_min_) ||
        !read_vec3_json(json.find("bounds_max"), loaded.world_max_) ||
        !is_finite_vec3(loaded.world_min_) || !is_finite_vec3(loaded.world_max_) ||
        loaded.world_max_.x <= loaded.world_min_.x || loaded.world_max_.z <= loaded.world_min_.z) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid or missing bounds_min/bounds_max in NavMesh JSON"));
    }
    if (const auto* v = json.find("grid_w"); v && v->is_number()) loaded.grid_w_ = static_cast<int32_t>(v->number_val);
    if (const auto* v = json.find("grid_d"); v && v->is_number()) loaded.grid_d_ = static_cast<int32_t>(v->number_val);
    if (const auto* v = json.find("tiles_x"); v && v->is_number()) loaded.tiles_x_ = static_cast<int32_t>(v->number_val);
    if (const auto* v = json.find("tiles_z"); v && v->is_number()) loaded.tiles_z_ = static_cast<int32_t>(v->number_val);

    if (loaded.grid_w_ <= 0 || loaded.grid_d_ <= 0 ||
        static_cast<int64_t>(loaded.grid_w_) * static_cast<int64_t>(loaded.grid_d_) > 4000000LL ||
        loaded.tiles_x_ <= 0 || loaded.tiles_z_ <= 0) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid grid/tile dimensions in NavMesh JSON"));
    }

    const auto* tiles_arr = json.find("tiles");
    if (!tiles_arr || !tiles_arr->is_array()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing tiles array in NavMesh JSON"));
    }
    const int64_t expected_tile_count = static_cast<int64_t>(loaded.tiles_x_) * static_cast<int64_t>(loaded.tiles_z_);
    if (static_cast<int64_t>(tiles_arr->array_val.size()) != expected_tile_count) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Mismatched tiles array size vs tiles_x * tiles_z in NavMesh JSON"));
    }
    loaded.tiles_.resize(tiles_arr->array_val.size());
    for (size_t ti = 0u; ti < tiles_arr->array_val.size(); ++ti) {
        const auto& tj = tiles_arr->array_val[ti];
        if (!tj.is_object()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "NavMesh JSON tile entry must be an object"));
        }
        NavTile& tile = loaded.tiles_[ti];
        if (const auto* v = tj.find("tx"); v && v->is_number()) tile.tx = static_cast<int32_t>(v->number_val);
        if (const auto* v = tj.find("tz"); v && v->is_number()) tile.tz = static_cast<int32_t>(v->number_val);
        if (const auto* v = tj.find("cell_x0"); v && v->is_number()) tile.cell_x0 = static_cast<int32_t>(v->number_val);
        if (const auto* v = tj.find("cell_z0"); v && v->is_number()) tile.cell_z0 = static_cast<int32_t>(v->number_val);
        if (const auto* v = tj.find("width_cells"); v && v->is_number()) tile.width_cells = static_cast<int32_t>(v->number_val);
        if (const auto* v = tj.find("depth_cells"); v && v->is_number()) tile.depth_cells = static_cast<int32_t>(v->number_val);
        if (tile.tx < 0 || tile.tx >= loaded.tiles_x_ || tile.tz < 0 || tile.tz >= loaded.tiles_z_ ||
            tile.width_cells <= 0 || tile.width_cells > loaded.config_.tile_size_cells ||
            tile.depth_cells <= 0 || tile.depth_cells > loaded.config_.tile_size_cells) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid tile coordinates/cell dimensions in NavMesh JSON"));
        }
        (void)read_vec3_json(tj.find("bounds_min"), tile.bounds_min);
        (void)read_vec3_json(tj.find("bounds_max"), tile.bounds_max);

        if (const auto* pa = tj.find("polys"); pa && pa->is_array()) {
            tile.polys.reserve(pa->array_val.size());
            for (const auto& pj : pa->array_val) {
                if (!pj.is_object()) continue;
                const auto* va = pj.find("verts");
                if (!va || !va->is_array() || va->array_val.size() < 4u) continue;
                NavPoly poly{};
                for (int vi = 0; vi < 4; ++vi) {
                    if (!read_vec3_json(&va->array_val[static_cast<size_t>(vi)], poly.verts[vi]) ||
                        !is_finite_vec3(poly.verts[vi])) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid polygon vertex in NavMesh JSON"));
                    }
                }
                poly.min_x = std::min({poly.verts[0].x, poly.verts[1].x, poly.verts[2].x, poly.verts[3].x});
                poly.max_x = std::max({poly.verts[0].x, poly.verts[1].x, poly.verts[2].x, poly.verts[3].x});
                poly.min_z = std::min({poly.verts[0].z, poly.verts[1].z, poly.verts[2].z, poly.verts[3].z});
                poly.max_z = std::max({poly.verts[0].z, poly.verts[1].z, poly.verts[2].z, poly.verts[3].z});
                poly.min_y = std::min({poly.verts[0].y, poly.verts[1].y, poly.verts[2].y, poly.verts[3].y});
                poly.max_y = std::max({poly.verts[0].y, poly.verts[1].y, poly.verts[2].y, poly.verts[3].y});
                poly.centroid = (poly.verts[0] + poly.verts[1] + poly.verts[2] + poly.verts[3]) * 0.25f;
                if (const auto* v = pj.find("area"); v && v->is_number()) {
                    const double av = v->number_val;
                    if (av < 0.0 || av >= static_cast<double>(kNavAreaMax)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Out-of-range polygon area in NavMesh JSON"));
                    }
                    poly.area = static_cast<uint8_t>(av);
                }
                if (const auto* v = pj.find("flags"); v && v->is_number()) poly.flags = static_cast<uint32_t>(v->number_val);

                if (const auto* pta = pj.find("portals"); pta && pta->is_array()) {
                    for (const auto& pej : pta->array_val) {
                        if (!pej.is_object()) continue;
                        NavPortalEdge pe{};
                        uint32_t nt = 0u;
                        uint32_t np = 0u;
                        if (const auto* v = pej.find("neighbor_tile"); v && v->is_number()) nt = static_cast<uint32_t>(v->number_val);
                        if (const auto* v = pej.find("neighbor_poly"); v && v->is_number()) np = static_cast<uint32_t>(v->number_val);
                        pe.neighbor = make_poly_ref(nt, np);
                        (void)read_vec3_json(pej.find("left"), pe.left);
                        (void)read_vec3_json(pej.find("right"), pe.right);
                        if (const auto* v = pej.find("side"); v && v->is_number()) pe.side = static_cast<uint8_t>(v->number_val);
                        poly.portals.push_back(pe);
                    }
                }
                tile.polys.push_back(std::move(poly));
            }
        }
    }

    for (const NavTile& tile : loaded.tiles_) {
        for (const NavPoly& poly : tile.polys) {
            for (const NavPortalEdge& pe : poly.portals) {
                const uint32_t nt = poly_ref_tile(pe.neighbor);
                const uint32_t np = poly_ref_index(pe.neighbor);
                if (nt >= loaded.tiles_.size() || np >= loaded.tiles_[nt].polys.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Out-of-bounds portal reference in NavMesh JSON"));
                }
            }
        }
    }

    if (const auto* la = json.find("off_mesh_links"); la && la->is_array()) {
        for (const auto& lj : la->array_val) {
            if (!lj.is_object()) continue;
            OffMeshLink link{};
            if (const auto* v = lj.find("id"); v && v->is_number()) link.id = static_cast<uint32_t>(v->number_val);
            (void)read_vec3_json(lj.find("start"), link.start);
            (void)read_vec3_json(lj.find("end"), link.end);
            if (const auto* v = lj.find("radius"); v && v->is_number()) link.radius = static_cast<float>(v->number_val);
            if (const auto* v = lj.find("cost_multiplier"); v && v->is_number()) link.cost_multiplier = static_cast<float>(v->number_val);
            if (const auto* v = lj.find("area"); v && v->is_number()) link.area = static_cast<uint8_t>(v->number_val);
            if (const auto* v = lj.find("flags"); v && v->is_number()) link.flags = static_cast<uint32_t>(v->number_val);
            if (const auto* v = lj.find("bidirectional"); v && v->is_bool()) link.bidirectional = v->bool_val;
            if (const auto* v = lj.find("enabled"); v && v->is_bool()) link.enabled = v->bool_val;
            loaded.next_link_id_ = std::max(loaded.next_link_id_, link.id + 1u);
            loaded.off_mesh_links_.push_back(link);
        }
    }

    loaded.built_ = true;
    loaded.rebind_off_mesh_links();
    loaded.version_ = version_ + 1ULL;
    *this = std::move(loaded);
    return {};
}

} // namespace stratum::nav
