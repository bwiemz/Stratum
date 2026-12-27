#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/physics_world.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <unordered_map>

namespace stratum::physics {

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr float kMaxAeroRelSpeed = 80.0f;
constexpr float kMaxAeroAccel = 220.0f;
constexpr float kMaxParticleSpeed = 60.0f;
constexpr uint32_t kSpatialHashTableSize = 2048u;

inline void fnv_mix_u8(uint64_t& h, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= kFnvPrime;
}

inline void fnv_mix_u32(uint64_t& h, uint32_t v) noexcept {
    for (unsigned s = 0u; s < 32u; s += 8u) {
        fnv_mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void fnv_mix_u64(uint64_t& h, uint64_t v) noexcept {
    for (unsigned s = 0u; s < 64u; s += 8u) {
        fnv_mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void fnv_mix_f32(uint64_t& h, float v) noexcept {
    const float c = (v == 0.0f) ? 0.0f : v;
    fnv_mix_u32(h, std::bit_cast<uint32_t>(c));
}

inline uint64_t edge_key(uint32_t a, uint32_t b) noexcept {
    const uint32_t lo = std::min(a, b);
    const uint32_t hi = std::max(a, b);
    return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

inline Vec3 safe_normalize_v3(Vec3 v, Vec3 fallback) noexcept {
    const float len2 = length_sq(v);
    if (!std::isfinite(len2) || len2 <= 1e-12f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(len2));
}

inline float wrap_angle_pi(float a) noexcept {
    constexpr float kPi = std::numbers::pi_v<float>;
    constexpr float kTwoPi = 2.0f * kPi;
    while (a > kPi) a -= kTwoPi;
    while (a < -kPi) a += kTwoPi;
    return a;
}

inline float compute_dihedral_angle(Vec3 x0, Vec3 x1, Vec3 x2, Vec3 x3, bool& valid) noexcept {
    const Vec3 e = x1 - x0;
    const float e_len = length(e);
    if (e_len <= 1e-6f) {
        valid = false;
        return 0.0f;
    }
    const Vec3 c1 = cross(e, x2 - x0);
    const Vec3 c2 = cross(x3 - x0, e);
    const float a1 = length(c1);
    const float a2 = length(c2);
    if (a1 <= 1e-7f || a2 <= 1e-7f) {
        valid = false;
        return 0.0f;
    }
    const Vec3 n1 = c1 * (1.0f / a1);
    const Vec3 n2 = c2 * (1.0f / a2);
    const Vec3 e_hat = e * (1.0f / e_len);
    const float cos_phi = std::clamp(dot(n1, n2), -1.0f, 1.0f);
    const float sin_phi = dot(cross(n2, n1), e_hat);
    valid = true;
    return std::atan2(sin_phi, cos_phi);
}

inline uint32_t hash_cell_coords(int32_t cx, int32_t cy, int32_t cz, uint32_t table_size) noexcept {
    const uint32_t h =
        (static_cast<uint32_t>(cx) * 73856093u) ^
        (static_cast<uint32_t>(cy) * 19349663u) ^
        (static_cast<uint32_t>(cz) * 83492791u);
    return h & (table_size - 1u);
}

inline Mat4 resolve_entity_world_matrix(const ecs::World& world, ecs::Entity e) noexcept {
    if (!e.is_valid() || !world.is_alive(e)) {
        return Mat4::identity();
    }
    if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
        return tf->dirty
            ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
            : tf->world_matrix;
    }
    return Mat4::identity();
}

inline ecs::Entity find_entity_by_name(const ecs::World& world, std::string_view target_name) noexcept {
    if (target_name.empty()) {
        return ecs::Entity::null();
    }
    ecs::Entity found = ecs::Entity::null();
    world.each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
        if (!found.is_valid() && nc.view() == target_name) {
            found = e;
        }
    });
    return found;
}

inline Vec3 transform_normal_mat4(const Mat4& m, Vec3 n) noexcept {
    const Vec3 res(
        m.cols[0].x * n.x + m.cols[1].x * n.y + m.cols[2].x * n.z,
        m.cols[0].y * n.x + m.cols[1].y * n.y + m.cols[2].y * n.z,
        m.cols[0].z * n.x + m.cols[1].z * n.y + m.cols[2].z * n.z
    );
    return safe_normalize_v3(res, Vec3(0.0f, 0.0f, 1.0f));
}

} // namespace

Vec3 evaluate_cloth_wind(Vec3 world_pos,
                         float sim_time,
                         Vec3 base_wind,
                         float turbulence) noexcept {
    if (turbulence <= 1e-6f) {
        return base_wind;
    }
    const float wx = std::sin(sim_time * 2.7f + world_pos.x * 0.9f + world_pos.y * 0.6f) +
                     0.5f * std::cos(sim_time * 5.3f - world_pos.z * 1.1f + world_pos.x * 0.7f);
    const float wy = 0.35f * std::sin(sim_time * 3.4f + world_pos.z * 1.2f - world_pos.y * 0.8f);
    const float wz = std::cos(sim_time * 2.3f + world_pos.x * 1.05f - world_pos.z * 0.85f) +
                     0.45f * std::sin(sim_time * 4.7f + world_pos.y * 1.1f);
    return base_wind + Vec3(wx, wy, wz) * turbulence;
}

void ClothSim::clear() noexcept {
    positions_.clear();
    prev_positions_.clear();
    velocities_.clear();
    normals_.clear();
    tangents_.clear();
    pin_targets_.clear();
    uvs_.clear();
    inv_masses_.clear();
    orig_inv_masses_.clear();
    triangles_.clear();
    stretch_constraints_.clear();
    bend_constraints_.clear();
    tether_constraints_.clear();
    stretch_batches_.clear();
    bend_batches_.clear();
    bone_pins_.clear();
    adj_offsets_.clear();
    adj_neighbors_.clear();
    vtx_tri_offsets_.clear();
    vtx_tri_indices_.clear();
    sh_cell_counts_.clear();
    sh_cell_starts_.clear();
    sh_cell_cursors_.clear();
    sh_sorted_verts_.clear();
    sh_vert_hashes_.clear();
    sim_time_ = 0.0f;
    step_count_ = 0u;
    self_collision_pairs_last_step_ = 0u;
    torn_edge_count_ = 0u;
    torn_triangle_count_ = 0u;
}

void ClothSim::init_grid(const ClothSimDesc& desc, const Mat4& initial_world_matrix) {
    clear();
    desc_ = desc;
    desc_.cols = std::clamp(desc_.cols, 2u, 128u);
    desc_.rows = std::clamp(desc_.rows, 2u, 128u);
    desc_.width = std::max(desc_.width, 0.05f);
    desc_.height = std::max(desc_.height, 0.05f);
    if (desc_.bottom_width <= 0.01f) {
        desc_.bottom_width = desc_.width;
    }

    const uint32_t cols = desc_.cols;
    const uint32_t rows = desc_.rows;
    const uint32_t n_verts = (cols + 1u) * (rows + 1u);

    detail::PhysicsVector<Float3> world_pos(n_verts);
    detail::PhysicsVector<Float2> grid_uvs(n_verts);
    detail::PhysicsVector<float> grid_inv_m(n_verts, 1.0f);

    const float cell_area = (0.5f * (desc_.width + desc_.bottom_width) * desc_.height) /
                            static_cast<float>(cols * rows);
    const float particle_mass = std::max(cell_area * 0.28f, 0.004f);
    const float default_inv_m = 1.0f / particle_mass;

    // Compute rest topology/lengths/dihedrals in translation-free space so cold save/reload
    // at any world origin produces bit-exact identical rest lengths & constraint compliance.
    Mat4 linear_m = initial_world_matrix;
    const Vec3 world_origin = initial_world_matrix.cols[3].xyz();
    linear_m.cols[3] = Vec4(0.0f, 0.0f, 0.0f, 1.0f);

    for (uint32_t r = 0u; r <= rows; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rows);
        const float row_w = desc_.width + (desc_.bottom_width - desc_.width) * v;
        const float y = -v * desc_.height;
        // Slight backward curve for cape mode so initial cape clears the body smoothly
        const float z_curve = (desc_.pin_mode == ClothPinMode::CapeShoulders)
            ? (-0.14f - 0.16f * v)
            : 0.0f;

        for (uint32_t c = 0u; c <= cols; ++c) {
            const float u = static_cast<float>(c) / static_cast<float>(cols);
            const float x = (u - 0.5f) * row_w;
            const uint32_t idx = r * (cols + 1u) + c;
            const Vec3 wp = linear_m.transform_point(Vec3(x, y, z_curve));
            world_pos[idx] = wp.to_float3();
            grid_uvs[idx] = Float2{u, v};

            bool pinned = false;
            switch (desc_.pin_mode) {
                case ClothPinMode::TopEdge:
                    pinned = (r == 0u);
                    break;
                case ClothPinMode::TopCorners:
                    pinned = (r == 0u && (c == 0u || c == cols));
                    break;
                case ClothPinMode::LeftEdge:
                    pinned = (c == 0u);
                    break;
                case ClothPinMode::CapeShoulders:
                    // Pin the shoulder collar across row 0
                    pinned = (r == 0u);
                    break;
                case ClothPinMode::None:
                    pinned = false;
                    break;
            }
            grid_inv_m[idx] = pinned ? 0.0f : default_inv_m;
        }
    }

    detail::PhysicsVector<uint32_t> indices;
    indices.reserve(static_cast<size_t>(cols) * rows * 6u);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            const uint32_t i00 = r * (cols + 1u) + c;
            const uint32_t i10 = i00 + 1u;
            const uint32_t i01 = (r + 1u) * (cols + 1u) + c;
            const uint32_t i11 = i01 + 1u;
            // Alternate quad diagonal to eliminate directional shear bias
            if (((r + c) & 1u) == 0u) {
                indices.push_back(i00); indices.push_back(i01); indices.push_back(i10);
                indices.push_back(i10); indices.push_back(i01); indices.push_back(i11);
            } else {
                indices.push_back(i00); indices.push_back(i01); indices.push_back(i11);
                indices.push_back(i00); indices.push_back(i11); indices.push_back(i10);
            }
        }
    }

    init_from_mesh(desc_,
                   std::span<const Float3>(world_pos.data(), world_pos.size()),
                   std::span<const Float2>(grid_uvs.data(), grid_uvs.size()),
                   std::span<const uint32_t>(indices.data(), indices.size()),
                   std::span<const float>(grid_inv_m.data(), grid_inv_m.size()));

    for (uint32_t i = 0u; i < vertex_count(); ++i) {
        const Float3 shifted = (Vec3(positions_[i]) + world_origin).to_float3();
        positions_[i] = shifted;
        prev_positions_[i] = shifted;
        pin_targets_[i] = shifted;
    }
}

void ClothSim::init_from_mesh(const ClothSimDesc& desc,
                              std::span<const Float3> world_positions,
                              std::span<const Float2> uvs,
                              std::span<const uint32_t> triangle_indices,
                              std::span<const float> inv_masses) {
    clear();
    desc_ = desc;
    const size_t n = world_positions.size();
    if (n < 3u || triangle_indices.size() < 3u) {
        return;
    }

    positions_.assign(world_positions.begin(), world_positions.end());
    prev_positions_.assign(world_positions.begin(), world_positions.end());
    pin_targets_.assign(world_positions.begin(), world_positions.end());
    velocities_.assign(n, Float3{0.0f, 0.0f, 0.0f});
    normals_.assign(n, Float3{0.0f, 0.0f, 1.0f});
    tangents_.assign(n, Float3{1.0f, 0.0f, 0.0f});
    uvs_.resize(n);
    inv_masses_.resize(n);
    orig_inv_masses_.resize(n);

    for (size_t i = 0u; i < n; ++i) {
        uvs_[i] = (i < uvs.size()) ? uvs[i] : Float2{0.0f, 0.0f};
        const float im = (i < inv_masses.size() && std::isfinite(inv_masses[i]) && inv_masses[i] >= 0.0f)
            ? inv_masses[i]
            : 1.0f;
        inv_masses_[i] = im;
        orig_inv_masses_[i] = (im > 0.0f) ? im : 1.0f;
    }

    const size_t n_tris = triangle_indices.size() / 3u;
    triangles_.reserve(n_tris);
    for (size_t t = 0u; t < n_tris; ++t) {
        const uint32_t i0 = triangle_indices[t * 3u + 0u];
        const uint32_t i1 = triangle_indices[t * 3u + 1u];
        const uint32_t i2 = triangle_indices[t * 3u + 2u];
        if (i0 < n && i1 < n && i2 < n && i0 != i1 && i1 != i2 && i2 != i0) {
            triangles_.push_back(ClothTriangle{i0, i1, i2, 0u});
        }
    }

    build_topology_and_constraints();
    build_constraint_colors();
    build_tether_constraints();
    build_adjacency_and_incident_tris();
    recompute_normals();
}

void ClothSim::build_topology_and_constraints() {
    struct EdgeInfo {
        uint32_t a = 0u;
        uint32_t b = 0u;
        uint32_t opp0 = UINT32_MAX;
        uint32_t opp1 = UINT32_MAX;
        uint32_t count = 0u;
    };

    std::unordered_map<uint64_t, EdgeInfo> edge_map;
    edge_map.reserve(triangles_.size() * 2u);
    std::vector<uint64_t> edge_order;
    edge_order.reserve(triangles_.size() * 2u);

    auto register_edge = [&](uint32_t u, uint32_t v, uint32_t opp) {
        const uint64_t k = edge_key(u, v);
        auto it = edge_map.find(k);
        if (it == edge_map.end()) {
            EdgeInfo ei{};
            ei.a = std::min(u, v);
            ei.b = std::max(u, v);
            ei.opp0 = opp;
            ei.count = 1u;
            edge_map.emplace(k, ei);
            edge_order.push_back(k);
        } else {
            if (it->second.count == 1u && it->second.opp0 != opp) {
                it->second.opp1 = opp;
                it->second.count = 2u;
            }
        }
    };

    for (const ClothTriangle& tri : triangles_) {
        register_edge(tri.i0, tri.i1, tri.i2);
        register_edge(tri.i1, tri.i2, tri.i0);
        register_edge(tri.i2, tri.i0, tri.i1);
    }

    stretch_constraints_.clear();
    bend_constraints_.clear();
    stretch_constraints_.reserve(edge_order.size() + edge_order.size() / 2u);
    bend_constraints_.reserve(edge_order.size());

    for (uint64_t k : edge_order) {
        const EdgeInfo& ei = edge_map[k];
        if (inv_masses_[ei.a] == 0.0f && inv_masses_[ei.b] == 0.0f) {
            continue;
        }
        const float rest_len = length(Vec3(positions_[ei.b]) - Vec3(positions_[ei.a]));
        if (rest_len > 1e-6f) {
            bool is_shear_edge = false;
            if (ei.count == 2u && ei.opp0 != UINT32_MAX && ei.opp1 != UINT32_MAX) {
                const Vec3 pa(positions_[ei.a]);
                const Vec3 pb(positions_[ei.b]);
                const Vec3 p0(positions_[ei.opp0]);
                const Vec3 p1(positions_[ei.opp1]);
                const float c0 = std::abs(dot(
                    safe_normalize_v3(pa - p0, Vec3(1.0f, 0.0f, 0.0f)),
                    safe_normalize_v3(pb - p0, Vec3(0.0f, 1.0f, 0.0f))));
                const float c1 = std::abs(dot(
                    safe_normalize_v3(pa - p1, Vec3(1.0f, 0.0f, 0.0f)),
                    safe_normalize_v3(pb - p1, Vec3(0.0f, 1.0f, 0.0f))));
                // Quad diagonal edges have right-angle opposite corners (cos ~ 0)
                if (c0 < 0.22f && c1 < 0.22f) {
                    is_shear_edge = true;
                }
            }
            ClothStretchConstraint sc{};
            sc.i0 = ei.a;
            sc.i1 = ei.b;
            sc.rest_length = rest_len;
            sc.compliance = std::max(is_shear_edge ? desc_.shear_compliance : desc_.stretch_compliance, 0.0f);
            sc.lambda = 0.0f;
            sc.active = 1u;
            sc.is_shear = is_shear_edge ? 1u : 0u;
            stretch_constraints_.push_back(sc);
        }

        // Interior edge shared by two triangles -> dihedral bend constraint
        if (ei.count == 2u && ei.opp0 != UINT32_MAX && ei.opp1 != UINT32_MAX) {
            const uint32_t i0 = ei.a;
            const uint32_t i1 = ei.b;
            const uint32_t i2 = ei.opp0;
            const uint32_t i3 = ei.opp1;
            if (inv_masses_[i0] > 0.0f || inv_masses_[i1] > 0.0f ||
                inv_masses_[i2] > 0.0f || inv_masses_[i3] > 0.0f) {
                bool valid_angle = false;
                const float rest_phi = compute_dihedral_angle(
                    Vec3(positions_[i0]), Vec3(positions_[i1]),
                    Vec3(positions_[i2]), Vec3(positions_[i3]), valid_angle);
                if (valid_angle) {
                    ClothBendConstraint bc{};
                    bc.i0 = i0;
                    bc.i1 = i1;
                    bc.i2 = i2;
                    bc.i3 = i3;
                    bc.rest_angle = rest_phi;
                    bc.compliance = std::max(desc_.bend_compliance, 0.0f);
                    bc.lambda = 0.0f;
                    bc.active = 1u;
                    bend_constraints_.push_back(bc);
                }
            }
        }
    }
}

void ClothSim::build_constraint_colors() {
    const uint32_t n = vertex_count();

    // Greedy deterministic graph coloring for stretch constraints (no two constraints in a batch share a vertex)
    stretch_batches_.clear();
    if (!stretch_constraints_.empty()) {
        std::vector<uint32_t> color_of(stretch_constraints_.size(), UINT32_MAX);
        std::vector<uint32_t> vtx_mark(n, UINT32_MAX);
        uint32_t remaining = static_cast<uint32_t>(stretch_constraints_.size());
        uint32_t color = 0u;
        while (remaining > 0u) {
            for (size_t ci = 0u; ci < stretch_constraints_.size(); ++ci) {
                if (color_of[ci] != UINT32_MAX) continue;
                const auto& sc = stretch_constraints_[ci];
                if (vtx_mark[sc.i0] != color && vtx_mark[sc.i1] != color) {
                    color_of[ci] = color;
                    vtx_mark[sc.i0] = color;
                    vtx_mark[sc.i1] = color;
                    --remaining;
                }
            }
            ++color;
        }

        detail::PhysicsVector<ClothStretchConstraint> sorted;
        sorted.reserve(stretch_constraints_.size());
        for (uint32_t c = 0u; c < color; ++c) {
            const uint32_t off = static_cast<uint32_t>(sorted.size());
            for (size_t ci = 0u; ci < stretch_constraints_.size(); ++ci) {
                if (color_of[ci] == c) {
                    sorted.push_back(stretch_constraints_[ci]);
                }
            }
            stretch_batches_.push_back(ClothColorBatch{off, static_cast<uint32_t>(sorted.size()) - off});
        }
        stretch_constraints_ = std::move(sorted);
    }

    // Greedy deterministic graph coloring for dihedral bend constraints (4 vertices per constraint)
    bend_batches_.clear();
    if (!bend_constraints_.empty()) {
        std::vector<uint32_t> color_of(bend_constraints_.size(), UINT32_MAX);
        std::vector<uint32_t> vtx_mark(n, UINT32_MAX);
        uint32_t remaining = static_cast<uint32_t>(bend_constraints_.size());
        uint32_t color = 0u;
        while (remaining > 0u) {
            for (size_t ci = 0u; ci < bend_constraints_.size(); ++ci) {
                if (color_of[ci] != UINT32_MAX) continue;
                const auto& bc = bend_constraints_[ci];
                if (vtx_mark[bc.i0] != color && vtx_mark[bc.i1] != color &&
                    vtx_mark[bc.i2] != color && vtx_mark[bc.i3] != color) {
                    color_of[ci] = color;
                    vtx_mark[bc.i0] = color;
                    vtx_mark[bc.i1] = color;
                    vtx_mark[bc.i2] = color;
                    vtx_mark[bc.i3] = color;
                    --remaining;
                }
            }
            ++color;
        }

        detail::PhysicsVector<ClothBendConstraint> sorted;
        sorted.reserve(bend_constraints_.size());
        for (uint32_t c = 0u; c < color; ++c) {
            const uint32_t off = static_cast<uint32_t>(sorted.size());
            for (size_t ci = 0u; ci < bend_constraints_.size(); ++ci) {
                if (color_of[ci] == c) {
                    sorted.push_back(bend_constraints_[ci]);
                }
            }
            bend_batches_.push_back(ClothColorBatch{off, static_cast<uint32_t>(sorted.size()) - off});
        }
        bend_constraints_ = std::move(sorted);
    }
}

void ClothSim::build_tether_constraints() {
    tether_constraints_.clear();
    const uint32_t n = vertex_count();
    std::vector<uint32_t> anchors;
    anchors.reserve(n);
    for (uint32_t i = 0u; i < n; ++i) {
        if (inv_masses_[i] == 0.0f) {
            anchors.push_back(i);
        }
    }
    if (anchors.empty()) {
        return;
    }

    const float stretch_mul = std::max(desc_.tether_max_stretch, 1.0f);
    tether_constraints_.reserve(n);
    for (uint32_t v = 0u; v < n; ++v) {
        if (inv_masses_[v] == 0.0f) {
            continue;
        }
        // Attach to nearest rest-pose pinned anchor (long-range attachment)
        uint32_t best_a = anchors[0];
        float best_d2 = std::numeric_limits<float>::max();
        const Vec3 pv(positions_[v]);
        for (uint32_t a : anchors) {
            const float d2 = length_sq(pv - Vec3(positions_[a]));
            if (d2 < best_d2) {
                best_d2 = d2;
                best_a = a;
            }
        }
        const float dist = std::sqrt(best_d2);
        if (dist > 1e-5f) {
            tether_constraints_.push_back(ClothTetherConstraint{best_a, v, dist * stretch_mul});
        }
    }
}

void ClothSim::build_adjacency_and_incident_tris() {
    const uint32_t n = vertex_count();
    std::vector<std::vector<uint32_t>> nbrs(n);
    std::vector<std::vector<uint32_t>> itris(n);

    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(triangles_.size()); ++ti) {
        const ClothTriangle& t = triangles_[ti];
        itris[t.i0].push_back(ti);
        itris[t.i1].push_back(ti);
        itris[t.i2].push_back(ti);

        nbrs[t.i0].push_back(t.i1); nbrs[t.i0].push_back(t.i2);
        nbrs[t.i1].push_back(t.i0); nbrs[t.i1].push_back(t.i2);
        nbrs[t.i2].push_back(t.i0); nbrs[t.i2].push_back(t.i1);
    }

    adj_offsets_.resize(static_cast<size_t>(n) + 1u);
    adj_neighbors_.clear();
    vtx_tri_offsets_.resize(static_cast<size_t>(n) + 1u);
    vtx_tri_indices_.clear();

    for (uint32_t i = 0u; i < n; ++i) {
        auto& list = nbrs[i];
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
        adj_offsets_[i] = static_cast<uint32_t>(adj_neighbors_.size());
        for (uint32_t nb : list) {
            adj_neighbors_.push_back(nb);
        }

        vtx_tri_offsets_[i] = static_cast<uint32_t>(vtx_tri_indices_.size());
        for (uint32_t ti : itris[i]) {
            vtx_tri_indices_.push_back(ti);
        }
    }
    adj_offsets_[n] = static_cast<uint32_t>(adj_neighbors_.size());
    vtx_tri_offsets_[n] = static_cast<uint32_t>(vtx_tri_indices_.size());

    sh_cell_counts_.assign(kSpatialHashTableSize, 0u);
    sh_cell_starts_.assign(kSpatialHashTableSize, 0u);
    sh_cell_cursors_.assign(kSpatialHashTableSize, 0u);
    sh_sorted_verts_.assign(n, 0u);
    sh_vert_hashes_.assign(n, 0u);
}

bool ClothSim::are_topological_neighbors(uint32_t a, uint32_t b) const noexcept {
    if (a == b) return true;
    const uint32_t begin = adj_offsets_[a];
    const uint32_t end = adj_offsets_[a + 1u];
    const uint32_t* ptr = adj_neighbors_.data();
    return std::binary_search(ptr + begin, ptr + end, b);
}

void ClothSim::set_pin(uint32_t vertex_index, bool pinned, Float3 world_pos) {
    if (vertex_index >= positions_.size()) {
        return;
    }
    if (pinned) {
        inv_masses_[vertex_index] = 0.0f;
        positions_[vertex_index] = world_pos;
        prev_positions_[vertex_index] = world_pos;
        pin_targets_[vertex_index] = world_pos;
        velocities_[vertex_index] = Float3{0.0f, 0.0f, 0.0f};
    } else {
        inv_masses_[vertex_index] = orig_inv_masses_[vertex_index];
    }
    build_tether_constraints();
}

void ClothSim::set_pin_world_position(uint32_t vertex_index, Float3 world_pos) noexcept {
    if (vertex_index >= positions_.size()) {
        return;
    }
    pin_targets_[vertex_index] = world_pos;
    if (inv_masses_[vertex_index] == 0.0f) {
        positions_[vertex_index] = world_pos;
    }
}

void ClothSim::add_bone_pin(uint32_t vertex_index, uint32_t bone_index, Float3 local_offset) {
    if (vertex_index >= positions_.size()) {
        return;
    }
    inv_masses_[vertex_index] = 0.0f;
    for (ClothBonePin& bp : bone_pins_) {
        if (bp.vertex_index == vertex_index) {
            bp.bone_index = bone_index;
            bp.local_offset = local_offset;
            return;
        }
    }
    bone_pins_.push_back(ClothBonePin{vertex_index, bone_index, local_offset});
    build_tether_constraints();
}

void ClothSim::attach_pinned_vertices_to_bone(uint32_t bone_index, const Mat4& bone_world_matrix) {
    const Mat4 inv_bone = bone_world_matrix.inverse();
    bone_pins_.clear();
    for (uint32_t i = 0u; i < vertex_count(); ++i) {
        if (inv_masses_[i] == 0.0f) {
            const Vec3 local_off = inv_bone.transform_point(Vec3(positions_[i]));
            bone_pins_.push_back(ClothBonePin{i, bone_index, local_off.to_float3()});
        }
    }
}

void ClothSim::apply_aerodynamic_forces(float h) {
    const Vec3 base_wind(desc_.wind_velocity);
    const float turb = std::max(desc_.wind_turbulence, 0.0f);
    const float c_drag = std::max(desc_.drag_coeff, 0.0f);
    const float c_lift = std::max(desc_.lift_coeff, 0.0f);
    if ((length_sq(base_wind) <= 1e-10f && turb <= 1e-6f) || (c_drag <= 1e-6f && c_lift <= 1e-6f)) {
        return;
    }

    // Gather-style per-vertex aerodynamic drag & lift over incident triangles
    // (100% race-free and mathematically identical to shaders/cloth_sim.comp).
    const uint32_t n = vertex_count();
    for (uint32_t vi = 0u; vi < n; ++vi) {
        const float w = inv_masses_[vi];
        if (w <= 0.0f) {
            continue;
        }
        Vec3 f_total = Vec3::zero();
        const uint32_t begin = vtx_tri_offsets_[vi];
        const uint32_t end = vtx_tri_offsets_[vi + 1u];
        for (uint32_t k = begin; k < end; ++k) {
            const ClothTriangle& tri = triangles_[vtx_tri_indices_[k]];
            if (tri.torn != 0u) {
                continue;
            }
            const Vec3 p0(positions_[tri.i0]);
            const Vec3 p1(positions_[tri.i1]);
            const Vec3 p2(positions_[tri.i2]);
            const Vec3 c = cross(p1 - p0, p2 - p0);
            const float dbl_area = length(c);
            if (!std::isfinite(dbl_area) || dbl_area <= 1e-7f) {
                continue;
            }
            const float area = 0.5f * dbl_area;
            const Vec3 nrm = c * (1.0f / dbl_area);

            const Vec3 centroid = (p0 + p1 + p2) * (1.0f / 3.0f);
            const Vec3 tri_vel = (Vec3(velocities_[tri.i0]) + Vec3(velocities_[tri.i1]) + Vec3(velocities_[tri.i2])) * (1.0f / 3.0f);
            const Vec3 wind = evaluate_cloth_wind(centroid, sim_time_, base_wind, turb);
            Vec3 v_rel = wind - tri_vel;
            float rel_speed = length(v_rel);
            if (!std::isfinite(rel_speed) || rel_speed <= 1e-5f) {
                continue;
            }
            if (rel_speed > kMaxAeroRelSpeed) {
                v_rel = v_rel * (kMaxAeroRelSpeed / rel_speed);
                rel_speed = kMaxAeroRelSpeed;
            }

            const float vn = dot(v_rel, nrm);
            const Vec3 v_tan = v_rel - nrm * vn;
            const float vt_len = length(v_tan);
            const Vec3 f_drag = nrm * (c_drag * vn * rel_speed * area * 0.5f) +
                                v_tan * (c_drag * 0.14f * rel_speed * area * 0.5f);
            const Vec3 f_lift = nrm * (c_lift * vn * vt_len * area * 0.5f);
            f_total += (f_drag + f_lift) * (1.0f / 3.0f);
        }

        Vec3 acc = f_total * w;
        const float a_len = length(acc);
        if (std::isfinite(a_len) && a_len > 1e-8f) {
            if (a_len > kMaxAeroAccel) {
                acc = acc * (kMaxAeroAccel / a_len);
            }
            velocities_[vi] = (Vec3(velocities_[vi]) + acc * h).to_float3();
        }
    }
}

void ClothSim::solve_stretch_constraints(float h) {
    const float inv_h2 = 1.0f / std::max(h * h, 1e-12f);
    for (const ClothColorBatch& batch : stretch_batches_) {
        const uint32_t end = batch.offset + batch.count;
        for (uint32_t ci = batch.offset; ci < end; ++ci) {
            ClothStretchConstraint& sc = stretch_constraints_[ci];
            if (sc.active == 0u) {
                continue;
            }
            const float w0 = inv_masses_[sc.i0];
            const float w1 = inv_masses_[sc.i1];
            const float w_sum = w0 + w1;
            if (w_sum <= 1e-12f) {
                continue;
            }
            const Vec3 p0(positions_[sc.i0]);
            const Vec3 p1(positions_[sc.i1]);
            const Vec3 diff = p1 - p0;
            const float dist = length(diff);
            if (!std::isfinite(dist) || dist <= 1e-7f) {
                continue;
            }
            const float C = dist - sc.rest_length;
            const float alpha_tilde = sc.compliance * inv_h2;
            const float denom = w_sum + alpha_tilde;
            const float dlambda = (-C - alpha_tilde * sc.lambda) / denom;
            sc.lambda += dlambda;
            const Vec3 corr = diff * (dlambda / dist);
            if (w0 > 0.0f) {
                positions_[sc.i0] = (p0 - corr * w0).to_float3();
            }
            if (w1 > 0.0f) {
                positions_[sc.i1] = (p1 + corr * w1).to_float3();
            }
        }
    }
}

void ClothSim::solve_bend_constraints(float h) {
    const float inv_h2 = 1.0f / std::max(h * h, 1e-12f);
    for (const ClothColorBatch& batch : bend_batches_) {
        const uint32_t end = batch.offset + batch.count;
        for (uint32_t ci = batch.offset; ci < end; ++ci) {
            ClothBendConstraint& bc = bend_constraints_[ci];
            if (bc.active == 0u) {
                continue;
            }
            const float w0 = inv_masses_[bc.i0];
            const float w1 = inv_masses_[bc.i1];
            const float w2 = inv_masses_[bc.i2];
            const float w3 = inv_masses_[bc.i3];
            if (w0 + w1 + w2 + w3 <= 1e-12f) {
                continue;
            }

            const Vec3 x0(positions_[bc.i0]);
            const Vec3 x1(positions_[bc.i1]);
            const Vec3 x2(positions_[bc.i2]);
            const Vec3 x3(positions_[bc.i3]);

            const Vec3 e = x1 - x0;
            const float e_len = length(e);
            if (e_len <= 1e-6f) continue;

            const Vec3 c1 = cross(e, x2 - x0);
            const Vec3 c2 = cross(x3 - x0, e);
            const float a1 = length(c1);
            const float a2 = length(c2);
            if (a1 <= 1e-6f || a2 <= 1e-6f) continue;

            const Vec3 n1 = c1 * (1.0f / a1);
            const Vec3 n2 = c2 * (1.0f / a2);
            const Vec3 e_hat = e * (1.0f / e_len);

            const float cos_phi = std::clamp(dot(n1, n2), -1.0f, 1.0f);
            const float sin_phi = dot(cross(n2, n1), e_hat);
            const float phi = std::atan2(sin_phi, cos_phi);
            const float C = wrap_angle_pi(phi - bc.rest_angle);
            if (std::abs(C) <= 1e-6f) continue;

            const float inv_e_a1 = 1.0f / (e_len * a1);
            const float inv_e_a2 = 1.0f / (e_len * a2);

            const Vec3 g2 = n1 * (e_len / a1);
            const Vec3 g3 = n2 * (e_len / a2);
            const Vec3 g0 = n1 * (-dot(x1 - x2, e) * inv_e_a1) + n2 * (-dot(x1 - x3, e) * inv_e_a2);
            const Vec3 g1 = n1 * (-dot(x2 - x0, e) * inv_e_a1) + n2 * (-dot(x3 - x0, e) * inv_e_a2);

            const float denom_grad =
                w0 * length_sq(g0) + w1 * length_sq(g1) + w2 * length_sq(g2) + w3 * length_sq(g3);
            if (!std::isfinite(denom_grad) || denom_grad <= 1e-12f) continue;

            const float alpha_tilde = bc.compliance * inv_h2;
            const float dlambda = (-C - alpha_tilde * bc.lambda) / (denom_grad + alpha_tilde);
            if (!std::isfinite(dlambda)) continue;
            bc.lambda += dlambda;

            // Clamp step size per iteration for guaranteed stability under sharp creases
            const float max_corr = 0.08f * e_len;
            auto apply_g = [&](uint32_t idx, float w, Vec3 g) {
                if (w <= 0.0f) return;
                Vec3 dx = g * (w * dlambda);
                const float dl = length(dx);
                if (!std::isfinite(dl)) return;
                if (dl > max_corr) {
                    dx = dx * (max_corr / dl);
                }
                positions_[idx] = (Vec3(positions_[idx]) + dx).to_float3();
            };

            apply_g(bc.i0, w0, g0);
            apply_g(bc.i1, w1, g1);
            apply_g(bc.i2, w2, g2);
            apply_g(bc.i3, w3, g3);
        }
    }
}

void ClothSim::solve_tether_constraints() {
    if (desc_.enable_tearing) {
        // When tearing is enabled, tethers must not override stress stretching across torn seams
        return;
    }
    for (const ClothTetherConstraint& tc : tether_constraints_) {
        if (inv_masses_[tc.vertex_index] <= 0.0f) {
            continue;
        }
        const Vec3 pa(positions_[tc.anchor_index]);
        const Vec3 pv(positions_[tc.vertex_index]);
        const Vec3 diff = pv - pa;
        const float dist = length(diff);
        if (dist > tc.max_distance && dist > 1e-6f) {
            const Vec3 clamped = pa + diff * (tc.max_distance / dist);
            positions_[tc.vertex_index] = clamped.to_float3();
        }
    }
}

void ClothSim::solve_colliders(std::span<const ClothCollider> colliders) {
    if (colliders.empty()) {
        return;
    }
    const uint32_t n = vertex_count();
    for (uint32_t i = 0u; i < n; ++i) {
        if (inv_masses_[i] <= 0.0f) {
            continue;
        }
        Vec3 p(positions_[i]);
        const Vec3 prev(prev_positions_[i]);

        for (const ClothCollider& col : colliders) {
            const float eff_r = col.radius + col.margin;
            const float mu = std::clamp(col.friction * desc_.friction, 0.0f, 1.0f);
            bool hit = false;
            Vec3 hit_normal(0.0f, 1.0f, 0.0f);
            float pen = 0.0f;

            if (col.type == ClothColliderType::Sphere) {
                const Vec3 c(col.center_a);
                const Vec3 d = p - c;
                const float dist = length(d);
                if (dist < eff_r) {
                    hit = true;
                    hit_normal = (dist > 1e-6f) ? (d * (1.0f / dist)) : Vec3(0.0f, 1.0f, 0.0f);
                    pen = eff_r - dist;
                    p = c + hit_normal * eff_r;
                }
            } else if (col.type == ClothColliderType::Capsule) {
                const Vec3 a(col.center_a);
                const Vec3 b(col.center_b);
                const Vec3 ab = b - a;
                const float ab_len2 = length_sq(ab);
                const float t = (ab_len2 > 1e-10f)
                    ? std::clamp(dot(p - a, ab) / ab_len2, 0.0f, 1.0f)
                    : 0.0f;
                const Vec3 closest = a + ab * t;
                const Vec3 d = p - closest;
                const float dist = length(d);
                if (dist < eff_r) {
                    hit = true;
                    hit_normal = (dist > 1e-6f) ? (d * (1.0f / dist)) : Vec3(0.0f, 1.0f, 0.0f);
                    pen = eff_r - dist;
                    p = closest + hit_normal * eff_r;
                }
            } else if (col.type == ClothColliderType::Plane) {
                const Vec3 nrm = safe_normalize_v3(Vec3(col.normal), Vec3(0.0f, 1.0f, 0.0f));
                const float signed_d = dot(p, nrm) - col.plane_offset;
                if (signed_d < col.margin) {
                    hit = true;
                    hit_normal = nrm;
                    pen = col.margin - signed_d;
                    p = p + nrm * pen;
                }
            }

            if (hit && mu > 0.0f) {
                const Vec3 disp = p - prev;
                const Vec3 disp_tan = disp - hit_normal * dot(disp, hit_normal);
                const float tan_len = length(disp_tan);
                if (tan_len > 1e-7f) {
                    const float max_fric = mu * pen;
                    const float scale = (tan_len <= max_fric) ? 1.0f : (max_fric / tan_len);
                    p = p - disp_tan * scale;
                }
            }
        }

        positions_[i] = p.to_float3();
    }
}

void ClothSim::solve_self_collisions() {
    if (!desc_.enable_self_collision) {
        return;
    }
    const uint32_t n = vertex_count();
    const float thickness = std::max(desc_.self_collision_thickness, 1e-4f);
    if (n < 4u) {
        return;
    }

    const float cell_size = std::max(thickness * 2.0f, 0.02f);
    const float inv_cell = 1.0f / cell_size;

    std::fill(sh_cell_counts_.begin(), sh_cell_counts_.end(), 0u);
    for (uint32_t i = 0u; i < n; ++i) {
        const Float3& p = positions_[i];
        const int32_t cx = static_cast<int32_t>(std::floor(p.x * inv_cell));
        const int32_t cy = static_cast<int32_t>(std::floor(p.y * inv_cell));
        const int32_t cz = static_cast<int32_t>(std::floor(p.z * inv_cell));
        const uint32_t h = hash_cell_coords(cx, cy, cz, kSpatialHashTableSize);
        sh_vert_hashes_[i] = h;
        ++sh_cell_counts_[h];
    }

    uint32_t running = 0u;
    for (uint32_t c = 0u; c < kSpatialHashTableSize; ++c) {
        sh_cell_starts_[c] = running;
        sh_cell_cursors_[c] = running;
        running += sh_cell_counts_[c];
    }

    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t h = sh_vert_hashes_[i];
        sh_sorted_verts_[sh_cell_cursors_[h]++] = i;
    }

    const float thick2 = thickness * thickness;
    for (uint32_t i = 0u; i < n; ++i) {
        const float wi = inv_masses_[i];
        const Vec3 pi(positions_[i]);
        const int32_t cx = static_cast<int32_t>(std::floor(pi.x * inv_cell));
        const int32_t cy = static_cast<int32_t>(std::floor(pi.y * inv_cell));
        const int32_t cz = static_cast<int32_t>(std::floor(pi.z * inv_cell));

        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const uint32_t h = hash_cell_coords(cx + dx, cy + dy, cz + dz, kSpatialHashTableSize);
                    const uint32_t begin = sh_cell_starts_[h];
                    const uint32_t end = begin + sh_cell_counts_[h];
                    for (uint32_t idx = begin; idx < end; ++idx) {
                        const uint32_t j = sh_sorted_verts_[idx];
                        if (j <= i) continue;
                        const float wj = inv_masses_[j];
                        const float w_sum = wi + wj;
                        if (w_sum <= 1e-12f) continue;
                        if (are_topological_neighbors(i, j)) continue;

                        const Vec3 cur_pi(positions_[i]);
                        const Vec3 cur_pj(positions_[j]);
                        const Vec3 diff = cur_pj - cur_pi;
                        const float d2 = length_sq(diff);
                        if (d2 >= thick2) continue;

                        const float dist = std::sqrt(d2);
                        const Vec3 dir = (dist > 1e-6f)
                            ? (diff * (1.0f / dist))
                            : safe_normalize_v3(Vec3(normals_[j]) - Vec3(normals_[i]), Vec3(0.0f, 1.0f, 0.0f));
                        const float corr = (thickness - dist) / w_sum;
                        if (wi > 0.0f) {
                            positions_[i] = (cur_pi - dir * (corr * wi)).to_float3();
                        }
                        if (wj > 0.0f) {
                            positions_[j] = (cur_pj + dir * (corr * wj)).to_float3();
                        }
                        ++self_collision_pairs_last_step_;
                    }
                }
            }
        }
    }
}

void ClothSim::evaluate_tearing() {
    if (!desc_.enable_tearing) {
        return;
    }
    const float threshold = std::max(desc_.tear_strain_threshold, 1.05f);
    for (ClothStretchConstraint& sc : stretch_constraints_) {
        if (sc.active == 0u || sc.rest_length <= 1e-6f) {
            continue;
        }
        const float dist = length(Vec3(positions_[sc.i1]) - Vec3(positions_[sc.i0]));
        if (dist > sc.rest_length * threshold) {
            sc.active = 0u;
            ++torn_edge_count_;
            const uint64_t torn_k = edge_key(sc.i0, sc.i1);

            for (ClothBendConstraint& bc : bend_constraints_) {
                if (bc.active != 0u && edge_key(bc.i0, bc.i1) == torn_k) {
                    bc.active = 0u;
                }
            }

            // Mark incident triangles sharing the torn edge as torn
            for (ClothTriangle& tri : triangles_) {
                if (tri.torn != 0u) continue;
                if (edge_key(tri.i0, tri.i1) == torn_k ||
                    edge_key(tri.i1, tri.i2) == torn_k ||
                    edge_key(tri.i2, tri.i0) == torn_k) {
                    tri.torn = 1u;
                    ++torn_triangle_count_;
                }
            }
        }
    }
}

void ClothSim::step(float dt,
                    std::span<const ClothCollider> colliders,
                    std::span<const Mat4> bone_world_matrices) {
    if (positions_.empty() || !std::isfinite(dt) || dt <= 0.0f) {
        return;
    }

    const float clamped_dt = std::min(dt, 0.05f);
    const uint32_t substeps = std::clamp(desc_.substeps, 1u, 16u);
    const uint32_t iters = std::clamp(desc_.solver_iterations, 1u, 16u);
    const float h = clamped_dt / static_cast<float>(substeps);
    const float damp = std::exp(-std::max(desc_.damping, 0.0f) * h * 60.0f);
    const Vec3 grav(desc_.gravity);
    const uint32_t n = vertex_count();
    self_collision_pairs_last_step_ = 0u;

    for (uint32_t s = 0u; s < substeps; ++s) {
        sim_time_ += h;

        // 1. Update live skinned bone pins (Rank 21 AnimationSystem)
        for (const ClothBonePin& bp : bone_pins_) {
            if (bp.vertex_index < n && bp.bone_index < bone_world_matrices.size()) {
                const Vec3 target = bone_world_matrices[bp.bone_index].transform_point(Vec3(bp.local_offset));
                pin_targets_[bp.vertex_index] = target.to_float3();
            }
        }

        // 2. Apply aerodynamic drag/lift forces
        apply_aerodynamic_forces(h);

        // 3. Symplectic prediction + pin enforcement
        for (uint32_t i = 0u; i < n; ++i) {
            prev_positions_[i] = positions_[i];
            if (inv_masses_[i] <= 0.0f) {
                positions_[i] = pin_targets_[i];
                velocities_[i] = Float3{0.0f, 0.0f, 0.0f};
                continue;
            }
            Vec3 v = (Vec3(velocities_[i]) + grav * h) * damp;
            const float sp = length(v);
            if (!std::isfinite(sp)) {
                v = Vec3::zero();
            } else if (sp > kMaxParticleSpeed) {
                v = v * (kMaxParticleSpeed / sp);
            }
            velocities_[i] = v.to_float3();
            positions_[i] = (Vec3(positions_[i]) + v * h).to_float3();
        }

        // 4. Reset XPBD Lagrange multipliers for this substep
        for (ClothStretchConstraint& sc : stretch_constraints_) {
            sc.lambda = 0.0f;
        }
        for (ClothBendConstraint& bc : bend_constraints_) {
            bc.lambda = 0.0f;
        }

        // 5. XPBD Gauss-Seidel constraint projection (color-ordered for CPU/GPU parity)
        for (uint32_t it = 0u; it < iters; ++it) {
            solve_stretch_constraints(h);
            solve_bend_constraints(h);
            solve_tether_constraints();
            solve_colliders(colliders);
        }

        // 6. Spatial-hash self-collision separation
        solve_self_collisions();

        // 7. Re-project colliders and pins after self-collision to guarantee zero penetration
        if (!colliders.empty()) {
            solve_colliders(colliders);
        }
        for (uint32_t i = 0u; i < n; ++i) {
            if (inv_masses_[i] <= 0.0f) {
                positions_[i] = pin_targets_[i];
            }
        }

        // 8. Optional stress-based tearing
        evaluate_tearing();

        // 9. Derive XPBD velocities from corrected positions
        const float inv_h = 1.0f / h;
        for (uint32_t i = 0u; i < n; ++i) {
            if (inv_masses_[i] <= 0.0f) {
                velocities_[i] = Float3{0.0f, 0.0f, 0.0f};
                continue;
            }
            Vec3 v = (Vec3(positions_[i]) - Vec3(prev_positions_[i])) * inv_h;
            const float sp = length(v);
            if (!std::isfinite(sp)) {
                positions_[i] = prev_positions_[i];
                v = Vec3::zero();
            } else if (sp > kMaxParticleSpeed) {
                v = v * (kMaxParticleSpeed / sp);
            }
            velocities_[i] = v.to_float3();
        }
    }

    ++step_count_;
    recompute_normals();
}

void ClothSim::recompute_normals() noexcept {
    const uint32_t n = vertex_count();
    for (uint32_t i = 0u; i < n; ++i) {
        Vec3 n_accum = Vec3::zero();
        Vec3 t_accum = Vec3::zero();
        const uint32_t begin = vtx_tri_offsets_[i];
        const uint32_t end = vtx_tri_offsets_[i + 1u];
        for (uint32_t k = begin; k < end; ++k) {
            const ClothTriangle& tri = triangles_[vtx_tri_indices_[k]];
            if (tri.torn != 0u) continue;
            const Vec3 p0(positions_[tri.i0]);
            const Vec3 p1(positions_[tri.i1]);
            const Vec3 p2(positions_[tri.i2]);
            const Vec3 e1 = p1 - p0;
            const Vec3 e2 = p2 - p0;
            n_accum += cross(e1, e2);

            const Float2& uv0 = uvs_[tri.i0];
            const Float2& uv1 = uvs_[tri.i1];
            const Float2& uv2 = uvs_[tri.i2];
            const float du1 = uv1.x - uv0.x;
            const float dv1 = uv1.y - uv0.y;
            const float du2 = uv2.x - uv0.x;
            const float dv2 = uv2.y - uv0.y;
            const float det = du1 * dv2 - du2 * dv1;
            if (std::abs(det) > 1e-8f) {
                t_accum += (e1 * dv2 - e2 * dv1) * (1.0f / det);
            } else {
                t_accum += e1;
            }
        }
        const Vec3 unit_n = safe_normalize_v3(n_accum, Vec3(0.0f, 0.0f, 1.0f));
        // Gram-Schmidt orthogonalize tangent
        Vec3 ortho_t = t_accum - unit_n * dot(t_accum, unit_n);
        if (length_sq(ortho_t) <= 1e-10f) {
            const Vec3 ref = (std::abs(unit_n.y) < 0.9f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
            ortho_t = cross(ref, unit_n);
        }
        normals_[i] = unit_n.to_float3();
        tangents_[i] = safe_normalize_v3(ortho_t, Vec3(1.0f, 0.0f, 0.0f)).to_float3();
    }
}

assets::MeshData ClothSim::build_render_mesh_data(const Mat4& inv_entity_world) const {
    assets::MeshData mesh{};
    const uint32_t n = vertex_count();
    const uint32_t tcount = triangle_count();
    if (n == 0u || tcount == 0u) {
        return mesh;
    }

    mesh.vertices.resize(render_vertex_count());
    pack_render_vertices(mesh.vertices, inv_entity_world);

    mesh.indices.reserve(static_cast<size_t>(tcount) * 6u);
    if (desc_.enable_tearing) {
        // Per-triangle unshared vertices (6 per cloth triangle: 3 front + 3 back) so live tearing
        // can cleanly collapse torn triangles to zero area without mutating the static index buffer.
        for (uint32_t t = 0u; t < tcount; ++t) {
            const uint32_t base = t * 6u;
            mesh.indices.push_back(base + 0u);
            mesh.indices.push_back(base + 1u);
            mesh.indices.push_back(base + 2u);
            mesh.indices.push_back(base + 3u);
            mesh.indices.push_back(base + 4u);
            mesh.indices.push_back(base + 5u);
        }
    } else {
        for (const ClothTriangle& tri : triangles_) {
            if (tri.torn != 0u) {
                mesh.indices.push_back(0u); mesh.indices.push_back(0u); mesh.indices.push_back(0u);
                mesh.indices.push_back(0u); mesh.indices.push_back(0u); mesh.indices.push_back(0u);
            } else {
                // Front face
                mesh.indices.push_back(tri.i0);
                mesh.indices.push_back(tri.i1);
                mesh.indices.push_back(tri.i2);
                // Back face (reversed winding, vertices [n .. 2n-1] with inverted normals)
                mesh.indices.push_back(n + tri.i0);
                mesh.indices.push_back(n + tri.i2);
                mesh.indices.push_back(n + tri.i1);
            }
        }
    }

    assets::compute_mesh_bounds(mesh);
    return mesh;
}

void ClothSim::pack_render_vertices(std::span<assets::PackedVertex> out_vertices,
                                    const Mat4& inv_entity_world,
                                    Float4* out_local_bounding_sphere) const noexcept {
    const uint32_t n = vertex_count();
    const uint32_t rv = render_vertex_count();
    if (n == 0u || rv == 0u || out_vertices.size() < static_cast<size_t>(rv)) {
        return;
    }

    const float half_t = std::max(desc_.half_thickness, 0.0005f);
    Vec3 bmin(std::numeric_limits<float>::max());
    Vec3 bmax(std::numeric_limits<float>::lowest());

    if (desc_.enable_tearing) {
        const uint32_t tcount = triangle_count();
        for (uint32_t t = 0u; t < tcount; ++t) {
            const ClothTriangle& tri = triangles_[t];
            const size_t base = static_cast<size_t>(t) * 6u;
            if (tri.torn != 0u) {
                const Vec3 lp0 = inv_entity_world.transform_point(Vec3(positions_[tri.i0]));
                const assets::PackedVertex deg = assets::pack_vertex(
                    lp0.to_float3(), Float3{0.0f, 1.0f, 0.0f}, Float3{1.0f, 0.0f, 0.0f}, uvs_[tri.i0]);
                for (size_t k = 0u; k < 6u; ++k) {
                    out_vertices[base + k] = deg;
                }
                continue;
            }
            const uint32_t idx_f[3] = {tri.i0, tri.i1, tri.i2};
            const uint32_t idx_b[3] = {tri.i0, tri.i2, tri.i1};
            for (uint32_t k = 0u; k < 3u; ++k) {
                const uint32_t vi = idx_f[k];
                const Vec3 lp = inv_entity_world.transform_point(Vec3(positions_[vi]));
                const Vec3 ln = transform_normal_mat4(inv_entity_world, Vec3(normals_[vi]));
                const Vec3 lt = transform_normal_mat4(inv_entity_world, Vec3(tangents_[vi]));
                const Vec3 pf = lp + ln * half_t;
                out_vertices[base + k] = assets::pack_vertex(pf.to_float3(), ln.to_float3(), lt.to_float3(), uvs_[vi]);
                bmin = min(bmin, pf);
                bmax = max(bmax, pf);
            }
            for (uint32_t k = 0u; k < 3u; ++k) {
                const uint32_t vi = idx_b[k];
                const Vec3 lp = inv_entity_world.transform_point(Vec3(positions_[vi]));
                const Vec3 ln = transform_normal_mat4(inv_entity_world, Vec3(normals_[vi]));
                const Vec3 lt = transform_normal_mat4(inv_entity_world, Vec3(tangents_[vi]));
                const Vec3 pb = lp - ln * half_t;
                out_vertices[base + 3u + k] = assets::pack_vertex(pb.to_float3(), (-ln).to_float3(), lt.to_float3(), uvs_[vi]);
                bmin = min(bmin, pb);
                bmax = max(bmax, pb);
            }
        }
    } else {
        for (uint32_t i = 0u; i < n; ++i) {
            const Vec3 lp = inv_entity_world.transform_point(Vec3(positions_[i]));
            const Vec3 ln = transform_normal_mat4(inv_entity_world, Vec3(normals_[i]));
            const Vec3 lt = transform_normal_mat4(inv_entity_world, Vec3(tangents_[i]));
            const Float2 uv = uvs_[i];

            const Vec3 p_front = lp + ln * half_t;
            const Vec3 p_back = lp - ln * half_t;

            out_vertices[i] = assets::pack_vertex(p_front.to_float3(), ln.to_float3(), lt.to_float3(), uv);
            out_vertices[static_cast<size_t>(n) + i] =
                assets::pack_vertex(p_back.to_float3(), (-ln).to_float3(), lt.to_float3(), uv);

            bmin = min(bmin, min(p_front, p_back));
            bmax = max(bmax, max(p_front, p_back));
        }
    }

    if (out_local_bounding_sphere != nullptr) {
        if (bmin.x > bmax.x) {
            *out_local_bounding_sphere = Float4{0.0f, 0.0f, 0.0f, 0.25f};
        } else {
            const Vec3 center = (bmin + bmax) * 0.5f;
            const float radius = std::max(length(bmax - center) * 1.15f, 0.25f);
            *out_local_bounding_sphere = Float4{center.x, center.y, center.z, radius};
        }
    }
}

uint64_t ClothSim::compute_state_hash() const noexcept {
    uint64_t h = kFnvOffset;
    fnv_mix_u32(h, vertex_count());
    fnv_mix_u32(h, triangle_count());
    fnv_mix_f32(h, sim_time_);
    fnv_mix_u64(h, step_count_);
    fnv_mix_u32(h, torn_edge_count_);
    fnv_mix_u32(h, torn_triangle_count_);

    for (size_t i = 0u; i < positions_.size(); ++i) {
        fnv_mix_f32(h, positions_[i].x);
        fnv_mix_f32(h, positions_[i].y);
        fnv_mix_f32(h, positions_[i].z);
        fnv_mix_f32(h, velocities_[i].x);
        fnv_mix_f32(h, velocities_[i].y);
        fnv_mix_f32(h, velocities_[i].z);
    }
    for (const ClothStretchConstraint& sc : stretch_constraints_) {
        fnv_mix_u8(h, sc.active);
    }
    for (const ClothTriangle& tri : triangles_) {
        fnv_mix_u8(h, tri.torn);
    }
    return h;
}

ClothSimSnapshot ClothSim::capture_snapshot() const {
    ClothSimSnapshot snap{};
    snap.positions.assign(positions_.begin(), positions_.end());
    snap.prev_positions.assign(prev_positions_.begin(), prev_positions_.end());
    snap.velocities.assign(velocities_.begin(), velocities_.end());
    snap.inv_masses.assign(inv_masses_.begin(), inv_masses_.end());
    snap.stretch_active.resize(stretch_constraints_.size());
    for (size_t i = 0u; i < stretch_constraints_.size(); ++i) {
        snap.stretch_active[i] = stretch_constraints_[i].active;
    }
    snap.bend_active.resize(bend_constraints_.size());
    for (size_t i = 0u; i < bend_constraints_.size(); ++i) {
        snap.bend_active[i] = bend_constraints_[i].active;
    }
    snap.tri_torn.resize(triangles_.size());
    for (size_t i = 0u; i < triangles_.size(); ++i) {
        snap.tri_torn[i] = triangles_[i].torn;
    }
    snap.bone_pins.assign(bone_pins_.begin(), bone_pins_.end());
    snap.sim_time = sim_time_;
    snap.step_count = step_count_;
    snap.torn_edge_count = torn_edge_count_;
    snap.torn_triangle_count = torn_triangle_count_;
    return snap;
}

bool ClothSim::restore_snapshot(const ClothSimSnapshot& snap) {
    if (positions_.empty() ||
        snap.positions.size() != positions_.size() ||
        snap.prev_positions.size() != prev_positions_.size() ||
        snap.velocities.size() != velocities_.size() ||
        snap.inv_masses.size() != inv_masses_.size()) {
        return false;
    }
    if (!snap.stretch_active.empty() && snap.stretch_active.size() != stretch_constraints_.size()) {
        return false;
    }
    if (!snap.bend_active.empty() && snap.bend_active.size() != bend_constraints_.size()) {
        return false;
    }
    if (!snap.tri_torn.empty() && snap.tri_torn.size() != triangles_.size()) {
        return false;
    }
    if (!std::isfinite(snap.sim_time) || snap.sim_time < 0.0f) {
        return false;
    }
    auto finite_f3 = [](const Float3& v) noexcept {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    for (size_t i = 0u; i < positions_.size(); ++i) {
        if (!finite_f3(snap.positions[i]) ||
            !finite_f3(snap.prev_positions[i]) ||
            !finite_f3(snap.velocities[i]) ||
            !std::isfinite(snap.inv_masses[i]) ||
            snap.inv_masses[i] < 0.0f) {
            return false;
        }
    }
    for (const ClothBonePin& bp : snap.bone_pins) {
        if (bp.vertex_index >= positions_.size() || !finite_f3(bp.local_offset)) {
            return false;
        }
    }

    for (size_t i = 0u; i < positions_.size(); ++i) {
        positions_[i] = snap.positions[i];
        prev_positions_[i] = snap.prev_positions[i];
        velocities_[i] = snap.velocities[i];
        inv_masses_[i] = snap.inv_masses[i];
        if (inv_masses_[i] <= 0.0f) {
            pin_targets_[i] = positions_[i];
        }
    }
    if (snap.stretch_active.size() == stretch_constraints_.size()) {
        for (size_t i = 0u; i < stretch_constraints_.size(); ++i) {
            stretch_constraints_[i].active = snap.stretch_active[i];
        }
    }
    if (snap.bend_active.size() == bend_constraints_.size()) {
        for (size_t i = 0u; i < bend_constraints_.size(); ++i) {
            bend_constraints_[i].active = snap.bend_active[i];
        }
    }
    if (snap.tri_torn.size() == triangles_.size()) {
        for (size_t i = 0u; i < triangles_.size(); ++i) {
            triangles_[i].torn = snap.tri_torn[i];
        }
    }
    bone_pins_.clear();
    bone_pins_.reserve(snap.bone_pins.size());
    for (const ClothBonePin& bp : snap.bone_pins) {
        bone_pins_.push_back(bp);
    }
    sim_time_ = snap.sim_time;
    step_count_ = snap.step_count;
    torn_edge_count_ = snap.torn_edge_count;
    torn_triangle_count_ = snap.torn_triangle_count;
    recompute_normals();
    return true;
}

ClothSimStats ClothSim::stats() const noexcept {
    ClothSimStats st{};
    st.vertex_count = vertex_count();
    st.triangle_count = triangle_count();
    st.stretch_constraint_count = static_cast<uint32_t>(stretch_constraints_.size());
    st.bend_constraint_count = static_cast<uint32_t>(bend_constraints_.size());
    st.tether_constraint_count = static_cast<uint32_t>(tether_constraints_.size());
    st.self_collision_pairs_last_step = self_collision_pairs_last_step_;
    st.torn_edge_count = torn_edge_count_;
    st.torn_triangle_count = torn_triangle_count_;

    for (size_t i = 0u; i < positions_.size(); ++i) {
        const Float3& p = positions_[i];
        const Float3& v = velocities_[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
            !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
            st.has_non_finite = true;
        }
        if (inv_masses_[i] <= 0.0f) {
            ++st.pinned_count;
        } else {
            const float m = 1.0f / inv_masses_[i];
            st.kinetic_energy += 0.5f * m * length_sq(Vec3(v));
        }
    }
    for (const ClothStretchConstraint& sc : stretch_constraints_) {
        if (sc.active == 0u || sc.rest_length <= 1e-6f) continue;
        const float dist = length(Vec3(positions_[sc.i1]) - Vec3(positions_[sc.i0]));
        const float strain = std::abs(dist - sc.rest_length) / sc.rest_length;
        st.max_stretch_strain = std::max(st.max_stretch_strain, strain);
    }
    return st;
}

ClothSimDesc cloth_desc_from_component(const ecs::ClothComponent& comp,
                                       Vec3 world_gravity) noexcept {
    ClothSimDesc d{};
    d.cols = std::clamp(comp.cols, 2u, 128u);
    d.rows = std::clamp(comp.rows, 2u, 128u);
    d.width = std::max(comp.width, 0.05f);
    d.height = std::max(comp.height, 0.05f);
    d.bottom_width = (comp.bottom_width > 0.01f) ? comp.bottom_width : d.width;
    d.pin_mode = static_cast<ClothPinMode>(std::min<uint8_t>(comp.pin_mode, 4u));
    d.gravity = (world_gravity * comp.gravity_scale).to_float3();
    d.wind_velocity = comp.wind_velocity;
    d.wind_turbulence = comp.wind_turbulence;
    d.drag_coeff = comp.drag_coeff;
    d.lift_coeff = comp.lift_coeff;
    d.stretch_compliance = comp.stretch_compliance;
    d.shear_compliance = comp.shear_compliance;
    d.bend_compliance = comp.bend_compliance;
    d.tether_max_stretch = comp.tether_max_stretch;
    d.damping = comp.damping;
    d.friction = comp.friction;
    d.half_thickness = comp.half_thickness;
    d.substeps = std::clamp(comp.substeps, 1u, 16u);
    d.solver_iterations = std::clamp(comp.solver_iterations, 1u, 16u);
    d.enable_self_collision = comp.enable_self_collision;
    d.self_collision_thickness = comp.self_collision_thickness;
    d.enable_tearing = comp.enable_tearing;
    d.tear_strain_threshold = comp.tear_strain_threshold;
    return d;
}

ClothSim& ensure_cloth_sim(ecs::ClothComponent& comp, const Mat4& entity_world_matrix) {
    ClothSim* sim = get_cloth_sim(comp);
    if (!sim || !sim->is_initialized()) {
        auto ptr = std::make_shared<ClothSim>();
        const ClothSimDesc desc = cloth_desc_from_component(comp, Vec3(0.0f, -9.81f, 0.0f));
        ptr->init_grid(desc, entity_world_matrix);
        comp.cloth_sim = ptr;
        return *ptr;
    }
    return *sim;
}

ClothSim* get_cloth_sim(ecs::ClothComponent& comp) noexcept {
    return static_cast<ClothSim*>(comp.cloth_sim.get());
}

const ClothSim* get_cloth_sim(const ecs::ClothComponent& comp) noexcept {
    return static_cast<const ClothSim*>(comp.cloth_sim.get());
}

void collect_cloth_colliders_for_entity(const ecs::World& world,
                                        ecs::Entity cloth_entity,
                                        const ecs::ClothComponent& comp,
                                        const PhysicsWorld* physics_world,
                                        std::vector<ClothCollider>& out_colliders) {
    out_colliders.clear();
    if (comp.collide_with_ground) {
        out_colliders.push_back(ClothCollider::make_plane(
            Float3{0.0f, 1.0f, 0.0f}, comp.ground_y, comp.friction, 0.015f));
    }

    if (comp.has_body_capsule) {
        ecs::Entity cap_ent = cloth_entity;
        if (!comp.capsule_entity_name.empty()) {
            const ecs::Entity named = find_entity_by_name(world, comp.capsule_entity_name);
            if (named.is_valid()) cap_ent = named;
        } else if (!comp.skeleton_entity_name.empty()) {
            const ecs::Entity named = find_entity_by_name(world, comp.skeleton_entity_name);
            if (named.is_valid()) cap_ent = named;
        } else if (const auto* hc = world.get<ecs::HierarchyComponent>(cloth_entity);
                   hc && hc->parent.is_valid() && world.is_alive(hc->parent)) {
            cap_ent = hc->parent;
        }
        const Mat4 cap_wm = resolve_entity_world_matrix(world, cap_ent);
        const Vec3 wa = cap_wm.transform_point(Vec3(comp.capsule_a));
        const Vec3 wb = cap_wm.transform_point(Vec3(comp.capsule_b));
        out_colliders.push_back(ClothCollider::make_capsule(
            wa.to_float3(), wb.to_float3(), std::max(comp.capsule_radius, 0.02f), comp.friction, 0.02f));
    }

    if (comp.collide_with_physics_world && physics_world != nullptr) {
        const Mat4 cloth_wm = resolve_entity_world_matrix(world, cloth_entity);
        const Vec3 cloth_origin = cloth_wm.cols[3].xyz();
        const float max_dist = std::max(comp.width, comp.height) + 4.0f;
        const float max_dist2 = max_dist * max_dist;

        std::vector<PhysicsWorld::BodyDebugInfo> bodies;
        physics_world->collect_debug_bodies(bodies);
        for (const auto& b : bodies) {
            if (b.is_trigger || b.entity == cloth_entity) continue;
            if (out_colliders.size() >= 16u) break;
            if (b.shape_type == ecs::ShapeType::Sphere) {
                if (length_sq(b.position - cloth_origin) > max_dist2) continue;
                const ColliderShape cs = physics_world->body_collider(b.handle);
                out_colliders.push_back(ClothCollider::make_sphere(
                    b.position.to_float3(), cs.radius, comp.friction, 0.015f));
            } else if (b.shape_type == ecs::ShapeType::Capsule) {
                if (length_sq(b.position - cloth_origin) > max_dist2) continue;
                const ColliderShape cs = physics_world->body_collider(b.handle);
                const Vec3 up = b.rotation.rotate(Vec3(0.0f, cs.half_height, 0.0f));
                out_colliders.push_back(ClothCollider::make_capsule(
                    (b.position - up).to_float3(),
                    (b.position + up).to_float3(),
                    cs.radius,
                    comp.friction,
                    0.015f));
            }
        }
    }
}

void step_world_cloth(ecs::World& world,
                      const PhysicsWorld* physics_world,
                      float fixed_dt,
                      Vec3 world_gravity,
                      const BoneMatrixLookupFn& bone_lookup,
                      const BoneIndexLookupFn& bone_index_lookup) {
    if (!std::isfinite(fixed_dt) || fixed_dt <= 0.0f) {
        return;
    }

    std::vector<ClothCollider> colliders;
    std::vector<Mat4> bone_mats;
    std::vector<ecs::Entity> cloth_entities;

    world.each<ecs::ClothComponent>([&](ecs::Entity e, const ecs::ClothComponent& cc) {
        if (cc.enabled) {
            cloth_entities.push_back(e);
        }
    });

    // Deterministic entity order by entity index
    std::sort(cloth_entities.begin(), cloth_entities.end(),
              [](ecs::Entity a, ecs::Entity b) noexcept {
                  return (a.index != b.index) ? (a.index < b.index) : (a.generation < b.generation);
              });

    for (ecs::Entity e : cloth_entities) {
        auto* cc = world.get<ecs::ClothComponent>(e);
        if (!cc || !cc->enabled) continue;

        const Mat4 wm = resolve_entity_world_matrix(world, e);
        const bool was_uninit = (get_cloth_sim(*cc) == nullptr || !get_cloth_sim(*cc)->is_initialized());
        ClothSim& sim = ensure_cloth_sim(*cc, wm);
        sim.set_desc(cloth_desc_from_component(*cc, world_gravity));

        // Resolve optional skinned bone attachment
        bone_mats.clear();
        ecs::Entity skel_ent = ecs::Entity::null();
        if (!cc->skeleton_entity_name.empty()) {
            skel_ent = find_entity_by_name(world, cc->skeleton_entity_name);
        } else if (world.has<ecs::SkinnedMeshComponent>(e)) {
            skel_ent = e;
        } else if (const auto* hc = world.get<ecs::HierarchyComponent>(e);
                   hc && hc->parent.is_valid() && world.has<ecs::SkinnedMeshComponent>(hc->parent)) {
            skel_ent = hc->parent;
        }

        bool has_bone_pins = false;
        if (skel_ent.is_valid() && !cc->attach_bone_name.empty() && bone_lookup && bone_index_lookup) {
            const int32_t j_idx = bone_index_lookup(skel_ent, cc->attach_bone_name);
            if (j_idx >= 0 && bone_lookup(skel_ent, bone_mats) &&
                static_cast<size_t>(j_idx) < bone_mats.size()) {
                const uint32_t bone_u = static_cast<uint32_t>(j_idx);
                const Mat4 bone_wm = bone_mats[bone_u];
                if (was_uninit && sim.step_count() == 0u) {
                    // Brand-new cloth: initialize grid in local bone frame and bind collar pins
                    const Mat4 offset_m = bone_wm * Mat4::translate(Vec3(cc->attach_offset));
                    const ClothSimDesc desc = cloth_desc_from_component(*cc, world_gravity);
                    sim.init_grid(desc, offset_m);
                    sim.attach_pinned_vertices_to_bone(bone_u, bone_wm);
                } else if (sim.bone_pins().empty()) {
                    // Never wipe restored/already-stepped simulation state!
                    // Re-attach existing pinned vertices in-place to the bone transform.
                    if (sim.step_count() == 0u) {
                        const Mat4 offset_m = bone_wm * Mat4::translate(Vec3(cc->attach_offset));
                        const ClothSimDesc desc = cloth_desc_from_component(*cc, world_gravity);
                        sim.init_grid(desc, offset_m);
                    }
                    sim.attach_pinned_vertices_to_bone(bone_u, bone_wm);
                }
                has_bone_pins = true;
            }
        }

        // If no skeleton bone pins, keep pinned vertices tracking entity transform dynamically
        if (!has_bone_pins) {
            const uint32_t cols = sim.desc().cols;
            const uint32_t rows = sim.desc().rows;
            const uint32_t expected = (cols + 1u) * (rows + 1u);
            if (sim.vertex_count() == expected) {
                const float w_top = sim.desc().width;
                const float w_bot = sim.desc().bottom_width;
                const float h_tot = sim.desc().height;
                for (uint32_t r = 0u; r <= rows; ++r) {
                    const float v = static_cast<float>(r) / static_cast<float>(rows);
                    const float row_w = w_top + (w_bot - w_top) * v;
                    const float y = -v * h_tot;
                    const float z_curve = (sim.desc().pin_mode == ClothPinMode::CapeShoulders)
                        ? (-0.14f - 0.16f * v)
                        : 0.0f;
                    for (uint32_t c = 0u; c <= cols; ++c) {
                        const uint32_t idx = r * (cols + 1u) + c;
                        if (sim.inv_masses()[idx] <= 0.0f) {
                            const float u = static_cast<float>(c) / static_cast<float>(cols);
                            const float x = (u - 0.5f) * row_w;
                            const Vec3 wp = wm.transform_point(Vec3(x, y, z_curve) + Vec3(cc->attach_offset));
                            sim.set_pin_world_position(idx, wp.to_float3());
                        }
                    }
                }
            }
        }

        collect_cloth_colliders_for_entity(world, e, *cc, physics_world, colliders);
        sim.step(fixed_dt, colliders, bone_mats);
    }
}

} // namespace stratum::physics
