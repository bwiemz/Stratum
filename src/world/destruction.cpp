#include "stratum/world/destruction.hpp"

#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <queue>
#include <unordered_map>

namespace stratum::world {

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

struct DetPcg32 {
    uint64_t state = 0x853c49e6748fea9bULL;
    uint64_t inc = 0xda3e39cb94b95bdbULL;

    void seed(uint64_t init_state, uint64_t init_seq = 1ULL) noexcept {
        state = 0ULL;
        inc = (init_seq << 1u) | 1ULL;
        (void)next_u32();
        state += init_state;
        (void)next_u32();
    }

    [[nodiscard]] uint32_t next_u32() noexcept {
        const uint64_t old = state;
        state = old * 6364136223846793005ULL + inc;
        const uint32_t xorshifted = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
        const uint32_t rot = static_cast<uint32_t>(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
    }

    [[nodiscard]] float next_f32() noexcept {
        return static_cast<float>(next_u32() >> 8u) * (1.0f / 16777216.0f);
    }

    [[nodiscard]] float next_range(float lo, float hi) noexcept {
        return lo + (hi - lo) * next_f32();
    }
};

[[nodiscard]] inline bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool is_finite_f4(Float4 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

[[nodiscard]] inline bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool is_valid_aabb(const AABB& b) noexcept {
    return is_finite_vec3(b.min) && is_finite_vec3(b.max) &&
           b.min.x <= b.max.x && b.min.y <= b.max.y && b.min.z <= b.max.z;
}

[[nodiscard]] inline bool is_valid_quat(Quat q) noexcept {
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
        return false;
    }
    const float len_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return std::isfinite(len_sq) && len_sq > 1e-6f;
}

inline void fnv_mix_u8(uint64_t& h, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= kFnvPrime;
}

inline void fnv_mix_u32(uint64_t& h, uint32_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= kFnvPrime;
}

inline void fnv_mix_u64(uint64_t& h, uint64_t v) noexcept {
    h ^= v;
    h *= kFnvPrime;
}

inline void fnv_mix_f32(uint64_t& h, float f) noexcept {
    if (std::isnan(f)) {
        fnv_mix_u32(h, 0x7FC00000u);
        return;
    }
    if (f == 0.0f) {
        f = 0.0f;
    }
    fnv_mix_u32(h, std::bit_cast<uint32_t>(f));
}

inline void fnv_mix_f3(uint64_t& h, Float3 v) noexcept {
    fnv_mix_f32(h, v.x);
    fnv_mix_f32(h, v.y);
    fnv_mix_f32(h, v.z);
}

inline void fnv_mix_quat(uint64_t& h, Quat q) noexcept {
    fnv_mix_f32(h, q.x);
    fnv_mix_f32(h, q.y);
    fnv_mix_f32(h, q.z);
    fnv_mix_f32(h, q.w);
}

[[nodiscard]] inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

[[nodiscard]] scene::EntityId derive_deterministic_pid(scene::EntityId base_id,
                                                       uint64_t salt_a,
                                                       uint64_t salt_b) noexcept {
    scene::EntityId out{};
    out.hi = splitmix64(base_id.hi ^ splitmix64(salt_a + 0xD3B21501ULL));
    out.lo = splitmix64(base_id.lo ^ splitmix64(salt_b + 0xF2AC7017ULL));
    if (out.hi == 0ULL && out.lo == 0ULL) {
        out.lo = 1ULL;
    }
    return out;
}

[[nodiscard]] scene::EntityId read_entity_pid(const ecs::World& world, ecs::Entity e) noexcept {
    if (!e.is_valid() || !world.is_alive(e)) {
        return {};
    }
    if (const auto* pid = world.get<ecs::PersistentIdComponent>(e)) {
        return scene::EntityId{pid->hi, pid->lo};
    }
    return {};
}

[[nodiscard]] Vec3 rotate_vec_by_quat(Quat q, Vec3 v) noexcept {
    const Quat nq = q.normalized();
    const Vec3 qv(nq.x, nq.y, nq.z);
    const Vec3 t = cross(qv, v) * 2.0f;
    return v + t * nq.w + cross(qv, t);
}

[[nodiscard]] float distance_to_oriented_box(Vec3 point_world,
                                             Vec3 box_center,
                                             Quat box_rot,
                                             Vec3 half_extents) noexcept {
    const Quat inv_rot = box_rot.normalized().conjugate();
    const Vec3 local = rotate_vec_by_quat(inv_rot, point_world - box_center);
    const float dx = std::max(0.0f, std::abs(local.x) - half_extents.x);
    const float dy = std::max(0.0f, std::abs(local.y) - half_extents.y);
    const float dz = std::max(0.0f, std::abs(local.z) - half_extents.z);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

} // namespace

// --- FracturePattern ---

bool FracturePattern::is_valid() const noexcept {
    if (!is_finite_f3(half_extents) ||
        half_extents.x <= 1e-3f || half_extents.y <= 1e-3f || half_extents.z <= 1e-3f ||
        half_extents.x > 1000.0f || half_extents.y > 1000.0f || half_extents.z > 1000.0f) {
        return false;
    }
    const size_t n = chunks.size();
    if (n < kMinFractureChunks || n > kMaxFractureChunks) {
        return false;
    }
    double mass_sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const FractureChunkDesc& ch = chunks[i];
        if (ch.chunk_index != static_cast<uint32_t>(i)) {
            return false;
        }
        if (!is_finite_f3(ch.local_centroid) || !is_finite_f3(ch.half_extents)) {
            return false;
        }
        if (ch.half_extents.x <= 1e-4f || ch.half_extents.y <= 1e-4f || ch.half_extents.z <= 1e-4f) {
            return false;
        }
        if (!std::isfinite(ch.mass_fraction) || ch.mass_fraction <= 0.0f || ch.mass_fraction > 1.0f) {
            return false;
        }
        for (uint32_t nb : ch.neighbors) {
            if (nb >= static_cast<uint32_t>(n) || nb == ch.chunk_index) {
                return false;
            }
        }
        mass_sum += static_cast<double>(ch.mass_fraction);
    }
    return std::abs(mass_sum - 1.0) <= 1e-4;
}

uint32_t FracturePattern::grounded_chunk_count() const noexcept {
    uint32_t cnt = 0u;
    for (const FractureChunkDesc& ch : chunks) {
        if (ch.is_grounded_support) {
            ++cnt;
        }
    }
    return cnt;
}

Result<FracturePattern> generate_voronoi_fracture_pattern(Float3 half_extents,
                                                          uint32_t chunk_count,
                                                          uint64_t seed,
                                                          bool anchor_bottom) {
    if (!is_finite_f3(half_extents) ||
        half_extents.x <= 0.01f || half_extents.y <= 0.01f || half_extents.z <= 0.01f ||
        half_extents.x > 1000.0f || half_extents.y > 1000.0f || half_extents.z > 1000.0f) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "generate_voronoi_fracture_pattern: half_extents must be finite and within (0.01, 1000]"));
    }
    if (chunk_count < kMinFractureChunks || chunk_count > kMaxFractureChunks) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "generate_voronoi_fracture_pattern: chunk_count out of valid range [2, 256]"));
    }

    const float sx = half_extents.x * 2.0f;
    const float sy = half_extents.y * 2.0f;
    const float sz = half_extents.z * 2.0f;

    // Choose stratified site counts proportional to structure aspect ratio, guaranteeing
    // vertical stratification when anchor_bottom is true and chunk_count >= 3 so base-support
    // removal deterministically detaches upper unsupported sections!
    uint32_t ny = 1u;
    if (anchor_bottom && chunk_count >= 3u) {
        const float aspect_y = sy / std::max(0.1f, std::cbrt(sx * sy * sz));
        ny = static_cast<uint32_t>(std::clamp(
            static_cast<int>(std::lround(std::cbrt(static_cast<double>(chunk_count)) * static_cast<double>(aspect_y))),
            2,
            static_cast<int>(std::min<uint32_t>(chunk_count, 12u))));
    } else {
        ny = static_cast<uint32_t>(std::clamp(
            static_cast<int>(std::lround(std::cbrt(static_cast<double>(chunk_count)) *
                                         static_cast<double>(sy / std::max(0.1f, std::cbrt(sx * sy * sz))))),
            1,
            static_cast<int>(chunk_count)));
    }

    DetPcg32 rng{};
    rng.seed(seed ^ 0x564F524F4E4F4931ULL, 0x17u);

    std::vector<Vec3> sites;
    sites.reserve(chunk_count);
    for (uint32_t i = 0u; i < chunk_count; ++i) {
        // Assign strata across Y deterministically (bottom stratum first, upper strata above)
        const uint32_t layer_idx = (i * ny) / chunk_count;
        const float y0 = -half_extents.y + (static_cast<float>(layer_idx) / static_cast<float>(ny)) * sy;
        const float y1 = -half_extents.y + (static_cast<float>(layer_idx + 1u) / static_cast<float>(ny)) * sy;
        const float layer_h = y1 - y0;

        // Within each stratum, spread horizontally across X/Z using stratified sub-cells + PCG jitter
        const uint32_t first_in_layer = (layer_idx * chunk_count + ny - 1u) / ny;
        const uint32_t next_layer_start = ((layer_idx + 1u) * chunk_count + ny - 1u) / ny;
        const uint32_t count_in_layer = std::max(1u, next_layer_start - first_in_layer);
        const uint32_t local_idx = (i >= first_in_layer) ? (i - first_in_layer) : 0u;

        const uint32_t nx = std::max(1u, static_cast<uint32_t>(std::round(
            std::sqrt(static_cast<double>(count_in_layer) * static_cast<double>(sx / std::max(0.05f, sz))))));
        const uint32_t nz = std::max(1u, (count_in_layer + nx - 1u) / nx);
        const uint32_t ix = local_idx % nx;
        const uint32_t iz = std::min(nz - 1u, local_idx / nx);

        const float cell_w = sx / static_cast<float>(nx);
        const float cell_d = sz / static_cast<float>(nz);
        const float px = -half_extents.x + (static_cast<float>(ix) + rng.next_range(0.18f, 0.82f)) * cell_w;
        const float py = y0 + rng.next_range(0.18f, 0.82f) * layer_h;
        const float pz = -half_extents.z + (static_cast<float>(iz) + rng.next_range(0.18f, 0.82f)) * cell_d;
        sites.emplace_back(
            std::clamp(px, -half_extents.x * 0.96f, half_extents.x * 0.96f),
            std::clamp(py, -half_extents.y * 0.96f, half_extents.y * 0.96f),
            std::clamp(pz, -half_extents.z * 0.96f, half_extents.z * 0.96f));
    }

    // Choose deterministic 3D voxel partition grid (bounded <= 4096 voxels, fast & exact volume ratios)
    const uint32_t base_res = (chunk_count <= 16u) ? 10u : ((chunk_count <= 64u) ? 12u : 16u);
    const float max_side = std::max({sx, sy, sz, 0.1f});
    const uint32_t vx = std::clamp(
        static_cast<uint32_t>(std::round(static_cast<double>(base_res) * static_cast<double>(sx / max_side))),
        std::max(4u, base_res / 2u), 16u);
    const uint32_t vy = std::clamp(
        static_cast<uint32_t>(std::round(static_cast<double>(base_res) * static_cast<double>(sy / max_side))),
        std::max(4u, ny * 2u), 16u);
    const uint32_t vz = std::clamp(
        static_cast<uint32_t>(std::round(static_cast<double>(base_res) * static_cast<double>(sz / max_side))),
        std::max(4u, base_res / 2u), 16u);

    const size_t total_voxels = static_cast<size_t>(vx) * static_cast<size_t>(vy) * static_cast<size_t>(vz);
    const float step_x = sx / static_cast<float>(vx);
    const float step_y = sy / static_cast<float>(vy);
    const float step_z = sz / static_cast<float>(vz);

    auto voxel_index = [&](uint32_t ix, uint32_t iy, uint32_t iz) noexcept -> size_t {
        return (static_cast<size_t>(iy) * static_cast<size_t>(vz) + static_cast<size_t>(iz)) *
                   static_cast<size_t>(vx) +
               static_cast<size_t>(ix);
    };
    auto voxel_center = [&](uint32_t ix, uint32_t iy, uint32_t iz) noexcept -> Vec3 {
        return Vec3(
            -half_extents.x + (static_cast<float>(ix) + 0.5f) * step_x,
            -half_extents.y + (static_cast<float>(iy) + 0.5f) * step_y,
            -half_extents.z + (static_cast<float>(iz) + 0.5f) * step_z);
    };

    std::vector<uint32_t> owner(total_voxels, 0u);
    std::vector<uint32_t> counts(chunk_count, 0u);

    for (uint32_t iy = 0u; iy < vy; ++iy) {
        for (uint32_t iz = 0u; iz < vz; ++iz) {
            for (uint32_t ix = 0u; ix < vx; ++ix) {
                const Vec3 vc = voxel_center(ix, iy, iz);
                uint32_t best_site = 0u;
                float best_d2 = std::numeric_limits<float>::max();
                for (uint32_t s = 0u; s < chunk_count; ++s) {
                    const Vec3 diff = vc - sites[s];
                    const float d2 = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_site = s;
                    }
                }
                owner[voxel_index(ix, iy, iz)] = best_site;
                ++counts[best_site];
            }
        }
    }

    // Guarantee every Voronoi site owns at least one voxel (steal closest voxel from a multi-voxel owner)
    for (uint32_t s = 0u; s < chunk_count; ++s) {
        if (counts[s] > 0u) {
            continue;
        }
        size_t best_v = total_voxels;
        float best_d2 = std::numeric_limits<float>::max();
        for (uint32_t iy = 0u; iy < vy; ++iy) {
            for (uint32_t iz = 0u; iz < vz; ++iz) {
                for (uint32_t ix = 0u; ix < vx; ++ix) {
                    const size_t vi = voxel_index(ix, iy, iz);
                    if (counts[owner[vi]] <= 1u) {
                        continue;
                    }
                    const Vec3 diff = voxel_center(ix, iy, iz) - sites[s];
                    const float d2 = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_v = vi;
                    }
                }
            }
        }
        if (best_v < total_voxels) {
            --counts[owner[best_v]];
            owner[best_v] = s;
            ++counts[s];
        }
    }

    // Accumulate exact centroids, tight bounds, grounded support flags, and 6-connected face adjacency
    std::vector<double> sum_x(chunk_count, 0.0);
    std::vector<double> sum_y(chunk_count, 0.0);
    std::vector<double> sum_z(chunk_count, 0.0);
    std::vector<Float3> bmin(chunk_count, Float3{half_extents.x, half_extents.y, half_extents.z});
    std::vector<Float3> bmax(chunk_count, Float3{-half_extents.x, -half_extents.y, -half_extents.z});
    std::vector<uint8_t> grounded(chunk_count, 0u);
    std::vector<std::vector<uint32_t>> adj(chunk_count);

    const Vec3 v_half(step_x * 0.5f, step_y * 0.5f, step_z * 0.5f);
    for (uint32_t iy = 0u; iy < vy; ++iy) {
        for (uint32_t iz = 0u; iz < vz; ++iz) {
            for (uint32_t ix = 0u; ix < vx; ++ix) {
                const size_t vi = voxel_index(ix, iy, iz);
                const uint32_t c = owner[vi];
                const Vec3 vc = voxel_center(ix, iy, iz);
                sum_x[c] += static_cast<double>(vc.x);
                sum_y[c] += static_cast<double>(vc.y);
                sum_z[c] += static_cast<double>(vc.z);
                bmin[c].x = std::min(bmin[c].x, vc.x - v_half.x);
                bmin[c].y = std::min(bmin[c].y, vc.y - v_half.y);
                bmin[c].z = std::min(bmin[c].z, vc.z - v_half.z);
                bmax[c].x = std::max(bmax[c].x, vc.x + v_half.x);
                bmax[c].y = std::max(bmax[c].y, vc.y + v_half.y);
                bmax[c].z = std::max(bmax[c].z, vc.z + v_half.z);
                if (anchor_bottom && iy == 0u) {
                    grounded[c] = 1u;
                }

                auto link_pair = [&](uint32_t a, uint32_t b) {
                    if (a != b) {
                        adj[a].push_back(b);
                        adj[b].push_back(a);
                    }
                };
                if (ix + 1u < vx) link_pair(c, owner[voxel_index(ix + 1u, iy, iz)]);
                if (iy + 1u < vy) link_pair(c, owner[voxel_index(ix, iy + 1u, iz)]);
                if (iz + 1u < vz) link_pair(c, owner[voxel_index(ix, iy, iz + 1u)]);
            }
        }
    }

    FracturePattern pattern{};
    pattern.half_extents = half_extents;
    pattern.seed = seed;
    pattern.anchor_bottom = anchor_bottom;
    pattern.chunks.resize(chunk_count);

    double total_mass_acc = 0.0;
    uint32_t largest_chunk = 0u;
    uint32_t largest_count = 0u;

    for (uint32_t i = 0u; i < chunk_count; ++i) {
        FractureChunkDesc& ch = pattern.chunks[i];
        ch.chunk_index = i;
        const uint32_t cnt = std::max(1u, counts[i]);
        const double inv_cnt = 1.0 / static_cast<double>(cnt);
        ch.local_centroid = Float3{
            static_cast<float>(sum_x[i] * inv_cnt),
            static_cast<float>(sum_y[i] * inv_cnt),
            static_cast<float>(sum_z[i] * inv_cnt)
        };
        ch.half_extents = Float3{
            std::clamp((bmax[i].x - bmin[i].x) * 0.5f, 0.02f, half_extents.x),
            std::clamp((bmax[i].y - bmin[i].y) * 0.5f, 0.02f, half_extents.y),
            std::clamp((bmax[i].z - bmin[i].z) * 0.5f, 0.02f, half_extents.z)
        };
        const float mf = static_cast<float>(static_cast<double>(cnt) / static_cast<double>(total_voxels));
        ch.mass_fraction = mf;
        total_mass_acc += static_cast<double>(mf);
        if (cnt > largest_count) {
            largest_count = cnt;
            largest_chunk = i;
        }
        ch.is_grounded_support = (grounded[i] != 0u);

        auto& nbs = adj[i];
        std::sort(nbs.begin(), nbs.end());
        nbs.erase(std::unique(nbs.begin(), nbs.end()), nbs.end());
        ch.neighbors = std::move(nbs);
    }

    // Enforce strict floating-point mass conservation (|sum - 1.0| < 1e-6)
    const double diff = 1.0 - total_mass_acc;
    pattern.chunks[largest_chunk].mass_fraction =
        static_cast<float>(static_cast<double>(pattern.chunks[largest_chunk].mass_fraction) + diff);

    // Guarantee at least one grounded support when anchor_bottom is enabled
    if (anchor_bottom && pattern.grounded_chunk_count() == 0u) {
        uint32_t lowest_idx = 0u;
        float lowest_y = std::numeric_limits<float>::max();
        for (uint32_t i = 0u; i < chunk_count; ++i) {
            if (pattern.chunks[i].local_centroid.y < lowest_y) {
                lowest_y = pattern.chunks[i].local_centroid.y;
                lowest_idx = i;
            }
        }
        pattern.chunks[lowest_idx].is_grounded_support = true;
    }

    return pattern;
}

// --- EnvironmentInteractionSystem ---

void EnvironmentInteractionSystem::clear() noexcept {
    foliage_bends_.clear();
    surface_ripples_.clear();
    next_bend_id_ = 1u;
    next_ripple_id_ = 1u;
    water_surface_y_ = 0.0f;
}

void EnvironmentInteractionSystem::set_max_foliage_bends(uint32_t max_count) noexcept {
    max_foliage_bends_ = std::clamp(max_count, 1u, kMaxFoliageBendStamps);
    while (foliage_bends_.size() > max_foliage_bends_) {
        foliage_bends_.erase(foliage_bends_.begin());
    }
}

void EnvironmentInteractionSystem::set_max_surface_ripples(uint32_t max_count) noexcept {
    max_surface_ripples_ = std::clamp(max_count, 1u, kMaxSurfaceRipples);
    while (surface_ripples_.size() > max_surface_ripples_) {
        surface_ripples_.erase(surface_ripples_.begin());
    }
}

void EnvironmentInteractionSystem::set_water_surface_y(float y) noexcept {
    if (std::isfinite(y)) {
        water_surface_y_ = y;
    }
}

Result<uint32_t> EnvironmentInteractionSystem::stamp_foliage_bend(Float3 pos,
                                                                  Float3 dir,
                                                                  float radius,
                                                                  float strength,
                                                                  float decay_rate) {
    if (!is_finite_f3(pos) || !is_finite_f3(dir)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Non-finite pos/dir in stamp_foliage_bend"));
    }
    if (!std::isfinite(radius) || radius <= 0.0f || radius > 500.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid radius in stamp_foliage_bend"));
    }
    if (!std::isfinite(strength) || strength < 0.0f || strength > 10.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid strength in stamp_foliage_bend"));
    }
    if (!std::isfinite(decay_rate) || decay_rate < 0.0f || decay_rate > 1000.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid decay_rate in stamp_foliage_bend"));
    }

    if (strength <= 1e-4f) {
        return 0u;
    }

    while (foliage_bends_.size() >= max_foliage_bends_) {
        foliage_bends_.erase(foliage_bends_.begin());
    }

    FoliageBendInteract st{};
    st.pos = pos;
    st.dir = dir;
    st.radius = radius;
    st.strength = std::clamp(strength, 0.0f, 2.0f);
    st.decay_rate = decay_rate;
    st.age_sec = 0.0f;
    st.stamp_id = next_bend_id_++;
    foliage_bends_.push_back(st);
    return st.stamp_id;
}

Result<uint32_t> EnvironmentInteractionSystem::emit_surface_ripple(Float3 origin,
                                                                   float max_radius,
                                                                   float speed,
                                                                   float wavelength,
                                                                   float amplitude,
                                                                   float decay) {
    if (!is_finite_f3(origin)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Non-finite origin in emit_surface_ripple"));
    }
    if (!std::isfinite(max_radius) || max_radius <= 0.0f || max_radius > 500.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid max_radius in emit_surface_ripple"));
    }
    if (!std::isfinite(speed) || speed <= 0.0f || speed > 500.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid speed in emit_surface_ripple"));
    }
    if (!std::isfinite(wavelength) || wavelength < 0.02f || wavelength > 100.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid wavelength in emit_surface_ripple"));
    }
    if (!std::isfinite(amplitude) || amplitude < 0.0f || amplitude > 10.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid amplitude in emit_surface_ripple"));
    }
    if (!std::isfinite(decay) || decay < 0.0f || decay > 100.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid decay in emit_surface_ripple"));
    }

    if (amplitude <= 1e-5f) {
        return 0u;
    }

    while (surface_ripples_.size() >= max_surface_ripples_) {
        surface_ripples_.erase(surface_ripples_.begin());
    }

    SurfaceRipple rip{};
    rip.origin = origin;
    rip.radius = 0.0f;
    rip.max_radius = max_radius;
    rip.speed = speed;
    rip.wavelength = wavelength;
    rip.amplitude = amplitude;
    rip.decay = decay;
    rip.age_sec = 0.0f;
    rip.ripple_id = next_ripple_id_++;
    surface_ripples_.push_back(rip);
    return rip.ripple_id;
}

void EnvironmentInteractionSystem::step(float fixed_dt) noexcept {
    if (!std::isfinite(fixed_dt) || fixed_dt <= 0.0f) {
        return;
    }

    // 1. Decay & spring back foliage bend stamps
    size_t write_bend = 0u;
    for (size_t i = 0u; i < foliage_bends_.size(); ++i) {
        FoliageBendInteract& b = foliage_bends_[i];
        b.age_sec += fixed_dt;
        b.strength *= std::exp(-b.decay_rate * fixed_dt);
        if (std::isfinite(b.strength) && b.strength >= 1e-3f && b.age_sec < 120.0f) {
            if (write_bend != i) {
                foliage_bends_[write_bend] = b;
            }
            ++write_bend;
        }
    }
    foliage_bends_.resize(write_bend);

    // 2. Propagate & damp expanding water/surface ripples
    size_t write_rip = 0u;
    for (size_t i = 0u; i < surface_ripples_.size(); ++i) {
        SurfaceRipple& r = surface_ripples_[i];
        r.age_sec += fixed_dt;
        r.radius += r.speed * fixed_dt;
        const float eff_amp = r.amplitude * std::exp(-r.decay * r.age_sec);
        const bool alive =
            std::isfinite(r.radius) &&
            std::isfinite(eff_amp) &&
            eff_amp >= 1e-4f &&
            r.radius <= (r.max_radius + r.wavelength * 2.0f) &&
            r.age_sec < 120.0f;
        if (alive) {
            if (write_rip != i) {
                surface_ripples_[write_rip] = r;
            }
            ++write_rip;
        }
    }
    surface_ripples_.resize(write_rip);
}

Vec3 EnvironmentInteractionSystem::sample_foliage_bend(Vec3 world_pos) const noexcept {
    return terrain::evaluate_foliage_bend_vector(world_pos, foliage_bends_);
}

float EnvironmentInteractionSystem::sample_ripple_height(Float2 world_xz) const noexcept {
    if (!std::isfinite(world_xz.x) || !std::isfinite(world_xz.y) || surface_ripples_.empty()) {
        return 0.0f;
    }
    constexpr float kTwoPiF = 6.28318530717958647692f;
    float height_sum = 0.0f;
    for (const SurfaceRipple& r : surface_ripples_) {
        const float dx = world_xz.x - r.origin.x;
        const float dz = world_xz.y - r.origin.z;
        const float dist = std::sqrt(dx * dx + dz * dz);
        const float sigma = std::max(r.wavelength * 1.15f, 0.35f);
        const float delta = dist - r.radius;
        if (std::abs(delta) > sigma * 4.0f) {
            continue;
        }
        const float u = delta / sigma;
        const float radial_env = std::exp(-0.5f * u * u);
        const float time_env = std::exp(-r.decay * r.age_sec);
        const float spread_atten = 1.0f / std::sqrt(1.0f + dist * 0.75f);
        const float max_fade = std::clamp(1.0f - (dist / std::max(r.max_radius, 0.1f)), 0.0f, 1.0f);
        const float wave = std::cos((kTwoPiF / r.wavelength) * delta);
        height_sum += r.amplitude * radial_env * time_env * spread_atten * max_fade * wave;
    }
    return std::isfinite(height_sum) ? std::clamp(height_sum, -4.0f, 4.0f) : 0.0f;
}

Vec3 EnvironmentInteractionSystem::sample_ripple_normal(Float2 world_xz, float /*eps*/) const noexcept {
    if (!std::isfinite(world_xz.x) || !std::isfinite(world_xz.y) || surface_ripples_.empty()) {
        return Vec3::unit_y();
    }
    constexpr double kTwoPiD = 6.28318530717958647692;
    double dhdx = 0.0;
    double dhdz = 0.0;
    for (const SurfaceRipple& r : surface_ripples_) {
        const double dx = static_cast<double>(world_xz.x) - static_cast<double>(r.origin.x);
        const double dz = static_cast<double>(world_xz.y) - static_cast<double>(r.origin.z);
        const double dist = std::hypot(dx, dz);
        if (dist <= 1e-6) {
            continue;
        }
        const double sigma = std::max(static_cast<double>(r.wavelength) * 1.15, 0.35);
        const double delta = dist - static_cast<double>(r.radius);
        if (std::abs(delta) > sigma * 4.0) {
            continue;
        }
        const double max_r = std::max(static_cast<double>(r.max_radius), 0.1);
        const double max_fade = std::clamp(1.0 - (dist / max_r), 0.0, 1.0);
        if (max_fade <= 0.0) {
            continue;
        }
        const double u = delta / sigma;
        const double radial_env = std::exp(-0.5 * u * u);
        const double time_env = std::exp(-static_cast<double>(r.decay) * static_cast<double>(r.age_sec));
        const double spread_base = 1.0 + dist * 0.75;
        const double spread_atten = 1.0 / std::sqrt(spread_base);
        const double k = kTwoPiD / static_cast<double>(r.wavelength);
        const double phase = k * delta;
        const double cos_p = std::cos(phase);
        const double sin_p = std::sin(phase);

        const double env = static_cast<double>(r.amplitude) * time_env * radial_env * spread_atten * max_fade;
        const double d_radial_rel = -delta / (sigma * sigma);
        const double d_spread_rel = -0.375 / spread_base;
        const double d_fade_rel = (dist < max_r) ? (-1.0 / (max_r - dist)) : 0.0;
        const double dh_dd = env * ((d_radial_rel + d_spread_rel + d_fade_rel) * cos_p - k * sin_p);
        const double inv_dist = 1.0 / dist;
        dhdx += dh_dd * (dx * inv_dist);
        dhdz += dh_dd * (dz * inv_dist);
    }
    if (!std::isfinite(dhdx) || !std::isfinite(dhdz)) {
        return Vec3::unit_y();
    }
    return normalize(Vec3(static_cast<float>(-dhdx), 1.0f, static_cast<float>(-dhdz)));
}

Result<assets::MeshData> EnvironmentInteractionSystem::build_water_ripple_mesh(
    Float3 center_world,
    Float2 half_extents_xz,
    uint32_t segments_x,
    uint32_t segments_z) const {
    if (!is_finite_f3(center_world) ||
        !std::isfinite(half_extents_xz.x) || !std::isfinite(half_extents_xz.y) ||
        half_extents_xz.x <= 0.05f || half_extents_xz.y <= 0.05f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid water surface bounds"));
    }
    const uint32_t sx = std::clamp(segments_x, 2u, 64u);
    const uint32_t sz = std::clamp(segments_z, 2u, 64u);

    assets::MeshData mesh{};
    const uint32_t cols = sx + 1u;
    const uint32_t rows = sz + 1u;
    mesh.vertices.reserve(static_cast<size_t>(cols) * static_cast<size_t>(rows));
    mesh.indices.reserve(static_cast<size_t>(sx) * static_cast<size_t>(sz) * 6u);

    const float full_x = half_extents_xz.x * 2.0f;
    const float full_z = half_extents_xz.y * 2.0f;

    for (uint32_t iz = 0u; iz < rows; ++iz) {
        const float v = static_cast<float>(iz) / static_cast<float>(sz);
        const float local_z = -half_extents_xz.y + v * full_z;
        const float world_z = center_world.z + local_z;
        for (uint32_t ix = 0u; ix < cols; ++ix) {
            const float u = static_cast<float>(ix) / static_cast<float>(sx);
            const float local_x = -half_extents_xz.x + u * full_x;
            const float world_x = center_world.x + local_x;

            const float h = sample_ripple_height(Float2{world_x, world_z});
            const Vec3 n = sample_ripple_normal(Float2{world_x, world_z});
            const Vec3 t = normalize(Vec3(1.0f, -n.x / std::max(n.y, 0.25f), 0.0f));
            mesh.vertices.push_back(assets::pack_vertex(
                Float3{local_x, h, local_z},
                n.to_float3(),
                t.to_float3(),
                Float2{u, v}));
        }
    }

    for (uint32_t iz = 0u; iz < sz; ++iz) {
        for (uint32_t ix = 0u; ix < sx; ++ix) {
            const uint32_t v00 = iz * cols + ix;
            const uint32_t v10 = v00 + 1u;
            const uint32_t v01 = (iz + 1u) * cols + ix;
            const uint32_t v11 = v01 + 1u;
            mesh.indices.push_back(v00);
            mesh.indices.push_back(v01);
            mesh.indices.push_back(v11);
            mesh.indices.push_back(v00);
            mesh.indices.push_back(v11);
            mesh.indices.push_back(v10);
        }
    }
    assets::compute_mesh_bounds(mesh);
    return mesh;
}

void EnvironmentInteractionSystem::rebase_origin(Vec3 local_shift) noexcept {
    if (!is_finite_vec3(local_shift)) {
        return;
    }
    water_surface_y_ += local_shift.y;
    for (FoliageBendInteract& b : foliage_bends_) {
        b.pos.x += local_shift.x;
        b.pos.y += local_shift.y;
        b.pos.z += local_shift.z;
    }
    for (SurfaceRipple& r : surface_ripples_) {
        r.origin.x += local_shift.x;
        r.origin.y += local_shift.y;
        r.origin.z += local_shift.z;
    }
}

uint64_t EnvironmentInteractionSystem::compute_state_hash() const noexcept {
    uint64_t h = kFnvOffset;
    fnv_mix_u32(h, max_foliage_bends_);
    fnv_mix_u32(h, max_surface_ripples_);
    fnv_mix_u32(h, next_bend_id_);
    fnv_mix_u32(h, next_ripple_id_);
    fnv_mix_f32(h, water_surface_y_);
    fnv_mix_u32(h, static_cast<uint32_t>(foliage_bends_.size()));
    for (const FoliageBendInteract& b : foliage_bends_) {
        fnv_mix_u32(h, b.stamp_id);
        fnv_mix_f3(h, b.pos);
        fnv_mix_f3(h, b.dir);
        fnv_mix_f32(h, b.radius);
        fnv_mix_f32(h, b.strength);
        fnv_mix_f32(h, b.decay_rate);
        fnv_mix_f32(h, b.age_sec);
    }
    fnv_mix_u32(h, static_cast<uint32_t>(surface_ripples_.size()));
    for (const SurfaceRipple& r : surface_ripples_) {
        fnv_mix_u32(h, r.ripple_id);
        fnv_mix_f3(h, r.origin);
        fnv_mix_f32(h, r.radius);
        fnv_mix_f32(h, r.max_radius);
        fnv_mix_f32(h, r.speed);
        fnv_mix_f32(h, r.wavelength);
        fnv_mix_f32(h, r.amplitude);
        fnv_mix_f32(h, r.decay);
        fnv_mix_f32(h, r.age_sec);
    }
    return h;
}

EnvironmentInteractionSnapshot EnvironmentInteractionSystem::capture_snapshot() const {
    EnvironmentInteractionSnapshot snap{};
    snap.max_foliage_bends = max_foliage_bends_;
    snap.max_surface_ripples = max_surface_ripples_;
    snap.next_bend_id = next_bend_id_;
    snap.next_ripple_id = next_ripple_id_;
    snap.water_surface_y = water_surface_y_;
    snap.foliage_bends = foliage_bends_;
    snap.surface_ripples = surface_ripples_;
    return snap;
}

Status EnvironmentInteractionSystem::restore_snapshot(const EnvironmentInteractionSnapshot& snap) {
    if (snap.max_foliage_bends == 0u || snap.max_foliage_bends > kMaxFoliageBendStamps ||
        snap.max_surface_ripples == 0u || snap.max_surface_ripples > kMaxSurfaceRipples ||
        snap.foliage_bends.size() > snap.max_foliage_bends ||
        snap.surface_ripples.size() > snap.max_surface_ripples ||
        !std::isfinite(snap.water_surface_y)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid EnvironmentInteractionSnapshot header"));
    }
    for (const FoliageBendInteract& b : snap.foliage_bends) {
        if (!is_finite_f3(b.pos) || !is_finite_f3(b.dir) ||
            !std::isfinite(b.radius) || b.radius <= 0.0f ||
            !std::isfinite(b.strength) || b.strength < 0.0f ||
            !std::isfinite(b.decay_rate) || b.decay_rate < 0.0f ||
            !std::isfinite(b.age_sec) || b.age_sec < 0.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid FoliageBendInteract in snapshot"));
        }
    }
    for (const SurfaceRipple& r : snap.surface_ripples) {
        if (!is_finite_f3(r.origin) ||
            !std::isfinite(r.radius) || r.radius < 0.0f ||
            !std::isfinite(r.max_radius) || r.max_radius <= 0.0f ||
            !std::isfinite(r.speed) || r.speed <= 0.0f ||
            !std::isfinite(r.wavelength) || r.wavelength < 0.02f ||
            !std::isfinite(r.amplitude) || r.amplitude < 0.0f ||
            !std::isfinite(r.decay) || r.decay < 0.0f ||
            !std::isfinite(r.age_sec) || r.age_sec < 0.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid SurfaceRipple in snapshot"));
        }
    }
    max_foliage_bends_ = snap.max_foliage_bends;
    max_surface_ripples_ = snap.max_surface_ripples;
    next_bend_id_ = snap.next_bend_id;
    next_ripple_id_ = snap.next_ripple_id;
    water_surface_y_ = snap.water_surface_y;
    foliage_bends_ = snap.foliage_bends;
    surface_ripples_ = snap.surface_ripples;
    return {};
}

// --- DestructionSystem ---

void DestructionSystem::clear(ecs::World* world,
                              physics::PhysicsWorld* physics) noexcept {
    if (world != nullptr && physics != nullptr) {
        for (const DebrisPieceInfo& dp : debris_pool_) {
            destroy_debris_entry(dp, *world, *physics);
        }
        for (const DestructibleRecord& rec : destructibles_) {
            for (ecs::Entity pe : rec.intact_chunk_entities) {
                if (pe.is_valid() && world->is_alive(pe)) {
                    world->destroy_entity(pe);
                }
            }
        }
    } else if (physics != nullptr) {
        for (const DebrisPieceInfo& dp : debris_pool_) {
            if (dp.body_handle != physics::kInvalidBody && physics->is_valid_body(dp.body_handle)) {
                physics->destroy_body(dp.body_handle);
            }
        }
    }
    destructibles_.clear();
    debris_pool_.clear();
    events_.clear();
    next_event_id_ = 1ULL;
    next_debris_id_ = 1ULL;
    total_chunks_fractured_ = 0ULL;
    total_chunks_collapsed_ = 0ULL;
    total_debris_evicted_ = 0ULL;
    total_nav_breaches_ = 0ULL;
}

void DestructionSystem::set_max_active_debris(uint32_t max_debris) noexcept {
    max_active_debris_ = std::clamp(max_debris, 1u, kMaxDebrisPoolSize);
}

void DestructionSystem::set_debris_lifetime(float lifetime_sec) noexcept {
    if (std::isfinite(lifetime_sec) && lifetime_sec > 0.05f && lifetime_sec <= 3600.0f) {
        debris_lifetime_sec_ = lifetime_sec;
    }
}

void DestructionSystem::emit_event(DestructionEvent ev) {
    ev.event_id = next_event_id_++;
    if (events_.size() >= kMaxDestructionEventQueue) {
        events_.erase(events_.begin());
    }
    events_.push_back(ev);
    if (event_callback_) {
        event_callback_(events_.back());
    }
}

void DestructionSystem::drain_events(std::vector<DestructionEvent>& out) {
    out.insert(out.end(), events_.begin(), events_.end());
    events_.clear();
}

void DestructionSystem::destroy_debris_entry(const DebrisPieceInfo& dp,
                                             ecs::World& world,
                                             physics::PhysicsWorld& physics) noexcept {
    physics::BodyHandle bh = dp.body_handle;
    if (dp.entity.is_valid() && world.is_alive(dp.entity)) {
        if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(dp.entity)) {
            if (rb->body_handle != physics::kInvalidBody) {
                bh = rb->body_handle;
            }
        }
        world.destroy_entity(dp.entity);
    }
    if (bh != physics::kInvalidBody && physics.is_valid_body(bh)) {
        physics.destroy_body(bh);
    }
}

void DestructionSystem::evict_oldest_debris(ecs::World& world,
                                            physics::PhysicsWorld& physics,
                                            uint64_t current_tick) {
    if (debris_pool_.empty()) {
        return;
    }
    const DebrisPieceInfo oldest = debris_pool_.front();
    Float3 last_pos{0.0f, 0.0f, 0.0f};
    if (oldest.entity.is_valid() && world.is_alive(oldest.entity)) {
        if (const auto* tf = world.get<ecs::TransformComponent>(oldest.entity)) {
            last_pos = tf->position;
        }
    }
    destroy_debris_entry(oldest, world, physics);
    debris_pool_.erase(debris_pool_.begin());
    ++total_debris_evicted_;

    DestructionEvent ev{};
    ev.tick = current_tick;
    ev.kind = DestructionEventKind::DebrisEvicted;
    ev.source_entity_id = oldest.source_entity_id;
    ev.chunk_index = oldest.chunk_index;
    ev.material_tag = oldest.material_tag;
    ev.world_pos = last_pos;
    emit_event(ev);
}

uint64_t DestructionSystem::resolve_debris_mesh_id(const DestructibleRecord& rec,
                                                   assets::AssetRegistry* assets) const {
    // No entity uses the mesh of the pieces before something breaks, so a streamed world may have evicted it meanwhile.
    if (rec.desc.debris_mesh_asset_id != 0ULL &&
        (assets == nullptr || assets->get_mesh(rec.desc.debris_mesh_asset_id) != nullptr)) {
        return rec.desc.debris_mesh_asset_id;
    }
    if (assets != nullptr) {
        if (auto res = assets->load_mesh("proc://cube"); res.has_value()) {
            return *res;
        }
    }
    return 0ULL;
}

void DestructionSystem::sync_intact_chunk_proxies(DestructibleRecord& rec,
                                                  ecs::World& world,
                                                  assets::AssetRegistry* assets) {
    const size_t n = rec.desc.pattern.chunks.size();
    if (rec.intact_chunk_entities.size() != n) {
        rec.intact_chunk_entities.assign(n, ecs::Entity::null());
    }
    const uint64_t mesh_id = resolve_debris_mesh_id(rec, assets);

    for (size_t i = 0u; i < n; ++i) {
        const bool broken = (rec.chunk_broken[i] != 0u);
        ecs::Entity& proxy = rec.intact_chunk_entities[i];
        if (broken) {
            if (proxy.is_valid() && world.is_alive(proxy)) {
                world.destroy_entity(proxy);
            }
            proxy = ecs::Entity::null();
        } else if (rec.intact_mesh_hidden) {
            if (!proxy.is_valid() || !world.is_alive(proxy)) {
                const FractureChunkDesc& ch = rec.desc.pattern.chunks[i];
                const Vec3 wpos = Vec3(rec.anchor_pos) +
                    rotate_vec_by_quat(rec.anchor_rot, Vec3(ch.local_centroid));
                const ecs::Entity pe = world.create_entity();
                ecs::NameComponent nc{};
                char nbuf[64]{};
                std::snprintf(nbuf, sizeof(nbuf), "IntactChunk_%u_%u",
                              static_cast<unsigned>(rec.entity.index),
                              static_cast<unsigned>(i));
                nc.set_name(nbuf);
                world.add_component(pe, nc);
                const scene::EntityId pid = derive_deterministic_pid(
                    rec.entity_id, 0x494E54414354ULL, static_cast<uint64_t>(i));
                world.add_component(pe, ecs::PersistentIdComponent{pid.hi, pid.lo});
                world.add_component(pe, ecs::TransformComponent{
                    .position = wpos.to_float3(),
                    .rotation = rec.anchor_rot,
                    .scale = Float3{ch.half_extents.x * 2.0f, ch.half_extents.y * 2.0f, ch.half_extents.z * 2.0f},
                    .dirty = true
                });
                if (mesh_id != 0ULL) {
                    world.add_component(pe, ecs::MeshRendererComponent{
                        .mesh_asset_id = mesh_id,
                        .bounds_min = Float3{-0.5f, -0.5f, -0.5f},
                        .bounds_max = Float3{ 0.5f,  0.5f,  0.5f},
                        .visible = true,
                        .cast_shadows = true
                    });
                    world.add_component(pe, ecs::MaterialComponent{
                        .base_color = rec.desc.debris_color,
                        .metallic = rec.desc.debris_metallic,
                        .roughness = rec.desc.debris_roughness
                    });
                }
                proxy = pe;
            }
        }
    }
}

Status DestructionSystem::register_destructible(ecs::Entity entity,
                                                const DestructibleDesc& desc,
                                                const ecs::World& world) {
    if (!entity.is_valid() || !world.is_alive(entity)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Destructible entity is not alive"));
    }
    if (destructibles_.size() >= kMaxDestructibleEntities) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Destructible entity limit exceeded"));
    }
    if (!desc.pattern.is_valid()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid FracturePattern in DestructibleDesc"));
    }
    if (!std::isfinite(desc.max_health) || desc.max_health <= 0.0f ||
        !std::isfinite(desc.fracture_threshold) || desc.fracture_threshold <= 0.0f ||
        !std::isfinite(desc.blast_impulse_scale) || desc.blast_impulse_scale < 0.0f ||
        !std::isfinite(desc.total_mass) || desc.total_mass <= 0.0f ||
        !std::isfinite(desc.breach_fraction) || desc.breach_fraction < 0.0f || desc.breach_fraction > 1.0f ||
        !is_finite_f4(desc.debris_color) ||
        !std::isfinite(desc.debris_metallic) || !std::isfinite(desc.debris_roughness)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid numeric parameter in DestructibleDesc"));
    }
    for (const DestructibleRecord& existing : destructibles_) {
        if (existing.entity == entity) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Entity already registered as destructible"));
        }
    }

    DestructibleRecord rec{};
    rec.entity = entity;
    rec.entity_id = read_entity_pid(world, entity);
    if (!rec.entity_id.is_valid()) {
        rec.entity_id = scene::EntityId{0x44455354ULL, static_cast<uint64_t>(entity.packed())};
    }
    if (const auto* tf = world.get<ecs::TransformComponent>(entity)) {
        rec.anchor_pos = tf->position;
        rec.anchor_rot = is_valid_quat(tf->rotation) ? tf->rotation.normalized() : Quat::identity();
    }
    rec.desc = desc;
    if (rec.desc.debris_mesh_asset_id == 0ULL) {
        if (const auto* mr = world.get<ecs::MeshRendererComponent>(entity)) {
            rec.desc.debris_mesh_asset_id = mr->mesh_asset_id;
        }
    }
    if (const auto* mat = world.get<ecs::MaterialComponent>(entity)) {
        if (desc.debris_color.x == 0.78f && desc.debris_color.y == 0.44f &&
            desc.debris_color.z == 0.20f && desc.debris_color.w == 1.0f) {
            rec.desc.debris_color = mat->base_color;
            rec.desc.debris_metallic = mat->metallic;
            rec.desc.debris_roughness = mat->roughness;
        }
    }
    if (rec.desc.nav_obstacle_handle == nav::kInvalidNavObstacle) {
        if (const auto* noc = world.get<ecs::NavObstacleComponent>(entity)) {
            rec.desc.nav_obstacle_handle = noc->obstacle_handle;
            if (!is_valid_aabb(rec.desc.nav_obstacle_bounds)) {
                const Vec3 he(noc->half_extents);
                rec.desc.nav_obstacle_bounds = AABB{Vec3(rec.anchor_pos) - he, Vec3(rec.anchor_pos) + he};
            }
        }
    }
    if (!is_valid_aabb(rec.desc.nav_obstacle_bounds)) {
        const Vec3 he(desc.pattern.half_extents);
        rec.desc.nav_obstacle_bounds = AABB{Vec3(rec.anchor_pos) - he, Vec3(rec.anchor_pos) + he};
    }

    rec.health = desc.max_health;
    const size_t n = desc.pattern.chunks.size();
    rec.chunk_health.assign(n, desc.fracture_threshold);
    rec.chunk_broken.assign(n, 0u);
    rec.intact_chunk_entities.assign(n, ecs::Entity::null());

    destructibles_.push_back(std::move(rec));
    return {};
}

bool DestructionSystem::unregister_destructible(ecs::Entity entity,
                                                ecs::World* world,
                                                physics::PhysicsWorld* /*physics*/) {
    for (size_t i = 0u; i < destructibles_.size(); ++i) {
        if (destructibles_[i].entity != entity) {
            continue;
        }
        if (world != nullptr) {
            for (ecs::Entity pe : destructibles_[i].intact_chunk_entities) {
                if (pe.is_valid() && world->is_alive(pe)) {
                    world->destroy_entity(pe);
                }
            }
        }
        destructibles_.erase(destructibles_.begin() + static_cast<std::ptrdiff_t>(i));
        return true;
    }
    return false;
}

bool DestructionSystem::is_registered(ecs::Entity entity) const noexcept {
    for (const DestructibleRecord& rec : destructibles_) {
        if (rec.entity == entity) return true;
    }
    return false;
}

std::optional<DestructibleStateView> DestructionSystem::inspect(ecs::Entity entity) const noexcept {
    for (const DestructibleRecord& rec : destructibles_) {
        if (rec.entity != entity) continue;
        DestructibleStateView v{};
        v.entity = rec.entity;
        v.entity_id = rec.entity_id;
        v.anchor_pos = rec.anchor_pos;
        v.anchor_rot = rec.anchor_rot;
        v.health = rec.health;
        v.max_health = rec.desc.max_health;
        v.total_chunks = static_cast<uint32_t>(rec.chunk_broken.size());
        uint32_t broken = 0u;
        for (uint8_t b : rec.chunk_broken) {
            if (b != 0u) ++broken;
        }
        v.broken_chunks = broken;
        v.intact_chunks = v.total_chunks - broken;
        v.material_tag = rec.desc.material_tag;
        v.net_id = rec.desc.net_id;
        v.nav_breached = rec.nav_breached;
        v.intact_mesh_hidden = rec.intact_mesh_hidden;
        return v;
    }
    return std::nullopt;
}

ecs::Entity DestructionSystem::find_by_net_id(uint32_t net_id) const noexcept {
    if (net_id == 0u) return ecs::Entity::null();
    for (const DestructibleRecord& rec : destructibles_) {
        if (rec.desc.net_id == net_id) {
            return rec.entity;
        }
    }
    return ecs::Entity::null();
}

Result<DestructionImpactResult> DestructionSystem::apply_impact_damage(
    ecs::Entity entity,
    Vec3 hit_world_pos,
    float radius_m,
    float damage,
    float blast_impulse,
    ecs::World& world,
    physics::PhysicsWorld& physics,
    assets::AssetRegistry* assets,
    nav::NavMesh* navmesh,
    nav::NavObstacleManager* nav_obstacles,
    EnvironmentInteractionSystem* env,
    uint64_t current_tick) {
    if (!is_finite_vec3(hit_world_pos)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Non-finite hit_world_pos in apply_impact_damage"));
    }
    if (!std::isfinite(radius_m) || radius_m <= 0.0f || radius_m > 500.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid radius_m in apply_impact_damage"));
    }
    if (!std::isfinite(damage) || damage < 0.0f || damage > 1e7f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid damage in apply_impact_damage"));
    }
    if (!std::isfinite(blast_impulse) || std::abs(blast_impulse) > 1e6f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid blast_impulse in apply_impact_damage"));
    }

    DestructibleRecord* rec_ptr = nullptr;
    for (DestructibleRecord& r : destructibles_) {
        if (r.entity == entity) {
            rec_ptr = &r;
            break;
        }
    }
    if (rec_ptr == nullptr) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Destructible entity is not registered"));
    }
    DestructibleRecord& rec = *rec_ptr;

    if (world.is_alive(entity)) {
        if (const auto* tf = world.get<ecs::TransformComponent>(entity)) {
            rec.anchor_pos = tf->position;
            rec.anchor_rot = is_valid_quat(tf->rotation) ? tf->rotation.normalized() : Quat::identity();
        }
    }

    DestructionImpactResult res{};
    if (damage <= 0.0f) {
        return res;
    }

    const size_t n = rec.desc.pattern.chunks.size();
    std::vector<uint32_t> newly_direct;
    std::vector<uint32_t> newly_collapsed;
    newly_direct.reserve(n);
    newly_collapsed.reserve(n);

    // 1. Damage intact chunks overlapping the impact sphere (falloff-weighted by distance)
    for (size_t i = 0u; i < n; ++i) {
        if (rec.chunk_broken[i] != 0u) {
            continue;
        }
        const FractureChunkDesc& ch = rec.desc.pattern.chunks[i];
        const Vec3 ch_world = Vec3(rec.anchor_pos) +
            rotate_vec_by_quat(rec.anchor_rot, Vec3(ch.local_centroid));
        const float dist = distance_to_oriented_box(
            hit_world_pos, ch_world, rec.anchor_rot, Vec3(ch.half_extents));
        if (dist > radius_m) {
            continue;
        }
        const float falloff = 1.0f - 0.65f * std::clamp(dist / radius_m, 0.0f, 1.0f);
        const float chunk_dmg = damage * falloff;
        rec.chunk_health[i] -= chunk_dmg;
        ++res.chunks_damaged;
        if (rec.chunk_health[i] <= 0.0f) {
            rec.chunk_health[i] = 0.0f;
            rec.chunk_broken[i] = 1u;
            newly_direct.push_back(static_cast<uint32_t>(i));
        }
    }

    if (res.chunks_damaged > 0u) {
        rec.health = std::max(0.0f, rec.health - damage);
    }

    // 2. Deterministic BFS connectivity from intact `is_grounded_support` chunks:
    //    any intact chunk no longer connected to ground automatically detaches & collapses!
    if (!newly_direct.empty()) {
        if (rec.desc.pattern.anchor_bottom) {
            std::vector<uint8_t> supported(n, 0u);
            std::queue<uint32_t> bfs;
            for (size_t i = 0u; i < n; ++i) {
                if (rec.chunk_broken[i] == 0u && rec.desc.pattern.chunks[i].is_grounded_support) {
                    supported[i] = 1u;
                    bfs.push(static_cast<uint32_t>(i));
                }
            }
            size_t bfs_guard = 0u;
            const size_t max_bfs_ops = n * 4u + 16u;
            while (!bfs.empty() && bfs_guard < max_bfs_ops) {
                ++bfs_guard;
                const uint32_t cur = bfs.front();
                bfs.pop();
                for (uint32_t nb : rec.desc.pattern.chunks[cur].neighbors) {
                    if (nb < static_cast<uint32_t>(n) &&
                        rec.chunk_broken[nb] == 0u &&
                        supported[nb] == 0u) {
                        supported[nb] = 1u;
                        bfs.push(nb);
                    }
                }
            }
            for (size_t i = 0u; i < n; ++i) {
                if (rec.chunk_broken[i] == 0u && supported[i] == 0u) {
                    rec.chunk_health[i] = 0.0f;
                    rec.chunk_broken[i] = 1u;
                    newly_collapsed.push_back(static_cast<uint32_t>(i));
                }
            }
        } else if (rec.health <= 0.0f) {
            for (size_t i = 0u; i < n; ++i) {
                if (rec.chunk_broken[i] == 0u) {
                    rec.chunk_health[i] = 0.0f;
                    rec.chunk_broken[i] = 1u;
                    newly_collapsed.push_back(static_cast<uint32_t>(i));
                }
            }
        }
    }

    res.chunks_fractured_direct = static_cast<uint32_t>(newly_direct.size());
    res.chunks_collapsed_unsupported = static_cast<uint32_t>(newly_collapsed.size());
    total_chunks_fractured_ += res.chunks_fractured_direct;
    total_chunks_collapsed_ += res.chunks_collapsed_unsupported;

    std::vector<std::pair<uint32_t, bool>> detached;
    detached.reserve(newly_direct.size() + newly_collapsed.size());
    for (uint32_t ci : newly_direct) detached.emplace_back(ci, false);
    for (uint32_t ci : newly_collapsed) detached.emplace_back(ci, true);
    std::sort(detached.begin(), detached.end(),
              [](const auto& a, const auto& b) noexcept { return a.first < b.first; });

    if (detached.empty()) {
        if (res.chunks_damaged > 0u) {
            DestructionEvent ev{};
            ev.tick = current_tick;
            ev.kind = DestructionEventKind::ChunkDamaged;
            ev.source_entity = entity;
            ev.source_entity_id = rec.entity_id;
            ev.net_id = rec.desc.net_id;
            ev.material_tag = rec.desc.material_tag;
            ev.world_pos = hit_world_pos.to_float3();
            ev.damage = damage;
            ev.radius_m = radius_m;
            ev.fracture_seed = static_cast<uint32_t>(rec.desc.pattern.seed & 0xFFFFFFFFULL);
            emit_event(ev);
        }
        return res;
    }

    // 3. Hide original intact entity mesh & disable its solid physics body on first fracture
    if (!rec.intact_mesh_hidden) {
        rec.intact_mesh_hidden = true;
        if (world.is_alive(entity)) {
            if (auto* mr = world.get<ecs::MeshRendererComponent>(entity)) {
                mr->visible = false;
            }
            if (auto* col = world.get<ecs::ColliderDescComponent>(entity)) {
                col->collision_mask = 0u;
                if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(entity);
                    rb && rb->body_handle != physics::kInvalidBody && physics.is_valid_body(rb->body_handle)) {
                    physics.set_collision_filter(rb->body_handle, col->collision_layer, 0u);
                }
            }
        }
    }

    // Update static visual proxies for any still-intact chunks
    sync_intact_chunk_proxies(rec, world, assets);

    // 4. Spawn dynamic PhysicsWorld rigid bodies + ECS mesh entities for every detached chunk
    const uint64_t debris_mesh_id = resolve_debris_mesh_id(rec, assets);
    for (const auto& [chunk_idx, is_collapsed] : detached) {
        while (debris_pool_.size() >= max_active_debris_) {
            evict_oldest_debris(world, physics, current_tick);
            ++res.debris_evicted;
        }

        const FractureChunkDesc& ch = rec.desc.pattern.chunks[chunk_idx];
        const Vec3 ch_world = Vec3(rec.anchor_pos) +
            rotate_vec_by_quat(rec.anchor_rot, Vec3(ch.local_centroid));
        const float chunk_mass = std::max(0.25f, rec.desc.total_mass * ch.mass_fraction);

        // Compute deterministic radial + tangential blast impulse
        Vec3 radial = ch_world - hit_world_pos;
        const float rlen = length(radial);
        if (rlen > 1e-4f) {
            radial = radial * (1.0f / rlen);
        } else {
            radial = Vec3(0.0f, 1.0f, 0.0f);
        }

        DetPcg32 crng{};
        crng.seed(rec.desc.pattern.seed ^ (static_cast<uint64_t>(chunk_idx) * 0x9E3779B9ULL), 0x73u);
        const Vec3 up_ref = (std::abs(radial.y) < 0.92f) ? Vec3::unit_y() : Vec3::unit_x();
        const Vec3 tangent = normalize(cross(up_ref, radial));
        const float tang_sign = crng.next_range(-1.0f, 1.0f);

        const float imp_scale = is_collapsed ? (0.30f * rec.desc.blast_impulse_scale)
                                             : rec.desc.blast_impulse_scale;
        const float eff_impulse = blast_impulse * imp_scale * std::clamp(ch.mass_fraction * 4.0f, 0.35f, 1.5f);
        const Vec3 lift(0.0f, is_collapsed ? 0.18f : 0.42f, 0.0f);
        const Vec3 impulse_vec = normalize(radial + tangent * (0.28f * tang_sign) + lift) * eff_impulse;
        const float ang_x = crng.next_range(-4.5f, 4.5f);
        const float ang_y = crng.next_range(-5.5f, 5.5f);
        const float ang_z = crng.next_range(-4.5f, 4.5f);
        const Vec3 ang_vel(ang_x, ang_y, ang_z);

        const uint64_t debris_id = next_debris_id_++;
        const ecs::Entity de = world.create_entity();
        ecs::NameComponent nc{};
        char dbuf[64]{};
        std::snprintf(dbuf, sizeof(dbuf), "Debris_%llu_c%u",
                      static_cast<unsigned long long>(debris_id),
                      static_cast<unsigned>(chunk_idx));
        nc.set_name(dbuf);
        world.add_component(de, nc);

        const scene::EntityId dpid = derive_deterministic_pid(rec.entity_id, debris_id, chunk_idx);
        world.add_component(de, ecs::PersistentIdComponent{dpid.hi, dpid.lo});

        world.add_component(de, ecs::TransformComponent{
            .position = ch_world.to_float3(),
            .rotation = rec.anchor_rot,
            .scale = Float3{ch.half_extents.x * 2.0f, ch.half_extents.y * 2.0f, ch.half_extents.z * 2.0f},
            .dirty = true
        });
        if (debris_mesh_id != 0ULL) {
            world.add_component(de, ecs::MeshRendererComponent{
                .mesh_asset_id = debris_mesh_id,
                .bounds_min = Float3{-0.5f, -0.5f, -0.5f},
                .bounds_max = Float3{ 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(de, ecs::MaterialComponent{
                .base_color = rec.desc.debris_color,
                .metallic = rec.desc.debris_metallic,
                .roughness = rec.desc.debris_roughness
            });
        }

        physics::BodyDesc bdesc{};
        bdesc.type = ecs::BodyType::Dynamic;
        bdesc.collider.type = ecs::ShapeType::Box;
        bdesc.collider.half_extents = Vec3(ch.half_extents);
        bdesc.position = ch_world;
        bdesc.rotation = rec.anchor_rot;
        bdesc.mass = chunk_mass;
        bdesc.restitution = 0.25f;
        bdesc.friction = 0.65f;
        bdesc.linear_damping = 0.08f;
        bdesc.angular_damping = 0.12f;
        bdesc.collision_layer = rec.desc.debris_collision_layer;
        bdesc.collision_mask = rec.desc.debris_collision_mask;
        bdesc.entity = de;

        const physics::BodyHandle bh = physics.create_body(bdesc);
        uint64_t b_nh = kFnvOffset;
        for (const char* p = dbuf; *p != '\0'; ++p) {
            fnv_mix_u8(b_nh, static_cast<uint8_t>(*p));
        }
        if (b_nh == 0ULL) b_nh = 1ULL;
        physics.set_body_persistent_id(bh, dpid.hi, dpid.lo, b_nh);
        physics.apply_impulse(bh, impulse_vec);
        physics.set_angular_velocity(bh, ang_vel);

        ecs::RigidBodyDescComponent rbc{};
        rbc.type = ecs::BodyType::Dynamic;
        rbc.mass = chunk_mass;
        rbc.restitution = bdesc.restitution;
        rbc.friction = bdesc.friction;
        rbc.linear_damping = bdesc.linear_damping;
        rbc.angular_damping = bdesc.angular_damping;
        rbc.linear_velocity = physics.body_linear_velocity(bh).to_float3();
        rbc.angular_velocity = ang_vel.to_float3();
        rbc.body_handle = bh;
        world.add_component(de, rbc);

        ecs::ColliderDescComponent cdc{};
        cdc.shape = ecs::ShapeType::Box;
        cdc.half_extents = ch.half_extents;
        cdc.collision_layer = bdesc.collision_layer;
        cdc.collision_mask = bdesc.collision_mask;
        world.add_component(de, cdc);

        DebrisPieceInfo dpi{};
        dpi.debris_id = debris_id;
        dpi.entity = de;
        dpi.body_handle = bh;
        dpi.entity_id = dpid;
        dpi.source_entity_id = rec.entity_id;
        dpi.chunk_index = chunk_idx;
        dpi.age_sec = 0.0f;
        dpi.lifetime_sec = debris_lifetime_sec_;
        dpi.half_extents = ch.half_extents;
        dpi.material_tag = rec.desc.material_tag;
        debris_pool_.push_back(dpi);
        ++res.debris_spawned;
    }

    // 5. Emit fracture / collapse events
    {
        DestructionEvent ev{};
        ev.tick = current_tick;
        ev.kind = (res.chunks_collapsed_unsupported > 0u)
            ? DestructionEventKind::StructuralCollapse
            : DestructionEventKind::ChunkFractured;
        ev.source_entity = entity;
        ev.source_entity_id = rec.entity_id;
        ev.net_id = rec.desc.net_id;
        ev.chunk_index = detached.front().first;
        ev.chunks_detached = static_cast<uint32_t>(detached.size());
        ev.material_tag = rec.desc.material_tag;
        ev.world_pos = hit_world_pos.to_float3();
        ev.impulse = Float3{blast_impulse, 0.0f, 0.0f};
        ev.damage = damage;
        ev.radius_m = radius_m;
        ev.fracture_seed = static_cast<uint32_t>(rec.desc.pattern.seed & 0xFFFFFFFFULL);
        emit_event(ev);
    }

    // 6. Stamp environmental blast foliage bend & surface ripple
    if (env != nullptr) {
        const float blast_r = std::clamp(radius_m * 1.85f, 1.5f, 24.0f);
        const float bend_s = std::clamp(0.55f + 0.06f * std::abs(blast_impulse), 0.5f, 1.8f);
        (void)env->stamp_foliage_bend(hit_world_pos.to_float3(), Float3{0.0f, 0.0f, 0.0f}, blast_r, bend_s, 1.6f);
        const float rip_amp = std::clamp(0.08f + 0.01f * std::abs(blast_impulse), 0.08f, 0.35f);
        (void)env->emit_surface_ripple(
            Float3{hit_world_pos.x, env->water_surface_y(), hit_world_pos.z},
            std::clamp(radius_m * 3.5f, 4.0f, 28.0f),
            3.4f, 1.05f, rip_amp, 0.85f);
    }

    // 7. Dynamic NavMesh obstacle breach dirtying
    uint32_t broken_total = 0u;
    uint32_t grounded_intact = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (rec.chunk_broken[i] != 0u) {
            ++broken_total;
        } else if (rec.desc.pattern.chunks[i].is_grounded_support) {
            ++grounded_intact;
        }
    }
    res.structure_fully_destroyed = (broken_total == static_cast<uint32_t>(n));

    const float broken_frac = static_cast<float>(broken_total) / static_cast<float>(n);
    const bool grounded_cleared = rec.desc.pattern.anchor_bottom && (grounded_intact == 0u);
    if (!rec.nav_breached && (broken_frac >= rec.desc.breach_fraction || grounded_cleared)) {
        rec.nav_breached = true;
        res.navmesh_breached_now = true;
        ++total_nav_breaches_;

        if (world.is_alive(entity)) {
            if (auto* noc = world.get<ecs::NavObstacleComponent>(entity)) {
                noc->carve = false;
                if (rec.desc.nav_obstacle_handle == nav::kInvalidNavObstacle &&
                    noc->obstacle_handle != nav::kInvalidNavObstacle) {
                    rec.desc.nav_obstacle_handle = noc->obstacle_handle;
                }
                noc->obstacle_handle = nav::kInvalidNavObstacle;
            }
        }
        if (navmesh != nullptr && nav_obstacles != nullptr &&
            rec.desc.nav_obstacle_handle != nav::kInvalidNavObstacle) {
            if (nav_obstacles->is_valid(rec.desc.nav_obstacle_handle)) {
                (void)nav_obstacles->remove_obstacle(*navmesh, rec.desc.nav_obstacle_handle, true);
            }
            rec.desc.nav_obstacle_handle = nav::kInvalidNavObstacle;
        } else if (navmesh != nullptr && is_valid_aabb(rec.desc.nav_obstacle_bounds)) {
            const Vec3 nav_off = navmesh->query_origin_offset();
            (void)navmesh->rebuild_tiles_in_bounds(
                rec.desc.nav_obstacle_bounds.min + nav_off,
                rec.desc.nav_obstacle_bounds.max + nav_off);
        }

        DestructionEvent bev{};
        bev.tick = current_tick;
        bev.kind = DestructionEventKind::NavMeshBreached;
        bev.source_entity = entity;
        bev.source_entity_id = rec.entity_id;
        bev.net_id = rec.desc.net_id;
        bev.chunks_detached = broken_total;
        bev.material_tag = rec.desc.material_tag;
        bev.world_pos = rec.anchor_pos;
        bev.fracture_seed = static_cast<uint32_t>(rec.desc.pattern.seed & 0xFFFFFFFFULL);
        emit_event(bev);
    }

    return res;
}

Result<DestructionImpactResult> DestructionSystem::apply_replicated_event(
    const DestructionEvent& ev,
    ecs::World& world,
    physics::PhysicsWorld& physics,
    assets::AssetRegistry* assets,
    nav::NavMesh* navmesh,
    nav::NavObstacleManager* nav_obstacles,
    EnvironmentInteractionSystem* env) {
    ecs::Entity target = ecs::Entity::null();
    if (ev.net_id != 0u) {
        target = find_by_net_id(ev.net_id);
    }
    if (!target.is_valid() && ev.source_entity_id.is_valid()) {
        for (const DestructibleRecord& rec : destructibles_) {
            if (rec.entity_id == ev.source_entity_id) {
                target = rec.entity;
                break;
            }
        }
    }
    if (!target.is_valid() && ev.source_entity.is_valid() && is_registered(ev.source_entity)) {
        target = ev.source_entity;
    }
    if (!target.is_valid()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Replicated destruction target entity not found"));
    }

    const float radius = (ev.radius_m > 0.0f) ? ev.radius_m : 1.0f;
    const float impulse = ev.impulse.x;
    return apply_impact_damage(
        target, Vec3(ev.world_pos), radius, ev.damage, impulse,
        world, physics, assets, navmesh, nav_obstacles, env, ev.tick);
}

void DestructionSystem::step(float fixed_dt,
                             ecs::World& world,
                             physics::PhysicsWorld& physics,
                             EnvironmentInteractionSystem* env,
                             uint64_t current_tick) {
    if (!std::isfinite(fixed_dt) || fixed_dt <= 0.0f) {
        return;
    }

    size_t write_idx = 0u;
    for (size_t i = 0u; i < debris_pool_.size(); ++i) {
        DebrisPieceInfo& dp = debris_pool_[i];
        dp.age_sec += fixed_dt;
        const bool alive_ent = dp.entity.is_valid() && world.is_alive(dp.entity);
        if (!alive_ent || dp.age_sec >= dp.lifetime_sec) {
            destroy_debris_entry(dp, world, physics);
            ++total_debris_evicted_;
            DestructionEvent ev{};
            ev.tick = current_tick;
            ev.kind = DestructionEventKind::DebrisEvicted;
            ev.source_entity_id = dp.source_entity_id;
            ev.chunk_index = dp.chunk_index;
            ev.material_tag = dp.material_tag;
            emit_event(ev);
            continue;
        }

        // Moving debris stamps subtle foliage bends & water surface splashes on low impact
        if (env != nullptr) {
            if (const auto* tf = world.get<ecs::TransformComponent>(dp.entity)) {
                Vec3 vel = Vec3::zero();
                if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(dp.entity);
                    rb && rb->body_handle != physics::kInvalidBody && physics.is_valid_body(rb->body_handle)) {
                    vel = physics.body_linear_velocity(rb->body_handle);
                }
                const float speed_sq = length_sq(vel);
                if (speed_sq > 1.2f) {
                    const float bend_r = std::max({dp.half_extents.x, dp.half_extents.z, 0.35f}) * 2.4f;
                    (void)env->stamp_foliage_bend(
                        tf->position, vel.to_float3(), bend_r, 0.45f, 3.0f);
                    if (std::abs(tf->position.y - env->water_surface_y()) <= dp.half_extents.y + 0.35f &&
                        std::abs(vel.y) > 0.6f) {
                        (void)env->emit_surface_ripple(
                            Float3{tf->position.x, env->water_surface_y(), tf->position.z},
                            5.5f, 2.8f, 0.85f, 0.08f, 1.15f);
                    }
                }
            }
        }

        if (write_idx != i) {
            debris_pool_[write_idx] = dp;
        }
        ++write_idx;
    }
    debris_pool_.resize(write_idx);
}

void DestructionSystem::rebase_origin(Vec3 local_shift) noexcept {
    if (!is_finite_vec3(local_shift)) {
        return;
    }
    for (DestructibleRecord& rec : destructibles_) {
        rec.anchor_pos.x += local_shift.x;
        rec.anchor_pos.y += local_shift.y;
        rec.anchor_pos.z += local_shift.z;
        if (is_valid_aabb(rec.desc.nav_obstacle_bounds)) {
            rec.desc.nav_obstacle_bounds.min = rec.desc.nav_obstacle_bounds.min + local_shift;
            rec.desc.nav_obstacle_bounds.max = rec.desc.nav_obstacle_bounds.max + local_shift;
        }
    }
    for (DestructionEvent& ev : events_) {
        ev.world_pos.x += local_shift.x;
        ev.world_pos.y += local_shift.y;
        ev.world_pos.z += local_shift.z;
    }
}

uint64_t DestructionSystem::compute_state_hash(const ecs::World* world) const noexcept {
    uint64_t h = kFnvOffset;
    fnv_mix_u32(h, max_active_debris_);
    fnv_mix_f32(h, debris_lifetime_sec_);
    fnv_mix_u64(h, next_event_id_);
    fnv_mix_u64(h, next_debris_id_);

    // Canonical order by persistent entity_id
    std::vector<size_t> d_order(destructibles_.size());
    for (size_t i = 0u; i < destructibles_.size(); ++i) d_order[i] = i;
    std::sort(d_order.begin(), d_order.end(), [&](size_t a, size_t b) noexcept {
        const auto& da = destructibles_[a].entity_id;
        const auto& db = destructibles_[b].entity_id;
        if (da.hi != db.hi) return da.hi < db.hi;
        return da.lo < db.lo;
    });

    fnv_mix_u32(h, static_cast<uint32_t>(d_order.size()));
    for (size_t idx : d_order) {
        const DestructibleRecord& rec = destructibles_[idx];
        fnv_mix_u64(h, rec.entity_id.hi);
        fnv_mix_u64(h, rec.entity_id.lo);
        fnv_mix_f3(h, rec.anchor_pos);
        fnv_mix_quat(h, rec.anchor_rot);
        fnv_mix_f32(h, rec.health);
        fnv_mix_u8(h, rec.nav_breached ? 1u : 0u);
        fnv_mix_u8(h, rec.intact_mesh_hidden ? 1u : 0u);
        fnv_mix_u32(h, rec.desc.material_tag);
        fnv_mix_u32(h, rec.desc.net_id);
        fnv_mix_u64(h, rec.desc.pattern.seed);
        fnv_mix_u32(h, static_cast<uint32_t>(rec.chunk_health.size()));
        for (size_t ci = 0u; ci < rec.chunk_health.size(); ++ci) {
            fnv_mix_f32(h, rec.chunk_health[ci]);
            fnv_mix_u8(h, rec.chunk_broken[ci]);
        }
    }

    fnv_mix_u32(h, static_cast<uint32_t>(debris_pool_.size()));
    for (const DebrisPieceInfo& dp : debris_pool_) {
        fnv_mix_u64(h, dp.debris_id);
        fnv_mix_u64(h, dp.entity_id.hi);
        fnv_mix_u64(h, dp.entity_id.lo);
        fnv_mix_u64(h, dp.source_entity_id.hi);
        fnv_mix_u64(h, dp.source_entity_id.lo);
        fnv_mix_u32(h, dp.chunk_index);
        fnv_mix_f32(h, dp.age_sec);
        fnv_mix_f32(h, dp.lifetime_sec);
        fnv_mix_f3(h, dp.half_extents);
        fnv_mix_u32(h, dp.material_tag);
        if (world != nullptr && dp.entity.is_valid() && world->is_alive(dp.entity)) {
            if (const auto* tf = world->get<ecs::TransformComponent>(dp.entity)) {
                fnv_mix_f3(h, tf->position);
                fnv_mix_quat(h, tf->rotation);
            }
        }
    }
    return h;
}

DestructionSystemSnapshot DestructionSystem::capture_snapshot(const ecs::World& world) const {
    DestructionSystemSnapshot snap{};
    snap.max_active_debris = max_active_debris_;
    snap.debris_lifetime_sec = debris_lifetime_sec_;
    snap.next_event_id = next_event_id_;
    snap.next_debris_id = next_debris_id_;

    snap.destructibles.reserve(destructibles_.size());
    for (const DestructibleRecord& rec : destructibles_) {
        DestructionSystemSnapshot::DestructibleEntry e{};
        e.source_entity_id = rec.entity_id;
        e.anchor_pos = rec.anchor_pos;
        e.anchor_rot = rec.anchor_rot;
        e.health = rec.health;
        e.max_health = rec.desc.max_health;
        e.fracture_threshold = rec.desc.fracture_threshold;
        e.blast_impulse_scale = rec.desc.blast_impulse_scale;
        e.total_mass = rec.desc.total_mass;
        e.breach_fraction = rec.desc.breach_fraction;
        e.material_tag = rec.desc.material_tag;
        e.net_id = rec.desc.net_id;
        e.debris_mesh_asset_id = rec.desc.debris_mesh_asset_id;
        e.debris_color = rec.desc.debris_color;
        e.debris_metallic = rec.desc.debris_metallic;
        e.debris_roughness = rec.desc.debris_roughness;
        e.debris_collision_layer = rec.desc.debris_collision_layer;
        e.debris_collision_mask = rec.desc.debris_collision_mask;
        e.nav_obstacle_handle = rec.desc.nav_obstacle_handle;
        if (is_valid_aabb(rec.desc.nav_obstacle_bounds)) {
            e.nav_bounds_min = rec.desc.nav_obstacle_bounds.min.to_float3();
            e.nav_bounds_max = rec.desc.nav_obstacle_bounds.max.to_float3();
        }
        e.nav_breached = rec.nav_breached;
        e.intact_mesh_hidden = rec.intact_mesh_hidden;
        e.pattern_half_extents = rec.desc.pattern.half_extents;
        e.pattern_seed = rec.desc.pattern.seed;
        e.pattern_anchor_bottom = rec.desc.pattern.anchor_bottom;
        e.chunk_count = static_cast<uint32_t>(rec.desc.pattern.chunks.size());
        e.chunk_health = rec.chunk_health;
        e.chunk_broken = rec.chunk_broken;
        e.intact_chunk_entity_ids.resize(rec.intact_chunk_entities.size());
        for (size_t i = 0u; i < rec.intact_chunk_entities.size(); ++i) {
            e.intact_chunk_entity_ids[i] = read_entity_pid(world, rec.intact_chunk_entities[i]);
        }
        snap.destructibles.push_back(std::move(e));
    }

    // Sort destructibles canonically by source_entity_id
    std::sort(snap.destructibles.begin(), snap.destructibles.end(),
              [](const auto& a, const auto& b) noexcept {
                  if (a.source_entity_id.hi != b.source_entity_id.hi) {
                      return a.source_entity_id.hi < b.source_entity_id.hi;
                  }
                  return a.source_entity_id.lo < b.source_entity_id.lo;
              });

    snap.debris_pool.reserve(debris_pool_.size());
    for (const DebrisPieceInfo& dp : debris_pool_) {
        DestructionSystemSnapshot::DebrisEntry d{};
        d.debris_id = dp.debris_id;
        d.debris_entity_id = dp.entity_id;
        d.source_entity_id = dp.source_entity_id;
        d.chunk_index = dp.chunk_index;
        d.age_sec = dp.age_sec;
        d.lifetime_sec = dp.lifetime_sec;
        d.half_extents = dp.half_extents;
        d.material_tag = dp.material_tag;
        snap.debris_pool.push_back(d);
    }
    return snap;
}

Status DestructionSystem::restore_snapshot(const DestructionSystemSnapshot& snap,
                                           ecs::World& world,
                                           physics::PhysicsWorld& /*physics*/,
                                           nav::NavMesh* navmesh,
                                           nav::NavObstacleManager* nav_obstacles) {
    if (snap.max_active_debris == 0u || snap.max_active_debris > kMaxDebrisPoolSize ||
        !std::isfinite(snap.debris_lifetime_sec) || snap.debris_lifetime_sec <= 0.0f ||
        snap.destructibles.size() > kMaxDestructibleEntities ||
        snap.debris_pool.size() > snap.max_active_debris) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid DestructionSystemSnapshot header"));
    }

    // Build PersistentId -> live ecs::Entity lookup from the restored world
    std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, ecs::Entity>>> pid_map;
    world.each<ecs::PersistentIdComponent>([&](ecs::Entity e, const ecs::PersistentIdComponent& pc) {
        pid_map[pc.hi].emplace_back(pc.lo, e);
    });
    auto lookup_pid = [&](scene::EntityId id) noexcept -> ecs::Entity {
        if (!id.is_valid()) return ecs::Entity::null();
        auto it = pid_map.find(id.hi);
        if (it == pid_map.end()) return ecs::Entity::null();
        for (const auto& [lo, e] : it->second) {
            if (lo == id.lo) return e;
        }
        return ecs::Entity::null();
    };

    std::vector<DestructibleRecord> rebuilt_destr;
    rebuilt_destr.reserve(snap.destructibles.size());
    for (const auto& e : snap.destructibles) {
        if (e.chunk_count < kMinFractureChunks || e.chunk_count > kMaxFractureChunks ||
            e.chunk_health.size() != e.chunk_count ||
            e.chunk_broken.size() != e.chunk_count ||
            !is_finite_f3(e.anchor_pos) || !is_valid_quat(e.anchor_rot) ||
            !std::isfinite(e.health) || e.health < 0.0f ||
            !std::isfinite(e.max_health) || e.max_health <= 0.0f ||
            !std::isfinite(e.fracture_threshold) || e.fracture_threshold <= 0.0f ||
            !std::isfinite(e.blast_impulse_scale) || e.blast_impulse_scale < 0.0f ||
            !std::isfinite(e.total_mass) || e.total_mass <= 0.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid DestructibleEntry in snapshot"));
        }
        auto pat_res = generate_voronoi_fracture_pattern(
            e.pattern_half_extents, e.chunk_count, e.pattern_seed, e.pattern_anchor_bottom);
        if (!pat_res) {
            return std::unexpected(pat_res.error());
        }
        for (float ch : e.chunk_health) {
            if (!std::isfinite(ch) || ch < 0.0f) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid chunk_health in snapshot"));
            }
        }

        DestructibleRecord rec{};
        rec.entity = lookup_pid(e.source_entity_id);
        rec.entity_id = e.source_entity_id;
        rec.anchor_pos = e.anchor_pos;
        rec.anchor_rot = e.anchor_rot.normalized();
        rec.health = e.health;
        rec.nav_breached = e.nav_breached;
        rec.intact_mesh_hidden = e.intact_mesh_hidden;
        rec.desc.max_health = e.max_health;
        rec.desc.fracture_threshold = e.fracture_threshold;
        rec.desc.blast_impulse_scale = e.blast_impulse_scale;
        rec.desc.total_mass = e.total_mass;
        rec.desc.breach_fraction = e.breach_fraction;
        rec.desc.material_tag = e.material_tag;
        rec.desc.net_id = e.net_id;
        rec.desc.debris_mesh_asset_id = e.debris_mesh_asset_id;
        rec.desc.debris_color = e.debris_color;
        rec.desc.debris_metallic = e.debris_metallic;
        rec.desc.debris_roughness = e.debris_roughness;
        rec.desc.debris_collision_layer = e.debris_collision_layer;
        rec.desc.debris_collision_mask = e.debris_collision_mask;
        rec.desc.nav_obstacle_handle = e.nav_obstacle_handle;
        rec.desc.nav_obstacle_bounds = AABB{Vec3(e.nav_bounds_min), Vec3(e.nav_bounds_max)};
        rec.desc.pattern = std::move(*pat_res);
        rec.chunk_health = e.chunk_health;
        rec.chunk_broken = e.chunk_broken;
        rec.intact_chunk_entities.resize(e.chunk_count, ecs::Entity::null());
        for (size_t i = 0u; i < e.intact_chunk_entity_ids.size() && i < e.chunk_count; ++i) {
            rec.intact_chunk_entities[i] = lookup_pid(e.intact_chunk_entity_ids[i]);
        }

        rebuilt_destr.push_back(std::move(rec));
    }

    std::vector<DebrisPieceInfo> rebuilt_debris;
    rebuilt_debris.reserve(snap.debris_pool.size());
    for (const auto& d : snap.debris_pool) {
        if (!std::isfinite(d.age_sec) || d.age_sec < 0.0f ||
            !std::isfinite(d.lifetime_sec) || d.lifetime_sec <= 0.0f ||
            !is_finite_f3(d.half_extents) ||
            d.half_extents.x <= 0.0f || d.half_extents.y <= 0.0f || d.half_extents.z <= 0.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid DebrisEntry in snapshot"));
        }
        DebrisPieceInfo dpi{};
        dpi.debris_id = d.debris_id;
        dpi.entity = lookup_pid(d.debris_entity_id);
        if (dpi.entity.is_valid() && world.is_alive(dpi.entity)) {
            if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(dpi.entity)) {
                dpi.body_handle = rb->body_handle;
            }
        }
        dpi.entity_id = d.debris_entity_id;
        dpi.source_entity_id = d.source_entity_id;
        dpi.chunk_index = d.chunk_index;
        dpi.age_sec = d.age_sec;
        dpi.lifetime_sec = d.lifetime_sec;
        dpi.half_extents = d.half_extents;
        dpi.material_tag = d.material_tag;
        rebuilt_debris.push_back(dpi);
    }

    // All snapshot entries validated -> commit state & reconcile visual/nav components atomically
    for (const DestructibleRecord& rec : rebuilt_destr) {
        for (ecs::Entity pe : rec.intact_chunk_entities) {
            if (pe.is_valid() && world.is_alive(pe) && !world.has<ecs::MaterialComponent>(pe)) {
                world.add_component(pe, ecs::MaterialComponent{
                    .base_color = rec.desc.debris_color,
                    .metallic = rec.desc.debris_metallic,
                    .roughness = rec.desc.debris_roughness
                });
            }
        }
    }
    for (const DebrisPieceInfo& dpi : rebuilt_debris) {
        if (dpi.entity.is_valid() && world.is_alive(dpi.entity) &&
            !world.has<ecs::MaterialComponent>(dpi.entity)) {
            Float4 dcol{0.78f, 0.44f, 0.20f, 1.0f};
            float dmet = 0.30f;
            float drgh = 0.50f;
            for (const DestructibleRecord& dr : rebuilt_destr) {
                if (dr.entity_id == dpi.source_entity_id) {
                    dcol = dr.desc.debris_color;
                    dmet = dr.desc.debris_metallic;
                    drgh = dr.desc.debris_roughness;
                    break;
                }
            }
            world.add_component(dpi.entity, ecs::MaterialComponent{
                .base_color = dcol,
                .metallic = dmet,
                .roughness = drgh
            });
        }
    }

    max_active_debris_ = snap.max_active_debris;
    debris_lifetime_sec_ = snap.debris_lifetime_sec;
    next_event_id_ = snap.next_event_id;
    next_debris_id_ = snap.next_debris_id;
    destructibles_ = std::move(rebuilt_destr);
    debris_pool_ = std::move(rebuilt_debris);
    events_.clear();

    // Reconcile ONLY destructible-owned NavObstacle handles without disturbing unrelated obstacles
    if (navmesh != nullptr && nav_obstacles != nullptr && navmesh->is_built()) {
        bool nav_dirty = false;
        for (DestructibleRecord& rec : destructibles_) {
            if (rec.nav_breached) {
                if (rec.desc.nav_obstacle_handle != nav::kInvalidNavObstacle &&
                    nav_obstacles->is_valid(rec.desc.nav_obstacle_handle)) {
                    (void)nav_obstacles->remove_obstacle(*navmesh, rec.desc.nav_obstacle_handle, false);
                    nav_dirty = true;
                }
                rec.desc.nav_obstacle_handle = nav::kInvalidNavObstacle;
                if (rec.entity.is_valid() && world.is_alive(rec.entity)) {
                    if (auto* noc = world.get<ecs::NavObstacleComponent>(rec.entity)) {
                        if (noc->obstacle_handle != nav::kInvalidNavObstacle &&
                            nav_obstacles->is_valid(noc->obstacle_handle)) {
                            (void)nav_obstacles->remove_obstacle(*navmesh, noc->obstacle_handle, false);
                            nav_dirty = true;
                        }
                        noc->carve = false;
                        noc->obstacle_handle = nav::kInvalidNavObstacle;
                    }
                }
            } else if (rec.entity.is_valid() && world.is_alive(rec.entity)) {
                if (auto* noc = world.get<ecs::NavObstacleComponent>(rec.entity)) {
                    noc->carve = true;
                    if (noc->obstacle_handle == nav::kInvalidNavObstacle ||
                        !nav_obstacles->is_valid(noc->obstacle_handle)) {
                        if (const auto* tf = world.get<ecs::TransformComponent>(rec.entity)) {
                            nav::NavObstacleDesc odesc{};
                            odesc.shape = (noc->shape == 1u) ? nav::NavObstacleShape::Cylinder
                                                             : nav::NavObstacleShape::Box;
                            odesc.position = Vec3(tf->position) + navmesh->query_origin_offset();
                            odesc.rotation = tf->rotation;
                            odesc.half_extents = Vec3(noc->half_extents);
                            odesc.radius = noc->radius;
                            odesc.height = noc->height;
                            odesc.enabled = true;
                            if (auto added = nav_obstacles->add_obstacle(*navmesh, odesc, false); added.has_value()) {
                                noc->obstacle_handle = *added;
                                rec.desc.nav_obstacle_handle = *added;
                                nav_dirty = true;
                            }
                        }
                    } else {
                        rec.desc.nav_obstacle_handle = noc->obstacle_handle;
                    }
                }
            }
        }
        if (nav_dirty) {
            (void)nav_obstacles->apply_pending_updates(*navmesh);
        }
    } else {
        for (DestructibleRecord& rec : destructibles_) {
            if (rec.entity.is_valid() && world.is_alive(rec.entity)) {
                if (auto* noc = world.get<ecs::NavObstacleComponent>(rec.entity)) {
                    noc->carve = !rec.nav_breached;
                    if (rec.nav_breached) {
                        noc->obstacle_handle = nav::kInvalidNavObstacle;
                    }
                }
            }
        }
    }

    return {};
}

// --- Deterministic Network Wire Replication Codec ---

Status write_destruction_event(network::SpanWriter& w, const DestructionEvent& ev) noexcept {
    if (static_cast<uint8_t>(ev.kind) > static_cast<uint8_t>(DestructionEventKind::DebrisEvicted)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid DestructionEventKind"));
    }
    if (!is_finite_f3(ev.world_pos) || !is_finite_f3(ev.impulse) ||
        !std::isfinite(ev.damage) || ev.damage < 0.0f ||
        !std::isfinite(ev.radius_m) || ev.radius_m < 0.0f || ev.radius_m > 1000.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Non-finite or out-of-range DestructionEvent"));
    }
    if (w.remaining() < kDestructionEventWireBytes) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for DestructionEvent"));
    }
    const bool ok =
        w.write_u64_le(ev.event_id) &&
        w.write_u64_le(ev.tick) &&
        w.write_u8(static_cast<uint8_t>(ev.kind)) &&
        w.write_u64_le(ev.source_entity_id.hi) &&
        w.write_u64_le(ev.source_entity_id.lo) &&
        w.write_u32_le(ev.net_id) &&
        w.write_u32_le(ev.chunk_index) &&
        w.write_u32_le(ev.chunks_detached) &&
        w.write_u32_le(ev.material_tag) &&
        w.write_f32_le(ev.world_pos.x) &&
        w.write_f32_le(ev.world_pos.y) &&
        w.write_f32_le(ev.world_pos.z) &&
        w.write_f32_le(ev.impulse.x) &&
        w.write_f32_le(ev.impulse.y) &&
        w.write_f32_le(ev.impulse.z) &&
        w.write_f32_le(ev.damage) &&
        w.write_f32_le(ev.radius_m) &&
        w.write_u32_le(ev.fracture_seed);
    if (!ok) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Failed writing DestructionEvent"));
    }
    return {};
}

Status read_destruction_event(network::ByteReader& r, DestructionEvent& out) noexcept {
    if (r.remaining() < kDestructionEventWireBytes) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated DestructionEvent payload"));
    }
    DestructionEvent tmp{};
    uint8_t kind_u8 = 0u;
    const bool ok =
        r.read_u64_le(tmp.event_id) &&
        r.read_u64_le(tmp.tick) &&
        r.read_u8(kind_u8) &&
        r.read_u64_le(tmp.source_entity_id.hi) &&
        r.read_u64_le(tmp.source_entity_id.lo) &&
        r.read_u32_le(tmp.net_id) &&
        r.read_u32_le(tmp.chunk_index) &&
        r.read_u32_le(tmp.chunks_detached) &&
        r.read_u32_le(tmp.material_tag) &&
        r.read_f32_le(tmp.world_pos.x) &&
        r.read_f32_le(tmp.world_pos.y) &&
        r.read_f32_le(tmp.world_pos.z) &&
        r.read_f32_le(tmp.impulse.x) &&
        r.read_f32_le(tmp.impulse.y) &&
        r.read_f32_le(tmp.impulse.z) &&
        r.read_f32_le(tmp.damage) &&
        r.read_f32_le(tmp.radius_m) &&
        r.read_u32_le(tmp.fracture_seed);
    if (!ok) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated DestructionEvent fields"));
    }
    if (kind_u8 > static_cast<uint8_t>(DestructionEventKind::DebrisEvicted)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid DestructionEventKind on wire"));
    }
    if (!is_finite_f3(tmp.world_pos) || !is_finite_f3(tmp.impulse) ||
        !std::isfinite(tmp.damage) || tmp.damage < 0.0f || tmp.damage > 1e7f ||
        !std::isfinite(tmp.radius_m) || tmp.radius_m < 0.0f || tmp.radius_m > 1000.0f ||
        tmp.chunks_detached > kMaxFractureChunks) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Non-finite or out-of-range DestructionEvent on wire"));
    }
    tmp.kind = static_cast<DestructionEventKind>(kind_u8);
    out = tmp;
    return {};
}

Status write_destruction_event_batch(network::SpanWriter& w,
                                     std::span<const DestructionEvent> events) noexcept {
    if (events.size() > kMaxDestructionWireEvents) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "DestructionEvent batch exceeds kMaxDestructionWireEvents"));
    }
    if (!w.write_u16_le(static_cast<uint16_t>(events.size()))) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for DestructionEvent batch count"));
    }
    for (const DestructionEvent& ev : events) {
        if (auto st = write_destruction_event(w, ev); !st) {
            return st;
        }
    }
    return {};
}

Status read_destruction_event_batch(network::ByteReader& r,
                                    std::vector<DestructionEvent>& out) noexcept {
    uint16_t count = 0u;
    if (!r.read_u16_le(count)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated DestructionEvent batch header"));
    }
    if (count > kMaxDestructionWireEvents) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "DestructionEvent batch count exceeds maximum"));
    }
    if (r.remaining() < static_cast<size_t>(count) * kDestructionEventWireBytes) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated DestructionEvent batch payload"));
    }
    out.clear();
    out.reserve(count);
    for (uint16_t i = 0u; i < count; ++i) {
        DestructionEvent ev{};
        if (auto st = read_destruction_event(r, ev); !st) {
            out.clear();
            return st;
        }
        out.push_back(ev);
    }
    return {};
}

} // namespace stratum::world
