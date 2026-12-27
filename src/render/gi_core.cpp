#include "stratum/render/gi_core.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stratum::render {

namespace {

inline constexpr std::array<Vec3, 6> kCardDirs = {
    Vec3( 1.0f,  0.0f,  0.0f),
    Vec3(-1.0f,  0.0f,  0.0f),
    Vec3( 0.0f,  1.0f,  0.0f),
    Vec3( 0.0f, -1.0f,  0.0f),
    Vec3( 0.0f,  0.0f,  1.0f),
    Vec3( 0.0f,  0.0f, -1.0f),
};

[[nodiscard]] inline float sign_not_zero(float v) noexcept {
    return (v >= 0.0f) ? 1.0f : -1.0f;
}

[[nodiscard]] inline float fract_f(float x) noexcept {
    return x - std::floor(x);
}

[[nodiscard]] inline float sanitize_finite(float v, float fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

[[nodiscard]] inline uint32_t clamp_probe_axis(uint32_t c) noexcept {
    return std::clamp(c, 2u, kDdgiMaxProbesPerAxis);
}

[[nodiscard]] inline Vec3 safe_normalize_vec3(Vec3 v, Vec3 fallback) noexcept {
    const float len_sq = length_sq(v);
    if (!std::isfinite(len_sq) || len_sq <= 1e-12f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(len_sq));
}

} // namespace

Float2 oct_encode(Vec3 dir) noexcept {
    const Vec3 v = safe_normalize_vec3(dir, Vec3(0.0f, 0.0f, 1.0f));
    const float l1 = std::abs(v.x) + std::abs(v.y) + std::abs(v.z);
    const float inv_l1 = (l1 > 1e-8f) ? (1.0f / l1) : 1.0f;
    float px = v.x * inv_l1;
    float py = v.y * inv_l1;
    if (v.z < 0.0f) {
        const float ox = (1.0f - std::abs(py)) * sign_not_zero(px);
        const float oy = (1.0f - std::abs(px)) * sign_not_zero(py);
        px = ox;
        py = oy;
    }
    return Float2{std::clamp(px, -1.0f, 1.0f), std::clamp(py, -1.0f, 1.0f)};
}

Vec3 oct_decode(Float2 oct) noexcept {
    const float ex = std::clamp(sanitize_finite(oct.x, 0.0f), -1.0f, 1.0f);
    const float ey = std::clamp(sanitize_finite(oct.y, 0.0f), -1.0f, 1.0f);
    float vx = ex;
    float vy = ey;
    const float vz = 1.0f - std::abs(ex) - std::abs(ey);
    if (vz < 0.0f) {
        const float ox = (1.0f - std::abs(vy)) * sign_not_zero(vx);
        const float oy = (1.0f - std::abs(vx)) * sign_not_zero(vy);
        vx = ox;
        vy = oy;
    }
    return safe_normalize_vec3(Vec3(vx, vy, vz), Vec3(0.0f, 0.0f, 1.0f));
}

Float2 oct_texel_to_coord(uint32_t x, uint32_t y, uint32_t interior_res) noexcept {
    const uint32_t n = std::max(interior_res, 1u);
    const float inv_n = 1.0f / static_cast<float>(n);
    const float u = (static_cast<float>(x) + 0.5f) * inv_n * 2.0f - 1.0f;
    const float v = (static_cast<float>(y) + 0.5f) * inv_n * 2.0f - 1.0f;
    return Float2{u, v};
}

void oct_border_source_texel(uint32_t tx,
                             uint32_t ty,
                             uint32_t interior_res,
                             uint32_t& out_sx,
                             uint32_t& out_sy) noexcept {
    const uint32_t n = std::max(interior_res, 1u);
    const uint32_t last = n + 1u;
    const bool left = (tx == 0u);
    const bool right = (tx >= last);
    const bool top = (ty == 0u);
    const bool bottom = (ty >= last);

    if ((left || right) && (top || bottom)) {
        // 4 corners wrap to diagonally opposite interior corner
        out_sx = left ? n : 1u;
        out_sy = top ? n : 1u;
        return;
    }
    if (top) {
        out_sx = n + 1u - std::clamp(tx, 1u, n);
        out_sy = 1u;
        return;
    }
    if (bottom) {
        out_sx = n + 1u - std::clamp(tx, 1u, n);
        out_sy = n;
        return;
    }
    if (left) {
        out_sx = 1u;
        out_sy = n + 1u - std::clamp(ty, 1u, n);
        return;
    }
    if (right) {
        out_sx = n;
        out_sy = n + 1u - std::clamp(ty, 1u, n);
        return;
    }
    out_sx = tx;
    out_sy = ty;
}

Float2 ddgi_probe_atlas_uv(uint32_t px,
                           uint32_t py,
                           uint32_t pz,
                           uint32_t count_x,
                           uint32_t count_y,
                           uint32_t count_z,
                           Vec3 dir,
                           uint32_t interior_res) noexcept {
    const uint32_t cx = std::max(count_x, 1u);
    const uint32_t cy = std::max(count_y, 1u);
    const uint32_t cz = std::max(count_z, 1u);
    const uint32_t n = std::max(interior_res, 1u);
    const uint32_t tile = n + 2u;
    const uint32_t tile_x = std::min(px, cx - 1u) + std::min(py, cy - 1u) * cx;
    const uint32_t tile_y = std::min(pz, cz - 1u);

    const Float2 oct = oct_encode(dir);
    const float u01 = oct.x * 0.5f + 0.5f;
    const float v01 = oct.y * 0.5f + 0.5f;

    const float atlas_w = static_cast<float>(cx * cy * tile);
    const float atlas_h = static_cast<float>(cz * tile);
    const float pixel_x = static_cast<float>(tile_x * tile) + 1.0f + u01 * static_cast<float>(n);
    const float pixel_y = static_cast<float>(tile_y * tile) + 1.0f + v01 * static_cast<float>(n);
    return Float2{pixel_x / atlas_w, pixel_y / atlas_h};
}

Vec3 fibonacci_sphere_dir(uint32_t index, uint32_t count) noexcept {
    const uint32_t n = std::max(count, 1u);
    const float fi = static_cast<float>(index % n);
    constexpr float kGoldenRatio = 1.6180339887498948482f;
    const float theta = kTwoPi * fract_f(fi / kGoldenRatio);
    const float cos_phi = std::clamp(1.0f - (2.0f * fi + 1.0f) / static_cast<float>(n), -1.0f, 1.0f);
    const float sin_phi = std::sqrt(std::max(0.0f, 1.0f - cos_phi * cos_phi));
    return Vec3(std::cos(theta) * sin_phi, std::sin(theta) * sin_phi, cos_phi);
}

Quat ddgi_frame_ray_rotation(uint32_t frame_index) noexcept {
    // Low-discrepancy R3 quasi-random sequence -> uniform SO(3) Shoemake quaternion
    const float f = static_cast<float>(frame_index & 0xFFFFu);
    const float u1 = fract_f(0.5f + f * 0.7548776662f);
    const float u2 = fract_f(0.5f + f * 0.5698402910f);
    const float u3 = fract_f(0.5f + f * 0.4301597090f);
    const float s1 = std::sqrt(std::max(0.0f, 1.0f - u1));
    const float s2 = std::sqrt(std::max(0.0f, u1));
    const float t1 = kTwoPi * u2;
    const float t2 = kTwoPi * u3;
    return normalize(Quat{
        s1 * std::sin(t1),
        s1 * std::cos(t1),
        s2 * std::sin(t2),
        s2 * std::cos(t2)
    });
}

Vec3 ddgi_rotate_dir(Quat q, Vec3 v) noexcept {
    const Vec3 u(q.x, q.y, q.z);
    const Vec3 t = cross(u, v) * 2.0f;
    return v + t * q.w + cross(u, t);
}

float evaluate_chebyshev_visibility(float dist,
                                    float mean_dist,
                                    float mean_dist_sq) noexcept {
    const float d = std::max(0.0f, sanitize_finite(dist, 0.0f));
    const float m = std::max(0.0f, sanitize_finite(mean_dist, 0.0f));
    const float m2 = std::max(m * m, sanitize_finite(mean_dist_sq, m * m));
    if (d <= m) {
        return 1.0f;
    }
    const float variance = std::max(m2 - m * m, 1e-4f);
    const float diff = d - m;
    const float p = variance / (variance + diff * diff);
    return std::clamp(p * p * p, 0.0f, 1.0f);
}

ProbeRelocationResult compute_probe_relocation(Vec3 current_offset,
                                               Vec3 probe_spacing,
                                               float max_reloc_frac,
                                               std::span<const Vec3> ray_dirs,
                                               std::span<const float> ray_dists) noexcept {
    ProbeRelocationResult res{};
    res.new_offset = current_offset;
    res.active = true;

    const size_t n = std::min(ray_dirs.size(), ray_dists.size());
    if (n == 0u) {
        return res;
    }

    const float frac = std::clamp(sanitize_finite(max_reloc_frac, 0.42f), 0.0f, 0.48f);
    const Vec3 max_off(
        std::max(probe_spacing.x, 0.05f) * frac,
        std::max(probe_spacing.y, 0.05f) * frac,
        std::max(probe_spacing.z, 0.05f) * frac);
    const float min_spacing = std::min({probe_spacing.x, probe_spacing.y, probe_spacing.z});
    const float min_front_dist = std::max(min_spacing * 0.22f, 0.05f);

    uint32_t backface_count = 0u;
    float closest_bf_dist = 1e9f;
    Vec3 closest_bf_dir = Vec3::zero();
    float closest_ff_dist = 1e9f;
    Vec3 closest_ff_dir = Vec3::zero();
    float farthest_ff_dist = -1.0f;
    Vec3 farthest_ff_dir = Vec3::zero();

    for (size_t i = 0u; i < n; ++i) {
        const float d = ray_dists[i];
        if (!std::isfinite(d)) {
            continue;
        }
        if (d < 0.0f) {
            ++backface_count;
            const float bd = -d;
            if (bd < closest_bf_dist) {
                closest_bf_dist = bd;
                closest_bf_dir = ray_dirs[i];
            }
        } else {
            if (d < closest_ff_dist) {
                closest_ff_dist = d;
                closest_ff_dir = ray_dirs[i];
            }
            if (d > farthest_ff_dist) {
                farthest_ff_dist = d;
                farthest_ff_dir = ray_dirs[i];
            }
        }
    }

    const float bf_ratio = static_cast<float>(backface_count) / static_cast<float>(n);
    Vec3 delta = Vec3::zero();
    if (bf_ratio > 0.25f && closest_bf_dist < 1e8f) {
        // Push out through the closest backface toward open space
        delta = closest_bf_dir * (closest_bf_dist + min_front_dist * 0.5f);
        if (bf_ratio > 0.55f) {
            res.active = false;
        }
    } else if (closest_ff_dist < min_front_dist) {
        // Too close to a wall: nudge away along farthest open ray if opposite, else away from wall
        Vec3 push_dir = -closest_ff_dir;
        if (farthest_ff_dist > min_front_dist * 2.0f && dot(farthest_ff_dir, closest_ff_dir) < 0.2f) {
            push_dir = safe_normalize_vec3(farthest_ff_dir - closest_ff_dir * 0.5f, push_dir);
        }
        delta = push_dir * std::min(min_front_dist - closest_ff_dist, min_front_dist * 0.5f);
    } else if (closest_ff_dist > min_front_dist * 2.5f && backface_count == 0u) {
        // Gently relax offset back toward grid center in wide open space
        delta = -current_offset * 0.15f;
    }

    const Vec3 cand = current_offset + delta * 0.5f;
    res.new_offset = Vec3(
        std::clamp(cand.x, -max_off.x, max_off.x),
        std::clamp(cand.y, -max_off.y, max_off.y),
        std::clamp(cand.z, -max_off.z, max_off.z));
    return res;
}

GpuDdgiUniforms build_ddgi_uniforms(const DdgiVolumeConfig& cfg,
                                    bool enabled,
                                    uint32_t frame_index,
                                    bool reset_history,
                                    uint32_t instance_count,
                                    uint32_t total_tris) noexcept {
    GpuDdgiUniforms u{};
    const uint32_t px = clamp_probe_axis(cfg.probe_count_x);
    const uint32_t py = clamp_probe_axis(cfg.probe_count_y);
    const uint32_t pz = clamp_probe_axis(cfg.probe_count_z);
    const uint32_t total_probes = px * py * pz;

    const float min_x = sanitize_finite(cfg.volume_min.x, -16.0f);
    const float min_y = sanitize_finite(cfg.volume_min.y, -1.5f);
    const float min_z = sanitize_finite(cfg.volume_min.z, -16.0f);
    const float max_x = std::max(sanitize_finite(cfg.volume_max.x, 16.0f), min_x + 1.0f);
    const float max_y = std::max(sanitize_finite(cfg.volume_max.y, 14.5f), min_y + 1.0f);
    const float max_z = std::max(sanitize_finite(cfg.volume_max.z, 16.0f), min_z + 1.0f);

    const float sx = max_x - min_x;
    const float sy = max_y - min_y;
    const float sz = max_z - min_z;

    const float sp_x = sx / static_cast<float>(px);
    const float sp_y = sy / static_cast<float>(py);
    const float sp_z = sz / static_cast<float>(pz);

    // Place probes at cell centers within [volume_min, volume_max]
    const float org_x = min_x + 0.5f * sp_x;
    const float org_y = min_y + 0.5f * sp_y;
    const float org_z = min_z + 0.5f * sp_z;

    const float max_vis_dist = std::sqrt(sp_x * sp_x + sp_y * sp_y + sp_z * sp_z) * 1.5f;
    const Quat rot = ddgi_frame_ray_rotation(frame_index);

    u.grid_origin_enabled = Float4{org_x, org_y, org_z, enabled ? 1.0f : 0.0f};
    u.probe_spacing_intensity = Float4{
        sp_x, sp_y, sp_z,
        std::clamp(sanitize_finite(cfg.irradiance_intensity, 1.0f), 0.0f, 16.0f)
    };
    u.voxel_min_bias = Float4{
        min_x, min_y, min_z,
        std::clamp(sanitize_finite(cfg.normal_bias, 0.22f), 0.0f, 2.0f)
    };
    u.voxel_size_view_bias = Float4{
        sx, sy, sz,
        std::clamp(sanitize_finite(cfg.view_bias, 0.14f), 0.0f, 2.0f)
    };
    u.params0 = Float4{
        std::clamp(sanitize_finite(cfg.hysteresis, 0.80f), 0.0f, 0.99f),
        std::clamp(sanitize_finite(cfg.visibility_sharpness, 32.0f), 1.0f, 128.0f),
        std::clamp(sanitize_finite(cfg.sky_intensity, 1.0f), 0.0f, 16.0f),
        cfg.enable_multi_bounce ? std::clamp(sanitize_finite(cfg.multi_bounce_weight, 0.40f), 0.0f, 0.75f) : 0.0f
    };
    u.params1 = Float4{
        max_vis_dist,
        std::clamp(sanitize_finite(cfg.max_relocation_frac, 0.42f), 0.0f, 0.48f),
        cfg.enable_relocation ? 1.0f : 0.0f,
        reset_history ? 1.0f : 0.0f
    };
    u.ray_rotation_quat = Float4{rot.x, rot.y, rot.z, rot.w};
    u.probe_counts[0] = px;
    u.probe_counts[1] = py;
    u.probe_counts[2] = pz;
    u.probe_counts[3] = total_probes;
    u.voxel_dims[0] = kDdgiVoxelDimX;
    u.voxel_dims[1] = kDdgiVoxelDimY;
    u.voxel_dims[2] = kDdgiVoxelDimZ;
    u.voxel_dims[3] = total_tris;
    u.atlas_dims[0] = px * py * kDdgiIrradianceTile;
    u.atlas_dims[1] = pz * kDdgiIrradianceTile;
    u.atlas_dims[2] = px * py * kDdgiVisibilityTile;
    u.atlas_dims[3] = pz * kDdgiVisibilityTile;
    u.flags_and_counts[0] = enabled ? 1u : 0u;
    u.flags_and_counts[1] = frame_index;
    u.flags_and_counts[2] = kDdgiRaysPerProbe;
    u.flags_and_counts[3] = instance_count;
    return u;
}

Vec3 closest_point_on_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) noexcept {
    // Ericson, Real-Time Collision Detection, Section 5.1.5 (exact Voronoi region test)
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    const Vec3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / std::max(d1 - d3, 1e-12f);
        return a + ab * v;
    }

    const Vec3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / std::max(d2 - d6, 1e-12f);
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-12f);
        return b + (c - b) * w;
    }

    const float denom = 1.0f / std::max(va + vb + vc, 1e-12f);
    const float v = vb * denom;
    const float w = vc * denom;
    return a + ab * v + ac * w;
}

// ============================================================================
// CpuRadianceVoxelGrid
// ============================================================================

CpuRadianceVoxelGrid::~CpuRadianceVoxelGrid() {
    shutdown();
}

CpuRadianceVoxelGrid::CpuRadianceVoxelGrid(CpuRadianceVoxelGrid&& other) noexcept
    : volume_min_(other.volume_min_),
      volume_max_(other.volume_max_),
      voxel_size_(other.voxel_size_),
      dim_x_(other.dim_x_),
      dim_y_(other.dim_y_),
      dim_z_(other.dim_z_),
      card_alloc_bytes_(other.card_alloc_bytes_),
      occ_alloc_bytes_(other.occ_alloc_bytes_),
      cards_(other.cards_),
      occ_(other.occ_) {
    other.cards_ = nullptr;
    other.occ_ = nullptr;
    other.card_alloc_bytes_ = 0u;
    other.occ_alloc_bytes_ = 0u;
    other.dim_x_ = other.dim_y_ = other.dim_z_ = 0u;
}

CpuRadianceVoxelGrid& CpuRadianceVoxelGrid::operator=(CpuRadianceVoxelGrid&& other) noexcept {
    if (this != &other) {
        shutdown();
        volume_min_ = other.volume_min_;
        volume_max_ = other.volume_max_;
        voxel_size_ = other.voxel_size_;
        dim_x_ = other.dim_x_;
        dim_y_ = other.dim_y_;
        dim_z_ = other.dim_z_;
        card_alloc_bytes_ = other.card_alloc_bytes_;
        occ_alloc_bytes_ = other.occ_alloc_bytes_;
        cards_ = other.cards_;
        occ_ = other.occ_;
        other.cards_ = nullptr;
        other.occ_ = nullptr;
        other.card_alloc_bytes_ = 0u;
        other.occ_alloc_bytes_ = 0u;
        other.dim_x_ = other.dim_y_ = other.dim_z_ = 0u;
    }
    return *this;
}

void CpuRadianceVoxelGrid::init(Float3 volume_min,
                                Float3 volume_max,
                                uint32_t dim_x,
                                uint32_t dim_y,
                                uint32_t dim_z) {
    shutdown();
    dim_x_ = std::max(dim_x, 1u);
    dim_y_ = std::max(dim_y, 1u);
    dim_z_ = std::max(dim_z, 1u);
    volume_min_ = volume_min;
    volume_max_ = Float3{
        std::max(volume_max.x, volume_min.x + 1.0f),
        std::max(volume_max.y, volume_min.y + 1.0f),
        std::max(volume_max.z, volume_min.z + 1.0f)
    };
    voxel_size_ = Vec3(
        (volume_max_.x - volume_min_.x) / static_cast<float>(dim_x_),
        (volume_max_.y - volume_min_.y) / static_cast<float>(dim_y_),
        (volume_max_.z - volume_min_.z) / static_cast<float>(dim_z_));

    const size_t total_voxels = static_cast<size_t>(dim_x_) * dim_y_ * dim_z_;
    card_alloc_bytes_ = total_voxels * kDdgiVoxelFaces * sizeof(CardAccum);
    occ_alloc_bytes_ = total_voxels * sizeof(uint8_t);
    cards_ = static_cast<CardAccum*>(tracked_alloc(card_alloc_bytes_, 16u, MemoryTag::Render));
    occ_ = static_cast<uint8_t*>(tracked_alloc(occ_alloc_bytes_, 16u, MemoryTag::Render));
    clear();
}

void CpuRadianceVoxelGrid::clear() noexcept {
    if (cards_ && card_alloc_bytes_ > 0u) {
        const size_t total_cards = static_cast<size_t>(dim_x_) * dim_y_ * dim_z_ * kDdgiVoxelFaces;
        std::fill_n(cards_, total_cards, CardAccum{});
    }
    if (occ_ && occ_alloc_bytes_ > 0u) {
        std::memset(occ_, 0, occ_alloc_bytes_);
    }
}

void CpuRadianceVoxelGrid::shutdown() noexcept {
    if (cards_) {
        tracked_free(cards_, card_alloc_bytes_, MemoryTag::Render);
        cards_ = nullptr;
    }
    if (occ_) {
        tracked_free(occ_, occ_alloc_bytes_, MemoryTag::Render);
        occ_ = nullptr;
    }
    card_alloc_bytes_ = 0u;
    occ_alloc_bytes_ = 0u;
    dim_x_ = dim_y_ = dim_z_ = 0u;
}

void CpuRadianceVoxelGrid::voxelize_triangle(Vec3 v0,
                                             Vec3 v1,
                                             Vec3 v2,
                                             Vec3 face_radiance,
                                             bool double_sided) noexcept {
    if (!cards_ || !occ_) {
        return;
    }
    const Vec3 cross_n = cross(v1 - v0, v2 - v0);
    if (length_sq(cross_n) <= 1e-12f) {
        return;
    }
    const Vec3 face_n = normalize(cross_n);

    const Vec3 tmin(
        std::min({v0.x, v1.x, v2.x}),
        std::min({v0.y, v1.y, v2.y}),
        std::min({v0.z, v1.z, v2.z}));
    const Vec3 tmax(
        std::max({v0.x, v1.x, v2.x}),
        std::max({v0.y, v1.y, v2.y}),
        std::max({v0.z, v1.z, v2.z}));

    const Vec3 vmin_w(volume_min_);
    const Vec3 vmax_w(volume_max_);
    if (tmax.x < vmin_w.x || tmin.x > vmax_w.x ||
        tmax.y < vmin_w.y || tmin.y > vmax_w.y ||
        tmax.z < vmin_w.z || tmin.z > vmax_w.z) {
        return;
    }

    auto to_idx = [](float val, float org, float step, uint32_t dim) noexcept -> int32_t {
        const float f = (val - org) / step;
        return std::clamp(static_cast<int32_t>(std::floor(f)), 0, static_cast<int32_t>(dim) - 1);
    };

    const int32_t ix0 = to_idx(tmin.x - voxel_size_.x * 0.25f, vmin_w.x, voxel_size_.x, dim_x_);
    const int32_t iy0 = to_idx(tmin.y - voxel_size_.y * 0.25f, vmin_w.y, voxel_size_.y, dim_y_);
    const int32_t iz0 = to_idx(tmin.z - voxel_size_.z * 0.25f, vmin_w.z, voxel_size_.z, dim_z_);
    const int32_t ix1 = to_idx(tmax.x + voxel_size_.x * 0.25f, vmin_w.x, voxel_size_.x, dim_x_);
    const int32_t iy1 = to_idx(tmax.y + voxel_size_.y * 0.25f, vmin_w.y, voxel_size_.y, dim_y_);
    const int32_t iz1 = to_idx(tmax.z + voxel_size_.z * 0.25f, vmin_w.z, voxel_size_.z, dim_z_);

    const Vec3 half_ext = voxel_size_ * 0.55f;
    const Vec3 clamped_rad(
        std::max(0.0f, sanitize_finite(face_radiance.x, 0.0f)),
        std::max(0.0f, sanitize_finite(face_radiance.y, 0.0f)),
        std::max(0.0f, sanitize_finite(face_radiance.z, 0.0f)));

    auto stamp_voxel = [&](int32_t vx, int32_t vy, int32_t vz) noexcept {
        if (vx < 0 || vy < 0 || vz < 0 ||
            vx >= static_cast<int32_t>(dim_x_) ||
            vy >= static_cast<int32_t>(dim_y_) ||
            vz >= static_cast<int32_t>(dim_z_)) {
            return;
        }
        const Vec3 vc(
            vmin_w.x + (static_cast<float>(vx) + 0.5f) * voxel_size_.x,
            vmin_w.y + (static_cast<float>(vy) + 0.5f) * voxel_size_.y,
            vmin_w.z + (static_cast<float>(vz) + 0.5f) * voxel_size_.z);
        const Vec3 cp = closest_point_on_triangle(vc, v0, v1, v2);
        const Vec3 diff = cp - vc;
        if (std::abs(diff.x) > half_ext.x ||
            std::abs(diff.y) > half_ext.y ||
            std::abs(diff.z) > half_ext.z) {
            return;
        }
        const size_t vidx = static_cast<size_t>(vx) +
                            static_cast<size_t>(vy) * dim_x_ +
                            static_cast<size_t>(vz) * dim_x_ * dim_y_;
        occ_[vidx] = 1u;
        const size_t card_base = vidx * kDdgiVoxelFaces;
        for (uint32_t f = 0u; f < kDdgiVoxelFaces; ++f) {
            float wd = dot(face_n, kCardDirs[f]);
            if (double_sided) {
                wd = std::abs(wd);
            }
            if (wd > 0.05f) {
                CardAccum& ca = cards_[card_base + f];
                ca.r += clamped_rad.x * wd;
                ca.g += clamped_rad.y * wd;
                ca.b += clamped_rad.z * wd;
                ca.w += wd;
            }
        }
    };

    // Dominant-axis 2D sweep keeps work O(N^2) even for large diagonal triangles
    const float ax = std::abs(face_n.x);
    const float ay = std::abs(face_n.y);
    const float az = std::abs(face_n.z);
    if (ay >= ax && ay >= az) {
        const float inv_ny = 1.0f / face_n.y;
        for (int32_t vz = iz0; vz <= iz1; ++vz) {
            const float wz = vmin_w.z + (static_cast<float>(vz) + 0.5f) * voxel_size_.z;
            for (int32_t vx = ix0; vx <= ix1; ++vx) {
                const float wx = vmin_w.x + (static_cast<float>(vx) + 0.5f) * voxel_size_.x;
                const float wy = v0.y - (face_n.x * (wx - v0.x) + face_n.z * (wz - v0.z)) * inv_ny;
                const int32_t cy = to_idx(wy, vmin_w.y, voxel_size_.y, dim_y_);
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    const int32_t vy = cy + dy;
                    if (vy >= iy0 && vy <= iy1) stamp_voxel(vx, vy, vz);
                }
            }
        }
    } else if (ax >= ay && ax >= az) {
        const float inv_nx = 1.0f / face_n.x;
        for (int32_t vz = iz0; vz <= iz1; ++vz) {
            const float wz = vmin_w.z + (static_cast<float>(vz) + 0.5f) * voxel_size_.z;
            for (int32_t vy = iy0; vy <= iy1; ++vy) {
                const float wy = vmin_w.y + (static_cast<float>(vy) + 0.5f) * voxel_size_.y;
                const float wx = v0.x - (face_n.y * (wy - v0.y) + face_n.z * (wz - v0.z)) * inv_nx;
                const int32_t cx = to_idx(wx, vmin_w.x, voxel_size_.x, dim_x_);
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int32_t vx = cx + dx;
                    if (vx >= ix0 && vx <= ix1) stamp_voxel(vx, vy, vz);
                }
            }
        }
    } else {
        const float inv_nz = 1.0f / face_n.z;
        for (int32_t vy = iy0; vy <= iy1; ++vy) {
            const float wy = vmin_w.y + (static_cast<float>(vy) + 0.5f) * voxel_size_.y;
            for (int32_t vx = ix0; vx <= ix1; ++vx) {
                const float wx = vmin_w.x + (static_cast<float>(vx) + 0.5f) * voxel_size_.x;
                const float wz = v0.z - (face_n.x * (wx - v0.x) + face_n.y * (wy - v0.y)) * inv_nz;
                const int32_t cz = to_idx(wz, vmin_w.z, voxel_size_.z, dim_z_);
                for (int32_t dz = -1; dz <= 1; ++dz) {
                    const int32_t vz = cz + dz;
                    if (vz >= iz0 && vz <= iz1) stamp_voxel(vx, vy, vz);
                }
            }
        }
    }
}

void CpuRadianceVoxelGrid::voxelize_box(Vec3 box_min,
                                        Vec3 box_max,
                                        const std::array<Vec3, 6>& face_radiance) noexcept {
    const Vec3 p000(box_min.x, box_min.y, box_min.z);
    const Vec3 p100(box_max.x, box_min.y, box_min.z);
    const Vec3 p010(box_min.x, box_max.y, box_min.z);
    const Vec3 p110(box_max.x, box_max.y, box_min.z);
    const Vec3 p001(box_min.x, box_min.y, box_max.z);
    const Vec3 p101(box_max.x, box_min.y, box_max.z);
    const Vec3 p011(box_min.x, box_max.y, box_max.z);
    const Vec3 p111(box_max.x, box_max.y, box_max.z);

    // +X (outward normal +X)
    voxelize_triangle(p101, p100, p110, face_radiance[0]);
    voxelize_triangle(p101, p110, p111, face_radiance[0]);
    // -X (outward normal -X)
    voxelize_triangle(p000, p001, p011, face_radiance[1]);
    voxelize_triangle(p000, p011, p010, face_radiance[1]);
    // +Y (outward normal +Y)
    voxelize_triangle(p011, p111, p110, face_radiance[2]);
    voxelize_triangle(p011, p110, p010, face_radiance[2]);
    // -Y (outward normal -Y)
    voxelize_triangle(p000, p100, p101, face_radiance[3]);
    voxelize_triangle(p000, p101, p001, face_radiance[3]);
    // +Z (outward normal +Z)
    voxelize_triangle(p001, p101, p111, face_radiance[4]);
    voxelize_triangle(p001, p111, p011, face_radiance[4]);
    // -Z (outward normal -Z)
    voxelize_triangle(p100, p000, p010, face_radiance[5]);
    voxelize_triangle(p100, p010, p110, face_radiance[5]);
}

void CpuRadianceVoxelGrid::finalize() noexcept {
    if (!cards_) {
        return;
    }
    const size_t total_cards = static_cast<size_t>(dim_x_) * dim_y_ * dim_z_ * kDdgiVoxelFaces;
    for (size_t i = 0u; i < total_cards; ++i) {
        CardAccum& ca = cards_[i];
        if (ca.w > 1e-6f) {
            const float inv_w = 1.0f / ca.w;
            ca.r *= inv_w;
            ca.g *= inv_w;
            ca.b *= inv_w;
            ca.w = 1.0f;
        } else {
            ca = CardAccum{};
        }
    }
}

uint32_t CpuRadianceVoxelGrid::occupied_voxel_count() const noexcept {
    if (!occ_) {
        return 0u;
    }
    const size_t total = static_cast<size_t>(dim_x_) * dim_y_ * dim_z_;
    uint32_t cnt = 0u;
    for (size_t i = 0u; i < total; ++i) {
        cnt += (occ_[i] != 0u) ? 1u : 0u;
    }
    return cnt;
}

VoxelRayHit CpuRadianceVoxelGrid::trace_ray_dda(Vec3 origin, Vec3 dir, float max_dist) const noexcept {
    VoxelRayHit out{};
    if (!cards_ || !occ_ || max_dist <= 0.0f) {
        return out;
    }
    const Vec3 d = safe_normalize_vec3(dir, Vec3(0.0f, 1.0f, 0.0f));
    const Vec3 vmin(volume_min_);
    const Vec3 vmax(volume_max_);

    // Ray-AABB clip against voxel volume
    float t_enter = 0.0f;
    float t_exit = max_dist;
    for (int axis = 0; axis < 3; ++axis) {
        const float da = d[axis];
        const float oa = origin[axis];
        if (std::abs(da) < 1e-7f) {
            if (oa < vmin[axis] || oa > vmax[axis]) {
                return out;
            }
        } else {
            const float inv_d = 1.0f / da;
            float t0 = (vmin[axis] - oa) * inv_d;
            float t1 = (vmax[axis] - oa) * inv_d;
            if (t0 > t1) std::swap(t0, t1);
            t_enter = std::max(t_enter, t0);
            t_exit = std::min(t_exit, t1);
            if (t_enter > t_exit) {
                return out;
            }
        }
    }

    const Vec3 start_p = origin + d * (t_enter + 1e-4f);
    const Vec3 grid_f(
        (start_p.x - vmin.x) / voxel_size_.x,
        (start_p.y - vmin.y) / voxel_size_.y,
        (start_p.z - vmin.z) / voxel_size_.z);
    int32_t vx = std::clamp(static_cast<int32_t>(std::floor(grid_f.x)), 0, static_cast<int32_t>(dim_x_) - 1);
    int32_t vy = std::clamp(static_cast<int32_t>(std::floor(grid_f.y)), 0, static_cast<int32_t>(dim_y_) - 1);
    int32_t vz = std::clamp(static_cast<int32_t>(std::floor(grid_f.z)), 0, static_cast<int32_t>(dim_z_) - 1);

    const int32_t step_x = (d.x >= 0.0f) ? 1 : -1;
    const int32_t step_y = (d.y >= 0.0f) ? 1 : -1;
    const int32_t step_z = (d.z >= 0.0f) ? 1 : -1;

    const float t_delta_x = (std::abs(d.x) > 1e-7f) ? (voxel_size_.x / std::abs(d.x)) : 1e30f;
    const float t_delta_y = (std::abs(d.y) > 1e-7f) ? (voxel_size_.y / std::abs(d.y)) : 1e30f;
    const float t_delta_z = (std::abs(d.z) > 1e-7f) ? (voxel_size_.z / std::abs(d.z)) : 1e30f;

    const float next_bx = vmin.x + static_cast<float>(vx + (step_x > 0 ? 1 : 0)) * voxel_size_.x;
    const float next_by = vmin.y + static_cast<float>(vy + (step_y > 0 ? 1 : 0)) * voxel_size_.y;
    const float next_bz = vmin.z + static_cast<float>(vz + (step_z > 0 ? 1 : 0)) * voxel_size_.z;

    float t_max_x = (std::abs(d.x) > 1e-7f) ? (t_enter + (next_bx - start_p.x) / d.x) : 1e30f;
    float t_max_y = (std::abs(d.y) > 1e-7f) ? (t_enter + (next_by - start_p.y) / d.y) : 1e30f;
    float t_max_z = (std::abs(d.z) > 1e-7f) ? (t_enter + (next_bz - start_p.z) / d.z) : 1e30f;

    // Facing card indices correspond to -d (surface normal facing back toward ray origin)
    const uint32_t fx = (-d.x >= 0.0f) ? 0u : 1u;
    const uint32_t fy = (-d.y >= 0.0f) ? 2u : 3u;
    const uint32_t fz = (-d.z >= 0.0f) ? 4u : 5u;
    const float wx = d.x * d.x;
    const float wy = d.y * d.y;
    const float wz = d.z * d.z;

    float t_curr = t_enter;
    const uint32_t max_steps = dim_x_ + dim_y_ + dim_z_ + 4u;

    for (uint32_t step = 0u; step < max_steps; ++step) {
        if (vx < 0 || vy < 0 || vz < 0 ||
            vx >= static_cast<int32_t>(dim_x_) ||
            vy >= static_cast<int32_t>(dim_y_) ||
            vz >= static_cast<int32_t>(dim_z_)) {
            break;
        }
        const size_t vidx = static_cast<size_t>(vx) +
                            static_cast<size_t>(vy) * dim_x_ +
                            static_cast<size_t>(vz) * dim_x_ * dim_y_;
        if (occ_[vidx] != 0u) {
            const size_t card_base = vidx * kDdgiVoxelFaces;
            const CardAccum& cx = cards_[card_base + fx];
            const CardAccum& cy = cards_[card_base + fy];
            const CardAccum& cz = cards_[card_base + fz];
            const float tw = wx * cx.w + wy * cy.w + wz * cz.w;
            out.hit = true;
            out.dist = std::max(0.0f, t_curr);
            if (tw <= 1e-4f) {
                out.backface = true;
                out.radiance = Vec3::zero();
            } else {
                const float inv_tw = 1.0f / tw;
                out.backface = false;
                out.radiance = Vec3(
                    (wx * cx.r * cx.w + wy * cy.r * cy.w + wz * cz.r * cz.w) * inv_tw,
                    (wx * cx.g * cx.w + wy * cy.g * cy.w + wz * cz.g * cz.w) * inv_tw,
                    (wx * cx.b * cx.w + wy * cy.b * cy.w + wz * cz.b * cz.w) * inv_tw);
            }
            return out;
        }

        if (t_max_x <= t_max_y && t_max_x <= t_max_z) {
            t_curr = t_max_x;
            t_max_x += t_delta_x;
            vx += step_x;
        } else if (t_max_y <= t_max_z) {
            t_curr = t_max_y;
            t_max_y += t_delta_y;
            vy += step_y;
        } else {
            t_curr = t_max_z;
            t_max_z += t_delta_z;
            vz += step_z;
        }
        if (t_curr > t_exit) {
            break;
        }
    }

    return out;
}

// ============================================================================
// CpuDdgiVolume (1-Bounce DDGI Reference Solver)
// ============================================================================

CpuDdgiVolume::~CpuDdgiVolume() {
    shutdown();
}

CpuDdgiVolume::CpuDdgiVolume(CpuDdgiVolume&& other) noexcept
    : cfg_(other.cfg_),
      grid_origin_(other.grid_origin_),
      probe_spacing_(other.probe_spacing_),
      irr_w_(other.irr_w_),
      irr_h_(other.irr_h_),
      vis_w_(other.vis_w_),
      vis_h_(other.vis_h_),
      has_history_(other.has_history_),
      irr_bytes_(other.irr_bytes_),
      vis_bytes_(other.vis_bytes_),
      pdata_bytes_(other.pdata_bytes_),
      irr_atlas_(other.irr_atlas_),
      vis_atlas_(other.vis_atlas_),
      probe_data_(other.probe_data_) {
    other.irr_atlas_ = nullptr;
    other.vis_atlas_ = nullptr;
    other.probe_data_ = nullptr;
    other.irr_bytes_ = other.vis_bytes_ = other.pdata_bytes_ = 0u;
    other.irr_w_ = other.irr_h_ = other.vis_w_ = other.vis_h_ = 0u;
}

CpuDdgiVolume& CpuDdgiVolume::operator=(CpuDdgiVolume&& other) noexcept {
    if (this != &other) {
        shutdown();
        cfg_ = other.cfg_;
        grid_origin_ = other.grid_origin_;
        probe_spacing_ = other.probe_spacing_;
        irr_w_ = other.irr_w_;
        irr_h_ = other.irr_h_;
        vis_w_ = other.vis_w_;
        vis_h_ = other.vis_h_;
        has_history_ = other.has_history_;
        irr_bytes_ = other.irr_bytes_;
        vis_bytes_ = other.vis_bytes_;
        pdata_bytes_ = other.pdata_bytes_;
        irr_atlas_ = other.irr_atlas_;
        vis_atlas_ = other.vis_atlas_;
        probe_data_ = other.probe_data_;
        other.irr_atlas_ = nullptr;
        other.vis_atlas_ = nullptr;
        other.probe_data_ = nullptr;
        other.irr_bytes_ = other.vis_bytes_ = other.pdata_bytes_ = 0u;
        other.irr_w_ = other.irr_h_ = other.vis_w_ = other.vis_h_ = 0u;
    }
    return *this;
}

void CpuDdgiVolume::init(const DdgiVolumeConfig& cfg) {
    shutdown();
    cfg_ = cfg;
    cfg_.probe_count_x = clamp_probe_axis(cfg_.probe_count_x);
    cfg_.probe_count_y = clamp_probe_axis(cfg_.probe_count_y);
    cfg_.probe_count_z = clamp_probe_axis(cfg_.probe_count_z);

    const GpuDdgiUniforms u = build_ddgi_uniforms(cfg_, true, 0u, true, 0u, 0u);
    grid_origin_ = Vec3(u.grid_origin_enabled.x, u.grid_origin_enabled.y, u.grid_origin_enabled.z);
    probe_spacing_ = Vec3(u.probe_spacing_intensity.x, u.probe_spacing_intensity.y, u.probe_spacing_intensity.z);
    irr_w_ = u.atlas_dims[0];
    irr_h_ = u.atlas_dims[1];
    vis_w_ = u.atlas_dims[2];
    vis_h_ = u.atlas_dims[3];

    const size_t irr_texels = static_cast<size_t>(irr_w_) * irr_h_;
    const size_t vis_texels = static_cast<size_t>(vis_w_) * vis_h_;
    const size_t p_count = static_cast<size_t>(probe_count());

    irr_bytes_ = irr_texels * sizeof(Float4);
    vis_bytes_ = vis_texels * sizeof(Float2);
    pdata_bytes_ = p_count * sizeof(Float4);

    irr_atlas_ = static_cast<Float4*>(tracked_alloc(irr_bytes_, 16u, MemoryTag::Render));
    vis_atlas_ = static_cast<Float2*>(tracked_alloc(vis_bytes_, 16u, MemoryTag::Render));
    probe_data_ = static_cast<Float4*>(tracked_alloc(pdata_bytes_, 16u, MemoryTag::Render));
    reset_history();
}

void CpuDdgiVolume::reset_history() noexcept {
    has_history_ = false;
    if (irr_atlas_ && irr_bytes_ > 0u) {
        std::fill_n(irr_atlas_, static_cast<size_t>(irr_w_) * irr_h_, Float4{});
    }
    if (vis_atlas_ && vis_bytes_ > 0u) {
        std::fill_n(vis_atlas_, static_cast<size_t>(vis_w_) * vis_h_, Float2{});
    }
    if (probe_data_) {
        const size_t n = static_cast<size_t>(probe_count());
        for (size_t i = 0u; i < n; ++i) {
            probe_data_[i] = Float4{0.0f, 0.0f, 0.0f, 1.0f};
        }
    }
}

void CpuDdgiVolume::shutdown() noexcept {
    if (irr_atlas_) {
        tracked_free(irr_atlas_, irr_bytes_, MemoryTag::Render);
        irr_atlas_ = nullptr;
    }
    if (vis_atlas_) {
        tracked_free(vis_atlas_, vis_bytes_, MemoryTag::Render);
        vis_atlas_ = nullptr;
    }
    if (probe_data_) {
        tracked_free(probe_data_, pdata_bytes_, MemoryTag::Render);
        probe_data_ = nullptr;
    }
    irr_bytes_ = vis_bytes_ = pdata_bytes_ = 0u;
    irr_w_ = irr_h_ = vis_w_ = vis_h_ = 0u;
    has_history_ = false;
}

Vec3 CpuDdgiVolume::probe_world_position(uint32_t px, uint32_t py, uint32_t pz) const noexcept {
    const Float4 pd = probe_offset_state(px, py, pz);
    return Vec3(
        grid_origin_.x + static_cast<float>(px) * probe_spacing_.x + pd.x,
        grid_origin_.y + static_cast<float>(py) * probe_spacing_.y + pd.y,
        grid_origin_.z + static_cast<float>(pz) * probe_spacing_.z + pd.z);
}

Float4 CpuDdgiVolume::probe_offset_state(uint32_t px, uint32_t py, uint32_t pz) const noexcept {
    if (!probe_data_) {
        return Float4{0.0f, 0.0f, 0.0f, 1.0f};
    }
    const uint32_t cx = std::min(px, cfg_.probe_count_x - 1u);
    const uint32_t cy = std::min(py, cfg_.probe_count_y - 1u);
    const uint32_t cz = std::min(pz, cfg_.probe_count_z - 1u);
    const size_t idx = static_cast<size_t>(cx + cy * cfg_.probe_count_x) +
                       static_cast<size_t>(cz) * cfg_.probe_count_x * cfg_.probe_count_y;
    return probe_data_[idx];
}

Float4 CpuDdgiVolume::irradiance_texel(uint32_t x, uint32_t y) const noexcept {
    if (!irr_atlas_ || irr_w_ == 0u || irr_h_ == 0u) return Float4{};
    const uint32_t cx = std::min(x, irr_w_ - 1u);
    const uint32_t cy = std::min(y, irr_h_ - 1u);
    return irr_atlas_[static_cast<size_t>(cy) * irr_w_ + cx];
}

Float2 CpuDdgiVolume::visibility_texel(uint32_t x, uint32_t y) const noexcept {
    if (!vis_atlas_ || vis_w_ == 0u || vis_h_ == 0u) return Float2{};
    const uint32_t cx = std::min(x, vis_w_ - 1u);
    const uint32_t cy = std::min(y, vis_h_ - 1u);
    return vis_atlas_[static_cast<size_t>(cy) * vis_w_ + cx];
}

Float4 CpuDdgiVolume::sample_irradiance_atlas_bilinear(Float2 uv) const noexcept {
    if (!irr_atlas_ || irr_w_ == 0u || irr_h_ == 0u) return Float4{};
    const float fx = std::clamp(uv.x, 0.0f, 1.0f) * static_cast<float>(irr_w_) - 0.5f;
    const float fy = std::clamp(uv.y, 0.0f, 1.0f) * static_cast<float>(irr_h_) - 0.5f;
    const int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(fx)), 0, static_cast<int32_t>(irr_w_) - 1);
    const int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(fy)), 0, static_cast<int32_t>(irr_h_) - 1);
    const int32_t x1 = std::min(x0 + 1, static_cast<int32_t>(irr_w_) - 1);
    const int32_t y1 = std::min(y0 + 1, static_cast<int32_t>(irr_h_) - 1);
    const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
    const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);

    const Float4 c00 = irradiance_texel(static_cast<uint32_t>(x0), static_cast<uint32_t>(y0));
    const Float4 c10 = irradiance_texel(static_cast<uint32_t>(x1), static_cast<uint32_t>(y0));
    const Float4 c01 = irradiance_texel(static_cast<uint32_t>(x0), static_cast<uint32_t>(y1));
    const Float4 c11 = irradiance_texel(static_cast<uint32_t>(x1), static_cast<uint32_t>(y1));

    auto bilerp = [tx, ty](float a, float b, float c, float d) noexcept {
        const float top = a + (b - a) * tx;
        const float bot = c + (d - c) * tx;
        return top + (bot - top) * ty;
    };
    return Float4{
        bilerp(c00.x, c10.x, c01.x, c11.x),
        bilerp(c00.y, c10.y, c01.y, c11.y),
        bilerp(c00.z, c10.z, c01.z, c11.z),
        bilerp(c00.w, c10.w, c01.w, c11.w)
    };
}

Float2 CpuDdgiVolume::sample_visibility_atlas_bilinear(Float2 uv) const noexcept {
    if (!vis_atlas_ || vis_w_ == 0u || vis_h_ == 0u) return Float2{};
    const float fx = std::clamp(uv.x, 0.0f, 1.0f) * static_cast<float>(vis_w_) - 0.5f;
    const float fy = std::clamp(uv.y, 0.0f, 1.0f) * static_cast<float>(vis_h_) - 0.5f;
    const int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(fx)), 0, static_cast<int32_t>(vis_w_) - 1);
    const int32_t y0 = std::clamp(static_cast<int32_t>(std::floor(fy)), 0, static_cast<int32_t>(vis_h_) - 1);
    const int32_t x1 = std::min(x0 + 1, static_cast<int32_t>(vis_w_) - 1);
    const int32_t y1 = std::min(y0 + 1, static_cast<int32_t>(vis_h_) - 1);
    const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
    const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);

    const Float2 c00 = visibility_texel(static_cast<uint32_t>(x0), static_cast<uint32_t>(y0));
    const Float2 c10 = visibility_texel(static_cast<uint32_t>(x1), static_cast<uint32_t>(y0));
    const Float2 c01 = visibility_texel(static_cast<uint32_t>(x0), static_cast<uint32_t>(y1));
    const Float2 c11 = visibility_texel(static_cast<uint32_t>(x1), static_cast<uint32_t>(y1));

    auto bilerp = [tx, ty](float a, float b, float c, float d) noexcept {
        const float top = a + (b - a) * tx;
        const float bot = c + (d - c) * tx;
        return top + (bot - top) * ty;
    };
    return Float2{
        bilerp(c00.x, c10.x, c01.x, c11.x),
        bilerp(c00.y, c10.y, c01.y, c11.y)
    };
}

void CpuDdgiVolume::update_from_voxels(const CpuRadianceVoxelGrid& voxels,
                                       Vec3 sky_radiance,
                                       uint32_t frame_index) {
    if (!is_initialized() || !voxels.is_initialized()) {
        return;
    }
    const Quat ray_rot = ddgi_frame_ray_rotation(frame_index);
    const float max_vis_dist = length(probe_spacing_) * 1.5f;
    const float max_trace_dist = length(Vec3(cfg_.volume_max) - Vec3(cfg_.volume_min));
    const float base_hyst = has_history_ ? std::clamp(cfg_.hysteresis, 0.0f, 0.99f) : 0.0f;
    const float vis_sharp = std::clamp(cfg_.visibility_sharpness, 1.0f, 128.0f);

    std::array<Vec3, kDdgiRaysPerProbe> ray_dirs{};
    std::array<Vec3, kDdgiRaysPerProbe> ray_rads{};
    std::array<float, kDdgiRaysPerProbe> ray_dists{};

    for (uint32_t r = 0u; r < kDdgiRaysPerProbe; ++r) {
        ray_dirs[r] = ddgi_rotate_dir(ray_rot, fibonacci_sphere_dir(r, kDdgiRaysPerProbe));
    }

    for (uint32_t pz = 0u; pz < cfg_.probe_count_z; ++pz) {
        for (uint32_t py = 0u; py < cfg_.probe_count_y; ++py) {
            for (uint32_t px = 0u; px < cfg_.probe_count_x; ++px) {
                const uint32_t tile_x = px + py * cfg_.probe_count_x;
                const uint32_t tile_y = pz;
                const size_t pidx = static_cast<size_t>(tile_x) +
                                    static_cast<size_t>(tile_y) * cfg_.probe_count_x * cfg_.probe_count_y;
                const Float4 cur_pd = probe_data_[pidx];
                const Vec3 probe_pos = probe_world_position(px, py, pz);

                for (uint32_t r = 0u; r < kDdgiRaysPerProbe; ++r) {
                    const VoxelRayHit hit = voxels.trace_ray_dda(probe_pos, ray_dirs[r], max_trace_dist);
                    if (hit.hit) {
                        if (hit.backface) {
                            ray_rads[r] = Vec3::zero();
                            ray_dists[r] = -std::max(hit.dist, 1e-4f);
                        } else {
                            ray_rads[r] = hit.radiance;
                            ray_dists[r] = hit.dist;
                        }
                    } else {
                        ray_rads[r] = sky_radiance * cfg_.sky_intensity;
                        ray_dists[r] = max_trace_dist;
                    }
                }

                // 1. Update 8x8 octahedral irradiance interior
                const uint32_t irr_ox = tile_x * kDdgiIrradianceTile;
                const uint32_t irr_oy = tile_y * kDdgiIrradianceTile;
                for (uint32_t iy = 0u; iy < kDdgiIrradianceRes; ++iy) {
                    for (uint32_t ix = 0u; ix < kDdgiIrradianceRes; ++ix) {
                        const Vec3 tdir = oct_decode(oct_texel_to_coord(ix, iy, kDdgiIrradianceRes));
                        Vec3 sum_rad = Vec3::zero();
                        float sum_w = 0.0f;
                        for (uint32_t r = 0u; r < kDdgiRaysPerProbe; ++r) {
                            if (ray_dists[r] < 0.0f) continue;
                            const float w = std::max(dot(tdir, ray_dirs[r]), 0.0f);
                            sum_rad += ray_rads[r] * w;
                            sum_w += w;
                        }
                        Vec3 linear_irrad = (sum_w > 1e-5f) ? (sum_rad * (1.0f / sum_w)) : Vec3::zero();
                        const Vec3 encoded_new(
                            std::sqrt(std::max(0.0f, linear_irrad.x)),
                            std::sqrt(std::max(0.0f, linear_irrad.y)),
                            std::sqrt(std::max(0.0f, linear_irrad.z)));

                        Float4& dst = irr_atlas_[static_cast<size_t>(irr_oy + 1u + iy) * irr_w_ + (irr_ox + 1u + ix)];
                        const Vec3 prev_enc(dst.x, dst.y, dst.z);
                        const float diff = std::max({
                            std::abs(encoded_new.x - prev_enc.x),
                            std::abs(encoded_new.y - prev_enc.y),
                            std::abs(encoded_new.z - prev_enc.z)
                        });
                        // Adaptive hysteresis drops on rapid change so moving occluders converge quickly
                        const float hyst = (diff > 0.15f) ? (base_hyst * 0.55f) : base_hyst;
                        const Vec3 blended = prev_enc * hyst + encoded_new * (1.0f - hyst);
                        dst = Float4{blended.x, blended.y, blended.z, 1.0f};
                    }
                }
                // Copy 1px irradiance border
                for (uint32_t ty = 0u; ty < kDdgiIrradianceTile; ++ty) {
                    for (uint32_t tx = 0u; tx < kDdgiIrradianceTile; ++tx) {
                        if (tx >= 1u && tx <= kDdgiIrradianceRes && ty >= 1u && ty <= kDdgiIrradianceRes) {
                            continue;
                        }
                        uint32_t sx = 0u;
                        uint32_t sy = 0u;
                        oct_border_source_texel(tx, ty, kDdgiIrradianceRes, sx, sy);
                        irr_atlas_[static_cast<size_t>(irr_oy + ty) * irr_w_ + (irr_ox + tx)] =
                            irr_atlas_[static_cast<size_t>(irr_oy + sy) * irr_w_ + (irr_ox + sx)];
                    }
                }

                // 2. Update 16x16 octahedral Chebyshev visibility interior
                const uint32_t vis_ox = tile_x * kDdgiVisibilityTile;
                const uint32_t vis_oy = tile_y * kDdgiVisibilityTile;
                for (uint32_t iy = 0u; iy < kDdgiVisibilityRes; ++iy) {
                    for (uint32_t ix = 0u; ix < kDdgiVisibilityRes; ++ix) {
                        const Vec3 tdir = oct_decode(oct_texel_to_coord(ix, iy, kDdgiVisibilityRes));
                        float sum_d = 0.0f;
                        float sum_d2 = 0.0f;
                        float sum_w = 0.0f;
                        for (uint32_t r = 0u; r < kDdgiRaysPerProbe; ++r) {
                            const float w = std::pow(std::max(dot(tdir, ray_dirs[r]), 0.0f), vis_sharp);
                            if (w <= 1e-6f) continue;
                            const float d = (ray_dists[r] < 0.0f) ? 0.0f : std::min(ray_dists[r], max_vis_dist);
                            sum_d += d * w;
                            sum_d2 += d * d * w;
                            sum_w += w;
                        }
                        const float mean = (sum_w > 1e-6f) ? (sum_d / sum_w) : max_vis_dist;
                        const float mean2 = (sum_w > 1e-6f) ? (sum_d2 / sum_w) : (max_vis_dist * max_vis_dist);

                        Float2& dst = vis_atlas_[static_cast<size_t>(vis_oy + 1u + iy) * vis_w_ + (vis_ox + 1u + ix)];
                        const float d_diff = std::abs(mean - dst.x) / std::max(max_vis_dist, 1e-3f);
                        const float hyst = (d_diff > 0.10f) ? (base_hyst * 0.50f) : base_hyst;
                        dst.x = dst.x * hyst + mean * (1.0f - hyst);
                        dst.y = dst.y * hyst + mean2 * (1.0f - hyst);
                    }
                }
                // Copy 1px visibility border
                for (uint32_t ty = 0u; ty < kDdgiVisibilityTile; ++ty) {
                    for (uint32_t tx = 0u; tx < kDdgiVisibilityTile; ++tx) {
                        if (tx >= 1u && tx <= kDdgiVisibilityRes && ty >= 1u && ty <= kDdgiVisibilityRes) {
                            continue;
                        }
                        uint32_t sx = 0u;
                        uint32_t sy = 0u;
                        oct_border_source_texel(tx, ty, kDdgiVisibilityRes, sx, sy);
                        vis_atlas_[static_cast<size_t>(vis_oy + ty) * vis_w_ + (vis_ox + tx)] =
                            vis_atlas_[static_cast<size_t>(vis_oy + sy) * vis_w_ + (vis_ox + sx)];
                    }
                }

                // 3. Probe relocation
                if (cfg_.enable_relocation) {
                    const ProbeRelocationResult rel = compute_probe_relocation(
                        Vec3(cur_pd.x, cur_pd.y, cur_pd.z),
                        probe_spacing_,
                        cfg_.max_relocation_frac,
                        ray_dirs,
                        ray_dists);
                    probe_data_[pidx] = Float4{
                        rel.new_offset.x, rel.new_offset.y, rel.new_offset.z,
                        rel.active ? 1.0f : 0.0f
                    };
                }
            }
        }
    }
    has_history_ = true;
}

Vec3 CpuDdgiVolume::sample_irradiance(Vec3 world_pos, Vec3 normal, Vec3 view_dir) const noexcept {
    if (!is_initialized()) {
        return Vec3::zero();
    }
    const Vec3 N = safe_normalize_vec3(normal, Vec3(0.0f, 1.0f, 0.0f));
    const Vec3 V = safe_normalize_vec3(view_dir, N);
    const Vec3 biased_pos = world_pos + N * cfg_.normal_bias + V * cfg_.view_bias;

    const Vec3 grid_f(
        (biased_pos.x - grid_origin_.x) / probe_spacing_.x,
        (biased_pos.y - grid_origin_.y) / probe_spacing_.y,
        (biased_pos.z - grid_origin_.z) / probe_spacing_.z);

    const int32_t bx = std::clamp(static_cast<int32_t>(std::floor(grid_f.x)), 0, static_cast<int32_t>(cfg_.probe_count_x) - 2);
    const int32_t by = std::clamp(static_cast<int32_t>(std::floor(grid_f.y)), 0, static_cast<int32_t>(cfg_.probe_count_y) - 2);
    const int32_t bz = std::clamp(static_cast<int32_t>(std::floor(grid_f.z)), 0, static_cast<int32_t>(cfg_.probe_count_z) - 2);

    const float ax = std::clamp(grid_f.x - static_cast<float>(bx), 0.0f, 1.0f);
    const float ay = std::clamp(grid_f.y - static_cast<float>(by), 0.0f, 1.0f);
    const float az = std::clamp(grid_f.z - static_cast<float>(bz), 0.0f, 1.0f);

    Vec3 sum_irrad = Vec3::zero();
    float sum_w = 0.0f;

    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t ox = i & 1u;
        const uint32_t oy = (i >> 1u) & 1u;
        const uint32_t oz = (i >> 2u) & 1u;
        const uint32_t px = static_cast<uint32_t>(bx) + ox;
        const uint32_t py = static_cast<uint32_t>(by) + oy;
        const uint32_t pz = static_cast<uint32_t>(bz) + oz;

        const Float4 pdata = probe_offset_state(px, py, pz);
        if (pdata.w < 0.5f) {
            continue;
        }
        const Vec3 probe_pos = probe_world_position(px, py, pz);

        const float tx = (ox != 0u) ? ax : (1.0f - ax);
        const float ty = (oy != 0u) ? ay : (1.0f - ay);
        const float tz = (oz != 0u) ? az : (1.0f - az);
        float weight = std::max(tx * ty * tz, 1e-4f);

        // Smooth backface weight against unbiased shading position
        const Vec3 true_dir = safe_normalize_vec3(probe_pos - world_pos, N);
        const float bf = (dot(true_dir, N) + 1.0f) * 0.5f;
        weight *= (bf * bf) + 0.05f;

        // Chebyshev visibility test from biased position to probe
        const Vec3 biased_to_probe = probe_pos - biased_pos;
        const float dist = length(biased_to_probe);
        const Vec3 probe_to_biased = (dist > 1e-5f) ? (-biased_to_probe * (1.0f / dist)) : (-N);
        const Float2 vis_uv = ddgi_probe_atlas_uv(
            px, py, pz, cfg_.probe_count_x, cfg_.probe_count_y, cfg_.probe_count_z,
            probe_to_biased, kDdgiVisibilityRes);
        const Float2 moments = sample_visibility_atlas_bilinear(vis_uv);
        const float cheb = evaluate_chebyshev_visibility(dist, moments.x, moments.y);
        weight *= std::max(cheb, 1e-4f);

        // Crush threshold prevents small leaked weights from dominating
        constexpr float kCrushThresh = 0.2f;
        if (weight < kCrushThresh) {
            weight *= (weight * weight) / (kCrushThresh * kCrushThresh);
        }

        const Float2 irr_uv = ddgi_probe_atlas_uv(
            px, py, pz, cfg_.probe_count_x, cfg_.probe_count_y, cfg_.probe_count_z,
            N, kDdgiIrradianceRes);
        const Float4 enc = sample_irradiance_atlas_bilinear(irr_uv);
        const Vec3 irrad(enc.x * enc.x, enc.y * enc.y, enc.z * enc.z);

        sum_irrad += irrad * weight;
        sum_w += weight;
    }

    if (sum_w <= 1e-6f) {
        return Vec3::zero();
    }
    return (sum_irrad * (1.0f / sum_w)) * cfg_.irradiance_intensity;
}

} // namespace stratum::render
