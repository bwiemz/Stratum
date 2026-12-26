#include "stratum/terrain/terrain_brush.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace stratum::terrain {

namespace {

float brush_weight(float dist, float radius, float falloff) noexcept {
    if (radius <= 1e-6f || dist >= radius) return 0.0f;
    const float f = std::clamp(falloff, 0.0f, 1.0f);
    const float inner = radius * (1.0f - f);
    if (dist <= inner) return 1.0f;
    const float t = std::clamp((dist - inner) / std::max(1e-6f, radius - inner), 0.0f, 1.0f);
    return 1.0f - (t * t * (3.0f - 2.0f * t));
}

} // namespace

bool apply_terrain_brush(TerrainData& data,
                         Vec3 terrain_entity_pos,
                         Vec3 world_hit_pos,
                         const TerrainBrushParams& params,
                         TerrainBrushDelta* out_delta) {
    if (out_delta) out_delta->clear();
    if (!data.is_valid() ||
        !std::isfinite(terrain_entity_pos.x) || !std::isfinite(terrain_entity_pos.y) || !std::isfinite(terrain_entity_pos.z) ||
        !std::isfinite(world_hit_pos.x) || !std::isfinite(world_hit_pos.y) || !std::isfinite(world_hit_pos.z) ||
        !std::isfinite(params.radius) || !std::isfinite(params.strength) ||
        !std::isfinite(params.falloff) || !std::isfinite(params.target_height) ||
        params.radius <= 1e-4f || std::abs(params.strength) <= 1e-7f) {
        return false;
    }

    const Vec3 local_hit = world_hit_pos - terrain_entity_pos;
    const Float3 org = data.origin();
    const float dx = data.cell_size_x();
    const float dz = data.cell_size_z();

    const float min_fx = (local_hit.x - params.radius - org.x) / dx;
    const float max_fx = (local_hit.x + params.radius - org.x) / dx;
    const float min_fz = (local_hit.z - params.radius - org.z) / dz;
    const float max_fz = (local_hit.z + params.radius - org.z) / dz;

    const float max_gx = static_cast<float>(data.width() - 1u);
    const float max_gz = static_cast<float>(data.depth() - 1u);
    if (!std::isfinite(min_fx) || !std::isfinite(max_fx) ||
        !std::isfinite(min_fz) || !std::isfinite(max_fz) ||
        max_fx < 0.0f || min_fx > max_gx ||
        max_fz < 0.0f || min_fz > max_gz) {
        return false;
    }

    const int32_t ix0 = static_cast<int32_t>(std::floor(std::clamp(min_fx, 0.0f, max_gx)));
    const int32_t ix1 = std::min<int32_t>(static_cast<int32_t>(data.width()),
                                          static_cast<int32_t>(std::ceil(std::clamp(max_fx, 0.0f, max_gx))) + 1);
    const int32_t iz0 = static_cast<int32_t>(std::floor(std::clamp(min_fz, 0.0f, max_gz)));
    const int32_t iz1 = std::min<int32_t>(static_cast<int32_t>(data.depth()),
                                          static_cast<int32_t>(std::ceil(std::clamp(max_fz, 0.0f, max_gz))) + 1);

    if (ix1 <= ix0 || iz1 <= iz0) return false;

    const uint32_t ux0 = static_cast<uint32_t>(ix0);
    const uint32_t uz0 = static_cast<uint32_t>(iz0);
    const uint32_t ux1 = static_cast<uint32_t>(ix1);
    const uint32_t uz1 = static_cast<uint32_t>(iz1);
    const uint32_t rw = ux1 - ux0;
    const uint32_t rd = uz1 - uz0;
    const size_t rect_count = static_cast<size_t>(rw) * rd;

    std::vector<float> before_h(rect_count);
    std::vector<uint8_t> before_s(rect_count * 4u);
    for (uint32_t z = uz0; z < uz1; ++z) {
        for (uint32_t x = ux0; x < ux1; ++x) {
            const size_t ri = static_cast<size_t>(z - uz0) * rw + (x - ux0);
            const size_t gi = static_cast<size_t>(z) * data.width() + x;
            before_h[ri] = data.heights()[gi];
            before_s[ri * 4u + 0u] = data.splat()[gi * 4u + 0u];
            before_s[ri * 4u + 1u] = data.splat()[gi * 4u + 1u];
            before_s[ri * 4u + 2u] = data.splat()[gi * 4u + 2u];
            before_s[ri * 4u + 3u] = data.splat()[gi * 4u + 3u];
        }
    }

    // For Smooth mode, compute neighborhood average from the unedited snapshot
    std::vector<float> smooth_targets;
    if (params.mode == TerrainBrushMode::Smooth) {
        smooth_targets.resize(rect_count);
        for (uint32_t z = uz0; z < uz1; ++z) {
            for (uint32_t x = ux0; x < ux1; ++x) {
                float sum = 0.0f;
                int cnt = 0;
                for (int dz_i = -1; dz_i <= 1; ++dz_i) {
                    const int32_t nz = static_cast<int32_t>(z) + dz_i;
                    if (nz < 0 || nz >= static_cast<int32_t>(data.depth())) continue;
                    for (int dx_i = -1; dx_i <= 1; ++dx_i) {
                        const int32_t nx = static_cast<int32_t>(x) + dx_i;
                        if (nx < 0 || nx >= static_cast<int32_t>(data.width())) continue;
                        sum += data.height_at(static_cast<uint32_t>(nx), static_cast<uint32_t>(nz));
                        ++cnt;
                    }
                }
                const size_t ri = static_cast<size_t>(z - uz0) * rw + (x - ux0);
                smooth_targets[ri] = (cnt > 0) ? (sum / static_cast<float>(cnt)) : before_h[ri];
            }
        }
    }

    bool changed = false;
    const uint32_t target_layer = std::min(params.splat_layer, kMaxTerrainLayers - 1u);

    for (uint32_t z = uz0; z < uz1; ++z) {
        const float lz = org.z + static_cast<float>(z) * dz;
        for (uint32_t x = ux0; x < ux1; ++x) {
            const float lx = org.x + static_cast<float>(x) * dx;
            const float dist = std::sqrt((lx - local_hit.x) * (lx - local_hit.x) +
                                         (lz - local_hit.z) * (lz - local_hit.z));
            const float w = brush_weight(dist, params.radius, params.falloff);
            if (w <= 1e-6f) continue;

            const size_t ri = static_cast<size_t>(z - uz0) * rw + (x - ux0);
            const size_t gi = static_cast<size_t>(z) * data.width() + x;

            switch (params.mode) {
                case TerrainBrushMode::Raise: {
                    const float nh = before_h[ri] + params.strength * w;
                    if (nh != before_h[ri]) {
                        data.heights()[gi] = nh;
                        changed = true;
                    }
                    break;
                }
                case TerrainBrushMode::Lower: {
                    const float nh = before_h[ri] - params.strength * w;
                    if (nh != before_h[ri]) {
                        data.heights()[gi] = nh;
                        changed = true;
                    }
                    break;
                }
                case TerrainBrushMode::Smooth: {
                    const float alpha = std::clamp(std::abs(params.strength) * w, 0.0f, 1.0f);
                    const float nh = before_h[ri] + alpha * (smooth_targets[ri] - before_h[ri]);
                    if (std::abs(nh - before_h[ri]) > 1e-7f) {
                        data.heights()[gi] = nh;
                        changed = true;
                    }
                    break;
                }
                case TerrainBrushMode::Flatten: {
                    const float alpha = std::clamp(std::abs(params.strength) * w, 0.0f, 1.0f);
                    const float nh = before_h[ri] + alpha * (params.target_height - before_h[ri]);
                    if (std::abs(nh - before_h[ri]) > 1e-7f) {
                        data.heights()[gi] = nh;
                        changed = true;
                    }
                    break;
                }
                case TerrainBrushMode::SplatPaint: {
                    const float alpha = std::clamp(std::abs(params.strength) * w, 0.0f, 1.0f);
                    Float4 cur = data.splat_at(x, z);
                    float vals[4]{cur.x, cur.y, cur.z, cur.w};
                    for (uint32_t l = 0u; l < 4u; ++l) {
                        const float goal = (l == target_layer) ? 1.0f : 0.0f;
                        vals[l] = vals[l] + alpha * (goal - vals[l]);
                    }
                    data.set_splat_weights(x, z, Float4{vals[0], vals[1], vals[2], vals[3]});
                    if (data.splat()[gi * 4u + 0u] != before_s[ri * 4u + 0u] ||
                        data.splat()[gi * 4u + 1u] != before_s[ri * 4u + 1u] ||
                        data.splat()[gi * 4u + 2u] != before_s[ri * 4u + 2u] ||
                        data.splat()[gi * 4u + 3u] != before_s[ri * 4u + 3u]) {
                        changed = true;
                    }
                    break;
                }
            }
        }
    }

    if (!changed) return false;

    data.recompute_bounds();
    data.bump_revision();

    if (out_delta) {
        out_delta->x0 = ux0;
        out_delta->z0 = uz0;
        out_delta->x1 = ux1;
        out_delta->z1 = uz1;
        out_delta->before_heights.assign(before_h.begin(), before_h.end());
        out_delta->after_heights.resize(rect_count);
        out_delta->before_splat.assign(before_s.begin(), before_s.end());
        out_delta->after_splat.resize(rect_count * 4u);

        for (uint32_t z = uz0; z < uz1; ++z) {
            for (uint32_t x = ux0; x < ux1; ++x) {
                const size_t ri = static_cast<size_t>(z - uz0) * rw + (x - ux0);
                const size_t gi = static_cast<size_t>(z) * data.width() + x;
                out_delta->after_heights[ri] = data.heights()[gi];
                out_delta->after_splat[ri * 4u + 0u] = data.splat()[gi * 4u + 0u];
                out_delta->after_splat[ri * 4u + 1u] = data.splat()[gi * 4u + 1u];
                out_delta->after_splat[ri * 4u + 2u] = data.splat()[gi * 4u + 2u];
                out_delta->after_splat[ri * 4u + 3u] = data.splat()[gi * 4u + 3u];
            }
        }
    }

    return true;
}

void apply_terrain_delta(TerrainData& data,
                         const TerrainBrushDelta& delta,
                         bool use_after) {
    if (!data.is_valid() || delta.empty()) return;
    if (delta.x1 > data.width() || delta.z1 > data.depth()) return;

    const uint32_t rw = delta.rect_width();
    const uint32_t rd = delta.rect_depth();
    const size_t expected = static_cast<size_t>(rw) * rd;
    const auto& src_h = use_after ? delta.after_heights : delta.before_heights;
    const auto& src_s = use_after ? delta.after_splat : delta.before_splat;
    if (src_h.size() != expected || src_s.size() != expected * 4u) return;

    for (uint32_t z = delta.z0; z < delta.z1; ++z) {
        for (uint32_t x = delta.x0; x < delta.x1; ++x) {
            const size_t ri = static_cast<size_t>(z - delta.z0) * rw + (x - delta.x0);
            const size_t gi = static_cast<size_t>(z) * data.width() + x;
            data.heights()[gi] = src_h[ri];
            data.splat()[gi * 4u + 0u] = src_s[ri * 4u + 0u];
            data.splat()[gi * 4u + 1u] = src_s[ri * 4u + 1u];
            data.splat()[gi * 4u + 2u] = src_s[ri * 4u + 2u];
            data.splat()[gi * 4u + 3u] = src_s[ri * 4u + 3u];
        }
    }

    data.recompute_bounds();
    data.bump_revision();
}

AABB terrain_delta_world_aabb(const TerrainData& data,
                              Vec3 terrain_entity_pos,
                              const TerrainBrushDelta& delta) noexcept {
    if (!data.is_valid() || delta.empty()) return AABB::empty();
    const Float3 org = data.origin();
    const float dx = data.cell_size_x();
    const float dz = data.cell_size_z();
    const uint32_t x0 = (delta.x0 > 0u) ? (delta.x0 - 1u) : 0u;
    const uint32_t z0 = (delta.z0 > 0u) ? (delta.z0 - 1u) : 0u;
    const uint32_t x1 = std::min(delta.x1, data.width() - 1u);
    const uint32_t z1 = std::min(delta.z1, data.depth() - 1u);

    float mn = data.min_height();
    float mx = data.max_height();
    if (!delta.before_heights.empty()) {
        mn = delta.before_heights[0];
        mx = delta.before_heights[0];
        for (float h : delta.before_heights) {
            if (h < mn) mn = h;
            if (h > mx) mx = h;
        }
        for (float h : delta.after_heights) {
            if (h < mn) mn = h;
            if (h > mx) mx = h;
        }
    }
    return AABB{
        terrain_entity_pos + Vec3(org.x + static_cast<float>(x0) * dx, org.y + mn - 1.0f, org.z + static_cast<float>(z0) * dz),
        terrain_entity_pos + Vec3(org.x + static_cast<float>(x1) * dx, org.y + mx + 1.0f, org.z + static_cast<float>(z1) * dz)
    };
}

void merge_terrain_deltas(const TerrainData& current_data,
                          TerrainBrushDelta& base,
                          const TerrainBrushDelta& next) {
    if (!current_data.is_valid() || next.empty()) return;
    if (next.x1 > current_data.width() || next.z1 > current_data.depth()) return;
    if (base.empty()) {
        base = next;
        return;
    }
    if (base.x1 > current_data.width() || base.z1 > current_data.depth()) return;

    const uint32_t ux0 = std::min(base.x0, next.x0);
    const uint32_t uz0 = std::min(base.z0, next.z0);
    const uint32_t ux1 = std::max(base.x1, next.x1);
    const uint32_t uz1 = std::max(base.z1, next.z1);
    const uint32_t uw = ux1 - ux0;
    const uint32_t ud = uz1 - uz0;
    const size_t ucount = static_cast<size_t>(uw) * ud;

    TerrainBrushDelta merged{};
    merged.x0 = ux0;
    merged.z0 = uz0;
    merged.x1 = ux1;
    merged.z1 = uz1;
    merged.before_heights.resize(ucount);
    merged.after_heights.resize(ucount);
    merged.before_splat.resize(ucount * 4u);
    merged.after_splat.resize(ucount * 4u);

    const uint32_t bw = base.rect_width();
    const uint32_t nw = next.rect_width();

    for (uint32_t z = uz0; z < uz1; ++z) {
        for (uint32_t x = ux0; x < ux1; ++x) {
            const size_t mi = static_cast<size_t>(z - uz0) * uw + (x - ux0);
            const bool in_base = (x >= base.x0 && x < base.x1 && z >= base.z0 && z < base.z1);
            const bool in_next = (x >= next.x0 && x < next.x1 && z >= next.z0 && z < next.z1);
            const size_t gi = static_cast<size_t>(z) * current_data.width() + x;

            // Earliest `before`: prefer base, then next, else current_data
            if (in_base) {
                const size_t bi = static_cast<size_t>(z - base.z0) * bw + (x - base.x0);
                merged.before_heights[mi] = base.before_heights[bi];
                for (uint32_t c = 0u; c < 4u; ++c) merged.before_splat[mi * 4u + c] = base.before_splat[bi * 4u + c];
            } else if (in_next) {
                const size_t ni = static_cast<size_t>(z - next.z0) * nw + (x - next.x0);
                merged.before_heights[mi] = next.before_heights[ni];
                for (uint32_t c = 0u; c < 4u; ++c) merged.before_splat[mi * 4u + c] = next.before_splat[ni * 4u + c];
            } else {
                merged.before_heights[mi] = current_data.heights()[gi];
                for (uint32_t c = 0u; c < 4u; ++c) merged.before_splat[mi * 4u + c] = current_data.splat()[gi * 4u + c];
            }

            // Latest `after`: prefer next, then base, else current_data
            if (in_next) {
                const size_t ni = static_cast<size_t>(z - next.z0) * nw + (x - next.x0);
                merged.after_heights[mi] = next.after_heights[ni];
                for (uint32_t c = 0u; c < 4u; ++c) merged.after_splat[mi * 4u + c] = next.after_splat[ni * 4u + c];
            } else if (in_base) {
                const size_t bi = static_cast<size_t>(z - base.z0) * bw + (x - base.x0);
                merged.after_heights[mi] = base.after_heights[bi];
                for (uint32_t c = 0u; c < 4u; ++c) merged.after_splat[mi * 4u + c] = base.after_splat[bi * 4u + c];
            } else {
                merged.after_heights[mi] = current_data.heights()[gi];
                for (uint32_t c = 0u; c < 4u; ++c) merged.after_splat[mi * 4u + c] = current_data.splat()[gi * 4u + c];
            }
        }
    }

    base = std::move(merged);
}

} // namespace stratum::terrain
