#pragma once

#include "stratum/core/math.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <cstdint>

namespace stratum::terrain {

enum class TerrainBrushMode : uint8_t {
    Raise = 0,
    Lower = 1,
    Smooth = 2,
    Flatten = 3,
    SplatPaint = 4
};

struct TerrainBrushParams {
    TerrainBrushMode mode = TerrainBrushMode::Raise;
    float radius = 4.0f;
    float strength = 1.0f;
    float falloff = 0.5f;         // [0..1] soft falloff fraction at outer rim
    float target_height = 0.0f;   // Local target height for Flatten mode
    uint32_t splat_layer = 0u;    // [0..3] target layer for SplatPaint mode
};

// Compact sub-rectangle delta storing only the affected height/splat samples for fast Undo/Redo.
struct TerrainBrushDelta {
    uint32_t x0 = 0u;
    uint32_t z0 = 0u;
    uint32_t x1 = 0u; // exclusive
    uint32_t z1 = 0u; // exclusive
    detail::TerrainVector<float> before_heights;
    detail::TerrainVector<float> after_heights;
    detail::TerrainVector<uint8_t> before_splat;
    detail::TerrainVector<uint8_t> after_splat;

    [[nodiscard]] bool empty() const noexcept { return x1 <= x0 || z1 <= z0; }
    [[nodiscard]] uint32_t rect_width() const noexcept { return (x1 > x0) ? (x1 - x0) : 0u; }
    [[nodiscard]] uint32_t rect_depth() const noexcept { return (z1 > z0) ? (z1 - z0) : 0u; }

    void clear() noexcept {
        x0 = z0 = x1 = z1 = 0u;
        detail::TerrainVector<float>().swap(before_heights);
        detail::TerrainVector<float>().swap(after_heights);
        detail::TerrainVector<uint8_t>().swap(before_splat);
        detail::TerrainVector<uint8_t>().swap(after_splat);
    }
};

// Applies a sculpt (Raise/Lower/Smooth/Flatten) or 4-layer SplatPaint brush centered at
// `world_hit_pos` onto `data` (positioned at `terrain_entity_pos`).
// Captures a compact sub-rect before/after delta in `out_delta` when non-null.
// Returns true if any sample changed (and bumps `data.revision()` + recomputes bounds).
[[nodiscard]] bool apply_terrain_brush(TerrainData& data,
                                       Vec3 terrain_entity_pos,
                                       Vec3 world_hit_pos,
                                       const TerrainBrushParams& params,
                                       TerrainBrushDelta* out_delta = nullptr);

// Applies a previously captured delta in forward (`use_after == true`) or undo (`use_after == false`)
// direction, bumping `data.revision()` and updating tight bounds.
void apply_terrain_delta(TerrainData& data,
                         const TerrainBrushDelta& delta,
                         bool use_after);

// Computes the tight world-space AABB affected by a brush delta (useful for waking physics bodies).
[[nodiscard]] AABB terrain_delta_world_aabb(const TerrainData& data,
                                            Vec3 terrain_entity_pos,
                                            const TerrainBrushDelta& delta) noexcept;

// Merges two consecutive brush deltas from the same stroke into a single union sub-rect delta.
void merge_terrain_deltas(const TerrainData& current_data,
                          TerrainBrushDelta& base,
                          const TerrainBrushDelta& next);

} // namespace stratum::terrain
