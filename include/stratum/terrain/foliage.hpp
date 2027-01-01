#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace stratum::terrain {

inline constexpr uint32_t kStFoliageMagic = 0x4C465453u; // "STFL"
inline constexpr uint32_t kStFoliageVersion = 1u;

enum class FoliagePlacementMode : uint8_t {
    PoissonDisk = 0,
    JitteredGrid = 1
};

// World-space axis-aligned exclusion box keeping procedural foliage off paved roads/courtyards.
struct FoliageExclusionBox {
    Float3 min{0.0f, 0.0f, 0.0f};
    Float3 max{0.0f, 0.0f, 0.0f};

    [[nodiscard]] bool contains_xz(float wx, float wz) const noexcept {
        if (!std::isfinite(wx) || !std::isfinite(wz) ||
            !std::isfinite(min.x) || !std::isfinite(max.x) ||
            !std::isfinite(min.z) || !std::isfinite(max.z)) {
            return false;
        }
        const float x0 = std::min(min.x, max.x);
        const float x1 = std::max(min.x, max.x);
        const float z0 = std::min(min.z, max.z);
        const float z1 = std::max(min.z, max.z);
        return wx >= x0 && wx <= x1 && wz >= z0 && wz <= z1;
    }

    [[nodiscard]] bool contains(float wx, float wy, float wz) const noexcept {
        if (!contains_xz(wx, wz) || !std::isfinite(wy) ||
            !std::isfinite(min.y) || !std::isfinite(max.y)) {
            return false;
        }
        const float y0 = std::min(min.y, max.y);
        const float y1 = std::max(min.y, max.y);
        return wy >= y0 && wy <= y1;
    }

    bool operator==(const FoliageExclusionBox&) const = default;
};

// Optional 2D [0..1] density map evaluated over terrain UV space (tracked under MemoryTag::Terrain).
struct FoliageDensityMap {
    uint32_t width = 0u;
    uint32_t height = 0u;
    detail::TerrainVector<float> values;

    [[nodiscard]] bool is_valid() const noexcept {
        return width >= 1u && height >= 1u &&
               values.size() == static_cast<size_t>(width) * static_cast<size_t>(height);
    }

    void clear() noexcept {
        width = 0u;
        height = 0u;
        detail::TerrainVector<float>().swap(values);
    }

    [[nodiscard]] float sample(float u, float v) const noexcept;

    bool operator==(const FoliageDensityMap&) const = default;
};

struct FoliageLayerDesc {
    std::string name = "Grass";
    std::string mesh_uri = "proc://grass_tuft";
    uint64_t mesh_asset_id = 0u;

    Float4 albedo{0.24f, 0.50f, 0.17f, 1.0f};
    float roughness = 0.78f;
    float metallic = 0.0f;
    float alpha_cutoff = 0.5f;
    std::string albedo_tex_uri;
    uint64_t albedo_tex_id = 0u;

    FoliagePlacementMode placement_mode = FoliagePlacementMode::PoissonDisk;
    float min_spacing_m = 1.5f;
    float density_scale = 1.0f;
    float min_height = -10000.0f;
    float max_height = 10000.0f;
    float max_slope_deg = 35.0f;
    int32_t splat_layer_index = -1; // -1 = any layer, 0..3 = specific terrain splat channel
    float min_splat_weight = 0.35f;
    float min_scale = 0.8f;
    float max_scale = 1.25f;
    float align_to_normal_weight = 0.5f;
    float wind_strength = 0.18f;
    float wind_frequency = 1.6f;
    float cull_distance_m = 90.0f;
    uint32_t seed = 1337u;
    uint32_t max_instances = 16384u;

    bool cast_shadows = true;
    bool double_sided = true;
    bool visible = true;

    std::vector<FoliageExclusionBox> exclusion_boxes;
    FoliageDensityMap density_map;

    bool operator==(const FoliageLayerDesc&) const = default;
};

struct FoliageInstance {
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    float scale = 1.0f;
    float wind_phase = 0.0f;
    uint32_t color_rgba8 = 0xFFFFFFFFu;
    uint32_t layer_index = 0u;
    uint64_t instance_uid = 0u;

    [[nodiscard]] Mat4 model_matrix() const noexcept;
    void write_rows3x4(float rows[12]) const noexcept;

    bool operator==(const FoliageInstance&) const = default;
};

struct FoliageLayerInstances {
    FoliageLayerDesc desc;
    detail::TerrainVector<FoliageInstance> instances;

    bool operator==(const FoliageLayerInstances&) const = default;
};

// Pure-CPU procedural & painted foliage collection tracked under MemoryTag::Terrain.
class FoliageData {
public:
    FoliageData() = default;
    ~FoliageData() = default;

    FoliageData(const FoliageData&) = default;
    FoliageData& operator=(const FoliageData&) = default;
    FoliageData(FoliageData&&) noexcept = default;
    FoliageData& operator=(FoliageData&&) noexcept = default;

    void clear() noexcept;
    [[nodiscard]] std::shared_ptr<FoliageData> clone() const;

    [[nodiscard]] size_t layer_count() const noexcept { return layers_.size(); }
    [[nodiscard]] size_t total_instance_count() const noexcept;

    [[nodiscard]] std::vector<FoliageLayerInstances>& layers() noexcept { return layers_; }
    [[nodiscard]] const std::vector<FoliageLayerInstances>& layers() const noexcept { return layers_; }

    [[nodiscard]] FoliageLayerInstances& add_layer(FoliageLayerDesc desc);

    [[nodiscard]] uint64_t revision() const noexcept { return revision_; }
    void bump_revision() noexcept { ++revision_; }
    [[nodiscard]] uint64_t next_uid() noexcept { return next_uid_++; }
    void sync_next_uid() noexcept;
    [[nodiscard]] uint64_t compute_checksum() const noexcept;

    // Binary .stfoliage persistence (magic "STFL", version 1, FNV-1a checksum, atomic replace).
    [[nodiscard]] Status save_stfoliage(const std::filesystem::path& path) const;
    [[nodiscard]] static Result<FoliageData> load_stfoliage(const std::filesystem::path& path);

private:
    std::vector<FoliageLayerInstances> layers_;
    uint64_t revision_ = 1u;
    uint64_t next_uid_ = 1u;
};

// Deterministic PCG32-seeded Bridson Poisson-disk / Jittered-grid scatter evaluated over
// Rank 17 TerrainData (`sample_height`, `sample_normal`, `sample_splat`) with full NaN/Inf/bounds guards.
void generate_foliage_layer(const FoliageLayerDesc& desc,
                            const TerrainData& terrain,
                            Vec3 terrain_entity_pos,
                            uint32_t layer_index,
                            detail::TerrainVector<FoliageInstance>& out_instances,
                            uint64_t* next_uid = nullptr);

// Regenerates all layers in `foliage` deterministically against `terrain` and bumps `revision()`.
void regenerate_foliage(FoliageData& foliage,
                        const TerrainData& terrain,
                        Vec3 terrain_entity_pos = Vec3::zero());

// Interactive Foliage Paint / Erase Brush (pure-CPU, routed through UndoStack in Editor).
enum class FoliageBrushMode : uint8_t {
    Paint = 0,
    Erase = 1
};

struct FoliageBrushParams {
    FoliageBrushMode mode = FoliageBrushMode::Paint;
    uint32_t layer_index = 0u;
    float radius = 3.5f;
    float density_scale = 1.0f;
    float min_spacing_override = 0.0f; // <= 0 uses layer desc min_spacing_m
    uint32_t stroke_seed = 1u;
    bool respect_layer_filters = true;
};

struct FoliageBrushDelta {
    uint32_t layer_index = 0u;
    detail::TerrainVector<FoliageInstance> added;
    detail::TerrainVector<FoliageInstance> removed;

    [[nodiscard]] bool empty() const noexcept { return added.empty() && removed.empty(); }
    void clear() noexcept {
        layer_index = 0u;
        detail::TerrainVector<FoliageInstance>().swap(added);
        detail::TerrainVector<FoliageInstance>().swap(removed);
    }
};

// Applies a Paint (Poisson-spaced, terrain-aligned) or Erase brush stroke centered at `world_hit_pos`.
// Returns true if any instance was added or removed, capturing exact undo/redo delta in `out_delta`.
[[nodiscard]] bool apply_foliage_brush(FoliageData& foliage,
                                       const TerrainData* terrain,
                                       Vec3 terrain_entity_pos,
                                       Vec3 world_hit_pos,
                                       const FoliageBrushParams& params,
                                       FoliageBrushDelta* out_delta = nullptr);

// Applies a captured delta forward (`use_after == true`) or in undo (`use_after == false`) direction.
void apply_foliage_delta(FoliageData& foliage,
                         const FoliageBrushDelta& delta,
                         bool use_after);

// Merges two consecutive brush deltas on the same layer into a single undoable stroke delta.
void merge_foliage_deltas(FoliageBrushDelta& base, const FoliageBrushDelta& next);

// Convenience helper for extracting strongly-typed FoliageData from a type-erased FoliageComponent.
template <typename FoliageComp>
[[nodiscard]] inline std::shared_ptr<FoliageData> foliage_data_from_component(const FoliageComp& comp) noexcept {
    return std::static_pointer_cast<FoliageData>(comp.foliage_data);
}

// --- P2 Rank 17 Interactive Foliage Bending / Trampling Field ---
inline constexpr uint32_t kMaxFoliageBendStamps = 256u;

struct FoliageBendInteract {
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 dir{0.0f, 0.0f, 0.0f}; // Preferred XZ bend push direction (zero => radial outward from pos)
    float radius = 1.5f;
    float strength = 0.75f;       // Normalized bend intensity in [0..2], smoothly decays toward 0
    float decay_rate = 2.2f;      // Spring-back exponential decay rate (1/sec)
    float age_sec = 0.0f;
    uint32_t stamp_id = 0u;

    constexpr bool operator==(const FoliageBendInteract&) const = default;
};

// Evaluates deterministic world-space horizontal bend vector (x, -droop_y, z) at `world_pos`
// across all active foliage bend stamps. Shared 1:1 between pure-CPU simulation queries and FoliageRenderer.
[[nodiscard]] Vec3 evaluate_foliage_bend_vector(
    Vec3 world_pos,
    std::span<const FoliageBendInteract> stamps) noexcept;

// The ground area that the stamps can bend. Plants outside it can skip the two functions around it, which look at every
// stamp; of the tens of thousands of plants in a world almost all are outside.
struct FoliageBendArea {
    float min_x = 1.0f;
    float max_x = -1.0f; // Empty: contains nothing
    float min_z = 1.0f;
    float max_z = -1.0f;

    [[nodiscard]] constexpr bool contains(Float3 pos) const noexcept {
        return pos.x >= min_x && pos.x <= max_x && pos.z >= min_z && pos.z <= max_z;
    }
};
[[nodiscard]] FoliageBendArea foliage_bend_area(std::span<const FoliageBendInteract> stamps) noexcept;

// Applies deterministic interactive bend tilt + subtle trampling compression to `inst` in place
// (keeping root position strictly pinned). Returns true if any non-zero bend was applied.
[[nodiscard]] bool apply_foliage_bend_to_instance(
    FoliageInstance& inst,
    std::span<const FoliageBendInteract> stamps) noexcept;

} // namespace stratum::terrain
