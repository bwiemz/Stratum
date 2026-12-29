#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace stratum::scene {

inline constexpr uint32_t kCurrentWorldPartitionVersion = 1u;
inline constexpr size_t kMaxWorldPartitionCells = 65536u;

struct GridCoord {
    int32_t x = 0;
    int32_t z = 0;

    constexpr bool operator==(const GridCoord&) const = default;
    constexpr auto operator<=>(const GridCoord&) const = default;
};

struct GridCoordHash {
    [[nodiscard]] size_t operator()(const GridCoord& c) const noexcept {
        const uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(c.x)) << 32u) |
                           static_cast<uint64_t>(static_cast<uint32_t>(c.z));
        uint64_t h = k ^ (k >> 33u);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33u);
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= (h >> 33u);
        return static_cast<size_t>(h);
    }
};

struct WorldGridConfig {
    float cell_size_m = 64.0f;
    float load_radius_m = 160.0f;
    float unload_radius_m = 200.0f;     // Hysteresis: must be >= load_radius_m
    float hlod_radius_m = 360.0f;       // 0 disables HLOD proxies; otherwise must be >= unload_radius_m
    float hlod_unload_radius_m = 0.0f;  // Outer HLOD hysteresis; 0 = auto margin above hlod_radius_m
    Float2 origin_xz{0.0f, 0.0f};
    uint32_t max_commits_per_frame = 2u;

    [[nodiscard]] float effective_hlod_unload_radius_m() const noexcept {
        if (hlod_radius_m <= 0.0f) return 0.0f;
        if (hlod_unload_radius_m >= hlod_radius_m) return hlod_unload_radius_m;
        const float detail_hyst = (unload_radius_m > load_radius_m) ? (unload_radius_m - load_radius_m) : 0.0f;
        const float margin = std::max(4.0f, std::max(detail_hyst, cell_size_m * 0.25f));
        return hlod_radius_m + margin;
    }

    bool operator==(const WorldGridConfig&) const = default;
};

struct HlodProxyDesc {
    bool enabled = true;
    std::string mesh_uri = "proc://cube";
    Float3 center{0.0f, 0.0f, 0.0f};
    Float3 scale{1.0f, 1.0f, 1.0f};
    Float4 albedo{0.48f, 0.52f, 0.58f, 1.0f};
    float roughness = 0.85f;
    float metallic = 0.05f;
    AABB bounds{Vec3::zero(), Vec3::zero()};

    bool operator==(const HlodProxyDesc&) const = default;
};

struct WorldCellDesc {
    GridCoord coord{};
    std::string scene_path;
    AABB world_bounds{Vec3::zero(), Vec3::zero()};
    uint32_t entity_count = 0u;
    bool always_loaded = false;
    HlodProxyDesc hlod{};

    bool operator==(const WorldCellDesc&) const = default;
};

struct StreamingVolume {
    std::string name;
    AABB bounds{Vec3::zero(), Vec3::zero()};
    // If true, forces intersecting cells loaded unconditionally whenever enabled.
    // If false, forces intersecting cells loaded whenever any enabled StreamingSource lies inside `bounds`.
    bool always_loaded = true;
    bool enabled = true;
    int32_t priority = 10;

    bool operator==(const StreamingVolume&) const = default;
};

struct StreamingSource {
    std::string name;
    Vec3 position{0.0f, 0.0f, 0.0f};
    float radius_scale = 1.0f;
    bool enabled = true;

    bool operator==(const StreamingSource&) const = default;
};

struct WorldPartitionManifest {
    uint32_t schema_version = kCurrentWorldPartitionVersion;
    std::string name;
    std::string base_scene_path;
    WorldGridConfig grid{};
    std::vector<WorldCellDesc> cells;
    std::vector<StreamingVolume> volumes;

    bool operator==(const WorldPartitionManifest&) const = default;
};

struct PartitionOptions {
    WorldGridConfig grid{};
    std::string manifest_filename = "world.stpartition";
    std::string base_scene_filename = "base_scene.stscene";
    std::string cells_subdir = "cells";
    std::string hlod_mesh_uri = "proc://cube";
    bool generate_hlod = true;
    std::unordered_set<std::string> always_resident_entities;
    std::vector<StreamingVolume> volumes;
};

struct PartitionResult {
    std::filesystem::path manifest_path;
    std::filesystem::path base_scene_path;
    WorldPartitionManifest manifest{};
    uint32_t total_entities_partitioned = 0u;
    uint32_t base_entities_count = 0u;
    uint32_t cell_count = 0u;
};

// Pure-CPU spatial grid math helpers for world partitioning & cell-distance queries.
class WorldPartitionGrid {
public:
    WorldPartitionGrid() = default;
    explicit WorldPartitionGrid(const WorldGridConfig& cfg) noexcept : cfg_(cfg) {}

    void set_config(const WorldGridConfig& cfg) noexcept { cfg_ = cfg; }
    [[nodiscard]] const WorldGridConfig& config() const noexcept { return cfg_; }

    // Converts a world-space XZ coordinate to its owning integer GridCoord (UBSan-safe for NaN/Inf/huge floats).
    [[nodiscard]] GridCoord world_to_cell(Vec3 world_pos) const noexcept;
    [[nodiscard]] GridCoord world_to_cell(float wx, float wz) const noexcept;

    // Returns the cell's XZ world footprint AABB (with Y in [min_y, max_y]).
    [[nodiscard]] AABB cell_bounds_xz(GridCoord coord, float min_y = 0.0f, float max_y = 0.0f) const noexcept;

    // Returns the center of the cell in world XZ (with y = 0).
    [[nodiscard]] Vec3 cell_center_xz(GridCoord coord) const noexcept;

    // Returns Euclidean XZ distance from `world_pos` to cell `coord`'s XZ footprint (0 if inside).
    [[nodiscard]] float distance_to_cell_xz(Vec3 world_pos, GridCoord coord) const noexcept;

    // True iff the cell's XZ footprint overlaps `box`'s XZ extent.
    [[nodiscard]] bool cell_intersects_aabb_xz(GridCoord coord, const AABB& box) const noexcept;

private:
    WorldGridConfig cfg_{};
};

// Validates that `rel` is a safe relative sub-path (no '..', no absolute root, no drive prefix, no control chars).
[[nodiscard]] bool is_safe_partition_relative_path(std::string_view rel) noexcept;

// Strictly validates a WorldPartitionManifest (schema version, finite bounds/radii, hysteresis, safe paths, unique cells).
[[nodiscard]] Status validate_world_partition(const WorldPartitionManifest& manifest);

// JSON serialization / deserialization for `.stpartition` manifests.
[[nodiscard]] JsonValue world_partition_to_json(const WorldPartitionManifest& manifest);
[[nodiscard]] Result<WorldPartitionManifest> world_partition_from_json(const JsonValue& root);

// Atomic `.stpartition` file persistence via `core::os_atomic_replace_file`.
[[nodiscard]] Status save_world_partition(const std::filesystem::path& path,
                                          const WorldPartitionManifest& manifest);
[[nodiscard]] Result<WorldPartitionManifest> load_world_partition(const std::filesystem::path& path);

// Splits a SceneDocument into a spatial grid of per-cell `.stscene` files + `base_scene.stscene` +
// deterministic HLOD proxy descriptors + atomic `.stpartition` manifest.
// Parent-child entity subtrees are strictly kept together in the root ancestor's owning cell.
[[nodiscard]] Result<PartitionResult> partition_scene_to_grid(
    const SceneDocument& doc,
    const std::filesystem::path& src_base_dir,
    const std::filesystem::path& out_dir,
    const PartitionOptions& options = {});

} // namespace stratum::scene
