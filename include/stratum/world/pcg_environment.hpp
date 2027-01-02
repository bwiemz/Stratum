#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/world_partition.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::world {

inline constexpr uint32_t kPcgEnvironmentSchemaVersion = 1u;
inline constexpr uint32_t kMinPcgGridResolution = 17u;
inline constexpr uint32_t kMaxPcgGridResolution = 2049u;
inline constexpr float kMinPcgWorldSizeM = 64.0f;
inline constexpr float kMaxPcgWorldSizeM = 16384.0f;
inline constexpr float kMinPcgHeightScaleM = 1.0f;
inline constexpr float kMaxPcgHeightScaleM = 4000.0f;
inline constexpr uint32_t kMaxPcgErosionIterations = 500000u;
inline constexpr uint32_t kMaxPcgThermalIterations = 512u;
inline constexpr uint32_t kMaxPcgSplines = 64u;
inline constexpr uint32_t kMaxPcgSplineControlPoints = 256u;
inline constexpr uint32_t kMaxPcgSettlements = 32u;
inline constexpr uint32_t kMaxPcgKitPieces = 64u; // per settlement
inline constexpr uint32_t kMaxPcgScatterRules = 64u;
inline constexpr uint32_t kMaxPcgTotalScatterInstances = 250000u;
inline constexpr uint32_t kMaxPcgGridCellsPerAxis = 32u;
inline constexpr size_t kMaxPcgJsonBytes = 4u * 1024u * 1024u;
inline constexpr size_t kBiomeCount = 5u;

enum class BiomeType : uint8_t {
    AlpinePeak = 0,
    TemperateForest = 1,
    RiverValley = 2,
    AridMesa = 3,
    CoastalWetland = 4,
};

enum class SplineKind : uint8_t {
    Road = 0,
    River = 1,
};

enum class SettlementSlotKind : uint8_t {
    TownHall = 0,
    House = 1,
    MarketStall = 2,
    Watchtower = 3,
    WallSegment = 4,
    Lantern = 5,
    NpcSpawn = 6,
    PlazaCenter = 7,
    Gate = 8, // spans the road between two watchtowers; nothing stands on the road itself
};

enum class ScatterCategory : uint8_t {
    Tree = 0,
    Boulder = 1,
    CliffProp = 2,
    GrassCluster = 3,
    Ruin = 4,
    RoadsideLantern = 5,
};

enum class ExclusionMaskBit : uint8_t {
    None = 0u,
    Road = 1u << 0u,
    River = 1u << 1u,
    SettlementInterior = 1u << 2u,
    SettlementBuilding = 1u << 3u,
    SettlementPlaza = 1u << 4u,
};

inline constexpr uint8_t kStrictExclusionMask =
    static_cast<uint8_t>(ExclusionMaskBit::Road) |
    static_cast<uint8_t>(ExclusionMaskBit::River) |
    static_cast<uint8_t>(ExclusionMaskBit::SettlementInterior) |
    static_cast<uint8_t>(ExclusionMaskBit::SettlementBuilding) |
    static_cast<uint8_t>(ExclusionMaskBit::SettlementPlaza);

[[nodiscard]] std::string_view biome_type_to_string(BiomeType b) noexcept;
[[nodiscard]] bool parse_biome_type(std::string_view s, BiomeType& out) noexcept;
[[nodiscard]] std::string_view spline_kind_to_string(SplineKind k) noexcept;
[[nodiscard]] bool parse_spline_kind(std::string_view s, SplineKind& out) noexcept;
[[nodiscard]] std::string_view settlement_slot_kind_to_string(SettlementSlotKind k) noexcept;
[[nodiscard]] bool parse_settlement_slot_kind(std::string_view s, SettlementSlotKind& out) noexcept;

// The four kinds of ground the generator paints, in the order of the terrain's layers.
enum class GroundKind : uint8_t { Grass = 0, Dirt = 1, Rock = 2, Snow = 3 };

[[nodiscard]] std::string_view ground_kind_to_string(GroundKind k) noexcept;
[[nodiscard]] bool parse_ground_kind(std::string_view s, GroundKind& out) noexcept;
[[nodiscard]] std::string_view scatter_category_to_string(ScatterCategory c) noexcept;
[[nodiscard]] bool parse_scatter_category(std::string_view s, ScatterCategory& out) noexcept;

struct TerrainMacroSpec {
    uint32_t octaves = 6u;
    float base_frequency = 0.00075f;
    float lacunarity = 2.05f;
    float gain = 0.5f;
    float ridge_weight = 0.35f;
    float warp_strength_m = 180.0f;
    float temperature_scale = 0.00045f;
    float moisture_scale = 0.00050f;
    float sea_level_m = 18.0f;
    float alpine_altitude_m = 148.0f;

    bool operator==(const TerrainMacroSpec&) const = default;
};

struct ErosionSpec {
    bool enabled = true;
    uint32_t hydraulic_droplets = 40000u;
    uint32_t max_droplet_steps = 48u;
    float inertia = 0.12f;
    float sediment_capacity_factor = 4.0f;
    float min_sediment_capacity = 0.01f;
    float erode_speed = 0.35f;
    float deposit_speed = 0.35f;
    float evaporate_speed = 0.02f;
    float gravity = 4.0f;
    uint32_t erosion_brush_radius = 2u;
    uint32_t thermal_iterations = 24u;
    float talus_angle_deg = 36.0f;
    float thermal_rate = 0.45f;

    bool operator==(const ErosionSpec&) const = default;
};

struct SplineCarveSpec {
    std::string name;
    SplineKind kind = SplineKind::Road;
    std::vector<Float2> control_points_xz;
    float half_width_m = 6.0f;
    float blend_width_m = 10.0f;
    float carve_depth_m = 0.0f;
    float exclusion_margin_m = 3.0f;
    uint32_t samples_per_segment = 24u;
    bool place_roadside_lanterns = false;
    float lantern_spacing_m = 60.0f;

    bool operator==(const SplineCarveSpec&) const = default;
};

// A model that stands in for the plain boxes of one kind of town piece.
struct SettlementKitPiece {
    SettlementSlotKind kind = SettlementSlotKind::House; // everything except NpcSpawn
    // `.stprefab`, relative to the `.stpcg` file. Its origin is the middle of its base, its front looks along +Z and the
    // long side of a wall or gate runs along Z.
    std::string prefab;
    Float3 size{1.0f, 1.0f, 1.0f}; // of the model as it was made, in metres

    bool operator==(const SettlementKitPiece&) const = default;
};

struct SettlementSpec {
    std::string name;
    Float2 center_xz{0.0f, 0.0f};
    float radius_m = 85.0f;
    float blend_margin_m = 35.0f;
    float exclusion_margin_m = 6.0f;
    float plaza_radius_m = 22.0f;
    float ring_road_width_m = 8.0f;
    bool use_explicit_elevation = false;
    float target_elevation_m = 0.0f;
    uint32_t building_count = 14u;
    uint32_t wall_segment_count = 16u;
    uint32_t lantern_count = 10u;
    uint32_t npc_spawn_count = 8u;
    uint32_t seed_offset = 0u;
    // Models for the town. Several pieces of one kind take turns; a kind without one keeps its plain box.
    std::vector<SettlementKitPiece> kit;

    bool operator==(const SettlementSpec&) const = default;
};

struct ScatterRuleSpec {
    std::string name;
    ScatterCategory category = ScatterCategory::Tree;
    std::string mesh_uri = "proc://pine_tree"; // or a mesh file relative to the `.stpcg` file
    std::string albedo_tex_uri;                // optional, also relative to the `.stpcg` file
    Float4 albedo{0.18f, 0.38f, 0.14f, 1.0f};
    float roughness = 0.80f;
    float metallic = 0.0f;
    std::vector<BiomeType> allowed_biomes;
    float min_height_m = -10000.0f;
    float max_height_m = 10000.0f;
    float min_slope_deg = 0.0f;
    float max_slope_deg = 32.0f;
    float min_spacing_m = 14.0f;
    float density = 0.85f;
    float density_noise_freq = 0.008f;
    float density_noise_threshold = 0.15f;
    float min_scale = 0.85f;
    float max_scale = 1.35f;
    float align_to_normal = 0.35f;
    float wind_strength = 0.12f;
    float wind_frequency = 1.3f;
    float cull_distance_m = 350.0f;
    uint32_t max_instances = 16000u;
    bool cast_shadows = true;
    bool double_sided = true;
    bool respect_exclusion_mask = true;
    uint32_t seed_offset = 0u;

    bool operator==(const ScatterRuleSpec&) const = default;
};

// A picture for one kind of ground. A kind without one keeps its plain colour.
struct GroundTextureSpec {
    GroundKind kind = GroundKind::Grass;
    std::string albedo_tex_uri;           // a texture file relative to the `.stpcg` file
    float tile_m = 5.0f;                  // the metres one tile of the picture covers
    Float3 tint{1.0f, 1.0f, 1.0f};
    float roughness = 0.9f;

    bool operator==(const GroundTextureSpec&) const = default;
};

struct PartitionBakeSpec {
    uint32_t cells_x = 4u;
    uint32_t cells_z = 4u;
    float load_radius_m = 1100.0f;
    float unload_radius_m = 1350.0f;
    float hlod_radius_m = 2400.0f;
    uint32_t max_commits_per_frame = 2u;
    uint32_t tile_resolution = 0u;
    bool generate_hlod = true;

    bool operator==(const PartitionBakeSpec&) const = default;
};

struct PcgEnvironmentSpec {
    uint32_t schema_version = kPcgEnvironmentSchemaVersion;
    std::string name = "PcgWorld";
    uint64_t seed = 42015ULL;
    float world_size_m = 4000.0f;
    uint32_t resolution = 513u;
    float height_scale_m = 240.0f;
    TerrainMacroSpec macro{};
    ErosionSpec erosion{};
    std::vector<SplineCarveSpec> splines;
    std::vector<SettlementSpec> settlements;
    std::vector<ScatterRuleSpec> scatter_rules;
    std::vector<GroundTextureSpec> ground; // at most one per kind
    PartitionBakeSpec partition{};

    bool operator==(const PcgEnvironmentSpec&) const = default;
};

struct ErosionStats {
    bool enabled = false;
    uint32_t hydraulic_droplets_executed = 0u;
    uint32_t thermal_iterations_executed = 0u;
    double total_eroded_volume_m3 = 0.0;
    double total_deposited_volume_m3 = 0.0;
    double sediment_delta_m = 0.0;
    double mean_abs_height_delta_m = 0.0;
    double max_abs_height_delta_m = 0.0;
};

struct CarvedSplineResult {
    std::string name;
    SplineKind kind = SplineKind::Road;
    float half_width_m = 6.0f;
    float blend_width_m = 10.0f;
    float exclusion_margin_m = 3.0f;
    float length_m = 0.0f;
    std::vector<Float3> sampled_points;
};

struct SettlementSlot {
    std::string name;
    SettlementSlotKind kind = SettlementSlotKind::House;
    Float3 position{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f;
    Float3 size{4.0f, 4.0f, 4.0f};
    std::string mesh_uri = "proc://cube";
    std::string prefab_uri;                // from the settlement's kit; if set it replaces mesh_uri and the colours
    Float3 prefab_size{1.0f, 1.0f, 1.0f};  // the kit piece's own size; the instance is scaled by size / prefab_size
    Float4 albedo{0.68f, 0.62f, 0.54f, 1.0f};
    float roughness = 0.78f;
    float metallic = 0.05f;
    float emissive = 0.0f;
    Float3 emissive_color{0.0f, 0.0f, 0.0f};
};

struct SettlementResult {
    std::string name;
    Float2 center_xz{0.0f, 0.0f};
    float radius_m = 85.0f;
    float blend_margin_m = 35.0f;
    float exclusion_margin_m = 6.0f;
    float plaza_radius_m = 22.0f;
    float plateau_elevation_m = 0.0f;
    float max_interior_slope_deg = 0.0f;
    std::vector<SettlementSlot> slots;
};

struct PcgScatterInstance {
    uint32_t rule_index = 0u;
    ScatterCategory category = ScatterCategory::Tree;
    BiomeType biome = BiomeType::TemperateForest;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    float scale = 1.0f;
    float wind_phase = 0.0f;
    uint32_t color_rgba8 = 0xFFFFFFFFu;
    uint64_t instance_uid = 0u;
};

struct PcgContentHashes {
    uint64_t heightmap_fnv1a = 0ULL;
    uint64_t splatmap_fnv1a = 0ULL;
    uint64_t biome_map_fnv1a = 0ULL;
    uint64_t exclusion_mask_fnv1a = 0ULL;
    uint64_t settlements_fnv1a = 0ULL;
    uint64_t scatter_fnv1a = 0ULL;
    uint64_t combined_fnv1a = 0ULL;
    std::string combined_sha256;

    bool operator==(const PcgContentHashes&) const = default;
};

struct PcgEnvironmentResult {
    PcgEnvironmentSpec spec{};
    std::shared_ptr<terrain::TerrainData> terrain;
    std::shared_ptr<terrain::FoliageData> foliage;

    // Per-vertex maps matching terrain width x depth
    std::vector<BiomeType> biome_map;
    std::vector<uint8_t> exclusion_mask;
    std::array<double, kBiomeCount> biome_percentages{};
    uint32_t biome_count_present = 0u;

    ErosionStats erosion_stats{};
    std::vector<CarvedSplineResult> carved_splines;
    double carved_road_length_m = 0.0;
    double carved_river_length_m = 0.0;
    uint32_t road_count = 0u;
    uint32_t river_count = 0u;

    std::vector<SettlementResult> settlements;
    uint32_t total_settlement_slots = 0u;
    float max_settlement_interior_slope_deg = 0.0f;

    std::vector<PcgScatterInstance> scatter_instances;
    std::array<uint32_t, 6> scatter_counts_by_category{};
    uint32_t excluded_scatter_violations = 0u;

    PcgContentHashes hashes{};

    [[nodiscard]] BiomeType biome_at_world(float wx, float wz) const noexcept;
    [[nodiscard]] uint8_t exclusion_at_world(float wx, float wz) const noexcept;
    [[nodiscard]] bool is_point_strictly_excluded(float wx, float wz,
                                                  bool allow_roadside_edge = false) const noexcept;
};

struct PcgBakeOptions {
    std::string world_manifest_filename = "world.stworld";
    std::string partition_manifest_filename = "world.stpartition";
    std::string base_scene_filename = "base_scene.stscene";
    std::string spec_filename = "world.stpcg";
    std::string cells_subdir = "cells";
    std::string tiles_subdir = "tiles";
    bool write_spec_copy = true;
    // Where the kit prefabs and scatter meshes of the spec are, usually the folder of the `.stpcg` file. The files they
    // need are copied into the baked world under the same relative paths, so the world can be moved on its own.
    std::filesystem::path asset_dir{};
};

struct PcgBakeResult {
    std::filesystem::path out_dir;
    std::filesystem::path world_manifest_path;
    std::filesystem::path partition_manifest_path;
    std::filesystem::path base_scene_path;
    std::filesystem::path spec_path;
    scene::WorldPartitionManifest partition_manifest{};
    uint32_t baked_cell_count = 0u;
    uint32_t total_baked_entities = 0u;
    uint32_t total_baked_foliage_instances = 0u;
    uint32_t copied_asset_files = 0u;
};

// Built-in deterministic presets ("4x4km" multi-biome world with 2 towns, "demo" close-up showcase).
[[nodiscard]] PcgEnvironmentSpec make_pcg_preset_4x4km(uint64_t seed = 42015ULL);
[[nodiscard]] PcgEnvironmentSpec make_pcg_preset_demo(uint64_t seed = 42015ULL);

// Strict `.stpcg` JSON codec (rejects duplicate/unknown keys, NaN/Inf, float/int overflows, out-of-range fields).
[[nodiscard]] Status validate_pcg_spec(const PcgEnvironmentSpec& spec);
[[nodiscard]] Result<PcgEnvironmentSpec> parse_stpcg_json(std::string_view json_text);
[[nodiscard]] Result<PcgEnvironmentSpec> load_stpcg(const std::filesystem::path& path);
[[nodiscard]] std::string serialize_stpcg_json(const PcgEnvironmentSpec& spec, int indent = 2);
[[nodiscard]] Status save_stpcg(const std::filesystem::path& path, const PcgEnvironmentSpec& spec);

// Runs all 4 deterministic CPU generation stages + canonical FNV-1a / SHA-256 content hashing.
[[nodiscard]] Result<PcgEnvironmentResult> generate_pcg_environment(const PcgEnvironmentSpec& spec);

// Stage 5: Partitions the generated environment into deterministic streaming grid cells,
// exporting `.stworld` + `.stpartition` + `base_scene.stscene` + per-cell `.stscene` +
// `.stheight` + `.stfoliage` tiles directly loadable by `WorldStreamer` and `TerrainRenderer`/`FoliageRenderer`.
[[nodiscard]] Result<PcgBakeResult> bake_pcg_streaming_cells(
    const PcgEnvironmentResult& env,
    const std::filesystem::path& out_dir,
    const PcgBakeOptions& options = {});

// Populates an in-memory ECS World + AssetRegistry directly from a generated PCG environment
// (terrain + foliage + settlement buildings + directional sun + atmosphere + camera) for live rendering.
// `asset_dir` is the folder that kit prefabs and scatter meshes are relative to.
[[nodiscard]] Status populate_pcg_world_for_render(
    const PcgEnvironmentResult& env,
    ecs::World& world,
    assets::AssetRegistry& assets,
    Float3 camera_pos,
    Float3 camera_look_at,
    float camera_far_z = 2500.0f,
    const std::filesystem::path& asset_dir = {});

// Serializes rich deterministic metrics summary JSON (shared by CLI `stratum pcg-generate --json` and `.stworld`).
[[nodiscard]] scene::JsonValue pcg_result_to_summary_json(
    const PcgEnvironmentResult& env,
    const PcgBakeResult* bake = nullptr,
    std::string_view preset_name = {});

} // namespace stratum::world
