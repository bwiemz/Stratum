#pragma once

#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/dependency_graph.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/job_system.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace stratum::assets {

inline constexpr uint32_t kCookerVersion = 1u;
inline constexpr uint32_t kCookerAbiVersion = 1u;
inline constexpr uint32_t kCookManifestSchemaVersion = 1u;

struct CookOptions {
    std::filesystem::path cache_dir;                        // defaults to <project_root>/.stratum_cache
    std::optional<TextureCompression> compression_override; // optional override for texture cooking
    bool force_recook = false;
    core::JobSystem* job_system = nullptr;                  // optional for parallel_for cooking
};

struct CookedAssetEntry {
    std::string cache_key;
    AssetUuid uuid{};
    AssetType type = AssetType::Unknown;
    std::string source_rel_path;
    std::filesystem::path cooked_path;
    std::string cooked_rel_name;
    uint64_t cook_key = 0;
    uint64_t content_hash = 0;
    uint64_t settings_hash = 0;
    uint64_t cooked_byte_size = 0;
    TextureFormat texture_format = TextureFormat::RGBA8;
    bool srgb = true;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    uint32_t vertex_count = 0;
    uint32_t index_count = 0;
    bool was_cached = false;
};

struct CookStats {
    uint32_t total_assets = 0;
    uint32_t cooked_count = 0;
    uint32_t skipped_up_to_date = 0;
    uint32_t failed_count = 0;
    uint64_t total_cooked_bytes = 0;
};

struct CookReport {
    CookStats stats{};
    std::vector<CookedAssetEntry> entries;
    std::unordered_map<AssetUuid, size_t> by_uuid;
};

class AssetCooker {
public:
    AssetCooker() = default;

    // Cooks an explicit list of asset UUIDs incrementally using <cache_dir>/cook_index.json.
    [[nodiscard]] Result<CookReport> cook_assets(const AssetDatabase& db,
                                                 const std::vector<AssetUuid>& uuids,
                                                 const CookOptions& options = {});

    // Cooks all transitive dependencies of `scene_uuid` incrementally.
    [[nodiscard]] Result<CookReport> cook_scene(const AssetDatabase& db,
                                                const AssetUuid& scene_uuid,
                                                const CookOptions& options = {});

    // Cooks all non-scene assets in `db` incrementally.
    [[nodiscard]] Result<CookReport> cook_project(const AssetDatabase& db,
                                                  const CookOptions& options = {});

    // Cooks (or hits cache for) a specific texture variant (explicit sRGB + compression) — used by
    // `stratum build` to preserve per-PBR-slot sRGB/linear encoding with incremental cache reuse.
    [[nodiscard]] Result<CookedAssetEntry> cook_texture_variant(const AssetDatabase& db,
                                                                const AssetRecord& rec,
                                                                bool srgb,
                                                                TextureCompression compression,
                                                                const std::filesystem::path& cache_dir,
                                                                bool force_recook = false);

private:
    struct CachedIndexEntry {
        std::string cache_key;
        AssetUuid uuid{};
        AssetType type = AssetType::Unknown;
        std::string source_rel_path;
        std::string cooked_rel_name;
        uint64_t cook_key = 0;
        uint64_t content_hash = 0;
        uint64_t settings_hash = 0;
        uint64_t cooked_byte_size = 0;
        TextureFormat texture_format = TextureFormat::RGBA8;
        bool srgb = true;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mip_levels = 1;
        uint32_t vertex_count = 0;
        uint32_t index_count = 0;
    };

    [[nodiscard]] static std::unordered_map<std::string, CachedIndexEntry> load_cook_index(
        const std::filesystem::path& index_path);
    [[nodiscard]] static Status save_cook_index(
        const std::filesystem::path& index_path,
        const std::unordered_map<std::string, CachedIndexEntry>& entries);
};

// ============================================================================
// Production Content-Addressed SHA-256 Incremental Cooker & Manifest (Rank 10)
// ============================================================================

enum class IncrementalCookReason : uint8_t {
    CacheHit = 0,
    ColdMiss = 1,
    CleanRebuild = 2,
    ContentChanged = 3,
    ImportSettingsChanged = 4,
    TransitiveDepChanged = 5,
    CookerAbiChanged = 6,
    CookedFileMissing = 7,
    CookedFileCorrupt = 8,
    OutputPathChanged = 9,
};

[[nodiscard]] std::string_view incremental_cook_reason_to_string(IncrementalCookReason reason) noexcept;

struct CookManifestEntry {
    std::string asset_id;
    std::string uri;
    AssetType type = AssetType::Unknown;
    std::string content_sha256;
    std::string import_settings_sha256;
    std::string transitive_sha256;
    uint32_t cooker_abi_version = kCookerAbiVersion;
    std::string cooked_rel_path;
    std::string cooked_sha256;
    uint64_t cooked_bytes = 0ULL;

    TextureFormat texture_format = TextureFormat::RGBA8;
    bool srgb = true;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t mip_levels = 1u;
    uint32_t vertex_count = 0u;
    uint32_t index_count = 0u;
    std::vector<std::string> dependencies;
};

struct CookManifest {
    uint32_t schema_version = kCookManifestSchemaVersion;
    uint32_t cooker_abi_version = kCookerAbiVersion;
    std::string project_root;
    std::vector<std::string> root_uris;
    std::vector<CookManifestEntry> entries; // sorted deterministically by uri
};

struct IncrementalCookConfig {
    std::filesystem::path project_root;               // inferred from root_scenes if empty
    std::vector<std::filesystem::path> root_scenes;   // root .stscene / .stworld / .stpartition / asset paths
    std::filesystem::path out_dir;                    // output cooked bundle dir (defaults to cache_dir / "cooked_bundle")
    std::filesystem::path cache_dir;                  // persistent manifest/cache dir (defaults to out_dir)
    std::optional<TextureCompression> compression_override;
    bool incremental = true;
    bool clean = false;
    bool dry_run = false;
    bool strict = false;
    bool scan_orphans = true;
    uint32_t cooker_abi_version_override = 0u;        // 0 = use kCookerAbiVersion
    core::JobSystem* job_system = nullptr;
};

struct IncrementalCookItemReport {
    CookManifestEntry entry{};
    bool cache_hit = false;
    bool cooked = false;
    IncrementalCookReason reason = IncrementalCookReason::ColdMiss;
};

struct IncrementalCookStats {
    uint32_t total_assets = 0u;
    uint32_t cooked_count = 0u;
    uint32_t cache_hits = 0u;
    uint32_t skipped_up_to_date = 0u;
    uint32_t failed_count = 0u;
    uint64_t total_cooked_bytes = 0ULL;
    double cache_hit_rate = 0.0;
    double elapsed_ms = 0.0;
};

struct IncrementalCookReport {
    bool ok = false;
    ErrorCode error_code = ErrorCode::Ok;
    std::string error_message;

    std::filesystem::path project_root;
    std::filesystem::path out_dir;
    std::filesystem::path cache_dir;
    std::filesystem::path manifest_path;

    bool dry_run = false;
    bool incremental = true;
    bool clean = false;
    bool manifest_quarantined = false;
    std::filesystem::path quarantined_manifest_path;

    AssetDependencyGraph graph{};
    CookManifest manifest{};
    IncrementalCookStats stats{};
    std::vector<IncrementalCookItemReport> items;
    std::unordered_map<std::string, size_t> by_uri;
};

[[nodiscard]] std::string serialize_cook_manifest_json(const CookManifest& manifest, int indent = 2);
[[nodiscard]] Result<CookManifest> parse_cook_manifest_json(std::string_view json_text);
[[nodiscard]] Status save_cook_manifest_atomic(const std::filesystem::path& manifest_path,
                                               const CookManifest& manifest);
[[nodiscard]] Result<CookManifest> load_cook_manifest(const std::filesystem::path& manifest_path);

[[nodiscard]] Result<IncrementalCookReport> cook_incremental(const IncrementalCookConfig& config);

} // namespace stratum::assets
