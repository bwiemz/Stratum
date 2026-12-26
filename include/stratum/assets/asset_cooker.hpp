#pragma once

#include "stratum/assets/asset_database.hpp"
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

} // namespace stratum::assets
