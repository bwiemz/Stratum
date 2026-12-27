#pragma once

#include "stratum/assets/asset_meta.hpp"
#include "stratum/core/error.hpp"

#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::assets {

// Extensible custom asset importer registry (Rank 25 Plugin SDK).
// Allows plugins to register custom file extensions (e.g. ".stcustom") discovered by
// AssetDatabase::scan and cooked by AssetCooker.
using CustomAssetImportCallback = std::function<Result<std::filesystem::path>(
    const std::filesystem::path& source_path,
    const std::filesystem::path& out_dir,
    std::string_view asset_name)>;

class CustomAssetImporterRegistry {
public:
    bool register_importer(std::string_view extension, CustomAssetImportCallback fn);
    bool unregister_importer(std::string_view extension);
    [[nodiscard]] bool has_importer(std::string_view extension) const;
    [[nodiscard]] std::optional<CustomAssetImportCallback> find(std::string_view extension) const;
    [[nodiscard]] std::vector<std::string> registered_extensions() const;
    void clear();
    [[nodiscard]] size_t size() const;

private:
    [[nodiscard]] static std::string normalize_ext(std::string_view extension);

    mutable std::mutex mutex_;
    std::map<std::string, CustomAssetImportCallback, std::less<>> importers_;
};

[[nodiscard]] CustomAssetImporterRegistry& global_custom_asset_importers();

struct AssetRecord {
    AssetUuid uuid{};
    AssetType type = AssetType::Unknown;
    std::string rel_path;               // project-relative generic path
    std::filesystem::path abs_path;     // canonical/absolute path
    std::filesystem::path meta_path;    // abs_path + ".stmeta"
    AssetMeta meta{};
    std::vector<AssetUuid> dependencies; // resolved direct dependencies
    std::vector<AssetUuid> dependents;   // reverse edges (assets depending on this asset)
    std::vector<std::string> raw_dependencies;
};

class AssetDatabase {
public:
    using SceneDepExtractor = std::function<Result<std::vector<std::string>>(const std::filesystem::path&)>;

    AssetDatabase() = default;

    // Optional overrides for extracting URIs from .stscene / .stprefab / .stmat files (built-in scanner works out of the box)
    void set_scene_dependency_extractor(SceneDepExtractor fn);
    void set_prefab_dependency_extractor(SceneDepExtractor fn);
    void set_material_dependency_extractor(SceneDepExtractor fn);

    // Scans `project_root`, loads/creates `.stmeta` sidecars, preserves UUIDs across file moves/renames,
    // and builds forward + reverse dependency graphs (.gltf -> .bin/.images, .stscene -> assets, explicit deps).
    // Automatically skips hidden directories, CMake build dirs, packaged bundles (manifest.json + main.stscene),
    // and any explicitly provided `exclude_dirs`.
    [[nodiscard]] Status scan(const std::filesystem::path& project_root,
                              bool create_missing_meta = true,
                              const std::vector<std::filesystem::path>& exclude_dirs = {});

    // Moves/renames an asset along with its `.stmeta` sidecar while preserving its persistent UUID.
    [[nodiscard]] Status move_asset(const std::filesystem::path& old_path,
                                    const std::filesystem::path& new_path);

    // Updates `.stmeta` import settings, recomputes settings_hash, and saves atomically.
    [[nodiscard]] Status reimport(const AssetUuid& uuid, const TextureImportSettings& settings);
    [[nodiscard]] Status reimport(const AssetUuid& uuid, const MeshImportSettings& settings);
    [[nodiscard]] Result<AssetUuid> reimport(std::string_view uuid_or_path,
                                             std::optional<TextureImportSettings> tex_settings,
                                             std::optional<MeshImportSettings> mesh_settings);

    // Lookup API
    [[nodiscard]] const AssetRecord* find_by_uuid(const AssetUuid& uuid) const noexcept;
    [[nodiscard]] const AssetRecord* find_by_path(const std::filesystem::path& path) const noexcept;
    [[nodiscard]] const AssetRecord* find_by_uri_or_path(std::string_view id_or_path,
                                                         const std::filesystem::path& base_dir = {}) const;

    // Resolves `asset://<uuid>` or relative/file:// URIs to an on-disk path.
    [[nodiscard]] std::optional<std::filesystem::path> resolve_uri(
        std::string_view uri,
        const std::filesystem::path& base_dir = {}) const;
    [[nodiscard]] std::optional<AssetUuid> uuid_for_uri(
        std::string_view uri,
        const std::filesystem::path& base_dir = {}) const;

    [[nodiscard]] std::vector<const AssetRecord*> list_all(
        std::optional<AssetType> filter = std::nullopt) const;

    // Cycle-safe dependency graph traversal (direct or transitive)
    [[nodiscard]] std::vector<AssetUuid> dependencies_of(const AssetUuid& uuid,
                                                         bool transitive = false) const;
    [[nodiscard]] std::vector<AssetUuid> dependents_of(const AssetUuid& uuid,
                                                       bool transitive = false) const;
    [[nodiscard]] std::vector<AssetUuid> collect_transitive_dependencies(const AssetUuid& uuid) const {
        return dependencies_of(uuid, true);
    }
    [[nodiscard]] std::vector<AssetUuid> collect_affected_assets(const AssetUuid& uuid) const {
        return dependents_of(uuid, true);
    }

    [[nodiscard]] const std::filesystem::path& project_root() const noexcept { return project_root_; }
    [[nodiscard]] size_t asset_count() const noexcept { return records_.size(); }
    void clear() noexcept;

private:
    [[nodiscard]] std::string normalize_rel_path(const std::filesystem::path& abs_path) const;
    void rebuild_dependency_graph();

    std::filesystem::path project_root_;
    SceneDepExtractor scene_extractor_;
    SceneDepExtractor prefab_extractor_;
    SceneDepExtractor material_extractor_;
    std::unordered_map<AssetUuid, AssetRecord> records_;
    std::unordered_map<std::string, AssetUuid> rel_path_to_uuid_;
    std::unordered_map<std::string, AssetUuid> abs_path_to_uuid_;
};

} // namespace stratum::assets
