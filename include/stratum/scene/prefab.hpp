#pragma once

#include "stratum/assets/asset_database.hpp"
#include "stratum/core/error.hpp"
#include "stratum/scene/scene.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::scene {

inline constexpr uint32_t kMaxPrefabDepth = 16u;

struct PrefabDocument {
    uint32_t schema_version = kCurrentSceneSchemaVersion;
    std::string name = "UntitledPrefab";
    std::string base_uri;
    std::vector<SceneEntity> entities;
    std::vector<ScenePrefabInstance> prefab_instances;
    std::vector<PrefabOverride> base_overrides;

    bool operator==(const PrefabDocument&) const = default;
};

struct FlattenedPrefabEntity {
    EntityId local_id{};
    std::string local_path;
    std::string local_parent;
    SceneEntity entity;
};

struct ResolvedScenePrefabs {
    SceneDocument expanded_doc;
    std::vector<std::filesystem::path> prefab_files;
};

// --- Prefab DSL & File I/O ---
[[nodiscard]] Result<PrefabDocument> parse_stprefab(std::string_view src);
[[nodiscard]] Result<PrefabDocument> load_stprefab(const std::filesystem::path& path);
[[nodiscard]] std::string format_stprefab(const PrefabDocument& doc);
[[nodiscard]] Status save_stprefab(const std::filesystem::path& path, const PrefabDocument& doc);

// --- Lossless JSON Roundtrip ---
[[nodiscard]] JsonValue prefab_to_json(const PrefabDocument& doc);
[[nodiscard]] Result<PrefabDocument> prefab_from_json(const JsonValue& json);

// Shared entity / override / prefab-instance JSON helpers (used by both scenes & prefabs)
[[nodiscard]] JsonValue entity_to_json(const SceneEntity& entity);
[[nodiscard]] Result<SceneEntity> entity_from_json(const JsonValue& json);
[[nodiscard]] JsonValue prefab_override_to_json(const PrefabOverride& ov);
[[nodiscard]] Result<PrefabOverride> prefab_override_from_json(const JsonValue& json);
[[nodiscard]] JsonValue prefab_instance_to_json(const ScenePrefabInstance& inst);
[[nodiscard]] Result<ScenePrefabInstance> prefab_instance_from_json(const JsonValue& json);

// --- Validation, Migration & Dependency Extraction ---
[[nodiscard]] Status validate_prefab(const PrefabDocument& doc);
void ensure_prefab_entity_ids(PrefabDocument& doc);
[[nodiscard]] Result<MigrationReport> migrate_prefab_document(PrefabDocument& doc);

[[nodiscard]] std::vector<std::string> extract_prefab_dependencies(const PrefabDocument& doc);
[[nodiscard]] Result<std::vector<std::string>> extract_prefab_dependencies(
    const std::filesystem::path& prefab_path);

// --- Override Application & Prefab Resolution ---
[[nodiscard]] Status apply_prefab_override(SceneEntity& entity,
                                           const PrefabOverride& ov,
                                           const std::filesystem::path& override_base_dir = {},
                                           const std::filesystem::path& target_base_dir = {});

[[nodiscard]] Result<std::vector<FlattenedPrefabEntity>> flatten_prefab(
    const std::filesystem::path& prefab_path,
    const std::filesystem::path& target_base_dir = {},
    const assets::AssetDatabase* db = nullptr,
    std::vector<std::filesystem::path>* out_prefab_files = nullptr);

[[nodiscard]] Result<ResolvedScenePrefabs> resolve_scene_prefabs(
    const SceneDocument& doc,
    const std::filesystem::path& base_dir = {},
    const assets::AssetDatabase* db = nullptr);

[[nodiscard]] Result<std::vector<std::filesystem::path>> collect_scene_prefab_files(
    const SceneDocument& doc,
    const std::filesystem::path& base_dir = {},
    const assets::AssetDatabase* db = nullptr);

} // namespace stratum::scene
