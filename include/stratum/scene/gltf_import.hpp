#pragma once

#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/gltf_scene.hpp"
#include "stratum/core/error.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace stratum::scene {

enum class GltfImportTarget : uint8_t {
    Prefab = 0,
    Scene = 1,
};

struct GltfImportOptions {
    std::filesystem::path out_dir; // defaults to input_path.parent_path()
    GltfImportTarget target = GltfImportTarget::Prefab;
    std::string asset_name;        // defaults to sanitized input stem
    assets::TextureCompression compression = assets::TextureCompression::None;
    bool write_meta = true;
    bool preserve_existing_ids = true;
    bool preserve_authored_overrides = false; // 3-way merge keeping Stratum-authored components & overrides
    bool extract_colliders = true;            // Convert UBX_/USP_/UCP_/UCX_ nodes to ScenePhysics
    bool generate_mipmaps = true;
    uint32_t max_texture_size = 0;            // 0 = no resize cap
    std::filesystem::path target_document_path; // Optional explicit existing .stscene/.stprefab path to merge/write
};

struct GltfEntityDiffEntry {
    std::string entity_name;
    EntityId entity_id{};
    std::vector<std::string> changed_fields;
    std::vector<std::string> preserved_overrides;
    bool collider_added = false;
    bool collider_updated = false;
    bool collider_removed = false;
    bool material_changed = false;
};

struct GltfReimportDiff {
    bool is_reimport = false;
    bool preserve_authored_overrides = false;
    std::filesystem::path source_path;
    std::filesystem::path target_path;
    uint64_t previous_source_hash = 0;
    uint64_t incoming_source_hash = 0;
    bool source_hash_changed = true;

    std::vector<std::string> added_entities;
    std::vector<std::string> removed_entities;
    std::vector<std::string> preserved_stratum_only_entities;
    std::vector<GltfEntityDiffEntry> updated_entities;

    uint32_t collider_changes = 0;
    uint32_t material_changes = 0;
    uint32_t preserved_override_count = 0;

    [[nodiscard]] bool has_changes() const noexcept {
        return !added_entities.empty() || !removed_entities.empty() || !updated_entities.empty();
    }
};

struct GltfImportResult {
    std::filesystem::path output_path;
    GltfImportTarget target = GltfImportTarget::Prefab;
    std::string asset_name;
    std::vector<std::filesystem::path> mesh_files;
    std::vector<std::filesystem::path> texture_files;
    std::vector<std::filesystem::path> skeleton_files;
    uint32_t entity_count = 0;
    uint32_t mesh_count = 0;
    uint32_t texture_count = 0;
    uint32_t camera_count = 0;
    uint32_t light_count = 0;
    uint32_t skin_count = 0;
    uint32_t animation_count = 0;
    uint32_t collider_count = 0;
    uint32_t morph_target_count = 0;
    assets::AssetUuid output_uuid{};
    std::filesystem::path source_path;
    uint64_t source_hash = 0;
    bool was_reimport = false;
    GltfReimportDiff diff{};
};

// One top-level object of a kit file, written as a prefab of its own.
struct GltfKitPiece {
    std::string name;
    std::filesystem::path prefab_path;
    uint32_t entity_count = 0;
    Float3 bounds_min{0.0f, 0.0f, 0.0f}; // around the piece's origin, in metres
    Float3 bounds_max{0.0f, 0.0f, 0.0f};
};

struct GltfKitImportResult {
    GltfImportResult files{}; // the meshes and textures all pieces share, and the totals
    std::vector<GltfKitPiece> pieces;
};

struct GltfSceneMergeResult {
    GltfImportResult import_result{};
    SceneDocument merged_doc{};
};

[[nodiscard]] JsonValue gltf_reimport_diff_to_json(const GltfReimportDiff& diff);

// Pure dry-run preview: parses glTF/GLB and computes exact 3-way GltfReimportDiff
// against existing output file on disk without modifying any files.
[[nodiscard]] Result<GltfReimportDiff> preview_gltf_reimport_diff(
    const std::filesystem::path& input_path,
    const GltfImportOptions& options = {});

// Pure dry-run preview against an in-memory SceneDocument (used by EditorApp / AuthoringSession).
[[nodiscard]] Result<GltfReimportDiff> preview_gltf_reimport_diff(
    const std::filesystem::path& input_path,
    const SceneDocument& existing_doc,
    const GltfImportOptions& options = {});

// Convenience alias for preview_gltf_reimport_diff.
[[nodiscard]] inline Result<GltfReimportDiff> preview_reimport_diff(
    const std::filesystem::path& input_path,
    const GltfImportOptions& options = {}) {
    return preview_gltf_reimport_diff(input_path, options);
}

[[nodiscard]] inline Result<GltfReimportDiff> preview_reimport_diff(
    const std::filesystem::path& input_path,
    const SceneDocument& existing_doc,
    const GltfImportOptions& options = {}) {
    return preview_gltf_reimport_diff(input_path, existing_doc, options);
}

// Imports a .gltf or binary .glb file into cooked .stmesh/.sttex assets, optional rig/morph copy,
// .stmeta UUID sidecars (with source path + hash), and either a reusable .stprefab or standalone .stscene (schema v2).
// Re-running import preserves .stmeta UUIDs, persistent EntityIds, and (when preserve_authored_overrides=true)
// all Stratum-authored components & overrides via 3-way merge.
[[nodiscard]] Result<GltfImportResult> import_gltf_asset(
    const std::filesystem::path& input_path,
    const GltfImportOptions& options = {});

// Imports a file that holds many separate pieces, such as the walls and houses of a town, and writes one .stprefab per
// top-level object, named after it. The pieces share their .stmesh and .sttex files, which are named after the kit.
// Where a piece stands in the file does not matter: its own origin becomes the prefab's. Cameras and lights are left out.
// Importing again gives every entity the same id as before; authored changes to the prefabs are not merged.
[[nodiscard]] Result<GltfKitImportResult> import_gltf_kit(
    const std::filesystem::path& input_path,
    const GltfImportOptions& options = {});

// Convenience wrapper targeting GltfImportTarget::Scene.
[[nodiscard]] Result<GltfImportResult> import_gltf_scene(
    const std::filesystem::path& input_path,
    const GltfImportOptions& options = {});

// Cooks .stmesh/.sttex/rig assets and merges incoming glTF/GLB into an in-memory SceneDocument
// without overwriting the .stscene on disk (used by undoable EditorApp::reimport_gltf_asset).
[[nodiscard]] Result<GltfSceneMergeResult> import_gltf_into_scene_document(
    const std::filesystem::path& input_path,
    const SceneDocument& existing_doc,
    const GltfImportOptions& options = {});

} // namespace stratum::scene
