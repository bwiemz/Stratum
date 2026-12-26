#pragma once

#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/gltf_scene.hpp"
#include "stratum/core/error.hpp"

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
    bool generate_mipmaps = true;
    uint32_t max_texture_size = 0; // 0 = no resize cap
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
    assets::AssetUuid output_uuid{};
    bool was_reimport = false;
};

// Imports a .gltf or binary .glb file into cooked .stmesh/.sttex assets, optional rig copy,
// .stmeta UUID sidecars, and either a reusable .stprefab or standalone .stscene (schema v2).
// Re-running import over an existing output preserves .stmeta UUIDs and persistent EntityIds.
[[nodiscard]] Result<GltfImportResult> import_gltf_asset(
    const std::filesystem::path& input_path,
    const GltfImportOptions& options = {});

} // namespace stratum::scene
