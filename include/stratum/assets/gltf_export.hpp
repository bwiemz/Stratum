#pragma once

#include "stratum/assets/gltf_scene.hpp"
#include "stratum/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace stratum::scene {
struct SceneDocument;
} // namespace stratum::scene

namespace stratum::assets {

struct GltfGlbWriteOptions {
    bool include_tangents = true;
    bool include_stratum_extras = true;
    std::string generator = "Stratum Engine GLB 2.0 Exporter";
};

struct GltfExportOptions {
    std::filesystem::path base_dir;        // Base dir for resolving relative asset URIs (defaults to scene parent dir)
    std::vector<std::string> entity_filter; // Empty = full scene; non-empty = selected entities + descendant subtrees
    bool include_cameras = true;
    bool include_lights = true;
    bool include_colliders = true;         // Emit UBX_/USP_/UCP_/UCX_ proxy child nodes for ScenePhysics
    bool embed_textures = true;            // Decode & embed RGBA8 PNG textures into GLB BIN chunk
    bool include_tangents = true;
    bool include_stratum_extras = true;    // Emit extras.stratum (entity_id, material_graph_uri, anim_graph_uri, prefab_uri, scene_revision)
    bool resolve_prefabs = false;          // If true, flatten prefab_instances before exporting
    std::string scene_revision;            // Optional revision override (computed automatically if empty)
};

struct GltfExportResult {
    std::filesystem::path output_path;
    uint64_t bytes_written = 0;
    uint64_t glb_hash = 0;
    uint32_t node_count = 0;
    uint32_t mesh_count = 0;
    uint32_t material_count = 0;
    uint32_t texture_count = 0;
    uint32_t collider_count = 0;
    uint32_t camera_count = 0;
    uint32_t light_count = 0;
    std::string scene_revision;
    bool is_selection_export = false;
};

// Pure-CPU deterministic GLB 2.0 binary serializer (4-byte aligned JSON + BIN chunks).
// Lives in stratum_assets with zero scene/GPU dependencies.
[[nodiscard]] Result<std::vector<uint8_t>> serialize_gltf_to_glb(
    const GltfSceneDocument& doc,
    const GltfGlbWriteOptions& options = {});

// Atomically writes a GltfSceneDocument to a binary .glb file on disk.
[[nodiscard]] Result<GltfExportResult> save_gltf_to_glb(
    const GltfSceneDocument& doc,
    const std::filesystem::path& output_path,
    const GltfGlbWriteOptions& options = {});

// Pure-CPU .stscene / SceneDocument -> binary GLB 2.0 exporter (full scene or selected subtrees).
// Implemented in stratum_scene; links cleanly in both CPU-only and full GPU builds.
[[nodiscard]] Result<GltfExportResult> export_scene_to_glb(
    const scene::SceneDocument& doc,
    const std::filesystem::path& output_path,
    const GltfExportOptions& options = {});

[[nodiscard]] Result<GltfExportResult> export_scene_to_glb(
    const std::filesystem::path& scene_path,
    const std::filesystem::path& output_path,
    const GltfExportOptions& options = {});

} // namespace stratum::assets

namespace stratum::scene {

using assets::GltfExportOptions;
using assets::GltfExportResult;
using assets::export_scene_to_glb;

} // namespace stratum::scene
