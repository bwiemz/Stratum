#pragma once

#include "stratum/animation/clip.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace stratum::animation {

struct SkinnedMeshAsset {
    Skeleton skeleton;
    assets::MeshData rest_mesh;
    std::vector<SkinnedVertex> skinned_vertices;
    std::vector<AnimationClip> clips;
};

// Loads a glTF 2.0 (.gltf or .glb) skinned mesh, skeleton, and animation clips.
[[nodiscard]] Result<SkinnedMeshAsset> load_gltf_skinned(const std::filesystem::path& path);

// Parses glTF 2.0 JSON (with optional external bin base_dir or embedded GLB BIN chunk).
[[nodiscard]] Result<SkinnedMeshAsset> parse_gltf_skinned(
    std::string_view json_text,
    const std::filesystem::path& base_dir = {},
    std::span<const uint8_t> glb_bin_chunk = {});

} // namespace stratum::animation
