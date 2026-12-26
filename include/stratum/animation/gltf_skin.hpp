#pragma once

#include "stratum/animation/clip.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::animation {

struct alignas(16) MorphVertexDelta {
    Float3 pos_delta{0.0f, 0.0f, 0.0f};
    float pad0 = 0.0f;
    Float3 normal_delta{0.0f, 0.0f, 0.0f};
    float pad1 = 0.0f;

    constexpr bool operator==(const MorphVertexDelta&) const = default;
};
static_assert(sizeof(MorphVertexDelta) == 32);
static_assert(alignof(MorphVertexDelta) == 16);

struct MorphTargetData {
    uint32_t target_count = 0;
    uint32_t vertex_count = 0;
    std::vector<std::string> target_names;
    std::vector<float> default_weights;   // size == target_count
    std::vector<MorphVertexDelta> deltas; // target-major: [t * vertex_count + v]

    [[nodiscard]] bool empty() const noexcept {
        return target_count == 0 || vertex_count == 0 || deltas.empty();
    }

    [[nodiscard]] const MorphVertexDelta& delta(uint32_t target_idx, uint32_t vertex_idx) const noexcept {
        return deltas[static_cast<size_t>(target_idx) * vertex_count + vertex_idx];
    }
};

struct SkinnedMeshAsset {
    Skeleton skeleton;
    assets::MeshData rest_mesh;
    std::vector<SkinnedVertex> skinned_vertices;
    std::vector<AnimationClip> clips;
    MorphTargetData morph_targets;
};

// Pure-CPU reference evaluator matching shaders/skinning.comp (morph deltas -> matrix-palette skinning).
void apply_morph_and_skin_cpu(std::span<const SkinnedVertex> rest_vertices,
                              const MorphTargetData* morph_targets,
                              std::span<const float> morph_weights,
                              std::span<const Mat4> skin_matrices,
                              std::span<assets::PackedVertex> out_vertices) noexcept;

// Loads a glTF 2.0 (.gltf or .glb) skinned mesh, skeleton, morph targets, and animation clips.
[[nodiscard]] Result<SkinnedMeshAsset> load_gltf_skinned(const std::filesystem::path& path);

// Parses glTF 2.0 JSON (with optional external bin base_dir or embedded GLB BIN chunk).
[[nodiscard]] Result<SkinnedMeshAsset> parse_gltf_skinned(
    std::string_view json_text,
    const std::filesystem::path& base_dir = {},
    std::span<const uint8_t> glb_bin_chunk = {});

} // namespace stratum::animation
