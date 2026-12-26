#pragma once

#include "stratum/assets/mesh.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace stratum::assets {

inline constexpr uint32_t kMaxMeshletVertices = 64u;
inline constexpr uint32_t kMaxMeshletTriangles = 124u;
inline constexpr uint32_t kMaxMeshLods = 3u;

struct alignas(16) MeshletDesc {
    float sphere[4]{0.0f, 0.0f, 0.0f, 0.0f}; // xyz = local center, w = radius
    uint32_t vertex_offset = 0;
    uint32_t triangle_offset = 0;
    uint8_t vertex_count = 0;   // <= kMaxMeshletVertices (64)
    uint8_t triangle_count = 0; // <= kMaxMeshletTriangles (124)
    uint16_t lod_level = 0;
    int8_t cone_axis[3]{0, 1, 0};
    int8_t cone_cutoff = 127;   // sin(half_angle) quantized to [-127,126], or 127 = no cone cull
};
static_assert(sizeof(MeshletDesc) == 32);

struct alignas(16) MeshLodInfo {
    uint32_t meshlet_offset = 0;
    uint32_t meshlet_count = 0;
    uint32_t index_offset = 0;
    uint32_t index_count = 0;
    float screen_threshold = 0.0f;
    uint32_t pad[3]{0, 0, 0};
};
static_assert(sizeof(MeshLodInfo) == 32);

struct MeshletBuildResult {
    std::array<MeshLodInfo, kMaxMeshLods> lods{};
    std::vector<MeshletDesc> meshlets;
    std::vector<uint32_t> meshlet_vertices;
    std::vector<uint32_t> indices; // Contiguous per-meshlet triangle indices into MeshData::vertices
};

[[nodiscard]] MeshletBuildResult build_mesh_lods_and_meshlets(const MeshData& mesh);

} // namespace stratum::assets
