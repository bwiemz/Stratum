#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

namespace stratum::assets {

inline constexpr uint32_t kStMeshMagic = 0x484D5453u; // "STMH"
inline constexpr uint32_t kStMeshVersion = 1u;

struct alignas(4) PackedVertex {
    float pos[3]{0.0f, 0.0f, 0.0f};
    uint32_t normal_oct = 0;
    uint32_t tangent_oct = 0;
    uint16_t uv[2]{0, 0};

    constexpr bool operator==(const PackedVertex&) const = default;
};
static_assert(sizeof(PackedVertex) == 24);
static_assert(alignof(PackedVertex) == 4);

struct StMeshHeader {
    uint32_t magic = kStMeshMagic;
    uint32_t version = kStMeshVersion;
    uint32_t vertex_count = 0;
    uint32_t index_count = 0;
    uint32_t flags = 0;
    uint32_t reserved = 0;
    float aabb_min[3]{0.0f, 0.0f, 0.0f};
    float aabb_max[3]{0.0f, 0.0f, 0.0f};
    float sphere[4]{0.0f, 0.0f, 0.0f, 0.0f};
};
static_assert(sizeof(StMeshHeader) == 64);

struct MeshData {
    std::vector<PackedVertex> vertices;
    std::vector<uint32_t> indices;
    Float3 aabb_min{0.0f, 0.0f, 0.0f};
    Float3 aabb_max{0.0f, 0.0f, 0.0f};
    Float4 bounding_sphere{0.0f, 0.0f, 0.0f, 0.0f}; // xyz = center, w = radius
};

// IEEE-754 binary16 conversion helpers
[[nodiscard]] uint16_t float_to_f16(float value) noexcept;
[[nodiscard]] float f16_to_float(uint16_t half) noexcept;

// Octahedral unit-vector encoding/decoding in snorm16x2 (low 16 = x, high 16 = y,
// matching GLSL unpackSnorm2x16).
[[nodiscard]] uint32_t encode_oct_snorm16x2(Float3 v) noexcept;
[[nodiscard]] Float3 decode_oct_snorm16x2(uint32_t packed) noexcept;

[[nodiscard]] PackedVertex pack_vertex(Float3 pos, Float3 normal, Float3 tangent, Float2 uv) noexcept;

void compute_mesh_bounds(MeshData& mesh) noexcept;

// Procedural primitives
[[nodiscard]] MeshData make_cube_mesh();
[[nodiscard]] MeshData make_sphere_mesh(uint32_t stacks = 16, uint32_t slices = 32);
[[nodiscard]] MeshData make_plane_mesh(float size = 1.0f, uint32_t subdivisions = 1);
[[nodiscard]] MeshData make_capsule_mesh(float radius = 0.5f, float half_height = 0.5f,
                                           uint32_t slices = 24, uint32_t hemi_rings = 8);
[[nodiscard]] MeshData make_cylinder_mesh(float radius = 0.5f, float height = 1.0f,
                                            uint32_t slices = 24);
[[nodiscard]] MeshData make_torus_mesh(float major_radius = 0.5f, float minor_radius = 0.2f,
                                         uint32_t major_segments = 32, uint32_t minor_segments = 16);
[[nodiscard]] MeshData make_grass_tuft_mesh(float width = 0.75f, float height = 0.95f);
[[nodiscard]] MeshData make_pine_tree_mesh(float trunk_radius = 0.22f, float height = 4.2f);
[[nodiscard]] MeshData make_shrub_mesh(float radius = 0.85f, float height = 1.25f);
// High-poly watertight sculpted monolith (~51,520 tris at default 160x160) for Rank 27 Virtualized Geometry
[[nodiscard]] MeshData make_sculpted_monolith_mesh(uint32_t height_segments = 160u,
                                                   uint32_t radial_segments = 160u,
                                                   float base_radius = 0.85f,
                                                   float height = 4.4f);

[[nodiscard]] bool is_supported_procedural_uri(std::string_view uri) noexcept;
[[nodiscard]] Result<MeshData> generate_procedural_mesh(std::string_view uri);

// Mesh importers & .stmesh binary serialization
[[nodiscard]] Result<MeshData> parse_obj(std::string_view obj_text);
[[nodiscard]] Result<MeshData> load_obj(const std::filesystem::path& path);
[[nodiscard]] Result<MeshData> load_gltf(const std::filesystem::path& path);

[[nodiscard]] Status save_stmesh(const std::filesystem::path& path, const MeshData& mesh);
[[nodiscard]] Result<MeshData> load_stmesh(const std::filesystem::path& path);

} // namespace stratum::assets
