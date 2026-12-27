#pragma once

#include "stratum/assets/mesh.hpp"
#include "stratum/assets/meshlet.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace stratum::assets {

inline constexpr uint32_t kStVgeoMagic = 0x4F475653u; // "SVGO"
inline constexpr uint32_t kStVgeoVersion = 1u;

inline constexpr uint32_t kVgeoMaxClusterVertices = kMaxMeshletVertices;   // 64
inline constexpr uint32_t kVgeoMaxClusterTriangles = kMaxMeshletTriangles; // 124
inline constexpr uint32_t kVgeoDefaultGroupSize = 4u;
inline constexpr uint32_t kVgeoMaxDagLevels = 12u;

// Finite sentinel error for root clusters so GPU/CPU error comparisons never produce NaN/Inf.
inline constexpr float kVgeoRootParentError = 1.0e20f;

// GPU-compatible 96-byte Hierarchical Cluster DAG node (matches std430 DagCluster in GLSL).
struct alignas(16) DagCluster {
    float bounds_sphere[4]{0.0f, 0.0f, 0.0f, 0.0f}; // xyz = tight cluster center, w = radius
    float lod_sphere[4]{0.0f, 0.0f, 0.0f, 0.0f};    // xyz = source group center, w = radius
    float parent_sphere[4]{0.0f, 0.0f, 0.0f, 0.0f}; // xyz = parent group center, w = radius
    float lod_error = 0.0f;                         // 0.0f for leaf clusters (LOD 0)
    float parent_error = kVgeoRootParentError;      // kVgeoRootParentError for root clusters
    uint32_t vertex_offset = 0u;                    // offset into ClusterDag::cluster_vertices
    uint32_t triangle_offset = 0u;                  // offset into ClusterDag::cluster_triangles
    uint32_t index_offset = 0u;                     // offset into ClusterDag::flat_indices
    uint32_t vertex_count = 0u;                     // <= kVgeoMaxClusterVertices (64)
    uint32_t triangle_count = 0u;                   // <= kVgeoMaxClusterTriangles (124)
    uint32_t lod_level = 0u;
    uint32_t source_group_id = UINT32_MAX;          // group that produced this cluster (UINT32_MAX for leaves)
    uint32_t parent_group_id = UINT32_MAX;          // group that consumes this cluster (UINT32_MAX for roots)
    int8_t cone_axis[3]{0, 127, 0};                 // quantized backface normal cone axis [-127, 127]
    int8_t cone_cutoff = 127;                       // quantized sin(half_angle), or 127 = disable cone cull
    uint32_t pad0 = 0u;
};
static_assert(sizeof(DagCluster) == 96);

// One bottom-up simplification group mapping `input_count` child clusters at `lod_level`
// into `output_count` simplified parent clusters at `lod_level + 1` with locked group boundaries.
struct ClusterGroup {
    uint32_t lod_level = 0u;
    float error = 0.0f;
    float sphere[4]{0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t input_offset = 0u;
    uint32_t input_count = 0u;
    uint32_t output_offset = 0u;
    uint32_t output_count = 0u;
    uint32_t locked_boundary_vertices = 0u;
};

struct ClusterDagBuildConfig {
    uint32_t max_cluster_vertices = kVgeoMaxClusterVertices;
    uint32_t max_cluster_triangles = kVgeoMaxClusterTriangles;
    uint32_t target_group_size = kVgeoDefaultGroupSize;
    uint32_t max_lod_levels = kVgeoMaxDagLevels;
    float simplify_target_ratio = 0.5f;
};

struct StVgeoHeader {
    uint32_t magic = kStVgeoMagic;
    uint32_t version = kStVgeoVersion;
    uint32_t vertex_count = 0u;
    uint32_t cluster_count = 0u;
    uint32_t group_count = 0u;
    uint32_t group_input_count = 0u;
    uint32_t group_output_count = 0u;
    uint32_t cluster_vertex_count = 0u;
    uint32_t cluster_triangle_count = 0u;
    uint32_t flat_index_count = 0u;
    uint32_t lod_count = 0u;
    uint32_t leaf_cluster_count = 0u;
    uint32_t root_cluster_count = 0u;
    uint32_t reserved = 0u;
    uint64_t payload_checksum = 0u;
    float aabb_min[3]{0.0f, 0.0f, 0.0f};
    float aabb_max[3]{0.0f, 0.0f, 0.0f};
    float bounding_sphere[4]{0.0f, 0.0f, 0.0f, 0.0f};
};
static_assert(sizeof(StVgeoHeader) == 104);

struct ClusterDag {
    std::vector<PackedVertex> vertices;
    std::vector<DagCluster> clusters;
    std::vector<ClusterGroup> groups;
    std::vector<uint32_t> group_input_clusters;
    std::vector<uint32_t> group_output_clusters;
    std::vector<uint32_t> cluster_vertices;  // Global indices into `vertices`
    std::vector<uint32_t> cluster_triangles; // Packed local triangle indices: i0 | (i1 << 8) | (i2 << 16)
    std::vector<uint32_t> flat_indices;      // Contiguous global triangle indices for indirect fallback
    Float3 aabb_min{0.0f, 0.0f, 0.0f};
    Float3 aabb_max{0.0f, 0.0f, 0.0f};
    Float4 bounding_sphere{0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t lod_count = 0u;
    uint32_t leaf_cluster_count = 0u;
    uint32_t root_cluster_count = 0u;

    [[nodiscard]] bool empty() const noexcept { return clusters.empty(); }
};

struct DagCutValidationResult {
    bool valid = false;
    uint32_t active_cluster_count = 0u;
    uint32_t active_triangle_count = 0u;
    uint32_t uncovered_leaf_count = 0u;
    uint32_t double_covered_leaf_count = 0u;
    uint32_t inconsistent_group_count = 0u;
    uint32_t open_boundary_edge_count = 0u;
    std::string diagnostic;
};

// Monotonic screen-space projected error in pixels for a cluster/group sphere.
// Uses closest sphere distance `max(length(cam - world_center) - world_radius, near_z)` so
// enclosing parent spheres with parent_error >= child_error are strictly monotonic from all viewpoints.
[[nodiscard]] float project_cluster_error_px(const float sphere[4],
                                             float error,
                                             const Mat4& model,
                                             float max_scale,
                                             Vec3 camera_pos,
                                             float proj_scale_px,
                                             float near_z = 0.05f) noexcept;

// Nanite cut predicate: `project_error(lod) <= thresh && project_error(parent) > thresh`.
[[nodiscard]] bool cluster_selected_for_cut(const DagCluster& cluster,
                                            const Mat4& model,
                                            float max_scale,
                                            Vec3 camera_pos,
                                            float proj_scale_px,
                                            float error_threshold_px,
                                            float near_z = 0.05f) noexcept;

// Evaluates the active DAG cut on CPU for a given camera and pixel error threshold.
[[nodiscard]] std::vector<uint32_t> evaluate_dag_cut(const ClusterDag& dag,
                                                     const Mat4& model,
                                                     Vec3 camera_pos,
                                                     float proj_scale_px,
                                                     float error_threshold_px,
                                                     float near_z = 0.05f);

// Validates the watertight DAG cut invariant (every leaf covered by exactly 1 cluster,
// zero uncovered leaves, zero overlaps, consistent groups) and counts open/unmatched
// geometric boundary half-edges across the active cut triangles.
[[nodiscard]] DagCutValidationResult validate_watertight_cut(
    const ClusterDag& dag,
    std::span<const uint32_t> active_cluster_ids);

// Builds a bottom-up Nanite-style Hierarchical Cluster DAG with boundary-locked QEM
// simplification and monotonic parent error / enclosing sphere bounds.
[[nodiscard]] ClusterDag build_cluster_dag(const MeshData& mesh,
                                           const ClusterDagBuildConfig& cfg = {});

// Binary `.stvgeo` serialization & deserialization with checksum integrity verification.
[[nodiscard]] Status save_stvgeo(const std::filesystem::path& path, const ClusterDag& dag);
[[nodiscard]] Result<ClusterDag> load_stvgeo(const std::filesystem::path& path);

} // namespace stratum::assets
