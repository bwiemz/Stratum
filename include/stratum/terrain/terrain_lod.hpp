#pragma once

#include "stratum/core/math.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <cstdint>
#include <vector>

namespace stratum::terrain {

struct TerrainVertex {
    Float3 position{0.0f, 0.0f, 0.0f};
    Float3 normal{0.0f, 1.0f, 0.0f};
    Float2 uv{0.0f, 0.0f};
    Float4 splat{1.0f, 0.0f, 0.0f, 0.0f};
};
static_assert(sizeof(TerrainVertex) == 48);

// Edge stitch bitmask indicating a neighbor across that border is 1 LOD coarser.
inline constexpr uint8_t kStitchNegX = 1u << 0u;
inline constexpr uint8_t kStitchPosX = 1u << 1u;
inline constexpr uint8_t kStitchNegZ = 1u << 2u;
inline constexpr uint8_t kStitchPosZ = 1u << 3u;

struct TerrainLodConfig {
    uint32_t max_lod_levels = 4u;
    uint32_t leaf_grid_cells = 16u;
    float lod_distance_scale = 2.0f;
    float geometric_error_threshold = 0.08f;
    float skirt_depth = 0.75f;
    bool enable_frustum_culling = false;
};

struct TerrainChunkDesc {
    uint32_t x0 = 0u;
    uint32_t z0 = 0u;
    uint32_t size_x = 0u;
    uint32_t size_z = 0u;
    uint32_t lod_level = 0u;
    uint32_t stride = 1u;
    uint8_t stitch_mask = 0u;
    float geometric_error = 0.0f;
    AABB local_aabb = AABB::empty();
};

struct TerrainChunkMesh {
    TerrainChunkDesc desc{};
    detail::TerrainVector<TerrainVertex> vertices;
    detail::TerrainVector<uint32_t> indices;
    uint32_t surface_vertex_count = 0u;
    uint32_t surface_index_count = 0u;

    void clear() noexcept {
        detail::TerrainVector<TerrainVertex>().swap(vertices);
        detail::TerrainVector<uint32_t>().swap(indices);
        surface_vertex_count = 0u;
        surface_index_count = 0u;
    }
};

struct TerrainLodSelectionStats {
    uint32_t chunk_count = 0u;
    uint32_t min_lod = 0u;
    uint32_t max_lod = 0u;
    uint32_t distinct_lod_count = 0u;
    uint32_t stitched_chunks = 0u;
};

// CDLOD Quadtree for camera-distance + geometric-error chunk selection with 2:1 neighbor
// balancing, edge stitching (snapping odd border vertices to linear neighbor interpolation),
// and downward border skirts to eliminate T-junction cracks across all LOD transitions.
class TerrainQuadtree {
public:
    TerrainQuadtree() = default;
    ~TerrainQuadtree() = default;

    void clear() noexcept;
    void build(const TerrainData& data, const TerrainLodConfig& cfg = {});

    [[nodiscard]] bool is_built() const noexcept { return !nodes_.empty(); }
    [[nodiscard]] uint64_t built_revision() const noexcept { return built_revision_; }
    [[nodiscard]] const TerrainLodConfig& config() const noexcept { return config_; }
    [[nodiscard]] uint32_t node_count() const noexcept { return static_cast<uint32_t>(nodes_.size()); }

    // Selects balanced CDLOD chunks in terrain-local space (camera_local = camera_world - entity_pos).
    [[nodiscard]] TerrainLodSelectionStats select_chunks(
        Vec3 camera_local_pos,
        std::vector<TerrainChunkDesc>& out_chunks,
        const Frustum* local_frustum = nullptr) const;

    // Builds crack-free surface + edge-stitched + skirted mesh for a selected chunk.
    static void build_chunk_mesh(const TerrainData& data,
                                 const TerrainChunkDesc& chunk,
                                 float skirt_depth,
                                 TerrainChunkMesh& out_mesh);

private:
    struct QuadNode {
        uint32_t x0 = 0u;
        uint32_t z0 = 0u;
        uint32_t size_x = 0u;
        uint32_t size_z = 0u;
        uint32_t lod_level = 0u;
        float geometric_error = 0.0f;
        AABB local_aabb = AABB::empty();
        int32_t children[4]{-1, -1, -1, -1};
    };

    int32_t build_node(const TerrainData& data,
                       uint32_t x0,
                       uint32_t z0,
                       uint32_t size_x,
                       uint32_t size_z,
                       uint32_t depth_from_root);
    void select_recursive(int32_t node_idx,
                          Vec3 cam_pos,
                          const Frustum* frustum,
                          std::vector<int32_t>& out_selected_nodes) const;
    [[nodiscard]] float compute_node_geometric_error(const TerrainData& data,
                                                     uint32_t x0,
                                                     uint32_t z0,
                                                     uint32_t size_x,
                                                     uint32_t size_z,
                                                     uint32_t stride) const noexcept;

    TerrainLodConfig config_{};
    uint32_t max_tree_depth_ = 0u;
    uint64_t built_revision_ = 0u;
    detail::TerrainVector<QuadNode> nodes_;
};

} // namespace stratum::terrain
