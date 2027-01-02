#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

namespace stratum::nav {

namespace detail {

template <typename T>
struct NavAllocator {
    using value_type = T;

    NavAllocator() noexcept = default;
    template <typename U>
    NavAllocator(const NavAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        return tracked_container_alloc<T>(n * sizeof(T), alignof(T), MemoryTag::Navigation);
    }

    void deallocate(T* p, size_t n) noexcept {
        tracked_container_free(p, n * sizeof(T), MemoryTag::Navigation);
    }

    template <typename U>
    bool operator==(const NavAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using NavVector = std::vector<T, NavAllocator<T>>;

} // namespace detail

using NavPolyRef = uint64_t;
inline constexpr NavPolyRef kInvalidNavPoly = UINT64_MAX;
inline constexpr uint32_t kInvalidOffMeshLink = UINT32_MAX;
inline constexpr uint8_t kNavAreaWalkable = 0u;
inline constexpr uint8_t kNavAreaMax = 16u;
inline constexpr uint32_t kNavFlagWalkable = 1u << 0u;
inline constexpr uint32_t kNavFlagOffMesh = 1u << 1u;
inline constexpr uint32_t kNavFlagAll = 0xFFFFFFFFu;

[[nodiscard]] constexpr NavPolyRef make_poly_ref(uint32_t tile_idx, uint32_t poly_idx) noexcept {
    return (static_cast<uint64_t>(tile_idx) << 32u) | static_cast<uint64_t>(poly_idx);
}

[[nodiscard]] constexpr uint32_t poly_ref_tile(NavPolyRef ref) noexcept {
    return static_cast<uint32_t>(ref >> 32u);
}

[[nodiscard]] constexpr uint32_t poly_ref_index(NavPolyRef ref) noexcept {
    return static_cast<uint32_t>(ref & 0xFFFFFFFFULL);
}

struct NavMeshConfig {
    float cell_size = 0.5f;
    float cell_height = 0.2f;
    float agent_radius = 0.35f;
    float agent_height = 1.8f;
    float max_slope_deg = 45.0f;
    float max_climb_height = 0.45f;
    int32_t tile_size_cells = 16;
    Float3 bounds_min{0.0f, 0.0f, 0.0f}; // Auto-computed from geometry if min.x >= max.x
    Float3 bounds_max{0.0f, 0.0f, 0.0f};
    uint32_t max_polys_per_tile = 4096u;
};

struct NavGeometryInput {
    detail::NavVector<Vec3> vertices;
    detail::NavVector<uint32_t> indices;

    void clear() noexcept {
        vertices.clear();
        indices.clear();
    }

    void add_triangle(Vec3 a, Vec3 b, Vec3 c);
    void add_quad(Vec3 a, Vec3 b, Vec3 c, Vec3 d);
    void add_plane(Vec3 center, float half_x, float half_z);
    void add_box(Vec3 center, Vec3 half_extents, Quat rotation = Quat::identity());
    void add_cylinder(Vec3 base_center, float radius, float height, uint32_t segments = 16u);
    void add_mesh(const assets::MeshData& mesh, const Mat4& world_matrix);
    void add_terrain(const terrain::TerrainData& terrain,
                     Vec3 world_offset = Vec3::zero(),
                     uint32_t stride = 1u);
};

// Collects static walkable geometry and static solid obstacles from ECS world + AssetRegistry,
// skipping dynamic rigid bodies, triggers, character controllers, nav agents, and dynamic nav obstacles.
[[nodiscard]] NavGeometryInput collect_nav_geometry(const ecs::World& world,
                                                    const assets::AssetRegistry& registry,
                                                    bool include_colliders = true);

enum class NavObstacleShape : uint8_t {
    Box = 0,
    Cylinder = 1
};

struct NavObstacleVolume {
    uint32_t id = 0u;
    NavObstacleShape shape = NavObstacleShape::Box;
    Vec3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Vec3 half_extents{0.5f, 1.0f, 0.5f};
    float radius = 0.5f;
    float height = 2.0f;
    bool enabled = true;

    [[nodiscard]] AABB world_bounds(float pad_xz = 0.0f, float pad_y = 0.0f) const noexcept;
    [[nodiscard]] bool contains_cell(float cx, float cz, float span_y_min, float span_y_max,
                                     float agent_radius, float agent_height) const noexcept;
};

struct OffMeshLink {
    uint32_t id = kInvalidOffMeshLink;
    Vec3 start{0.0f, 0.0f, 0.0f};
    Vec3 end{0.0f, 0.0f, 0.0f};
    float radius = 0.6f;
    float cost_multiplier = 1.0f;
    uint8_t area = kNavAreaWalkable;
    uint32_t flags = kNavFlagWalkable | kNavFlagOffMesh;
    bool bidirectional = true;
    bool enabled = true;

    // Resolved dynamically against active navmesh polygons
    NavPolyRef start_poly = kInvalidNavPoly;
    NavPolyRef end_poly = kInvalidNavPoly;
};

struct NavPortalEdge {
    NavPolyRef neighbor = kInvalidNavPoly;
    Vec3 left{0.0f, 0.0f, 0.0f};
    Vec3 right{0.0f, 0.0f, 0.0f};
    uint8_t side = 0u; // 0=-X, 1=+X, 2=-Z, 3=+Z
};

// Strictly convex 4-vertex CCW quad in XZ with per-corner surface heights (Y-up).
// Vertex order: 0=(min_x, min_z), 1=(min_x, max_z), 2=(max_x, max_z), 3=(max_x, min_z).
struct NavPoly {
    Vec3 verts[4]{};
    Vec3 centroid{0.0f, 0.0f, 0.0f};
    float min_x = 0.0f;
    float max_x = 0.0f;
    float min_z = 0.0f;
    float max_z = 0.0f;
    float min_y = 0.0f;
    float max_y = 0.0f;
    uint8_t area = kNavAreaWalkable;
    uint32_t flags = kNavFlagWalkable;
    detail::NavVector<NavPortalEdge> portals;

    [[nodiscard]] float sample_y(float x, float z) const noexcept;
    [[nodiscard]] Vec3 closest_point(Vec3 p) const noexcept;
    [[nodiscard]] bool contains_xz(float x, float z, float eps = 1e-4f) const noexcept;
};

struct NavPolyPoint {
    NavPolyRef ref = kInvalidNavPoly;
    Vec3 point{0.0f, 0.0f, 0.0f};
    bool valid = false;
};

// Cached base rasterized height spans per cell for fast tile-local dynamic obstacle carving/restoration.
struct NavSpan {
    float y_min = 0.0f;
    float y_max = 0.0f;
    uint8_t walkable = 0u;
    uint8_t area = kNavAreaWalkable;
};

struct NavTile {
    int32_t tx = 0;
    int32_t tz = 0;
    int32_t cell_x0 = 0;
    int32_t cell_z0 = 0;
    int32_t width_cells = 0;
    int32_t depth_cells = 0;
    Vec3 bounds_min{0.0f, 0.0f, 0.0f};
    Vec3 bounds_max{0.0f, 0.0f, 0.0f};

    detail::NavVector<NavPoly> polys;

    // Base rasterized spans (before dynamic obstacle carving) stored flat with per-cell offset+count
    detail::NavVector<NavSpan> base_spans;
    detail::NavVector<uint32_t> cell_span_offset;
    detail::NavVector<uint32_t> cell_span_count;
};

class NavMesh {
public:
    NavMesh() = default;
    ~NavMesh() = default;

    NavMesh(const NavMesh&) = delete;
    NavMesh& operator=(const NavMesh&) = delete;
    NavMesh(NavMesh&&) noexcept = default;
    NavMesh& operator=(NavMesh&&) noexcept = default;

    void clear() noexcept;

    [[nodiscard]] Status build(const NavGeometryInput& geom, const NavMeshConfig& cfg = {});

    // Off-mesh links (automatically re-bound on tile rebuilds)
    [[nodiscard]] uint32_t add_off_mesh_link(const OffMeshLink& link);
    [[nodiscard]] Status remove_off_mesh_link(uint32_t link_id);
    [[nodiscard]] Status set_off_mesh_link_enabled(uint32_t link_id, bool enabled);
    [[nodiscard]] const detail::NavVector<OffMeshLink>& off_mesh_links() const noexcept { return off_mesh_links_; }

    // Internal/obstacle-manager carving hooks (rebuilds only overlapping tiles from cached base spans)
    void set_active_obstacles(const detail::NavVector<NavObstacleVolume>& obstacles);
    [[nodiscard]] uint32_t rebuild_tiles_in_bounds(Vec3 min_b, Vec3 max_b);

    // Spatial queries (automatically account for floating-origin query offset when rebased)
    void set_build_origin_world(WorldCoord3 build_origin_world_m) noexcept {
        build_origin_world_m_ = build_origin_world_m;
    }
    [[nodiscard]] WorldCoord3 build_origin_world() const noexcept { return build_origin_world_m_; }
    void set_query_origin_world(WorldCoord3 query_origin_world_m) noexcept {
        query_origin_world_m_ = query_origin_world_m;
    }
    [[nodiscard]] WorldCoord3 query_origin_world() const noexcept { return query_origin_world_m_; }
    void set_query_origin_offset(Vec3 offset_nav_minus_local) noexcept {
        query_origin_world_m_ = local_to_world(offset_nav_minus_local, build_origin_world_m_);
    }
    [[nodiscard]] Vec3 query_origin_offset() const noexcept {
        return world_to_local(query_origin_world_m_, build_origin_world_m_);
    }

    [[nodiscard]] NavPolyPoint find_nearest_poly_navspace(Vec3 nav_pos,
                                                          Vec3 half_extents = Vec3(4.0f, 4.0f, 4.0f)) const noexcept;
    [[nodiscard]] NavPolyPoint find_nearest_poly(Vec3 pos, Vec3 half_extents = Vec3(4.0f, 4.0f, 4.0f)) const noexcept;
    [[nodiscard]] bool sample_height(Vec3 pos, float& out_y, float max_vertical_dist = 4.0f) const noexcept;
    [[nodiscard]] bool is_point_walkable(Vec3 pos, float vertical_tolerance = 0.75f) const noexcept;

    [[nodiscard]] const NavPoly* get_poly(NavPolyRef ref) const noexcept;
    [[nodiscard]] Status set_poly_area(NavPolyRef ref, uint8_t area) noexcept;
    [[nodiscard]] Status set_poly_flags(NavPolyRef ref, uint32_t flags) noexcept;
    [[nodiscard]] const NavMeshConfig& config() const noexcept { return config_; }
    [[nodiscard]] Vec3 bounds_min() const noexcept { return world_min_; }
    [[nodiscard]] Vec3 bounds_max() const noexcept { return world_max_; }
    [[nodiscard]] uint32_t tile_count() const noexcept { return static_cast<uint32_t>(tiles_.size()); }
    [[nodiscard]] uint32_t total_poly_count() const noexcept;
    [[nodiscard]] uint64_t version() const noexcept { return version_; }
    [[nodiscard]] bool is_built() const noexcept { return built_; }
    [[nodiscard]] const detail::NavVector<NavTile>& tiles() const noexcept { return tiles_; }

    // Serialization (.stnav binary with magic + FNV-1a checksum, and JSON export/import)
    [[nodiscard]] Status save_binary(const std::filesystem::path& path) const;
    [[nodiscard]] Status load_binary(const std::filesystem::path& path);
    [[nodiscard]] scene::JsonValue to_json() const;
    [[nodiscard]] Status from_json(const scene::JsonValue& json);

private:
    [[nodiscard]] int32_t find_tile_index(int32_t tx, int32_t tz) const noexcept;
    void build_tile_polys(uint32_t tile_idx);
    void stitch_tile_portals(uint32_t tile_idx);
    void stitch_tile_pair(uint32_t tile_a_idx, uint32_t tile_b_idx, uint8_t side_from_a);
    void rebind_off_mesh_links() noexcept;

    NavMeshConfig config_{};
    WorldCoord3 build_origin_world_m_{0.0, 0.0, 0.0};
    WorldCoord3 query_origin_world_m_{0.0, 0.0, 0.0};
    Vec3 world_min_{0.0f, 0.0f, 0.0f};
    Vec3 world_max_{0.0f, 0.0f, 0.0f};
    int32_t grid_w_ = 0;
    int32_t grid_d_ = 0;
    int32_t tiles_x_ = 0;
    int32_t tiles_z_ = 0;
    bool built_ = false;
    uint64_t version_ = 0ULL;
    uint32_t next_link_id_ = 1u;

    detail::NavVector<NavTile> tiles_;
    detail::NavVector<OffMeshLink> off_mesh_links_;
    detail::NavVector<NavObstacleVolume> active_obstacles_;
};

} // namespace stratum::nav
