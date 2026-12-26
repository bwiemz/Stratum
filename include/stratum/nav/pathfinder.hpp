#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/nav/navmesh.hpp"

#include <array>
#include <cstdint>

namespace stratum::nav {

struct NavQueryFilter {
    std::array<float, kNavAreaMax> area_costs{};
    uint32_t include_flags = kNavFlagAll;
    uint32_t exclude_flags = 0u;
    Vec3 search_extents{4.0f, 4.0f, 4.0f};
    bool allow_off_mesh_links = true;
    bool allow_partial_path = false;
    uint32_t max_nodes_expanded = 65536u;

    NavQueryFilter() noexcept {
        area_costs.fill(1.0f);
    }

    [[nodiscard]] bool passes(uint32_t poly_flags) const noexcept {
        return ((poly_flags & include_flags) != 0u) && ((poly_flags & exclude_flags) == 0u);
    }

    [[nodiscard]] float area_cost(uint8_t area) const noexcept {
        return area < kNavAreaMax ? area_costs[area] : 1.0f;
    }
};

struct NavWaypoint {
    Vec3 position{0.0f, 0.0f, 0.0f};
    NavPolyRef poly = kInvalidNavPoly;
    uint32_t off_mesh_link_id = kInvalidOffMeshLink;
    bool is_off_mesh_start = false;
    bool is_off_mesh_end = false;
};

struct NavPath {
    bool complete = false;
    bool partial = false;
    detail::NavVector<NavPolyRef> corridor;
    detail::NavVector<NavWaypoint> waypoints;
    float total_length = 0.0f;

    [[nodiscard]] bool empty() const noexcept { return waypoints.empty(); }
};

class NavPathfinder {
public:
    // Runs A* over navmesh polygon adjacency + off-mesh links, followed by
    // Simple Stupid Funnel string-pulling to emit minimal smooth 3D waypoints.
    [[nodiscard]] static Result<NavPath> find_path(const NavMesh& mesh,
                                                   Vec3 start,
                                                   Vec3 goal,
                                                   const NavQueryFilter& filter = {});
};

} // namespace stratum::nav
