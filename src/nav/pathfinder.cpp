#include "stratum/nav/pathfinder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <vector>

namespace stratum::nav {

namespace {

// Signed 2x area in XZ matching standard Simple Stupid Funnel orientation:
// Looking from A toward (R, L), tri_area_2d(A, R, L) < 0 when L is left and R is right.
[[nodiscard]] float tri_area_2d(Vec3 a, Vec3 b, Vec3 c) noexcept {
    return (b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z);
}

[[nodiscard]] bool vequal_2d(Vec3 a, Vec3 b) noexcept {
    const float dx = a.x - b.x;
    const float dz = a.z - b.z;
    return (dx * dx + dz * dz) < 1e-8f;
}

// Picks the optimal crossing point on portal segment [a, b] for pathing from `cur` toward `goal`.
[[nodiscard]] Vec3 portal_crossing_point(Vec3 a, Vec3 b, Vec3 cur, Vec3 goal) noexcept {
    const float px = b.x - a.x;
    const float pz = b.z - a.z;
    const float p_len_sq = px * px + pz * pz;
    if (p_len_sq < 1e-8f) {
        return a;
    }

    // Intersect 2D line (cur -> goal) with portal line (a -> b)
    const float rx = goal.x - cur.x;
    const float rz = goal.z - cur.z;
    const float denom = rx * pz - rz * px;
    float t = 0.5f;
    if (std::abs(denom) > 1e-6f) {
        const float qx = a.x - cur.x;
        const float qz = a.z - cur.z;
        // cur + s*r = a + t*p  =>  t = (rx*qz - rz*qx) / denom
        t = (rx * qz - rz * qx) / denom;
        t = std::clamp(t, 0.0f, 1.0f);
    } else {
        // Nearly parallel: project midpoint of (cur, goal) onto [a, b]
        const float mx = 0.5f * (cur.x + goal.x) - a.x;
        const float mz = 0.5f * (cur.z + goal.z) - a.z;
        t = std::clamp((mx * px + mz * pz) / p_len_sq, 0.0f, 1.0f);
    }
    return a + (b - a) * t;
}

[[nodiscard]] bool segment_is_walkable_los(const NavMesh& mesh,
                                           Vec3 a,
                                           Vec3 b,
                                           const NavQueryFilter& filter,
                                           float max_allowed_area_cost,
                                           float max_weighted_cost) noexcept {
    const float dist = length(b - a);
    if (dist < 1e-4f) return true;
    const float step = std::clamp(mesh.config().cell_size * 0.25f, 0.05f, 0.15f);
    const uint32_t samples = std::max(2u, static_cast<uint32_t>(std::ceil(dist / step)));
    const float climb = std::max(mesh.config().max_climb_height, 0.35f);
    const float seg_step_len = dist / static_cast<float>(samples);
    const Vec3 probe_ext(mesh.config().cell_size * 0.5f, climb * 2.0f, mesh.config().cell_size * 0.5f);

    float prev_y = a.y;
    float accum_cost = 0.0f;
    for (uint32_t i = 1u; i < samples; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(samples);
        const Vec3 p = a + (b - a) * t;
        const NavPolyPoint pt = mesh.find_nearest_poly_navspace(Vec3(p.x, prev_y, p.z), probe_ext);
        if (!pt.valid) {
            return false;
        }
        const NavPoly* poly = mesh.get_poly(pt.ref);
        if (!poly || !poly->contains_xz(p.x, p.z, 1e-3f)) {
            return false;
        }
        if (!filter.passes(poly->flags)) {
            return false;
        }
        const float area_c = filter.area_cost(poly->area);
        if (area_c > max_allowed_area_cost + 1e-5f) {
            return false;
        }
        const float sampled_y = poly->sample_y(p.x, p.z);
        if (std::abs(sampled_y - prev_y) > climb + 0.1f) {
            return false;
        }
        accum_cost += seg_step_len * area_c;
        prev_y = sampled_y;
    }
    if (std::abs(b.y - prev_y) > climb + 0.1f) {
        return false;
    }
    accum_cost += seg_step_len * max_allowed_area_cost;
    return accum_cost <= max_weighted_cost + 1e-3f;
}

struct PortalPair {
    Vec3 left{0.0f, 0.0f, 0.0f};
    Vec3 right{0.0f, 0.0f, 0.0f};
    NavPolyRef poly = kInvalidNavPoly;
};

struct AStarNode {
    NavPolyRef poly = kInvalidNavPoly;
    NavPolyRef parent = kInvalidNavPoly;
    Vec3 entry_pos{0.0f, 0.0f, 0.0f};
    uint32_t via_off_mesh_link = kInvalidOffMeshLink;
    Vec3 link_start{0.0f, 0.0f, 0.0f};
    Vec3 link_end{0.0f, 0.0f, 0.0f};
    float g_cost = std::numeric_limits<float>::max();
    float f_cost = std::numeric_limits<float>::max();
    bool closed = false;
};

struct OpenEntry {
    float f_cost = 0.0f;
    NavPolyRef poly = kInvalidNavPoly;

    bool operator>(const OpenEntry& rhs) const noexcept {
        if (f_cost != rhs.f_cost) return f_cost > rhs.f_cost;
        return poly > rhs.poly; // Deterministic tie-breaking
    }
};

void run_funnel_segment(const NavMesh& mesh,
                        const std::vector<PortalPair>& portals,
                        const NavQueryFilter& filter,
                        detail::NavVector<NavWaypoint>& out_waypoints) {
    if (portals.size() < 2u) {
        return;
    }

    auto emit_point = [&](Vec3 pt, NavPolyRef poly_ref, bool is_corner) {
        if (is_corner) {
            // Pull reflex corners slightly along the bisector of corridor polygons touching `pt`
            // so segments strictly stay inside passable corridor polygons and never graze excluded/hazard borders.
            Vec3 dir_sum = Vec3::zero();
            uint32_t touch_cnt = 0u;
            for (const PortalPair& pp : portals) {
                const NavPoly* cp = mesh.get_poly(pp.poly);
                if (!cp || !cp->contains_xz(pt.x, pt.z, 1e-2f)) continue;
                Vec3 d = cp->centroid - pt;
                d.y = 0.0f;
                const float dl = length(d);
                if (dl > 1e-4f) {
                    dir_sum += d * (1.0f / dl);
                    ++touch_cnt;
                }
            }
            const float dsum_len = length(dir_sum);
            if (touch_cnt > 0u && dsum_len > 1e-4f) {
                const float inset = std::min(0.04f, mesh.config().cell_size * 0.08f);
                const Vec3 shifted = pt + dir_sum * (inset / dsum_len);
                const NavPolyPoint sp = mesh.find_nearest_poly_navspace(
                    shifted, Vec3(mesh.config().cell_size * 0.5f,
                                  std::max(mesh.config().max_climb_height * 2.0f, 1.0f),
                                  mesh.config().cell_size * 0.5f));
                if (sp.valid) {
                    if (const NavPoly* np = mesh.get_poly(sp.ref);
                        np && np->contains_xz(shifted.x, shifted.z, 1e-3f) && filter.passes(np->flags)) {
                        pt = Vec3(shifted.x, np->sample_y(shifted.x, shifted.z), shifted.z);
                        poly_ref = sp.ref;
                    }
                }
            }
        }
        if (const NavPoly* p = mesh.get_poly(poly_ref)) {
            pt = p->closest_point(pt);
        }
        if (!out_waypoints.empty() && length_sq(out_waypoints.back().position - pt) < 1e-6f) {
            return;
        }
        NavWaypoint wp{};
        wp.position = pt;
        wp.poly = poly_ref;
        out_waypoints.push_back(wp);
    };

    Vec3 apex = portals[0].left;
    Vec3 left = portals[0].left;
    Vec3 right = portals[0].right;
    size_t apex_idx = 0u;
    size_t left_idx = 0u;
    size_t right_idx = 0u;

    emit_point(apex, portals[0].poly, false);

    for (size_t i = 1u; i < portals.size(); ++i) {
        const Vec3 p_left = portals[i].left;
        const Vec3 p_right = portals[i].right;

        // Update right funnel edge
        if (tri_area_2d(apex, right, p_right) <= 0.0f) {
            if (vequal_2d(apex, right) || tri_area_2d(apex, left, p_right) > 0.0f) {
                right = p_right;
                right_idx = i;
            } else {
                // Right crossed over left: commit left corner and restart funnel
                emit_point(left, portals[left_idx].poly, true);
                apex = left;
                apex_idx = left_idx;
                left = apex;
                right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx;
                continue;
            }
        }

        // Update left funnel edge
        if (tri_area_2d(apex, left, p_left) >= 0.0f) {
            if (vequal_2d(apex, left) || tri_area_2d(apex, right, p_left) < 0.0f) {
                left = p_left;
                left_idx = i;
            } else {
                // Left crossed over right: commit right corner and restart funnel
                emit_point(right, portals[right_idx].poly, true);
                apex = right;
                apex_idx = right_idx;
                left = apex;
                right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx;
                continue;
            }
        }
    }

    emit_point(portals.back().left, portals.back().poly, false);

    // Post-funnel walkable line-of-sight simplification removes any redundant tile-corner kinks
    // while strictly respecting NavQueryFilter flags, area costs, and walkability.
    if (out_waypoints.size() >= 3u) {
        detail::NavVector<NavWaypoint> simplified;
        simplified.reserve(out_waypoints.size());
        size_t anchor = 0u;
        simplified.push_back(out_waypoints[0]);
        while (anchor + 1u < out_waypoints.size()) {
            size_t furthest = anchor + 1u;
            for (size_t cand = out_waypoints.size() - 1u; cand > anchor + 1u; --cand) {
                float max_chain_area_cost = 0.0f;
                float subchain_weighted_cost = 0.0f;
                for (size_t k = anchor; k < cand; ++k) {
                    const NavPoly* pk = mesh.get_poly(out_waypoints[k].poly);
                    const NavPoly* pk1 = mesh.get_poly(out_waypoints[k + 1u].poly);
                    const float ck = pk ? filter.area_cost(pk->area) : 1.0f;
                    const float ck1 = pk1 ? filter.area_cost(pk1->area) : 1.0f;
                    max_chain_area_cost = std::max(max_chain_area_cost, std::max(ck, ck1));
                    subchain_weighted_cost +=
                        length(out_waypoints[k + 1u].position - out_waypoints[k].position) * 0.5f * (ck + ck1);
                }
                if (segment_is_walkable_los(mesh,
                                            out_waypoints[anchor].position,
                                            out_waypoints[cand].position,
                                            filter,
                                            max_chain_area_cost,
                                            subchain_weighted_cost)) {
                    furthest = cand;
                    break;
                }
            }
            simplified.push_back(out_waypoints[furthest]);
            anchor = furthest;
        }
        out_waypoints = std::move(simplified);
    }
}

} // namespace

Result<NavPath> NavPathfinder::find_path(const NavMesh& mesh,
                                         Vec3 start,
                                         Vec3 goal,
                                         const NavQueryFilter& filter) {
    if (!mesh.is_built()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "NavPathfinder::find_path called on unbuilt NavMesh"));
    }

    NavPath result{};
    const Vec3 nav_off = mesh.query_origin_offset();
    const NavPolyPoint start_pt = mesh.find_nearest_poly_navspace(start + nav_off, filter.search_extents);
    const NavPolyPoint goal_pt = mesh.find_nearest_poly_navspace(goal + nav_off, filter.search_extents);
    if (!start_pt.valid || !goal_pt.valid) {
        return result; // Unreachable (complete = false, empty waypoints)
    }

    const NavPoly* start_poly = mesh.get_poly(start_pt.ref);
    const NavPoly* goal_poly = mesh.get_poly(goal_pt.ref);
    if (!start_poly || !goal_poly || !filter.passes(start_poly->flags) || !filter.passes(goal_poly->flags)) {
        return result;
    }

    // Trivial same-polygon path
    if (start_pt.ref == goal_pt.ref) {
        result.complete = true;
        result.corridor.push_back(start_pt.ref);
        NavWaypoint wp0{};
        wp0.position = start_pt.point - nav_off;
        wp0.poly = start_pt.ref;
        result.waypoints.push_back(wp0);
        if (length_sq(goal_pt.point - start_pt.point) > 1e-6f) {
            NavWaypoint wp1{};
            wp1.position = goal_pt.point - nav_off;
            wp1.poly = goal_pt.ref;
            result.waypoints.push_back(wp1);
            result.total_length = length(goal_pt.point - start_pt.point);
        }
        return result;
    }

    // Admissible heuristic scale (minimum non-zero area/link multiplier <= 1.0)
    float min_cost_scale = 1.0f;
    for (float c : filter.area_costs) {
        if (c > 0.0f && c < min_cost_scale) {
            min_cost_scale = c;
        }
    }
    if (filter.allow_off_mesh_links) {
        for (const OffMeshLink& link : mesh.off_mesh_links()) {
            if (link.enabled && link.cost_multiplier > 0.0f && link.cost_multiplier < min_cost_scale) {
                min_cost_scale = link.cost_multiplier;
            }
        }
    }

    // Pre-index enabled off-mesh links by start/end polygon for fast expansion
    struct LinkEdge {
        NavPolyRef dst_poly = kInvalidNavPoly;
        uint32_t link_id = kInvalidOffMeshLink;
        Vec3 from_pos{0.0f, 0.0f, 0.0f};
        Vec3 to_pos{0.0f, 0.0f, 0.0f};
        float cost_mul = 1.0f;
        uint8_t area = kNavAreaWalkable;
        uint32_t flags = kNavFlagWalkable;
    };
    std::unordered_map<NavPolyRef, std::vector<LinkEdge>> link_adj;
    if (filter.allow_off_mesh_links) {
        for (const OffMeshLink& l : mesh.off_mesh_links()) {
            if (!l.enabled || l.start_poly == kInvalidNavPoly || l.end_poly == kInvalidNavPoly) continue;
            if (!filter.passes(l.flags)) continue;
            link_adj[l.start_poly].push_back(LinkEdge{
                l.end_poly, l.id, l.start, l.end, l.cost_multiplier, l.area, l.flags
            });
            if (l.bidirectional) {
                link_adj[l.end_poly].push_back(LinkEdge{
                    l.start_poly, l.id, l.end, l.start, l.cost_multiplier, l.area, l.flags
                });
            }
        }
    }

    std::unordered_map<NavPolyRef, AStarNode> nodes;
    std::priority_queue<OpenEntry, std::vector<OpenEntry>, std::greater<OpenEntry>> open;

    AStarNode root{};
    root.poly = start_pt.ref;
    root.entry_pos = start_pt.point;
    root.g_cost = 0.0f;
    root.f_cost = length(goal_pt.point - start_pt.point) * min_cost_scale;
    nodes.emplace(start_pt.ref, root);
    open.push(OpenEntry{root.f_cost, start_pt.ref});

    NavPolyRef best_partial_poly = start_pt.ref;
    float best_partial_dist = length(goal_pt.point - start_pt.point);
    bool reached_goal = false;
    uint32_t expanded = 0u;

    while (!open.empty() && expanded < filter.max_nodes_expanded) {
        const OpenEntry top = open.top();
        open.pop();

        auto it = nodes.find(top.poly);
        if (it == nodes.end() || it->second.closed) continue;
        if (top.f_cost > it->second.f_cost + 1e-5f) continue;

        it->second.closed = true;
        ++expanded;

        if (top.poly == goal_pt.ref) {
            reached_goal = true;
            break;
        }

        const Vec3 cur_pos = it->second.entry_pos;
        const float cur_g = it->second.g_cost;
        const float dist_to_goal = length(goal_pt.point - cur_pos);
        if (dist_to_goal < best_partial_dist) {
            best_partial_dist = dist_to_goal;
            best_partial_poly = top.poly;
        }

        const NavPoly* cur_poly = mesh.get_poly(top.poly);
        if (!cur_poly) continue;

        // 1. Expand polygon adjacency portals
        for (const NavPortalEdge& pe : cur_poly->portals) {
            const NavPoly* nb_poly = mesh.get_poly(pe.neighbor);
            if (!nb_poly || !filter.passes(nb_poly->flags)) continue;

            const Vec3 cross_pt = portal_crossing_point(pe.left, pe.right, cur_pos, goal_pt.point);
            const float edge_len = length(cross_pt - cur_pos);
            const float step_cost = edge_len * filter.area_cost(nb_poly->area);
            const float new_g = cur_g + step_cost;

            auto& nb_node = nodes[pe.neighbor];
            if (nb_node.closed || new_g >= nb_node.g_cost - 1e-6f) continue;

            nb_node.poly = pe.neighbor;
            nb_node.parent = top.poly;
            nb_node.entry_pos = cross_pt;
            nb_node.via_off_mesh_link = kInvalidOffMeshLink;
            nb_node.g_cost = new_g;
            nb_node.f_cost = new_g + length(goal_pt.point - cross_pt) * min_cost_scale;
            open.push(OpenEntry{nb_node.f_cost, pe.neighbor});
        }

        // 2. Expand off-mesh links originating at this polygon
        if (const auto lit = link_adj.find(top.poly); lit != link_adj.end()) {
            for (const LinkEdge& le : lit->second) {
                const NavPoly* nb_poly = mesh.get_poly(le.dst_poly);
                if (!nb_poly || !filter.passes(nb_poly->flags)) continue;

                const float approach_cost = length(le.from_pos - cur_pos) * filter.area_cost(cur_poly->area);
                const float jump_cost = length(le.to_pos - le.from_pos) * le.cost_mul * filter.area_cost(le.area);
                const float new_g = cur_g + approach_cost + jump_cost;

                auto& nb_node = nodes[le.dst_poly];
                if (nb_node.closed || new_g >= nb_node.g_cost - 1e-6f) continue;

                nb_node.poly = le.dst_poly;
                nb_node.parent = top.poly;
                nb_node.entry_pos = le.to_pos;
                nb_node.via_off_mesh_link = le.link_id;
                nb_node.link_start = le.from_pos;
                nb_node.link_end = le.to_pos;
                nb_node.g_cost = new_g;
                nb_node.f_cost = new_g + length(goal_pt.point - le.to_pos) * min_cost_scale;
                open.push(OpenEntry{nb_node.f_cost, le.dst_poly});
            }
        }
    }

    if (!reached_goal && !filter.allow_partial_path) {
        return result; // Unreachable
    }

    const NavPolyRef end_poly_ref = reached_goal ? goal_pt.ref : best_partial_poly;
    Vec3 final_goal_pos = goal_pt.point;
    if (!reached_goal) {
        if (const NavPoly* p = mesh.get_poly(end_poly_ref)) {
            final_goal_pos = p->closest_point(goal_pt.point);
        }
    }

    // Reconstruct corridor in forward order
    struct CorridorStep {
        NavPolyRef poly = kInvalidNavPoly;
        uint32_t via_link = kInvalidOffMeshLink;
        Vec3 link_start{0.0f, 0.0f, 0.0f};
        Vec3 link_end{0.0f, 0.0f, 0.0f};
    };
    std::vector<CorridorStep> steps;
    NavPolyRef cur = end_poly_ref;
    while (cur != kInvalidNavPoly) {
        const auto it = nodes.find(cur);
        if (it == nodes.end()) break;
        steps.push_back(CorridorStep{
            it->second.poly,
            it->second.via_off_mesh_link,
            it->second.link_start,
            it->second.link_end
        });
        cur = it->second.parent;
    }
    std::reverse(steps.begin(), steps.end());

    result.complete = reached_goal;
    result.partial = !reached_goal;
    result.corridor.reserve(steps.size());
    for (const CorridorStep& st : steps) {
        result.corridor.push_back(st.poly);
    }

    // String-pull each contiguous ground segment between off-mesh links using Simple Stupid Funnel
    Vec3 seg_start = start_pt.point;
    size_t seg_begin = 0u;
    for (size_t idx = 1u; idx <= steps.size(); ++idx) {
        const bool is_end = (idx == steps.size());
        const bool is_link = (!is_end && steps[idx].via_link != kInvalidOffMeshLink);
        if (!is_end && !is_link) continue;

        const Vec3 seg_end = is_link ? steps[idx].link_start : final_goal_pos;
        const size_t seg_last = idx - 1u;

        std::vector<PortalPair> portals;
        portals.push_back(PortalPair{seg_start, seg_start, steps[seg_begin].poly});
        for (size_t k = seg_begin; k < seg_last; ++k) {
            const NavPoly* pa = mesh.get_poly(steps[k].poly);
            if (!pa) continue;
            for (const NavPortalEdge& pe : pa->portals) {
                if (pe.neighbor == steps[k + 1u].poly) {
                    portals.push_back(PortalPair{pe.left, pe.right, steps[k + 1u].poly});
                    break;
                }
            }
        }
        portals.push_back(PortalPair{seg_end, seg_end, steps[seg_last].poly});

        detail::NavVector<NavWaypoint> seg_waypoints;
        run_funnel_segment(mesh, portals, filter, seg_waypoints);
        for (const NavWaypoint& swp : seg_waypoints) {
            if (!result.waypoints.empty() && length_sq(result.waypoints.back().position - swp.position) < 1e-6f) {
                continue;
            }
            result.waypoints.push_back(swp);
        }

        if (is_link) {
            if (!result.waypoints.empty()) {
                result.waypoints.back().is_off_mesh_start = true;
                result.waypoints.back().off_mesh_link_id = steps[idx].via_link;
            }
            NavWaypoint wp_end{};
            wp_end.position = steps[idx].link_end;
            wp_end.poly = steps[idx].poly;
            wp_end.off_mesh_link_id = steps[idx].via_link;
            wp_end.is_off_mesh_end = true;
            result.waypoints.push_back(wp_end);

            seg_start = steps[idx].link_end;
            seg_begin = idx;
        }
    }

    // Convert nav-space waypoints back to caller's floating-origin local space
    if (nav_off.x != 0.0f || nav_off.y != 0.0f || nav_off.z != 0.0f) {
        for (NavWaypoint& wp : result.waypoints) {
            wp.position -= nav_off;
        }
    }

    // Compute total 3D waypoint path length
    float total_len = 0.0f;
    for (size_t i = 1u; i < result.waypoints.size(); ++i) {
        total_len += length(result.waypoints[i].position - result.waypoints[i - 1u].position);
    }
    result.total_length = total_len;
    return result;
}

} // namespace stratum::nav
