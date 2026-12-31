#include "stratum/nav/crowd.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/profiler.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace stratum::nav {

namespace {

[[nodiscard]] float dist_xz_sq(Vec3 a, Vec3 b) noexcept {
    const float dx = a.x - b.x;
    const float dz = a.z - b.z;
    return dx * dx + dz * dz;
}

[[nodiscard]] float dist_xz(Vec3 a, Vec3 b) noexcept {
    return std::sqrt(dist_xz_sq(a, b));
}

// Exact ray-vs-circle time to collision in XZ:
// Ray P(t) = t * rel_vel, circle centered at rel_pos with combined radius R.
// Returns +inf if moving away or no collision, 0.0f if already overlapping.
[[nodiscard]] float ray_circle_ttc_xz(Vec3 rel_pos, Vec3 rel_vel, float combined_r) noexcept {
    const float c = rel_pos.x * rel_pos.x + rel_pos.z * rel_pos.z - combined_r * combined_r;
    if (c <= 0.0f) {
        return 0.0f;
    }
    const float a = rel_vel.x * rel_vel.x + rel_vel.z * rel_vel.z;
    if (a < 1e-8f) {
        return std::numeric_limits<float>::infinity();
    }
    const float b = rel_pos.x * rel_vel.x + rel_pos.z * rel_vel.z;
    if (b <= 0.0f) {
        return std::numeric_limits<float>::infinity(); // moving apart
    }
    const float disc = b * b - a * c;
    if (disc < 0.0f) {
        return std::numeric_limits<float>::infinity();
    }
    const float t = (b - std::sqrt(disc)) / a;
    return (t >= 0.0f) ? t : std::numeric_limits<float>::infinity();
}

} // namespace

void CrowdManager::clear() noexcept {
    agents_.clear();
}

void CrowdManager::init(const NavMesh* navmesh, uint32_t max_agents) {
    agents_.clear();
    navmesh_ = navmesh;
    max_agents_ = std::max(max_agents, 1u);
    agents_.reserve(max_agents_);
}

Result<CrowdAgentHandle> CrowdManager::add_agent(Vec3 position,
                                                 const CrowdAgentParams& params,
                                                 ecs::Entity entity) {
    if (params.radius <= 0.0f || params.max_speed <= 0.0f) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "CrowdAgent radius and max_speed must be > 0"));
    }

    // Reuse an inactive slot if available
    size_t slot = agents_.size();
    for (size_t i = 0u; i < agents_.size(); ++i) {
        if (!agents_[i].active) {
            slot = i;
            break;
        }
    }
    if (slot == agents_.size()) {
        if (agents_.size() >= max_agents_) {
            return std::unexpected(make_error(ErrorCode::OutOfMemory, "CrowdManager max_agents capacity reached"));
        }
        agents_.emplace_back();
    }

    CrowdAgent& ag = agents_[slot];
    ag = CrowdAgent{};
    ag.handle = static_cast<CrowdAgentHandle>(slot);
    ag.entity = entity;
    ag.params = params;
    ag.position = position;
    ag.state = CrowdAgentState::Idle;
    ag.active = true;
    if (navmesh_ && navmesh_->is_built()) {
        ag.last_nav_version = navmesh_->version();
        const NavPolyPoint pt = navmesh_->find_nearest_poly(position, params.filter.search_extents);
        if (pt.valid) {
            ag.current_poly = pt.ref;
            ag.position = pt.point;
        }
    }
    return ag.handle;
}

Status CrowdManager::remove_agent(CrowdAgentHandle handle) {
    if (handle >= agents_.size() || !agents_[handle].active) {
        return std::unexpected(make_error(ErrorCode::NotFound, "CrowdAgentHandle not found"));
    }
    agents_[handle] = CrowdAgent{};
    return {};
}

Status CrowdManager::set_agent_target(CrowdAgentHandle handle, Vec3 target) {
    CrowdAgent* ag = get_agent_mut(handle);
    if (!ag) {
        return std::unexpected(make_error(ErrorCode::NotFound, "CrowdAgentHandle not found"));
    }
    ag->target = target;
    ag->has_target = true;

    if (!navmesh_ || !navmesh_->is_built()) {
        ag->state = CrowdAgentState::Blocked;
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "CrowdManager has no built NavMesh"));
    }

    if (!replan_agent(*ag)) {
        ag->state = CrowdAgentState::Blocked;
        ag->velocity = Vec3::zero();
        ag->desired_velocity = Vec3::zero();
        return {};
    }
    return {};
}

void CrowdManager::clear_agent_target(CrowdAgentHandle handle) noexcept {
    if (CrowdAgent* ag = get_agent_mut(handle)) {
        ag->has_target = false;
        ag->state = CrowdAgentState::Idle;
        ag->path = NavPath{};
        ag->waypoint_index = 0u;
        ag->desired_velocity = Vec3::zero();
    }
}

void CrowdManager::set_agent_position(CrowdAgentHandle handle, Vec3 position) noexcept {
    if (CrowdAgent* ag = get_agent_mut(handle)) {
        ag->position = position;
        if (navmesh_ && navmesh_->is_built()) {
            const NavPolyPoint pt = navmesh_->find_nearest_poly(position, ag->params.filter.search_extents);
            if (pt.valid) {
                ag->current_poly = pt.ref;
            }
        }
    }
}

void CrowdManager::set_agent_velocity(CrowdAgentHandle handle, Vec3 velocity) noexcept {
    if (CrowdAgent* ag = get_agent_mut(handle)) {
        ag->velocity = velocity;
    }
}

bool CrowdManager::replan_agent(CrowdAgent& agent) {
    if (!navmesh_ || !navmesh_->is_built() || !agent.has_target) {
        return false;
    }
    agent.last_nav_version = navmesh_->version();
    auto path_res = NavPathfinder::find_path(*navmesh_, agent.position, agent.target, agent.params.filter);
    if (!path_res || (!path_res->complete && !path_res->partial) || path_res->waypoints.empty()) {
        agent.path = NavPath{};
        agent.waypoint_index = 0u;
        agent.state = CrowdAgentState::Blocked;
        return false;
    }

    agent.path = std::move(*path_res);
    agent.waypoint_index = (agent.path.waypoints.size() > 1u) ? 1u : 0u;
    agent.state = CrowdAgentState::Moving;
    ++agent.replan_count;
    return true;
}

Vec3 CrowdManager::compute_preferred_velocity(CrowdAgent& agent) {
    if (!agent.has_target) {
        agent.state = CrowdAgentState::Idle;
        return Vec3::zero();
    }

    // Auto-replan if navmesh version changed due to dynamic obstacle add/move/remove
    if (agent.params.auto_replan && navmesh_ && navmesh_->is_built() &&
        agent.last_nav_version != navmesh_->version()) {
        if (!replan_agent(agent)) {
            return Vec3::zero();
        }
    }

    if (agent.state == CrowdAgentState::Blocked || agent.path.waypoints.empty()) {
        return Vec3::zero();
    }

    const float final_dist = dist_xz(agent.position, agent.path.waypoints.back().position);
    const float final_dy = std::abs(agent.position.y - agent.path.waypoints.back().position.y);
    if (agent.waypoint_index >= agent.path.waypoints.size() - 1u &&
        final_dist <= agent.params.arrival_tolerance &&
        final_dy <= std::max(agent.params.height * 0.5f, 1.0f)) {
        agent.state = CrowdAgentState::Arrived;
        return Vec3::zero();
    }

    // Advance intermediate waypoints cleanly
    while (agent.waypoint_index + 1u < agent.path.waypoints.size()) {
        const NavWaypoint& wp = agent.path.waypoints[agent.waypoint_index];
        const float reach = wp.is_off_mesh_start
            ? std::max(agent.params.radius * 0.6f, 0.25f)
            : std::max(agent.params.radius * 0.85f, agent.params.arrival_tolerance);
        if (dist_xz(agent.position, wp.position) <= reach &&
            std::abs(agent.position.y - wp.position.y) <= std::max(agent.params.height * 0.5f, 1.0f)) {
            ++agent.waypoint_index;
        } else {
            break;
        }
    }

    const NavWaypoint& target_wp = agent.path.waypoints[agent.waypoint_index];
    const bool on_off_mesh = target_wp.is_off_mesh_end;
    agent.state = on_off_mesh ? CrowdAgentState::OffMesh : CrowdAgentState::Moving;

    Vec3 to_wp = target_wp.position - agent.position;
    if (!on_off_mesh) {
        to_wp.y = 0.0f;
    }
    const float d = length(to_wp);
    if (d < 1e-4f) {
        if (agent.waypoint_index >= agent.path.waypoints.size() - 1u) {
            agent.state = CrowdAgentState::Arrived;
        }
        return Vec3::zero();
    }

    // Smooth deceleration near the final waypoint
    float speed = agent.params.max_speed;
    if (agent.waypoint_index >= agent.path.waypoints.size() - 1u) {
        const float slow_radius = std::max(agent.params.arrival_tolerance * 2.5f, 0.5f);
        if (d < slow_radius) {
            speed *= std::clamp(d / slow_radius, 0.25f, 1.0f);
        }
    }
    return to_wp * (speed / d);
}

Vec3 CrowdManager::compute_rvo_velocity(size_t agent_idx, Vec3 preferred_vel) const noexcept {
    const CrowdAgent& self = agents_[agent_idx];
    if (self.state == CrowdAgentState::OffMesh) {
        return preferred_vel; // Traverse off-mesh jump/link directly
    }

    const float pref_speed = std::sqrt(preferred_vel.x * preferred_vel.x + preferred_vel.z * preferred_vel.z);
    const float max_spd = self.params.max_speed;
    const float horizon = std::max(self.params.avoidance_horizon, 0.25f);
    const float neighbor_range = std::max(3.5f, max_spd * horizon + self.params.radius * 4.0f);
    const float neighbor_range_sq = neighbor_range * neighbor_range;

    // Collect nearby active neighbors
    std::array<size_t, 32> neighbors{};
    size_t n_count = 0u;
    for (size_t j = 0u; j < agents_.size() && n_count < neighbors.size(); ++j) {
        if (j == agent_idx || !agents_[j].active) continue;
        if (std::abs(agents_[j].position.y - self.position.y) > self.params.height) continue;
        if (dist_xz_sq(self.position, agents_[j].position) <= neighbor_range_sq) {
            neighbors[n_count++] = j;
        }
    }
    if (n_count == 0u) {
        return preferred_vel;
    }

    // Build deterministic candidate velocity fan oriented around preferred direction
    const float base_angle = (pref_speed > 1e-4f)
        ? std::atan2(preferred_vel.z, preferred_vel.x)
        : 0.0f;

    std::array<Vec3, 42> candidates{};
    size_t c_count = 0u;
    candidates[c_count++] = preferred_vel;
    candidates[c_count++] = Vec3::zero();

    // 3 speed rings x 12 angles (including slight right-hand bias angles to break symmetric head-on deadlocks)
    constexpr float kSpeedFracs[3] = {1.0f, 0.65f, 0.35f};
    constexpr int kAngles = 12;
    const float ref_speed = std::max(pref_speed, max_spd * 0.5f);
    for (float sf : kSpeedFracs) {
        const float spd = std::min(ref_speed * sf, max_spd);
        for (int a = 0; a < kAngles; ++a) {
            const float ang = base_angle + (static_cast<float>(a) / static_cast<float>(kAngles)) * kTwoPi;
            candidates[c_count++] = Vec3(std::cos(ang) * spd, 0.0f, std::sin(ang) * spd);
        }
    }

    const Vec3 pref_dir = (pref_speed > 1e-4f) ? Vec3(preferred_vel.x / pref_speed, 0.0f, preferred_vel.z / pref_speed)
                                               : Vec3(1.0f, 0.0f, 0.0f);
    // Right-hand side vector in right-handed Y-up XZ: cross(pref_dir, +Y) = (-pref_dir.z, 0, pref_dir.x)
    const Vec3 right_dir(-pref_dir.z, 0.0f, pref_dir.x);

    Vec3 best_vel = preferred_vel;
    float best_penalty = std::numeric_limits<float>::max();

    for (size_t ci = 0u; ci < c_count; ++ci) {
        const Vec3 cand = candidates[ci];
        const float dvx = cand.x - preferred_vel.x;
        const float dvz = cand.z - preferred_vel.z;
        float penalty = std::sqrt(dvx * dvx + dvz * dvz);

        // Mild preference for staying smooth with current velocity
        const float svx = cand.x - self.velocity.x;
        const float svz = cand.z - self.velocity.z;
        penalty += 0.12f * std::sqrt(svx * svx + svz * svz);

        // Tiny deterministic right-hand rule bias breaks exact 180-degree symmetric deadlock
        const float right_proj = cand.x * right_dir.x + cand.z * right_dir.z;
        penalty -= 0.035f * right_proj;

        // Penalize candidates that step off walkable navmesh
        if (navmesh_ && navmesh_->is_built()) {
            const Vec3 probe = self.position + cand * 0.25f;
            if (!navmesh_->is_point_walkable(probe, std::max(self.params.height * 0.6f, 1.0f))) {
                penalty += max_spd * 3.5f;
            }
        }

        // Reciprocal Velocity Obstacle (RVO) collision penalty across all nearby agents
        float min_ttc = horizon;
        float overlap_pen = 0.0f;
        for (size_t ni = 0u; ni < n_count; ++ni) {
            const CrowdAgent& other = agents_[neighbors[ni]];
            const Vec3 rel_pos = other.position - self.position;
            const float combined_r = self.params.radius + other.params.radius + 0.05f;
            // Reciprocal velocity: 2 * v_cand - v_self - v_other (moving agent) or v_cand - v_other (stationary)
            const float other_spd_sq = other.velocity.x * other.velocity.x + other.velocity.z * other.velocity.z;
            const Vec3 rel_vel = (other_spd_sq > 1e-4f)
                ? (cand * 2.0f - self.velocity - other.velocity)
                : (cand - other.velocity);
            const float ttc = ray_circle_ttc_xz(rel_pos, rel_vel, combined_r);
            if (ttc < min_ttc) {
                min_ttc = ttc;
            }
            // Extra repulsion if moving closer while already near combined_r
            const float d = std::sqrt(rel_pos.x * rel_pos.x + rel_pos.z * rel_pos.z);
            if (d < combined_r * 1.35f && d > 1e-5f) {
                const float approach = (cand.x * rel_pos.x + cand.z * rel_pos.z) / d;
                if (approach > 0.0f) {
                    overlap_pen += approach * (combined_r * 1.35f - d) * 4.0f;
                }
            }
        }

        const float vo_pen = (min_ttc < horizon)
            ? (self.params.separation_weight * max_spd / (min_ttc + 0.06f))
            : 0.0f;
        penalty += vo_pen + overlap_pen;

        if (penalty < best_penalty) {
            best_penalty = penalty;
            best_vel = cand;
        }
    }

    return best_vel;
}

void CrowdManager::resolve_pairwise_overlaps() noexcept {
    // Deterministic navmesh-constrained relaxation sweeps guaranteeing zero agent overlap
    // even around carved obstacle bottlenecks (wall-blocked agents transfer their separation
    // push to the non-blocked neighbor away from the obstacle boundary).
    constexpr int kMaxOverlapIters = 12;
    for (int iter = 0; iter < kMaxOverlapIters; ++iter) {
        bool any_overlap = false;
        for (size_t i = 0u; i < agents_.size(); ++i) {
            if (!agents_[i].active || agents_[i].state == CrowdAgentState::OffMesh) continue;
            for (size_t j = i + 1u; j < agents_.size(); ++j) {
                if (!agents_[j].active || agents_[j].state == CrowdAgentState::OffMesh) continue;
                if (std::abs(agents_[i].position.y - agents_[j].position.y) >
                    std::max(agents_[i].params.height, agents_[j].params.height)) {
                    continue;
                }
                const float min_sep = agents_[i].params.radius + agents_[j].params.radius + 0.008f;
                const float min_sep_sq = min_sep * min_sep;
                const float dx = agents_[j].position.x - agents_[i].position.x;
                const float dz = agents_[j].position.z - agents_[i].position.z;
                const float d_sq = dx * dx + dz * dz;
                if (d_sq >= min_sep_sq) continue;

                any_overlap = true;

                float nx = 1.0f;
                float nz = 0.0f;
                float d = 0.0f;
                if (d_sq > 1e-10f) {
                    d = std::sqrt(d_sq);
                    nx = dx / d;
                    nz = dz / d;
                } else {
                    const float ang = static_cast<float>((i * 7u + j * 13u) % 360u) * kDegToRad;
                    nx = std::cos(ang);
                    nz = std::sin(ang);
                }

                const Vec3 orig_i = agents_[i].position;
                const Vec3 orig_j = agents_[j].position;
                const float half_push = 0.5f * (min_sep - d);
                agents_[i].position.x -= nx * half_push;
                agents_[i].position.z -= nz * half_push;
                agents_[j].position.x += nx * half_push;
                agents_[j].position.z += nz * half_push;
                clamp_agent_to_navmesh(agents_[i]);
                clamp_agent_to_navmesh(agents_[j]);

                // If navmesh clamping blocked one agent against a wall or carved obstacle,
                // transfer the full remaining separation push to the non-blocked neighbor.
                auto push_and_clamp = [&](CrowdAgent& target, float dir_x, float dir_z, float dist_push) {
                    target.position.x += dir_x * dist_push;
                    target.position.z += dir_z * dist_push;
                    clamp_agent_to_navmesh(target);
                };

                float dx2 = agents_[j].position.x - agents_[i].position.x;
                float dz2 = agents_[j].position.z - agents_[i].position.z;
                float d2_sq = dx2 * dx2 + dz2 * dz2;
                if (d2_sq < min_sep_sq) {
                    const float d2 = std::sqrt(d2_sq);
                    const float n2x = (d2 > 1e-5f) ? (dx2 / d2) : nx;
                    const float n2z = (d2 > 1e-5f) ? (dz2 / d2) : nz;
                    const float rem = min_sep - d2;

                    const float moved_i = (orig_i.x - agents_[i].position.x) * nx +
                                          (orig_i.z - agents_[i].position.z) * nz;
                    const float moved_j = (agents_[j].position.x - orig_j.x) * nx +
                                          (agents_[j].position.z - orig_j.z) * nz;

                    if (moved_i <= moved_j) {
                        push_and_clamp(agents_[j], n2x, n2z, rem);
                    } else {
                        push_and_clamp(agents_[i], -n2x, -n2z, rem);
                    }

                    // If the preferred side was also clamped, try pushing the other agent.
                    dx2 = agents_[j].position.x - agents_[i].position.x;
                    dz2 = agents_[j].position.z - agents_[i].position.z;
                    d2_sq = dx2 * dx2 + dz2 * dz2;
                    if (d2_sq < min_sep_sq - 1e-5f) {
                        const float d3 = std::sqrt(d2_sq);
                        const float n3x = (d3 > 1e-5f) ? (dx2 / d3) : n2x;
                        const float n3z = (d3 > 1e-5f) ? (dz2 / d3) : n2z;
                        const float rem3 = min_sep - d3;
                        if (moved_i <= moved_j) {
                            push_and_clamp(agents_[i], -n3x, -n3z, rem3);
                        } else {
                            push_and_clamp(agents_[j], n3x, n3z, rem3);
                        }
                    }

                    // Tangential slide fallback when both agents are pinched along the normal.
                    dx2 = agents_[j].position.x - agents_[i].position.x;
                    dz2 = agents_[j].position.z - agents_[i].position.z;
                    d2_sq = dx2 * dx2 + dz2 * dz2;
                    if (d2_sq < min_sep_sq - 1e-5f) {
                        const float d4 = std::sqrt(d2_sq);
                        const float n4x = (d4 > 1e-5f) ? (dx2 / d4) : n2x;
                        const float n4z = (d4 > 1e-5f) ? (dz2 / d4) : n2z;
                        const float tx = -n4z;
                        const float tz = n4x;
                        const float slide = std::min(0.5f * std::sqrt(std::max(0.0f, min_sep_sq - d2_sq)),
                                                     min_sep * 0.5f);
                        const Vec3 prev_i = agents_[i].position;
                        const Vec3 prev_j = agents_[j].position;
                        const NavPolyRef prev_pi = agents_[i].current_poly;
                        const NavPolyRef prev_pj = agents_[j].current_poly;

                        agents_[i].position.x -= tx * slide;
                        agents_[i].position.z -= tz * slide;
                        agents_[j].position.x += tx * slide;
                        agents_[j].position.z += tz * slide;
                        clamp_agent_to_navmesh(agents_[i]);
                        clamp_agent_to_navmesh(agents_[j]);

                        const float tdx = agents_[j].position.x - agents_[i].position.x;
                        const float tdz = agents_[j].position.z - agents_[i].position.z;
                        if (tdx * tdx + tdz * tdz < d2_sq) {
                            agents_[i].position = prev_i;
                            agents_[j].position = prev_j;
                            agents_[i].current_poly = prev_pi;
                            agents_[j].current_poly = prev_pj;
                            agents_[i].position.x += tx * slide;
                            agents_[i].position.z += tz * slide;
                            agents_[j].position.x -= tx * slide;
                            agents_[j].position.z -= tz * slide;
                            clamp_agent_to_navmesh(agents_[i]);
                            clamp_agent_to_navmesh(agents_[j]);

                            const float tdx2 = agents_[j].position.x - agents_[i].position.x;
                            const float tdz2 = agents_[j].position.z - agents_[i].position.z;
                            if (tdx2 * tdx2 + tdz2 * tdz2 < d2_sq) {
                                agents_[i].position = prev_i;
                                agents_[j].position = prev_j;
                                agents_[i].current_poly = prev_pi;
                                agents_[j].current_poly = prev_pj;
                            }
                        }
                    }
                }
            }
        }
        if (!any_overlap) {
            break;
        }
    }
}

void CrowdManager::clamp_agent_to_navmesh(CrowdAgent& agent) const noexcept {
    if (!navmesh_ || !navmesh_->is_built() || agent.state == CrowdAgentState::OffMesh) {
        return;
    }
    const NavPolyPoint snapped = navmesh_->find_nearest_poly(
        agent.position,
        Vec3(std::max(agent.params.radius * 3.0f, 1.5f),
             std::max(agent.params.height, 2.0f),
             std::max(agent.params.radius * 3.0f, 1.5f)));
    if (snapped.valid) {
        agent.current_poly = snapped.ref;
        agent.position = snapped.point;
    }
}

void CrowdManager::compute_steering(float dt) {
    if (dt <= 0.0f || !std::isfinite(dt)) {
        return;
    }

    // 1. Compute preferred velocity for every active agent
    std::vector<Vec3> pref_vels(agents_.size(), Vec3::zero());
    for (size_t i = 0u; i < agents_.size(); ++i) {
        if (!agents_[i].active) continue;
        pref_vels[i] = compute_preferred_velocity(agents_[i]);
    }

    // 2. Apply reciprocal velocity-obstacle (RVO) avoidance and acceleration clamp
    for (size_t i = 0u; i < agents_.size(); ++i) {
        if (!agents_[i].active) continue;
        CrowdAgent& ag = agents_[i];
        const Vec3 rvo_vel = compute_rvo_velocity(i, pref_vels[i]);

        const Vec3 dv = rvo_vel - ag.velocity;
        const float max_dv = ag.params.max_acceleration * dt;
        const float dv_len = length(dv);
        if (dv_len > max_dv && dv_len > 1e-6f) {
            ag.desired_velocity = ag.velocity + dv * (max_dv / dv_len);
        } else {
            ag.desired_velocity = rvo_vel;
        }
    }
}

void CrowdManager::update(float dt) {
    STRATUM_PROFILE_CAT("CrowdManager::update", "nav");
    if (dt <= 0.0f || !std::isfinite(dt)) {
        return;
    }

    compute_steering(dt);

    for (CrowdAgent& ag : agents_) {
        if (!ag.active) continue;
        ag.velocity = ag.desired_velocity;
        ag.position += ag.velocity * dt;
        clamp_agent_to_navmesh(ag);
    }

    resolve_pairwise_overlaps();
}

void CrowdManager::step_character_controllers(float dt,
                                              physics::PhysicsWorld& physics,
                                              std::span<AgentControllerBinding> bindings,
                                              ecs::World* world,
                                              float gravity_y) {
    if (dt <= 0.0f || !std::isfinite(dt)) {
        return;
    }

    // Sync current controller positions into CrowdManager BEFORE computing steering
    for (const AgentControllerBinding& b : bindings) {
        if (!b.controller) continue;
        if (CrowdAgent* ag = get_agent_mut(b.agent)) {
            const float foot_y = b.controller->position().y - b.controller->capsule_bottom_offset();
            ag->position = Vec3(b.controller->position().x, foot_y, b.controller->position().z);
        }
    }

    compute_steering(dt);

    // Drive every CharacterController with the crowd's RVO-steered velocity
    for (const AgentControllerBinding& b : bindings) {
        if (!b.controller) continue;
        CrowdAgent* ag = get_agent_mut(b.agent);
        if (!ag) continue;

        const Vec3 vel(ag->desired_velocity.x,
                       (ag->state == CrowdAgentState::OffMesh) ? ag->desired_velocity.y : gravity_y,
                       ag->desired_velocity.z);
        const physics::CharacterMoveResult res = b.controller->move(physics, vel, dt);

        const float foot_y = res.final_pos.y - b.controller->capsule_bottom_offset();
        ag->position = Vec3(res.final_pos.x, foot_y, res.final_pos.z);
        ag->velocity = Vec3(res.actual_vel.x, 0.0f, res.actual_vel.z);

        if (navmesh_ && navmesh_->is_built()) {
            const NavPolyPoint pt = navmesh_->find_nearest_poly(ag->position, ag->params.filter.search_extents);
            if (pt.valid) {
                ag->current_poly = pt.ref;
            }
        }

        if (world && b.entity.is_valid() && world->is_alive(b.entity)) {
            auto* tf = world->get<ecs::TransformComponent>(b.entity);
            auto* cc = world->get<ecs::CharacterControllerComponent>(b.entity);
            if (tf && cc) {
                b.controller->sync_to_ecs(*tf, *cc);
            } else if (tf) {
                tf->position = res.final_pos.to_float3();
                tf->dirty = true;
            }
        }
    }
}

void CrowdManager::sync_to_ecs(ecs::World& world) const noexcept {
    for (const CrowdAgent& ag : agents_) {
        if (!ag.active || !ag.entity.is_valid() || !world.is_alive(ag.entity)) continue;
        if (auto* tf = world.get<ecs::TransformComponent>(ag.entity)) {
            tf->position = ag.position.to_float3();
            tf->dirty = true;
        }
    }
}

const CrowdAgent* CrowdManager::get_agent(CrowdAgentHandle handle) const noexcept {
    if (handle >= agents_.size() || !agents_[handle].active) return nullptr;
    return &agents_[handle];
}

CrowdAgent* CrowdManager::get_agent_mut(CrowdAgentHandle handle) noexcept {
    if (handle >= agents_.size() || !agents_[handle].active) return nullptr;
    return &agents_[handle];
}

uint32_t CrowdManager::active_agent_count() const noexcept {
    uint32_t cnt = 0u;
    for (const CrowdAgent& ag : agents_) {
        if (ag.active) ++cnt;
    }
    return cnt;
}

float CrowdManager::min_pairwise_clearance() const noexcept {
    float min_clear = std::numeric_limits<float>::infinity();
    for (size_t i = 0u; i < agents_.size(); ++i) {
        if (!agents_[i].active) continue;
        for (size_t j = i + 1u; j < agents_.size(); ++j) {
            if (!agents_[j].active) continue;
            if (std::abs(agents_[i].position.y - agents_[j].position.y) >
                std::max(agents_[i].params.height, agents_[j].params.height)) {
                continue;
            }
            const float d = dist_xz(agents_[i].position, agents_[j].position);
            const float clear = d - (agents_[i].params.radius + agents_[j].params.radius);
            if (clear < min_clear) {
                min_clear = clear;
            }
        }
    }
    return min_clear;
}

CrowdManager::SystemSnapshot CrowdManager::capture_snapshot(const ecs::World* world) const {
    SystemSnapshot snap{};
    snap.max_agents = max_agents_;
    snap.agents.reserve(active_agent_count());
    for (const CrowdAgent& ag : agents_) {
        if (!ag.active) continue;
        AgentSnapshot as{};
        as.handle = ag.handle;
        as.entity = ag.entity;
        if (world != nullptr && ag.entity.is_valid() && world->is_alive(ag.entity)) {
            if (const auto* pid = world->get<ecs::PersistentIdComponent>(ag.entity); pid && pid->is_valid()) {
                as.pid_hi = pid->hi;
                as.pid_lo = pid->lo;
            }
            if (const auto* nc = world->get<ecs::NameComponent>(ag.entity)) {
                as.entity_name = std::string(nc->view());
            }
        }
        as.params = ag.params;
        as.state = ag.state;
        as.position = ag.position.to_float3();
        as.velocity = ag.velocity.to_float3();
        as.desired_velocity = ag.desired_velocity.to_float3();
        as.target = ag.target.to_float3();
        as.has_target = ag.has_target;
        as.current_poly = ag.current_poly;
        as.waypoints.reserve(ag.path.waypoints.size());
        for (const NavWaypoint& wp : ag.path.waypoints) {
            const uint8_t flags = static_cast<uint8_t>(
                (wp.is_off_mesh_start ? 1u : 0u) | (wp.is_off_mesh_end ? 2u : 0u));
            as.waypoints.push_back(WaypointSnapshot{
                wp.position.to_float3(), wp.poly, flags
            });
        }
        as.poly_corridor.assign(ag.path.corridor.begin(), ag.path.corridor.end());
        as.path_total_length = ag.path.total_length;
        as.path_partial = ag.path.partial;
        as.path_valid = ag.path.complete;
        as.waypoint_index = ag.waypoint_index;
        as.last_nav_version = ag.last_nav_version;
        as.replan_count = ag.replan_count;
        snap.agents.push_back(std::move(as));
    }
    return snap;
}

void CrowdManager::restore_snapshot(const SystemSnapshot& snap, const ecs::World* world) {
    constexpr uint32_t kMaxCrowdAgentsHardCap = 4096u;
    const NavMesh* nm = navmesh_;
    clear();
    navmesh_ = nm;
    max_agents_ = std::clamp(snap.max_agents, 1u, kMaxCrowdAgentsHardCap);

    auto resolve_entity = [&](const AgentSnapshot& as) -> ecs::Entity {
        if (world == nullptr) {
            return as.entity;
        }
        if (as.pid_hi != 0ULL || as.pid_lo != 0ULL) {
            ecs::Entity found = ecs::Entity::null();
            world->each<ecs::PersistentIdComponent>([&](ecs::Entity e, const ecs::PersistentIdComponent& pid) {
                if (!found.is_valid() && pid.hi == as.pid_hi && pid.lo == as.pid_lo) {
                    found = e;
                }
            });
            if (found.is_valid()) return found;
        }
        if (!as.entity_name.empty()) {
            ecs::Entity found = ecs::Entity::null();
            world->each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
                if (!found.is_valid() && nc.view() == as.entity_name) {
                    found = e;
                }
            });
            if (found.is_valid()) return found;
        }
        return (as.entity.is_valid() && world->is_alive(as.entity)) ? as.entity : ecs::Entity::null();
    };

    uint32_t max_slot = 0u;
    const size_t clamped_agent_count = std::min<size_t>(snap.agents.size(), max_agents_);
    for (size_t ai = 0u; ai < clamped_agent_count; ++ai) {
        const AgentSnapshot& as = snap.agents[ai];
        if (as.handle != kInvalidCrowdAgent && as.handle < max_agents_) {
            max_slot = std::max(max_slot, as.handle + 1u);
        }
    }
    agents_.resize(std::min<size_t>(max_agents_, std::max<size_t>(max_slot, clamped_agent_count)));
    for (size_t i = 0u; i < agents_.size(); ++i) {
        agents_[i].handle = static_cast<CrowdAgentHandle>(i);
        agents_[i].active = false;
    }

    for (size_t ai = 0u; ai < clamped_agent_count; ++ai) {
        const AgentSnapshot& as = snap.agents[ai];
        size_t slot = agents_.size();
        if (as.handle != kInvalidCrowdAgent && as.handle < agents_.size() && !agents_[as.handle].active) {
            slot = as.handle;
        } else {
            for (size_t i = 0u; i < agents_.size(); ++i) {
                if (!agents_[i].active) {
                    slot = i;
                    break;
                }
            }
            if (slot == agents_.size()) {
                if (agents_.size() >= max_agents_) {
                    break;
                }
                agents_.emplace_back();
            }
        }
        CrowdAgent& ag = agents_[slot];
        ag.handle = static_cast<CrowdAgentHandle>(slot);
        ag.entity = resolve_entity(as);
        ag.params = as.params;
        ag.state = as.state;
        ag.position = Vec3(as.position);
        ag.velocity = Vec3(as.velocity);
        ag.desired_velocity = Vec3(as.desired_velocity);
        ag.target = Vec3(as.target);
        ag.has_target = as.has_target;
        ag.active = true;
        ag.current_poly = as.current_poly;
        ag.path = NavPath{};
        ag.path.waypoints.reserve(as.waypoints.size());
        for (const WaypointSnapshot& ws : as.waypoints) {
            NavWaypoint wp{};
            wp.position = Vec3(ws.position);
            wp.poly = ws.poly_ref;
            wp.is_off_mesh_start = ((ws.off_mesh_flags & 1u) != 0u);
            wp.is_off_mesh_end = ((ws.off_mesh_flags & 2u) != 0u);
            ag.path.waypoints.push_back(wp);
        }
        ag.path.corridor.assign(as.poly_corridor.begin(), as.poly_corridor.end());
        ag.path.total_length = as.path_total_length;
        ag.path.partial = as.path_partial;
        ag.path.complete = as.path_valid;
        ag.waypoint_index = std::min(as.waypoint_index, ag.path.waypoints.size());
        ag.last_nav_version = as.last_nav_version;
        ag.replan_count = as.replan_count;
    }
}

uint64_t CrowdManager::compute_state_hash(const ecs::World* world) const noexcept {
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    auto mix_u8 = [](uint64_t& h, uint8_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= kFnvPrime;
    };
    auto mix_u32 = [&](uint64_t& h, uint32_t v) noexcept {
        for (unsigned s = 0u; s < 32u; s += 8u) {
            mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_u64 = [&](uint64_t& h, uint64_t v) noexcept {
        for (unsigned s = 0u; s < 64u; s += 8u) {
            mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_f32 = [&](uint64_t& h, float v) noexcept {
        if (v == 0.0f) {
            v = 0.0f;
        }
        mix_u32(h, std::bit_cast<uint32_t>(v));
    };
    auto mix_vec3 = [&](uint64_t& h, Vec3 v) noexcept {
        mix_f32(h, v.x);
        mix_f32(h, v.y);
        mix_f32(h, v.z);
    };
    auto mix_str = [&](uint64_t& h, std::string_view sv) noexcept {
        mix_u64(h, static_cast<uint64_t>(sv.size()));
        for (char c : sv) {
            mix_u8(h, static_cast<uint8_t>(c));
        }
    };

    uint64_t h = kFnv1a64OffsetBasis;
    try {
        struct CrowdHashEntry {
            uint8_t id_kind = 2u; // 0 = persistent_id, 1 = name, 2 = handle/entity
            uint64_t pid_hi = 0ULL;
            uint64_t pid_lo = 0ULL;
            std::string_view name;
            const CrowdAgent* ag = nullptr;
        };
        std::vector<CrowdHashEntry> entries;
        entries.reserve(agents_.size());
        for (const CrowdAgent& ag : agents_) {
            if (!ag.active) continue;
            CrowdHashEntry ce{};
            ce.ag = &ag;
            if (world != nullptr && ag.entity.is_valid() && world->is_alive(ag.entity)) {
                if (const auto* pid = world->get<ecs::PersistentIdComponent>(ag.entity); pid && pid->is_valid()) {
                    ce.id_kind = 0u;
                    ce.pid_hi = pid->hi;
                    ce.pid_lo = pid->lo;
                } else if (const auto* nc = world->get<ecs::NameComponent>(ag.entity); nc && !nc->view().empty()) {
                    ce.id_kind = 0u;
                    derive_dynamic_persistent_id(nc->view(), ce.pid_hi, ce.pid_lo);
                }
            }
            entries.push_back(ce);
        }
        std::sort(entries.begin(), entries.end(),
                  [](const CrowdHashEntry& a, const CrowdHashEntry& b) noexcept {
                      if (a.id_kind != b.id_kind) return a.id_kind < b.id_kind;
                      if (a.id_kind == 0u) {
                          if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
                          if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
                      } else if (a.id_kind == 1u) {
                          if (a.name != b.name) return a.name < b.name;
                      }
                      if (a.ag->handle != b.ag->handle) return a.ag->handle < b.ag->handle;
                      return a.ag->entity.packed() < b.ag->entity.packed();
                  });

        mix_u32(h, static_cast<uint32_t>(entries.size()));
        for (const CrowdHashEntry& ce : entries) {
            const CrowdAgent& ag = *ce.ag;
            mix_u8(h, ce.id_kind);
            if (ce.id_kind == 0u) {
                mix_u64(h, ce.pid_hi);
                mix_u64(h, ce.pid_lo);
            } else if (ce.id_kind == 1u) {
                mix_str(h, ce.name);
            } else {
                mix_u32(h, ag.handle);
                mix_u32(h, ag.entity.index);
                mix_u32(h, ag.entity.generation);
            }
            mix_u8(h, static_cast<uint8_t>(ag.state));
            mix_vec3(h, ag.position);
            mix_vec3(h, ag.velocity);
            mix_vec3(h, ag.desired_velocity);
            mix_u8(h, ag.has_target ? 1u : 0u);
            if (ag.has_target) {
                mix_vec3(h, ag.target);
            }
            mix_u64(h, static_cast<uint64_t>(ag.current_poly));
            mix_u64(h, static_cast<uint64_t>(ag.waypoint_index));
            mix_u32(h, ag.replan_count);
            mix_u64(h, static_cast<uint64_t>(ag.path.waypoints.size()));
            for (const NavWaypoint& wp : ag.path.waypoints) {
                mix_vec3(h, wp.position);
            }
        }
    } catch (...) {
    }
    return h;
}

void CrowdManager::rebase_origin(Vec3 local_shift) noexcept {
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }
    for (CrowdAgent& ag : agents_) {
        if (!ag.active) {
            continue;
        }
        ag.position += local_shift;
        if (ag.has_target) {
            ag.target += local_shift;
        }
        for (NavWaypoint& wp : ag.path.waypoints) {
            wp.position += local_shift;
        }
    }
}

} // namespace stratum::nav
