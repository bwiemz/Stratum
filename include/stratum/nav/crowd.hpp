#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/nav/pathfinder.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/physics_world.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace stratum::nav {

using CrowdAgentHandle = uint32_t;
inline constexpr CrowdAgentHandle kInvalidCrowdAgent = UINT32_MAX;

enum class CrowdAgentState : uint8_t {
    Idle = 0,
    Moving = 1,
    Arrived = 2,
    OffMesh = 3,
    Blocked = 4
};

struct CrowdAgentParams {
    float radius = 0.35f;
    float height = 1.8f;
    float max_speed = 3.5f;
    float max_acceleration = 14.0f;
    float avoidance_horizon = 2.2f;
    float separation_weight = 2.5f;
    float arrival_tolerance = 0.25f;
    bool auto_replan = true;
    NavQueryFilter filter{};
};

struct CrowdAgent {
    CrowdAgentHandle handle = kInvalidCrowdAgent;
    ecs::Entity entity = ecs::Entity::null();
    CrowdAgentParams params{};
    CrowdAgentState state = CrowdAgentState::Idle;

    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 velocity{0.0f, 0.0f, 0.0f};
    Vec3 desired_velocity{0.0f, 0.0f, 0.0f};
    Vec3 target{0.0f, 0.0f, 0.0f};
    bool has_target = false;
    bool active = false;

    NavPolyRef current_poly = kInvalidNavPoly;
    NavPath path{};
    size_t waypoint_index = 0u;
    uint64_t last_nav_version = 0ULL;
    uint32_t replan_count = 0u;
};

struct AgentControllerBinding {
    CrowdAgentHandle agent = kInvalidCrowdAgent;
    physics::CharacterController* controller = nullptr;
    ecs::Entity entity = ecs::Entity::null();
};

// Multi-agent crowd manager with corridor following, automatic dynamic-obstacle replanning,
// deterministic reciprocal velocity-obstacle (RVO) local avoidance, and Rank 7 CharacterController integration.
class CrowdManager {
public:
    CrowdManager() = default;
    ~CrowdManager() = default;

    void clear() noexcept;
    void rebase_origin(Vec3 local_shift) noexcept;
    void init(const NavMesh* navmesh, uint32_t max_agents = 128u);
    void set_navmesh(const NavMesh* navmesh) noexcept { navmesh_ = navmesh; }
    [[nodiscard]] const NavMesh* navmesh() const noexcept { return navmesh_; }

    [[nodiscard]] Result<CrowdAgentHandle> add_agent(Vec3 position,
                                                     const CrowdAgentParams& params = {},
                                                     ecs::Entity entity = ecs::Entity::null());
    [[nodiscard]] Status remove_agent(CrowdAgentHandle handle);

    [[nodiscard]] Status set_agent_target(CrowdAgentHandle handle, Vec3 target);
    void clear_agent_target(CrowdAgentHandle handle) noexcept;
    void set_agent_position(CrowdAgentHandle handle, Vec3 position) noexcept;
    void set_agent_velocity(CrowdAgentHandle handle, Vec3 velocity) noexcept;

    // Computes avoidance-steered velocities and advances crowd agents directly on the NavMesh.
    void update(float dt);

    // Computes avoidance-steered desired velocities WITHOUT moving agent positions (for external physics stepping).
    void compute_steering(float dt);

    // Drives Rank 7 CharacterControllers using crowd-steered velocities, feeds resulting positions
    // back into CrowdManager, and syncs ECS Transform + CharacterControllerComponent if `world != nullptr`.
    void step_character_controllers(float dt,
                                    physics::PhysicsWorld& physics,
                                    std::span<AgentControllerBinding> bindings,
                                    ecs::World* world = nullptr,
                                    float gravity_y = -9.81f);

    // Copies active agent positions into ECS TransformComponent for agents bound to entities.
    void sync_to_ecs(ecs::World& world) const noexcept;

    [[nodiscard]] const CrowdAgent* get_agent(CrowdAgentHandle handle) const noexcept;
    [[nodiscard]] CrowdAgent* get_agent_mut(CrowdAgentHandle handle) noexcept;
    [[nodiscard]] uint32_t active_agent_count() const noexcept;
    [[nodiscard]] uint32_t max_agents() const noexcept { return max_agents_; }

    // Minimum center-to-center distance minus combined radii across all active agent pairs
    // (values >= 0.0 indicate zero overlap). Returns +inf if fewer than 2 active agents.
    [[nodiscard]] float min_pairwise_clearance() const noexcept;

    // Deterministic FNV-1a state hash across all active crowd agents and their paths.
    // When `world` is provided, agents are sorted & hashed by persistent ID / name instead of raw handles.
    [[nodiscard]] uint64_t compute_state_hash(const ecs::World* world = nullptr) const noexcept;

    struct WaypointSnapshot {
        Float3 position{0.0f, 0.0f, 0.0f};
        NavPolyRef poly_ref = kInvalidNavPoly;
        uint8_t off_mesh_flags = 0u; // bit 0: start, bit 1: end
    };

    struct AgentSnapshot {
        CrowdAgentHandle handle = kInvalidCrowdAgent;
        ecs::Entity entity = ecs::Entity::null();
        uint64_t pid_hi = 0ULL;
        uint64_t pid_lo = 0ULL;
        std::string entity_name;
        CrowdAgentParams params{};
        CrowdAgentState state = CrowdAgentState::Idle;
        Float3 position{0.0f, 0.0f, 0.0f};
        Float3 velocity{0.0f, 0.0f, 0.0f};
        Float3 desired_velocity{0.0f, 0.0f, 0.0f};
        Float3 target{0.0f, 0.0f, 0.0f};
        bool has_target = false;
        NavPolyRef current_poly = kInvalidNavPoly;
        std::vector<WaypointSnapshot> waypoints;
        std::vector<NavPolyRef> poly_corridor;
        float path_total_length = 0.0f;
        bool path_partial = false;
        bool path_valid = false;
        size_t waypoint_index = 0u;
        uint64_t last_nav_version = 0ULL;
        uint32_t replan_count = 0u;
    };

    struct SystemSnapshot {
        uint32_t max_agents = 128u;
        std::vector<AgentSnapshot> agents;
    };

    [[nodiscard]] SystemSnapshot capture_snapshot(const ecs::World* world = nullptr) const;
    void restore_snapshot(const SystemSnapshot& snap, const ecs::World* world = nullptr);

private:
    [[nodiscard]] bool replan_agent(CrowdAgent& agent);
    [[nodiscard]] Vec3 compute_preferred_velocity(CrowdAgent& agent);
    [[nodiscard]] Vec3 compute_rvo_velocity(size_t agent_idx, Vec3 preferred_vel) const noexcept;
    void resolve_pairwise_overlaps() noexcept;
    void clamp_agent_to_navmesh(CrowdAgent& agent) const noexcept;

    const NavMesh* navmesh_ = nullptr;
    uint32_t max_agents_ = 128u;
    detail::NavVector<CrowdAgent> agents_;
};

} // namespace stratum::nav
