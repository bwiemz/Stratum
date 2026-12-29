#pragma once

#include "stratum/animation/ik.hpp"
#include "stratum/animation/inertializer.hpp"
#include "stratum/animation/motion_matching.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace stratum::animation {

// Decoupled world-space raycast result & callback (keeps stratum_animation_core free of stratum_physics).
struct IkRaycastHit {
    bool hit = false;
    Vec3 point = Vec3::zero();
    Vec3 normal = Vec3(0.0f, 1.0f, 0.0f);
    float distance = 0.0f;
};

using IkRaycastFn = std::function<IkRaycastHit(Vec3 origin, Vec3 dir, float max_dist)>;

// --- 1. Full-Body Foot Placement Solver ---

struct FootPlacementConfig {
    bool enabled = false;
    uint32_t pelvis_joint = kInvalidJointIndex;
    uint32_t left_hip_joint = kInvalidJointIndex;
    uint32_t left_knee_joint = kInvalidJointIndex;
    uint32_t left_ankle_joint = kInvalidJointIndex;
    uint32_t right_hip_joint = kInvalidJointIndex;
    uint32_t right_knee_joint = kInvalidJointIndex;
    uint32_t right_ankle_joint = kInvalidJointIndex;

    Float3 left_knee_pole_local{0.0f, 0.0f, 1.0f};
    Float3 right_knee_pole_local{0.0f, 0.0f, 1.0f};

    float foot_height_offset = 0.05f;
    float ray_start_height = 0.65f;
    float ray_length = 1.45f;
    float max_step_up = 0.45f;
    float max_step_down = 0.45f;
    float pelvis_half_life_sec = 0.07f;
    float foot_offset_half_life_sec = 0.04f;
    float ankle_align_half_life_sec = 0.05f;
    float max_ankle_pitch_deg = 35.0f;
    float max_ankle_roll_deg = 25.0f;
    float weight = 1.0f;

    [[nodiscard]] constexpr bool operator==(const FootPlacementConfig&) const = default;
};

struct FootPlacementState {
    float pelvis_offset_y = 0.0f;
    float pelvis_offset_vel_y = 0.0f;
    float left_foot_offset_y = 0.0f;
    float left_foot_vel_y = 0.0f;
    float right_foot_offset_y = 0.0f;
    float right_foot_vel_y = 0.0f;
    Float3 left_ground_normal{0.0f, 1.0f, 0.0f};
    Float3 right_ground_normal{0.0f, 1.0f, 0.0f};
    float left_ankle_pitch_rad = 0.0f;
    float left_ankle_pitch_vel = 0.0f;
    float left_ankle_roll_rad = 0.0f;
    float left_ankle_roll_vel = 0.0f;
    float right_ankle_pitch_rad = 0.0f;
    float right_ankle_pitch_vel = 0.0f;
    float right_ankle_roll_rad = 0.0f;
    float right_ankle_roll_vel = 0.0f;
    bool left_grounded = false;
    bool right_grounded = false;

    void reset() noexcept { *this = FootPlacementState{}; }
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;
    [[nodiscard]] constexpr bool operator==(const FootPlacementState&) const = default;
};

struct FootPlacementResult {
    bool valid = false;
    bool left_hit = false;
    bool right_hit = false;
    float pelvis_offset_y = 0.0f;
    float left_foot_offset_y = 0.0f;
    float right_foot_offset_y = 0.0f;
    float left_ankle_pitch_deg = 0.0f;
    float left_ankle_roll_deg = 0.0f;
    float right_ankle_pitch_deg = 0.0f;
    float right_ankle_roll_deg = 0.0f;
    TwoBoneIkResult left_leg_ik{};
    TwoBoneIkResult right_leg_ik{};
};

class FootPlacementSolver {
public:
    // Solves pelvis drop, raycasted left/right foot TwoBoneIK (optionally fused with FootLockSolver),
    // and ground-normal ankle pitch/roll alignment within anatomical limits.
    // When `dt == 0.0f`, applies current damped state directly without advancing springs (for save restore).
    [[nodiscard]] static FootPlacementResult solve(const Skeleton& skel,
                                                   std::span<PoseTrs> local_pose,
                                                   const Mat4& entity_world_matrix,
                                                   const FootPlacementConfig& config,
                                                   FootPlacementState& state,
                                                   const IkRaycastFn& raycast,
                                                   float dt,
                                                   const FootLockSolver* foot_lock = nullptr);
};

// --- 2. Distributed Look-At / Aim-IK Solver ---

struct AimIkConfig {
    bool enabled = false;
    std::vector<uint32_t> chain_joints; // ordered parent -> ... -> head/aim bone
    std::vector<float> bone_weights;    // per-bone distribution weights (normalized automatically)
    Float3 local_aim_axis{0.0f, 0.0f, 1.0f};
    Float3 local_up_axis{0.0f, 1.0f, 0.0f};
    Float3 target_world_pos{0.0f, 0.0f, 0.0f};
    float max_yaw_deg = 75.0f;
    float max_pitch_deg = 45.0f;
    float deadzone_deg = 2.0f;
    float behind_fade_start_deg = 135.0f;
    float behind_fade_end_deg = 175.0f;
    float half_life_sec = 0.08f;
    float weight = 1.0f;

    [[nodiscard]] bool operator==(const AimIkConfig&) const = default;
};

struct AimIkState {
    float current_yaw_rad = 0.0f;
    float yaw_vel_rad = 0.0f;
    float current_pitch_rad = 0.0f;
    float pitch_vel_rad = 0.0f;
    float effective_weight = 0.0f;

    void reset() noexcept { *this = AimIkState{}; }
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;
    [[nodiscard]] constexpr bool operator==(const AimIkState&) const = default;
};

struct AimIkResult {
    bool valid = false;
    bool in_deadzone = false;
    bool clamped = false;
    float applied_yaw_deg = 0.0f;
    float applied_pitch_deg = 0.0f;
    float effective_weight = 0.0f;
};

class AimLookAtSolver {
public:
    // Distributes smoothed, clamped yaw/pitch aim rotation across `config.chain_joints`.
    // When `dt == 0.0f`, applies current smoothed angles without advancing springs.
    [[nodiscard]] static AimIkResult solve(const Skeleton& skel,
                                           std::span<PoseTrs> local_pose,
                                           const Mat4& entity_world_matrix,
                                           const AimIkConfig& config,
                                           AimIkState& state,
                                           float dt);
};

// --- 3. Hand Contact / Weapon & Ledge Lock Solver ---

struct HandIkConfig {
    bool enabled = false;
    uint32_t shoulder_joint = kInvalidJointIndex;
    uint32_t elbow_joint = kInvalidJointIndex;
    uint32_t wrist_joint = kInvalidJointIndex;
    uint32_t clavicle_joint = kInvalidJointIndex; // optional pre-pull
    Float3 target_world_pos{0.0f, 0.0f, 0.0f};
    Quat target_world_rot{Quat::identity()};
    bool align_wrist_rotation = true;
    Float3 elbow_pole_local{0.0f, -0.35f, -1.0f};
    ecs::Entity target_entity = ecs::Entity::null();
    Float3 target_socket_local_pos{0.0f, 0.0f, 0.0f};
    Quat target_socket_local_rot{Quat::identity()};
    float max_reach_ratio = 0.985f;
    float engage_blend_sec = 0.14f;
    float release_blend_sec = 0.14f;
    bool engage = false;
    float weight = 1.0f;

    [[nodiscard]] constexpr bool operator==(const HandIkConfig&) const = default;
};

struct HandIkState {
    float blend_alpha = 0.0f; // linear [0, 1] parameter fed into C1 smoothstep
    Float3 last_resolved_world_pos{0.0f, 0.0f, 0.0f};
    Quat last_resolved_world_rot{Quat::identity()};
    float last_final_error = 0.0f;
    bool clamped = false;

    void reset() noexcept { *this = HandIkState{}; }
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;
    [[nodiscard]] constexpr bool operator==(const HandIkState&) const = default;
};

struct HandIkResult {
    bool valid = false;
    bool clamped = false;
    float effective_weight = 0.0f;
    float final_error = 0.0f;
    Vec3 resolved_world_pos = Vec3::zero();
    Vec3 solved_world_pos = Vec3::zero();
};

class HandContactSolver {
public:
    // Locks hand effector position and optional wrist orientation to a static world pose or
    // dynamic target entity socket, with reach clamping, optional clavicle pre-pull, and C1 engage/release.
    // When `dt == 0.0f`, applies current `state.blend_alpha` without advancing engage/release ramp.
    [[nodiscard]] static HandIkResult solve(const Skeleton& skel,
                                            std::span<PoseTrs> local_pose,
                                            const Mat4& entity_world_matrix,
                                            const HandIkConfig& config,
                                            HandIkState& state,
                                            float dt,
                                            const ecs::World* world = nullptr);
};

} // namespace stratum::animation
