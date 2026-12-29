#pragma once

#include "stratum/animation/skeleton.hpp"
#include "stratum/core/math.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace stratum::animation {

enum class InertializeMode : uint8_t {
    CriticallyDampedSpring = 0,
    QuinticPolynomial = 1,
};

struct JointVelocity {
    Float3 linear_vel{0.0f, 0.0f, 0.0f};
    Float3 angular_vel{0.0f, 0.0f, 0.0f}; // rotation vector velocity (rad/s)
    Float3 scale_vel{0.0f, 0.0f, 0.0f};

    [[nodiscard]] constexpr bool operator==(const JointVelocity&) const = default;
};

struct InertializerJointOffset {
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 pos_vel{0.0f, 0.0f, 0.0f};
    Float3 rot_vec{0.0f, 0.0f, 0.0f}; // shortest-arc axis * angle (rad)
    Float3 rot_vel{0.0f, 0.0f, 0.0f}; // angular velocity (rad/s)
    Float3 scale{0.0f, 0.0f, 0.0f};
    Float3 scale_vel{0.0f, 0.0f, 0.0f};

    // Initial snapshot values for finite-duration quintic polynomial mode
    Float3 pos_x0{0.0f, 0.0f, 0.0f};
    Float3 pos_v0{0.0f, 0.0f, 0.0f};
    Float3 rot_x0{0.0f, 0.0f, 0.0f};
    Float3 rot_v0{0.0f, 0.0f, 0.0f};
    Float3 scale_x0{0.0f, 0.0f, 0.0f};
    Float3 scale_v0{0.0f, 0.0f, 0.0f};

    [[nodiscard]] constexpr bool operator==(const InertializerJointOffset&) const = default;
};

// Shortest-arc quaternion logarithm: unit Quat -> axis-angle rotation vector (radians).
[[nodiscard]] Vec3 quat_log_rotvec(Quat q) noexcept;

// Quaternion exponential map: axis-angle rotation vector (radians) -> unit Quat.
[[nodiscard]] Quat quat_exp_rotvec(Vec3 rot_vec) noexcept;

// Exact critically-damped spring decay step toward zero (C1-continuous, unconditional stability).
void spring_damper_decay_f32(float& x, float& v, float half_life_sec, float dt) noexcept;
void spring_damper_decay_vec3(Vec3& x, Vec3& v, float half_life_sec, float dt) noexcept;

// Exact critically-damped spring tracking toward a target value `goal` (with optional goal velocity).
void spring_damper_track_f32(float& x, float& v, float goal, float half_life_sec, float dt) noexcept;
void spring_damper_track_vec3(Vec3& x, Vec3& v, Vec3 goal, float half_life_sec, float dt) noexcept;

// Estimates per-joint linear, angular (shortest-arc log-map), and scale velocities from two consecutive poses.
void estimate_pose_velocities(std::span<const PoseTrs> prev_pose,
                              std::span<const PoseTrs> curr_pose,
                              float dt,
                              std::vector<JointVelocity>& out_vel);

// Per-joint O(J) Inertialization / Dead-Blending state.
// Smoothly decays pose and velocity discontinuities across Motion Matching cuts or state transitions
// with zero dual-clip evaluation overhead and exact deterministic snapshot/hash support.
struct InertializerState {
    bool enabled = false;
    InertializeMode mode = InertializeMode::CriticallyDampedSpring;
    float half_life_sec = 0.12f;
    float duration_sec = 0.25f;
    float elapsed_sec = 0.0f;
    bool active = false;
    bool has_prev_pose = false;
    float prev_dt = 1.0f / 60.0f;
    uint32_t cut_count = 0u;

    std::vector<InertializerJointOffset> offsets;
    std::vector<PoseTrs> prev_output_pose;
    std::vector<JointVelocity> prev_output_vel;

    void reset(uint32_t joint_count = 0u);
    void clear_offsets() noexcept;

    // Captures a cut from (prev_pose, prev_vel) -> (new_pose, new_vel) with C1 velocity continuity.
    // Note: pass the *already inertialized* previous output pose & velocity as `prev_pose` / `prev_vel`
    // so rapid back-to-back cuts remain completely pop-free!
    void inertialize_cut(std::span<const PoseTrs> prev_pose,
                         std::span<const JointVelocity> prev_vel,
                         std::span<const PoseTrs> new_pose,
                         std::span<const JointVelocity> new_vel,
                         float cut_half_life_sec = -1.0f);

    // Convenience overload when previous pose & velocity are already tracked via `record_output_pose()`.
    void inertialize_cut_from_history(std::span<const PoseTrs> new_pose,
                                      std::span<const JointVelocity> new_vel,
                                      float cut_half_life_sec = -1.0f);

    // Advances the inertializer offsets by `dt` (seconds) without modifying a pose.
    void advance(float dt) noexcept;

    // Applies the current offsets onto `in_out_pose` in O(J) time (pure read of offsets).
    void apply_offsets(std::span<PoseTrs> in_out_pose) const noexcept;

    // Advances by `dt`, applies offsets to `in_out_pose`, and updates internal pose/velocity history.
    void update_and_apply(float dt, std::span<PoseTrs> in_out_pose);

    // Updates tracked output pose & velocity history (call even when no cut is active so next cut is C1).
    void record_output_pose(std::span<const PoseTrs> output_pose, float dt);

    [[nodiscard]] float max_position_offset_magnitude() const noexcept;
    [[nodiscard]] float max_rotation_offset_rad() const noexcept;
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

    [[nodiscard]] bool operator==(const InertializerState&) const = default;
};

} // namespace stratum::animation
