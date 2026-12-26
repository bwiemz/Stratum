#pragma once

#include "stratum/core/math.hpp"
#include "stratum/physics/queries.hpp"

#include <cstdint>

namespace stratum::physics {

using JointHandle = uint32_t;
inline constexpr JointHandle kInvalidJoint = UINT32_MAX;

enum class JointType : uint8_t {
    Fixed = 0,
    Distance = 1,
    Hinge = 2,
    BallSocket = 3,
    Slider = 4
};

struct JointDesc {
    JointType type = JointType::Fixed;
    BodyHandle body_a = kInvalidBody;
    // Optional second body; kInvalidBody anchors body_a directly to static world space.
    BodyHandle body_b = kInvalidBody;

    Vec3 local_anchor_a{0.0f, 0.0f, 0.0f};
    // Local anchor on body_b, or world-space anchor when body_b == kInvalidBody.
    Vec3 local_anchor_b{0.0f, 0.0f, 0.0f};

    // Primary axis for Hinge (rotation) or Slider (translation) in local spaces.
    Vec3 local_axis_a{0.0f, 1.0f, 0.0f};
    Vec3 local_axis_b{0.0f, 1.0f, 0.0f};

    // Target relative rotation q_ref = inv(rot_a0) * rot_b0 for Fixed/Hinge/Slider.
    // When use_current_relative_rotation is true, computed automatically at create_joint().
    Quat reference_rotation{Quat::identity()};
    bool use_current_relative_rotation = true;

    // Distance joint rest length; if < 0, auto-computed from initial world anchor separation.
    float rest_length = -1.0f;
    float min_distance = 0.0f;
    float max_distance = 0.0f;

    // Limits (radians for Hinge, meters for Slider, min/max distance for Distance).
    bool enable_limits = false;
    float lower_limit = 0.0f;
    float upper_limit = 0.0f;

    // Motor (rad/s for Hinge, m/s for Slider).
    bool enable_motor = false;
    float motor_target_velocity = 0.0f;
    float max_motor_force = 0.0f;

    // Softness compliance (m/N or rad/(N*m); 0 = rigid) and velocity damping.
    float compliance = 0.0f;
    float damping = 0.0f;

    // Maximum allowed constraint reaction force/torque before the joint breaks (<= 0: unbreakable).
    float break_force = 0.0f;

    // Whether the two joined bodies collide with each other.
    bool collide_connected = false;
};

} // namespace stratum::physics
