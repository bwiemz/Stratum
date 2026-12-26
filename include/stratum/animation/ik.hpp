#pragma once

#include "stratum/animation/skeleton.hpp"
#include "stratum/core/math.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace stratum::animation {

struct TwoBoneIkParams {
    uint32_t root_joint = 0; // e.g. shoulder / hip
    uint32_t mid_joint = 0;  // e.g. elbow / knee
    uint32_t end_joint = 0;  // e.g. hand / foot
    Vec3 target_pos = Vec3::zero();             // in skeleton/model space
    Vec3 pole_target = Vec3(0.0f, 0.0f, 1.0f);  // pole hint in skeleton/model space
    bool use_pole_target = true;
    float weight = 1.0f;                        // [0, 1] blend weight
    float max_extension_ratio = 0.999f;         // clamp slightly below full lock to prevent jitter/NaN
};

struct TwoBoneIkResult {
    bool valid = false;
    bool clamped = false;
    float final_error = 0.0f;
    Vec3 end_pos = Vec3::zero();
};

struct FabrikIkParams {
    std::vector<uint32_t> chain_joints; // ordered root -> ... -> effector (>= 2 joints)
    Vec3 target_pos = Vec3::zero();     // in skeleton/model space
    float tolerance = 1e-4f;
    uint32_t max_iterations = 24u;
    float weight = 1.0f;                // [0, 1] blend weight
    // Optional per-joint angular cone limits (degrees) relative to parent bone direction.
    // Values <= 0 or >= 180 leave that joint unconstrained.
    std::vector<float> max_cone_angles_deg;
    float default_max_cone_angle_deg = 180.0f;
};

struct FabrikIkResult {
    bool valid = false;
    bool converged = false;
    uint32_t iterations = 0;
    float final_error = 0.0f;
    Vec3 end_pos = Vec3::zero();
};

// Transforms a world-space point into skeleton/model space given the entity's world matrix.
[[nodiscard]] Vec3 world_to_skeleton_point(const Mat4& entity_world_matrix, Vec3 world_pos) noexcept;

// Analytic 2-bone law-of-cosines IK with pole vector, reach clamp, and NaN-free collinear handling.
// Writes resulting local joint rotations directly into `local_pose`.
[[nodiscard]] TwoBoneIkResult solve_two_bone_ik(const Skeleton& skel,
                                                std::span<PoseTrs> local_pose,
                                                const TwoBoneIkParams& params);

// Iterative multi-bone FABRIK IK with per-joint angular cone limits and exact local rotation writeback.
[[nodiscard]] FabrikIkResult solve_fabrik_ik(const Skeleton& skel,
                                             std::span<PoseTrs> local_pose,
                                             const FabrikIkParams& params);

} // namespace stratum::animation
