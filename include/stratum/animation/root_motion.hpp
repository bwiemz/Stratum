#pragma once

#include "stratum/animation/clip.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/core/math.hpp"

#include <cstdint>
#include <span>

namespace stratum::animation {

struct RootMotionDelta {
    Vec3 delta_pos = Vec3::zero();
    Quat delta_rot = Quat::identity();

    [[nodiscard]] static RootMotionDelta identity() noexcept { return {}; }
};

struct RootMotionConfig {
    bool enabled = false;
    uint32_t root_joint_index = 0;
    bool extract_xz = true;
    bool extract_y = false;
    bool extract_yaw = true;
    bool zero_extracted_in_pose = true;
};

// Projects quaternion rotation onto the world/model +Y yaw axis (twist component around +Y).
[[nodiscard]] Quat extract_yaw_quat(Quat q) noexcept;

// Extracts exact per-tick root motion delta from a clip over (prev_time -> curr_time),
// handling looping wrap-around (and multi-loop dt) cleanly without backward jump spikes.
[[nodiscard]] RootMotionDelta extract_clip_root_motion(const AnimationClip& clip,
                                                       const Skeleton& skel,
                                                       float prev_time,
                                                       float curr_time,
                                                       bool looping,
                                                       const RootMotionConfig& config) noexcept;

// Zeroes extracted root XZ/Y/yaw channels from local_pose relative to rest pose so
// the mesh does not double-move once root motion is applied to the entity/CharacterController.
void strip_root_motion_from_pose(std::span<PoseTrs> local_pose,
                                 const Skeleton& skel,
                                 const RootMotionConfig& config) noexcept;

// Composes two sequential root motion deltas (a followed by b).
[[nodiscard]] RootMotionDelta compose_root_motion(const RootMotionDelta& a,
                                                  const RootMotionDelta& b) noexcept;

// Blends two root motion deltas by alpha in [0, 1].
[[nodiscard]] RootMotionDelta blend_root_motion(const RootMotionDelta& a,
                                                const RootMotionDelta& b,
                                                float alpha) noexcept;

// Converts a local-space RootMotionDelta into a world-space linear velocity suitable for
// feeding directly into CharacterController::move(physics, vel, fixed_dt), and returns
// the updated world-space entity rotation.
[[nodiscard]] Vec3 compute_root_motion_world_velocity(const RootMotionDelta& delta,
                                                      Quat entity_world_rot,
                                                      float dt) noexcept;

[[nodiscard]] Quat apply_root_motion_rotation(Quat entity_world_rot,
                                              const RootMotionDelta& delta) noexcept;

} // namespace stratum::animation
