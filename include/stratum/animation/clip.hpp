#pragma once

#include "stratum/animation/skeleton.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace stratum::animation {

enum class TrackInterpolation : uint8_t {
    Linear = 0,
    Step = 1,
    CubicSpline = 2
};

struct KeyframeVec3 {
    float time_sec = 0.0f;
    Float3 value{0.0f, 0.0f, 0.0f};
    Float3 in_tangent{0.0f, 0.0f, 0.0f};
    Float3 out_tangent{0.0f, 0.0f, 0.0f};
};

struct KeyframeQuat {
    float time_sec = 0.0f;
    Quat value{Quat::identity()};
    Quat in_tangent{0.0f, 0.0f, 0.0f, 0.0f};
    Quat out_tangent{0.0f, 0.0f, 0.0f, 0.0f};
};

struct JointTrack {
    uint32_t joint_index = 0;
    TrackInterpolation pos_interp = TrackInterpolation::Linear;
    TrackInterpolation rot_interp = TrackInterpolation::Linear;
    TrackInterpolation scale_interp = TrackInterpolation::Linear;
    std::vector<KeyframeVec3> positions;
    std::vector<KeyframeQuat> rotations;
    std::vector<KeyframeVec3> scales;
};

struct AnimationClip {
    std::string name;
    float duration_sec = 0.0f;
    std::vector<JointTrack> tracks;

    void sort_and_finalize() noexcept;

    // Samples tracks into out_pose. Joints without a track retain their existing values in out_pose.
    void sample_pose(float time_sec, bool looping, std::span<PoseTrs> out_pose) const noexcept;
};

} // namespace stratum::animation
