#pragma once

#include "stratum/animation/skeleton.hpp"
#include "stratum/ecs/entity.hpp"

#include <cstdint>
#include <functional>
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

struct KeyframeMorphWeights {
    float time_sec = 0.0f;
    std::vector<float> values;
    std::vector<float> in_tangent;
    std::vector<float> out_tangent;
};

struct MorphWeightTrack {
    TrackInterpolation interp = TrackInterpolation::Linear;
    uint32_t target_count = 0;
    std::vector<KeyframeMorphWeights> keys;
};

struct AnimEvent {
    float time_sec = 0.0f;
    std::string name;
    float param = 0.0f;

    bool operator==(const AnimEvent&) const = default;
};

struct FiredAnimEvent {
    ecs::Entity entity = ecs::Entity::null();
    uint32_t clip_index = 0;
    uint32_t layer_index = 0;
    float time_sec = 0.0f;
    float param = 0.0f;
    std::string name;
};

using AnimEventCallback = std::function<void(const FiredAnimEvent&)>;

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
    std::vector<MorphWeightTrack> morph_tracks;
    std::vector<AnimEvent> events;

    void sort_and_finalize() noexcept;

    // Samples tracks into out_pose. Joints without a track retain their existing values in out_pose.
    void sample_pose(float time_sec, bool looping, std::span<PoseTrs> out_pose) const noexcept;

    // Samples a single joint without wrap-around at t == duration_sec (clamped to [0, duration_sec]).
    [[nodiscard]] PoseTrs sample_joint_clamped(uint32_t joint_index,
                                                 float time_sec,
                                                 const PoseTrs& rest_trs) const noexcept;

    // Samples animated morph target weights into out_weights (retaining existing values if no track).
    void sample_morph_weights(float time_sec, bool looping, std::span<float> out_weights) const noexcept;

    // Collects all events deterministically crossed in half-open interval (prev_time, curr_time],
    // handling both monotonic times across loop wraps and pre-wrapped looping intervals (curr_time < prev_time).
    void collect_events(float prev_time,
                        float curr_time,
                        bool looping,
                        std::vector<const AnimEvent*>& out_events) const;
};

} // namespace stratum::animation
