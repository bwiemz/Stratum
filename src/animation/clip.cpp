#include "stratum/animation/clip.hpp"

#include <algorithm>
#include <cmath>

namespace stratum::animation {

namespace {

float wrap_or_clamp_time(float time_sec, float duration_sec, bool looping) noexcept {
    if (duration_sec <= 0.0f || !std::isfinite(duration_sec)) {
        return 0.0f;
    }
    if (!std::isfinite(time_sec)) {
        return 0.0f;
    }
    if (looping) {
        float t = std::fmod(time_sec, duration_sec);
        if (t < 0.0f) {
            t += duration_sec;
        }
        return t;
    }
    return std::clamp(time_sec, 0.0f, duration_sec);
}

Float3 sample_vec3_track(std::span<const KeyframeVec3> keys,
                         TrackInterpolation interp,
                         float t,
                         Float3 fallback) noexcept {
    if (keys.empty()) {
        return fallback;
    }
    if (keys.size() == 1 || t <= keys.front().time_sec) {
        return keys.front().value;
    }
    if (t >= keys.back().time_sec) {
        return keys.back().value;
    }

    auto it = std::upper_bound(
        keys.begin(), keys.end(), t,
        [](float val, const KeyframeVec3& kf) noexcept { return val < kf.time_sec; });
    if (it == keys.begin()) {
        return keys.front().value;
    }
    if (it == keys.end()) {
        return keys.back().value;
    }

    const KeyframeVec3& k1 = *it;
    const KeyframeVec3& k0 = *(it - 1);
    const float dt = k1.time_sec - k0.time_sec;
    if (dt <= 1e-7f || interp == TrackInterpolation::Step) {
        return k0.value;
    }

    const float u = std::clamp((t - k0.time_sec) / dt, 0.0f, 1.0f);
    if (interp == TrackInterpolation::CubicSpline) {
        const float u2 = u * u;
        const float u3 = u2 * u;
        const float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
        const float h10 = u3 - 2.0f * u2 + u;
        const float h01 = -2.0f * u3 + 3.0f * u2;
        const float h11 = u3 - u2;
        const Vec3 p = Vec3(k0.value) * h00 +
                       Vec3(k0.out_tangent) * (h10 * dt) +
                       Vec3(k1.value) * h01 +
                       Vec3(k1.in_tangent) * (h11 * dt);
        return p.to_float3();
    }

    return lerp(Vec3(k0.value), Vec3(k1.value), u).to_float3();
}

Quat sample_quat_track(std::span<const KeyframeQuat> keys,
                       TrackInterpolation interp,
                       float t,
                       Quat fallback) noexcept {
    if (keys.empty()) {
        return fallback;
    }
    if (keys.size() == 1 || t <= keys.front().time_sec) {
        return keys.front().value.normalized();
    }
    if (t >= keys.back().time_sec) {
        return keys.back().value.normalized();
    }

    auto it = std::upper_bound(
        keys.begin(), keys.end(), t,
        [](float val, const KeyframeQuat& kf) noexcept { return val < kf.time_sec; });
    if (it == keys.begin()) {
        return keys.front().value.normalized();
    }
    if (it == keys.end()) {
        return keys.back().value.normalized();
    }

    const KeyframeQuat& k1 = *it;
    const KeyframeQuat& k0 = *(it - 1);
    const float dt = k1.time_sec - k0.time_sec;
    if (dt <= 1e-7f || interp == TrackInterpolation::Step) {
        return k0.value.normalized();
    }

    const float u = std::clamp((t - k0.time_sec) / dt, 0.0f, 1.0f);
    if (interp == TrackInterpolation::CubicSpline) {
        const float u2 = u * u;
        const float u3 = u2 * u;
        const float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
        const float h10 = u3 - 2.0f * u2 + u;
        const float h01 = -2.0f * u3 + 3.0f * u2;
        const float h11 = u3 - u2;
        const float dot_q = k0.value.x * k1.value.x + k0.value.y * k1.value.y +
                            k0.value.z * k1.value.z + k0.value.w * k1.value.w;
        const float sign = (dot_q < 0.0f) ? -1.0f : 1.0f;
        const Quat q(
            h00 * k0.value.x + h10 * dt * k0.out_tangent.x + sign * (h01 * k1.value.x + h11 * dt * k1.in_tangent.x),
            h00 * k0.value.y + h10 * dt * k0.out_tangent.y + sign * (h01 * k1.value.y + h11 * dt * k1.in_tangent.y),
            h00 * k0.value.z + h10 * dt * k0.out_tangent.z + sign * (h01 * k1.value.z + h11 * dt * k1.in_tangent.z),
            h00 * k0.value.w + h10 * dt * k0.out_tangent.w + sign * (h01 * k1.value.w + h11 * dt * k1.in_tangent.w)
        );
        return q.normalized();
    }

    return Quat::slerp(k0.value.normalized(), k1.value.normalized(), u).normalized();
}

} // namespace

void AnimationClip::sort_and_finalize() noexcept {
    float max_t = 0.0f;
    for (JointTrack& tr : tracks) {
        std::stable_sort(tr.positions.begin(), tr.positions.end(),
                         [](const KeyframeVec3& a, const KeyframeVec3& b) noexcept {
                             return a.time_sec < b.time_sec;
                         });
        std::stable_sort(tr.rotations.begin(), tr.rotations.end(),
                         [](const KeyframeQuat& a, const KeyframeQuat& b) noexcept {
                             return a.time_sec < b.time_sec;
                         });
        std::stable_sort(tr.scales.begin(), tr.scales.end(),
                         [](const KeyframeVec3& a, const KeyframeVec3& b) noexcept {
                             return a.time_sec < b.time_sec;
                         });
        if (!tr.positions.empty()) max_t = std::max(max_t, tr.positions.back().time_sec);
        if (!tr.rotations.empty()) max_t = std::max(max_t, tr.rotations.back().time_sec);
        if (!tr.scales.empty()) max_t = std::max(max_t, tr.scales.back().time_sec);
    }
    duration_sec = std::max(duration_sec, max_t);
}

void AnimationClip::sample_pose(float time_sec, bool looping, std::span<PoseTrs> out_pose) const noexcept {
    const float t = wrap_or_clamp_time(time_sec, duration_sec, looping);
    for (const JointTrack& tr : tracks) {
        if (tr.joint_index >= out_pose.size()) {
            continue;
        }
        PoseTrs& dst = out_pose[tr.joint_index];
        if (!tr.positions.empty()) {
            dst.position = sample_vec3_track(tr.positions, tr.pos_interp, t, dst.position);
        }
        if (!tr.rotations.empty()) {
            dst.rotation = sample_quat_track(tr.rotations, tr.rot_interp, t, dst.rotation);
        }
        if (!tr.scales.empty()) {
            dst.scale = sample_vec3_track(tr.scales, tr.scale_interp, t, dst.scale);
        }
    }
}

} // namespace stratum::animation
