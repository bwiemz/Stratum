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
    for (MorphWeightTrack& mt : morph_tracks) {
        std::stable_sort(mt.keys.begin(), mt.keys.end(),
                         [](const KeyframeMorphWeights& a, const KeyframeMorphWeights& b) noexcept {
                             return a.time_sec < b.time_sec;
                         });
        if (!mt.keys.empty()) max_t = std::max(max_t, mt.keys.back().time_sec);
    }
    std::stable_sort(events.begin(), events.end(),
                     [](const AnimEvent& a, const AnimEvent& b) noexcept {
                         return a.time_sec < b.time_sec;
                     });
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

PoseTrs AnimationClip::sample_joint_clamped(uint32_t joint_index,
                                            float time_sec,
                                            const PoseTrs& rest_trs) const noexcept {
    const float t = wrap_or_clamp_time(time_sec, duration_sec, false);
    PoseTrs dst = rest_trs;
    for (const JointTrack& tr : tracks) {
        if (tr.joint_index != joint_index) {
            continue;
        }
        if (!tr.positions.empty()) {
            dst.position = sample_vec3_track(tr.positions, tr.pos_interp, t, dst.position);
        }
        if (!tr.rotations.empty()) {
            dst.rotation = sample_quat_track(tr.rotations, tr.rot_interp, t, dst.rotation);
        }
        if (!tr.scales.empty()) {
            dst.scale = sample_vec3_track(tr.scales, tr.scale_interp, t, dst.scale);
        }
        break;
    }
    return dst;
}

void AnimationClip::sample_morph_weights(float time_sec,
                                         bool looping,
                                         std::span<float> out_weights) const noexcept {
    if (morph_tracks.empty() || out_weights.empty()) {
        return;
    }
    const float t = wrap_or_clamp_time(time_sec, duration_sec, looping);
    for (const MorphWeightTrack& mt : morph_tracks) {
        if (mt.keys.empty()) {
            continue;
        }
        const size_t n = std::min<size_t>(out_weights.size(), mt.target_count);
        if (n == 0) {
            continue;
        }
        if (mt.keys.size() == 1 || t <= mt.keys.front().time_sec) {
            const auto& v = mt.keys.front().values;
            for (size_t i = 0; i < std::min(n, v.size()); ++i) out_weights[i] = v[i];
            continue;
        }
        if (t >= mt.keys.back().time_sec) {
            const auto& v = mt.keys.back().values;
            for (size_t i = 0; i < std::min(n, v.size()); ++i) out_weights[i] = v[i];
            continue;
        }
        auto it = std::upper_bound(
            mt.keys.begin(), mt.keys.end(), t,
            [](float val, const KeyframeMorphWeights& kf) noexcept { return val < kf.time_sec; });
        if (it == mt.keys.begin()) {
            const auto& v = mt.keys.front().values;
            for (size_t i = 0; i < std::min(n, v.size()); ++i) out_weights[i] = v[i];
            continue;
        }
        if (it == mt.keys.end()) {
            const auto& v = mt.keys.back().values;
            for (size_t i = 0; i < std::min(n, v.size()); ++i) out_weights[i] = v[i];
            continue;
        }
        const KeyframeMorphWeights& k1 = *it;
        const KeyframeMorphWeights& k0 = *(it - 1);
        const float dt = k1.time_sec - k0.time_sec;
        if (dt <= 1e-7f || mt.interp == TrackInterpolation::Step) {
            for (size_t i = 0; i < std::min(n, k0.values.size()); ++i) out_weights[i] = k0.values[i];
            continue;
        }
        const float u = std::clamp((t - k0.time_sec) / dt, 0.0f, 1.0f);
        if (mt.interp == TrackInterpolation::CubicSpline) {
            const float u2 = u * u;
            const float u3 = u2 * u;
            const float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
            const float h10 = u3 - 2.0f * u2 + u;
            const float h01 = -2.0f * u3 + 3.0f * u2;
            const float h11 = u3 - u2;
            for (size_t i = 0; i < n; ++i) {
                const float v0 = (i < k0.values.size()) ? k0.values[i] : 0.0f;
                const float v1 = (i < k1.values.size()) ? k1.values[i] : 0.0f;
                const float ot0 = (i < k0.out_tangent.size()) ? k0.out_tangent[i] : 0.0f;
                const float it1 = (i < k1.in_tangent.size()) ? k1.in_tangent[i] : 0.0f;
                out_weights[i] = h00 * v0 + h10 * dt * ot0 + h01 * v1 + h11 * dt * it1;
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                const float v0 = (i < k0.values.size()) ? k0.values[i] : 0.0f;
                const float v1 = (i < k1.values.size()) ? k1.values[i] : 0.0f;
                out_weights[i] = v0 + (v1 - v0) * u;
            }
        }
    }
}

void AnimationClip::collect_events(float prev_time,
                                   float curr_time,
                                   bool looping,
                                   std::vector<const AnimEvent*>& out_events) const {
    if (events.empty() || !std::isfinite(prev_time) || !std::isfinite(curr_time)) {
        return;
    }
    const double dur = static_cast<double>(duration_sec);
    if (dur <= 1e-7) {
        return;
    }

    double p = static_cast<double>(prev_time);
    double c = static_cast<double>(curr_time);

    if (!looping) {
        if (c <= p) {
            return;
        }
        const double lo = std::clamp(p, 0.0, dur);
        const double hi = std::clamp(c, 0.0, dur);
        if (hi <= lo) {
            return;
        }
        for (const AnimEvent& ev : events) {
            const double et = std::clamp(static_cast<double>(ev.time_sec), 0.0, dur);
            if (et > lo && et <= hi) {
                out_events.push_back(&ev);
            }
        }
        return;
    }

    // Looping clip: support both monotonic (c > p) and pre-wrapped (c < p within [0, dur)) intervals
    if (c < p) {
        // Caller passed wrapped times in [0, dur): advance curr by one period
        c += dur;
    }
    if (c <= p) {
        return;
    }

    // Shift into a small non-negative cycle window to avoid precision loss at large playback times
    const int64_t k_base = static_cast<int64_t>(std::floor(p / dur));
    const double p_rel = p - static_cast<double>(k_base) * dur;
    const double c_rel = c - static_cast<double>(k_base) * dur;
    const int64_t max_cycles = std::min<int64_t>(
        static_cast<int64_t>(std::floor((c_rel + 1e-7) / dur)), 64);

    for (int64_t k = 0; k <= max_cycles; ++k) {
        const double base_t = static_cast<double>(k) * dur;
        for (const AnimEvent& ev : events) {
            const double et = std::clamp(static_cast<double>(ev.time_sec), 0.0, dur);
            const double t_abs = base_t + et;
            if (t_abs > p_rel + 1e-7 && t_abs <= c_rel + 1e-7) {
                out_events.push_back(&ev);
            }
        }
    }
}

} // namespace stratum::animation
