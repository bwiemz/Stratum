#include "stratum/animation/root_motion.hpp"

#include <algorithm>
#include <cmath>

namespace stratum::animation {

namespace {

Vec3 mask_delta_pos(Vec3 dp, const RootMotionConfig& cfg) noexcept {
    return Vec3(
        cfg.extract_xz ? dp.x : 0.0f,
        cfg.extract_y ? dp.y : 0.0f,
        cfg.extract_xz ? dp.z : 0.0f
    );
}

Quat segment_yaw_delta(Quat r_start, Quat r_end, bool extract_yaw) noexcept {
    if (!extract_yaw) {
        return Quat::identity();
    }
    const Quat y0 = extract_yaw_quat(r_start);
    const Quat y1 = extract_yaw_quat(r_end);
    return (y1 * y0.conjugate()).normalized();
}

} // namespace

Quat extract_yaw_quat(Quat q) noexcept {
    const Quat n = q.normalized();
    const float len_sq = n.y * n.y + n.w * n.w;
    if (len_sq <= 1e-10f) {
        return Quat::identity();
    }
    const float inv = 1.0f / std::sqrt(len_sq);
    Quat yaw(0.0f, n.y * inv, 0.0f, n.w * inv);
    if (yaw.w < 0.0f) {
        yaw = Quat(0.0f, -yaw.y, 0.0f, -yaw.w);
    }
    return yaw;
}

RootMotionDelta extract_clip_root_motion(const AnimationClip& clip,
                                         const Skeleton& skel,
                                         float prev_time,
                                         float curr_time,
                                         bool looping,
                                         const RootMotionConfig& config) noexcept {
    if (!config.enabled || config.root_joint_index >= skel.joint_count() ||
        !std::isfinite(prev_time) || !std::isfinite(curr_time)) {
        return RootMotionDelta::identity();
    }
    const float dur = clip.duration_sec;
    if (dur <= 1e-7f) {
        return RootMotionDelta::identity();
    }

    const PoseTrs rest = skel.joints[config.root_joint_index].rest_trs();

    if (!looping) {
        const float t0 = std::clamp(prev_time, 0.0f, dur);
        const float t1 = std::clamp(curr_time, 0.0f, dur);
        if (std::abs(t1 - t0) <= 1e-7f) {
            return RootMotionDelta::identity();
        }
        const PoseTrs p0 = clip.sample_joint_clamped(config.root_joint_index, t0, rest);
        const PoseTrs p1 = clip.sample_joint_clamped(config.root_joint_index, t1, rest);
        return RootMotionDelta{
            mask_delta_pos(Vec3(p1.position) - Vec3(p0.position), config),
            segment_yaw_delta(p0.rotation, p1.rotation, config.extract_yaw)
        };
    }

    // Looping clip: support both monotonic (curr >= prev) and pre-wrapped (curr < prev in [0, dur))
    double p = static_cast<double>(prev_time);
    double c = static_cast<double>(curr_time);
    const double d = static_cast<double>(dur);
    if (c < p) {
        c += d;
    }
    if (c <= p + 1e-9) {
        return RootMotionDelta::identity();
    }

    const int64_t k0 = static_cast<int64_t>(std::floor(p / d));
    const int64_t k1 = static_cast<int64_t>(std::floor(c / d));
    const float t_prev = static_cast<float>(std::clamp(p - static_cast<double>(k0) * d, 0.0, d));
    const float t_curr = static_cast<float>(std::clamp(c - static_cast<double>(k1) * d, 0.0, d));

    if (k0 == k1) {
        const PoseTrs p0 = clip.sample_joint_clamped(config.root_joint_index, t_prev, rest);
        const PoseTrs p1 = clip.sample_joint_clamped(config.root_joint_index, t_curr, rest);
        return RootMotionDelta{
            mask_delta_pos(Vec3(p1.position) - Vec3(p0.position), config),
            segment_yaw_delta(p0.rotation, p1.rotation, config.extract_yaw)
        };
    }

    // Wrapped across one or more loop boundaries: compose [t_prev -> dur] + (wraps-1)*[0 -> dur] + [0 -> t_curr]
    const PoseTrs p_prev = clip.sample_joint_clamped(config.root_joint_index, t_prev, rest);
    const PoseTrs p_end = clip.sample_joint_clamped(config.root_joint_index, dur, rest);
    const PoseTrs p_start = clip.sample_joint_clamped(config.root_joint_index, 0.0f, rest);
    const PoseTrs p_curr = clip.sample_joint_clamped(config.root_joint_index, t_curr, rest);

    RootMotionDelta total{
        mask_delta_pos(Vec3(p_end.position) - Vec3(p_prev.position), config),
        segment_yaw_delta(p_prev.rotation, p_end.rotation, config.extract_yaw)
    };

    const int64_t full_loops = std::min<int64_t>(k1 - k0 - 1, 64);
    if (full_loops > 0) {
        const RootMotionDelta full_seg{
            mask_delta_pos(Vec3(p_end.position) - Vec3(p_start.position), config),
            segment_yaw_delta(p_start.rotation, p_end.rotation, config.extract_yaw)
        };
        for (int64_t i = 0; i < full_loops; ++i) {
            total = compose_root_motion(total, full_seg);
        }
    }

    const RootMotionDelta head_seg{
        mask_delta_pos(Vec3(p_curr.position) - Vec3(p_start.position), config),
        segment_yaw_delta(p_start.rotation, p_curr.rotation, config.extract_yaw)
    };
    total = compose_root_motion(total, head_seg);
    return total;
}

void strip_root_motion_from_pose(std::span<PoseTrs> local_pose,
                                 const Skeleton& skel,
                                 const RootMotionConfig& config) noexcept {
    if (!config.enabled || !config.zero_extracted_in_pose ||
        config.root_joint_index >= local_pose.size() ||
        config.root_joint_index >= skel.joint_count()) {
        return;
    }
    const PoseTrs rest = skel.joints[config.root_joint_index].rest_trs();
    PoseTrs& root = local_pose[config.root_joint_index];
    if (config.extract_xz) {
        root.position.x = rest.position.x;
        root.position.z = rest.position.z;
    }
    if (config.extract_y) {
        root.position.y = rest.position.y;
    }
    if (config.extract_yaw) {
        const Quat rest_yaw = extract_yaw_quat(rest.rotation);
        const Quat cur_yaw = extract_yaw_quat(root.rotation);
        const Quat delta_yaw = (cur_yaw * rest_yaw.conjugate()).normalized();
        root.rotation = (delta_yaw.conjugate() * root.rotation.normalized()).normalized();
    }
}

RootMotionDelta compose_root_motion(const RootMotionDelta& a,
                                    const RootMotionDelta& b) noexcept {
    return RootMotionDelta{
        a.delta_pos + a.delta_rot.rotate(b.delta_pos),
        (a.delta_rot * b.delta_rot).normalized()
    };
}

RootMotionDelta blend_root_motion(const RootMotionDelta& a,
                                  const RootMotionDelta& b,
                                  float alpha) noexcept {
    const float w = std::clamp(alpha, 0.0f, 1.0f);
    return RootMotionDelta{
        lerp(a.delta_pos, b.delta_pos, w),
        Quat::slerp(a.delta_rot.normalized(), b.delta_rot.normalized(), w).normalized()
    };
}

Vec3 compute_root_motion_world_velocity(const RootMotionDelta& delta,
                                        Quat entity_world_rot,
                                        float dt) noexcept {
    if (!std::isfinite(dt) || dt <= 1e-6f) {
        return Vec3::zero();
    }
    const Vec3 world_delta = entity_world_rot.normalized().rotate(delta.delta_pos);
    return world_delta * (1.0f / dt);
}

Quat apply_root_motion_rotation(Quat entity_world_rot,
                                const RootMotionDelta& delta) noexcept {
    return (entity_world_rot.normalized() * delta.delta_rot.normalized()).normalized();
}

} // namespace stratum::animation
