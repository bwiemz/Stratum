#include "stratum/animation/procedural_ik.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

namespace stratum::animation {

namespace {

[[nodiscard]] inline float safe_finite(float v, float fallback = 0.0f) noexcept {
    return std::isfinite(v) ? v : fallback;
}

[[nodiscard]] inline Vec3 safe_vec3(Float3 v, Vec3 fallback = Vec3::zero()) noexcept {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        return fallback;
    }
    return Vec3(v.x, v.y, v.z);
}

[[nodiscard]] inline Vec3 mat4_translation(const Mat4& m) noexcept {
    return Vec3(m.cols[3].x, m.cols[3].y, m.cols[3].z);
}

[[nodiscard]] inline Vec3 orthogonal_unit(Vec3 n) noexcept {
    const Vec3 ref = (std::abs(n.y) < 0.9f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
    const Vec3 c = cross(ref, n);
    const float l2 = length_sq(c);
    if (l2 <= 1e-12f) {
        return Vec3(1.0f, 0.0f, 0.0f);
    }
    return c * (1.0f / std::sqrt(l2));
}

[[nodiscard]] inline Vec3 normalize_safe(Vec3 v, Vec3 fallback) noexcept {
    const float l2 = length_sq(v);
    if (!std::isfinite(l2) || l2 <= 1e-12f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(l2));
}

[[nodiscard]] inline Quat mat4_to_rotation_quat(const Mat4& m) noexcept {
    Vec3 c0 = normalize_safe(Vec3(m.cols[0].x, m.cols[0].y, m.cols[0].z), Vec3(1.0f, 0.0f, 0.0f));
    Vec3 c1 = normalize_safe(Vec3(m.cols[1].x, m.cols[1].y, m.cols[1].z), Vec3(0.0f, 1.0f, 0.0f));
    c1 = normalize_safe(c1 - c0 * dot(c0, c1), orthogonal_unit(c0));
    const Vec3 c2 = normalize_safe(cross(c0, c1), Vec3(0.0f, 0.0f, 1.0f));

    const float m00 = c0.x, m01 = c1.x, m02 = c2.x;
    const float m10 = c0.y, m11 = c1.y, m12 = c2.y;
    const float m20 = c0.z, m21 = c1.z, m22 = c2.z;
    const float trace = m00 + m11 + m22;
    Quat q{};
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q = Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(std::max(1.0f + m00 - m11 - m22, 1e-12f)) * 2.0f;
        q = Quat(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
    } else if (m11 > m22) {
        const float s = std::sqrt(std::max(1.0f + m11 - m00 - m22, 1e-12f)) * 2.0f;
        q = Quat((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
    } else {
        const float s = std::sqrt(std::max(1.0f + m22 - m00 - m11, 1e-12f)) * 2.0f;
        q = Quat((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
    }
    return q.normalized();
}

inline void apply_model_delta_rotation(const Skeleton& skel,
                                       uint32_t joint_idx,
                                       Quat delta_model_rot,
                                       std::span<const Mat4> globals,
                                       std::span<PoseTrs> local_pose) noexcept {
    const int32_t parent_idx = skel.joints[joint_idx].parent_index;
    const Quat parent_rot = (parent_idx >= 0 && static_cast<uint32_t>(parent_idx) < globals.size())
        ? mat4_to_rotation_quat(globals[static_cast<uint32_t>(parent_idx)])
        : Quat::identity();
    const Quat local_delta = (parent_rot.conjugate() * delta_model_rot * parent_rot).normalized();
    local_pose[joint_idx].rotation = (local_delta * local_pose[joint_idx].rotation.normalized()).normalized();
}

[[nodiscard]] inline float smoothstep01(float x) noexcept {
    const float t = std::clamp(x, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline void mix_u8(uint64_t& h, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= 1099511628211ULL;
}

inline void mix_u32(uint64_t& h, uint32_t v) noexcept {
    for (unsigned s = 0u; s < 32u; s += 8u) {
        mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void mix_f32(uint64_t& h, float v) noexcept {
    if (!std::isfinite(v) || v == 0.0f) {
        v = 0.0f;
    }
    mix_u32(h, std::bit_cast<uint32_t>(v));
}

inline void mix_f3(uint64_t& h, Float3 v) noexcept {
    mix_f32(h, v.x);
    mix_f32(h, v.y);
    mix_f32(h, v.z);
}

inline void mix_quat(uint64_t& h, Quat q) noexcept {
    mix_f32(h, q.x);
    mix_f32(h, q.y);
    mix_f32(h, q.z);
    mix_f32(h, q.w);
}

} // namespace

// --- FootPlacementState / FootPlacementSolver ---

uint64_t FootPlacementState::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_f32(h, pelvis_offset_y);
    mix_f32(h, pelvis_offset_vel_y);
    mix_f32(h, left_foot_offset_y);
    mix_f32(h, left_foot_vel_y);
    mix_f32(h, right_foot_offset_y);
    mix_f32(h, right_foot_vel_y);
    mix_f3(h, left_ground_normal);
    mix_f3(h, right_ground_normal);
    mix_f32(h, left_ankle_pitch_rad);
    mix_f32(h, left_ankle_pitch_vel);
    mix_f32(h, left_ankle_roll_rad);
    mix_f32(h, left_ankle_roll_vel);
    mix_f32(h, right_ankle_pitch_rad);
    mix_f32(h, right_ankle_pitch_vel);
    mix_f32(h, right_ankle_roll_rad);
    mix_f32(h, right_ankle_roll_vel);
    mix_u8(h, left_grounded ? 1u : 0u);
    mix_u8(h, right_grounded ? 1u : 0u);
    return h;
}

FootPlacementResult FootPlacementSolver::solve(const Skeleton& skel,
                                               std::span<PoseTrs> local_pose,
                                               const Mat4& entity_world_matrix,
                                               const FootPlacementConfig& config,
                                               FootPlacementState& state,
                                               const IkRaycastFn& raycast,
                                               float dt,
                                               const FootLockSolver* foot_lock) {
    FootPlacementResult res{};
    const uint32_t jcount = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    if (!config.enabled || jcount == 0u) {
        return res;
    }

    const float weight = std::clamp(safe_finite(config.weight, 1.0f), 0.0f, 1.0f);
    if (weight <= 1e-6f) {
        res.valid = true;
        return res;
    }

    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), jcount);
    compute_global_transforms(skel, local_pose, gspan);

    const bool has_left_leg =
        config.left_hip_joint < jcount &&
        config.left_knee_joint < jcount &&
        config.left_ankle_joint < jcount;
    const bool has_right_leg =
        config.right_hip_joint < jcount &&
        config.right_knee_joint < jcount &&
        config.right_ankle_joint < jcount;
    const bool has_pelvis = config.pelvis_joint < jcount;
    if (!has_left_leg && !has_right_leg && !has_pelvis) {
        return res;
    }

    const Mat4 inv_world = entity_world_matrix.inverse();
    const Quat entity_world_rot = mat4_to_rotation_quat(entity_world_matrix);
    const Quat inv_entity_rot = entity_world_rot.conjugate();

    // Base animated foot positions in world space (incorporating FootLockSolver XZ if active)
    Vec3 left_foot_world = Vec3::zero();
    Vec3 right_foot_world = Vec3::zero();
    if (has_left_leg) {
        left_foot_world = entity_world_matrix.transform_point(mat4_translation(globals[config.left_ankle_joint]));
        if (foot_lock && foot_lock->config.enabled && foot_lock->left.lock_weight > 1e-5f) {
            const Vec3 lk = safe_vec3(foot_lock->left.locked_world_pos, left_foot_world);
            left_foot_world.x = left_foot_world.x + (lk.x - left_foot_world.x) * foot_lock->left.lock_weight;
            left_foot_world.z = left_foot_world.z + (lk.z - left_foot_world.z) * foot_lock->left.lock_weight;
        }
    } else if (has_pelvis) {
        const Vec3 p_skel = mat4_translation(globals[config.pelvis_joint]);
        left_foot_world = entity_world_matrix.transform_point(p_skel + Vec3(-0.18f, -0.80f, 0.0f));
    }

    if (has_right_leg) {
        right_foot_world = entity_world_matrix.transform_point(mat4_translation(globals[config.right_ankle_joint]));
        if (foot_lock && foot_lock->config.enabled && foot_lock->right.lock_weight > 1e-5f) {
            const Vec3 lk = safe_vec3(foot_lock->right.locked_world_pos, right_foot_world);
            right_foot_world.x = right_foot_world.x + (lk.x - right_foot_world.x) * foot_lock->right.lock_weight;
            right_foot_world.z = right_foot_world.z + (lk.z - right_foot_world.z) * foot_lock->right.lock_weight;
        }
    } else if (has_pelvis) {
        const Vec3 p_skel = mat4_translation(globals[config.pelvis_joint]);
        right_foot_world = entity_world_matrix.transform_point(p_skel + Vec3(0.18f, -0.80f, 0.0f));
    }

    const float safe_dt = std::isfinite(dt) ? std::max(dt, 0.0f) : 0.0f;
    const float max_up = std::max(safe_finite(config.max_step_up, 0.45f), 0.0f);
    const float max_dn = std::max(safe_finite(config.max_step_down, 0.45f), 0.0f);
    const float max_pitch_rad = radians(std::clamp(safe_finite(config.max_ankle_pitch_deg, 35.0f), 0.0f, 80.0f));
    const float max_roll_rad = radians(std::clamp(safe_finite(config.max_ankle_roll_deg, 25.0f), 0.0f, 80.0f));

    if (safe_dt > 0.0f && raycast) {
        const float ray_start = std::max(safe_finite(config.ray_start_height, 0.65f), 0.05f);
        const float ray_len = std::max(safe_finite(config.ray_length, 1.45f), ray_start + 0.1f);
        const float sole_off = safe_finite(config.foot_height_offset, 0.05f);

        auto probe_foot = [&](Vec3 foot_w,
                              bool& out_hit,
                              float& out_delta_y,
                              Vec3& out_normal,
                              float& out_pitch_rad,
                              float& out_roll_rad) {
            const Vec3 origin = foot_w + Vec3(0.0f, ray_start, 0.0f);
            const IkRaycastHit hit = raycast(origin, Vec3(0.0f, -1.0f, 0.0f), ray_len);
            if (hit.hit && std::isfinite(hit.point.y)) {
                out_hit = true;
                const float target_y = hit.point.y + sole_off;
                out_delta_y = std::clamp(target_y - foot_w.y, -max_dn, max_up);
                out_normal = normalize_safe(hit.normal, Vec3(0.0f, 1.0f, 0.0f));
                if (out_normal.y < 0.1f) {
                    out_normal = Vec3(0.0f, 1.0f, 0.0f);
                }
                const Vec3 n_skel = normalize_safe(inv_entity_rot.rotate(out_normal), Vec3(0.0f, 1.0f, 0.0f));
                const float ny = std::max(n_skel.y, 0.1f);
                out_pitch_rad = std::clamp(std::atan2(n_skel.z, ny), -max_pitch_rad, max_pitch_rad);
                out_roll_rad = std::clamp(std::atan2(-n_skel.x, ny), -max_roll_rad, max_roll_rad);
            } else {
                out_hit = false;
                out_delta_y = 0.0f;
                out_normal = Vec3(0.0f, 1.0f, 0.0f);
                out_pitch_rad = 0.0f;
                out_roll_rad = 0.0f;
            }
        };

        bool l_hit = false, r_hit = false;
        float l_dy = 0.0f, r_dy = 0.0f;
        Vec3 l_norm(0.0f, 1.0f, 0.0f), r_norm(0.0f, 1.0f, 0.0f);
        float l_pitch = 0.0f, l_roll = 0.0f, r_pitch = 0.0f, r_roll = 0.0f;

        probe_foot(left_foot_world, l_hit, l_dy, l_norm, l_pitch, l_roll);
        probe_foot(right_foot_world, r_hit, r_dy, r_norm, r_pitch, r_roll);

        state.left_grounded = l_hit;
        state.right_grounded = r_hit;
        state.left_ground_normal = l_norm.to_float3();
        state.right_ground_normal = r_norm.to_float3();

        // Pelvis vertical offset: drop to reach the lower foot without leg hyper-extension!
        float target_pelvis_y = 0.0f;
        if (l_hit && r_hit) {
            target_pelvis_y = std::min(l_dy, r_dy);
        } else if (l_hit) {
            target_pelvis_y = l_dy;
        } else if (r_hit) {
            target_pelvis_y = r_dy;
        }
        target_pelvis_y = std::clamp(target_pelvis_y, -max_dn, max_up);

        spring_damper_track_f32(state.pelvis_offset_y, state.pelvis_offset_vel_y,
                                target_pelvis_y, config.pelvis_half_life_sec, safe_dt);
        spring_damper_track_f32(state.left_foot_offset_y, state.left_foot_vel_y,
                                l_dy, config.foot_offset_half_life_sec, safe_dt);
        spring_damper_track_f32(state.right_foot_offset_y, state.right_foot_vel_y,
                                r_dy, config.foot_offset_half_life_sec, safe_dt);

        spring_damper_track_f32(state.left_ankle_pitch_rad, state.left_ankle_pitch_vel,
                                l_pitch, config.ankle_align_half_life_sec, safe_dt);
        spring_damper_track_f32(state.left_ankle_roll_rad, state.left_ankle_roll_vel,
                                l_roll, config.ankle_align_half_life_sec, safe_dt);
        spring_damper_track_f32(state.right_ankle_pitch_rad, state.right_ankle_pitch_vel,
                                r_pitch, config.ankle_align_half_life_sec, safe_dt);
        spring_damper_track_f32(state.right_ankle_roll_rad, state.right_ankle_roll_vel,
                                r_roll, config.ankle_align_half_life_sec, safe_dt);
    }

    // 1. Apply smoothed pelvis vertical offset (converted into pelvis parent local space)
    const float applied_pelvis_y = state.pelvis_offset_y * weight;
    if (has_pelvis && std::abs(applied_pelvis_y) > 1e-6f) {
        const Vec3 world_delta(0.0f, applied_pelvis_y, 0.0f);
        const Vec3 skel_delta = inv_world.transform_vector(world_delta);
        const int32_t parent_idx = skel.joints[config.pelvis_joint].parent_index;
        Vec3 local_delta = skel_delta;
        if (parent_idx >= 0 && static_cast<uint32_t>(parent_idx) < jcount) {
            local_delta = globals[static_cast<uint32_t>(parent_idx)].inverse().transform_vector(skel_delta);
        }
        local_pose[config.pelvis_joint].position =
            (Vec3(local_pose[config.pelvis_joint].position) + local_delta).to_float3();
        compute_global_transforms(skel, local_pose, gspan);
    }

    // 2. Solve Left & Right TwoBoneIK + Ground-Normal Ankle Alignment
    auto solve_leg = [&](bool valid_leg,
                         bool grounded,
                         uint32_t hip_j,
                         uint32_t knee_j,
                         uint32_t ankle_j,
                         Float3 pole_local,
                         Vec3 foot_world_orig,
                         float foot_off_y,
                         float ankle_pitch_rad,
                         float ankle_roll_rad,
                         TwoBoneIkResult& out_ik) {
        if (!valid_leg) {
            return;
        }
        const float eff_off_y = foot_off_y * weight;
        const Vec3 target_world = foot_world_orig + Vec3(0.0f, eff_off_y, 0.0f);
        const Vec3 target_skel = world_to_skeleton_point(entity_world_matrix, target_world);
        const Vec3 hip_skel = mat4_translation(globals[hip_j]);

        TwoBoneIkParams ikp{};
        ikp.root_joint = hip_j;
        ikp.mid_joint = knee_j;
        ikp.end_joint = ankle_j;
        ikp.target_pos = target_skel;
        ikp.pole_target = hip_skel + safe_vec3(pole_local, Vec3(0.0f, 0.0f, 1.0f));
        ikp.use_pole_target = true;
        ikp.weight = grounded ? weight : (weight * 0.5f);
        ikp.max_extension_ratio = 0.998f;

        out_ik = solve_two_bone_ik(skel, local_pose, ikp);

        const float eff_pitch = std::clamp(ankle_pitch_rad, -max_pitch_rad, max_pitch_rad) * weight;
        const float eff_roll = std::clamp(ankle_roll_rad, -max_roll_rad, max_roll_rad) * weight;
        if (std::abs(eff_pitch) > 1e-5f || std::abs(eff_roll) > 1e-5f) {
            compute_global_transforms(skel, local_pose, gspan);
            const Quat delta_align = (Quat::from_axis_angle(Vec3::unit_z(), eff_roll) *
                                      Quat::from_axis_angle(Vec3::unit_x(), eff_pitch)).normalized();
            apply_model_delta_rotation(skel, ankle_j, delta_align, gspan, local_pose);
        }
    };

    solve_leg(has_left_leg, state.left_grounded,
              config.left_hip_joint, config.left_knee_joint, config.left_ankle_joint,
              config.left_knee_pole_local, left_foot_world,
              state.left_foot_offset_y, state.left_ankle_pitch_rad, state.left_ankle_roll_rad,
              res.left_leg_ik);
    if (has_left_leg && has_right_leg) {
        compute_global_transforms(skel, local_pose, gspan);
    }
    solve_leg(has_right_leg, state.right_grounded,
              config.right_hip_joint, config.right_knee_joint, config.right_ankle_joint,
              config.right_knee_pole_local, right_foot_world,
              state.right_foot_offset_y, state.right_ankle_pitch_rad, state.right_ankle_roll_rad,
              res.right_leg_ik);

    res.valid = true;
    res.left_hit = state.left_grounded;
    res.right_hit = state.right_grounded;
    res.pelvis_offset_y = applied_pelvis_y;
    res.left_foot_offset_y = state.left_foot_offset_y * weight;
    res.right_foot_offset_y = state.right_foot_offset_y * weight;
    res.left_ankle_pitch_deg = degrees(state.left_ankle_pitch_rad * weight);
    res.left_ankle_roll_deg = degrees(state.left_ankle_roll_rad * weight);
    res.right_ankle_pitch_deg = degrees(state.right_ankle_pitch_rad * weight);
    res.right_ankle_roll_deg = degrees(state.right_ankle_roll_rad * weight);
    return res;
}

// --- AimIkState / AimLookAtSolver ---

uint64_t AimIkState::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_f32(h, current_yaw_rad);
    mix_f32(h, yaw_vel_rad);
    mix_f32(h, current_pitch_rad);
    mix_f32(h, pitch_vel_rad);
    mix_f32(h, effective_weight);
    return h;
}

AimIkResult AimLookAtSolver::solve(const Skeleton& skel,
                                   std::span<PoseTrs> local_pose,
                                   const Mat4& entity_world_matrix,
                                   const AimIkConfig& config,
                                   AimIkState& state,
                                   float dt) {
    AimIkResult res{};
    const uint32_t jcount = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    if (!config.enabled || jcount == 0u || config.chain_joints.empty()) {
        return res;
    }

    for (uint32_t ji : config.chain_joints) {
        if (ji >= jcount) {
            return res;
        }
    }

    const float base_w = std::clamp(safe_finite(config.weight, 1.0f), 0.0f, 1.0f);
    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), jcount);
    compute_global_transforms(skel, local_pose, gspan);

    // Orthonormal local aim frame (right, up, fwd) in skeleton space
    const Vec3 fwd = normalize_safe(safe_vec3(config.local_aim_axis, Vec3(0.0f, 0.0f, 1.0f)), Vec3(0.0f, 0.0f, 1.0f));
    Vec3 up = safe_vec3(config.local_up_axis, Vec3(0.0f, 1.0f, 0.0f));
    up = normalize_safe(up - fwd * dot(up, fwd), orthogonal_unit(fwd));
    const Vec3 right = normalize_safe(cross(up, fwd), orthogonal_unit(up));

    const uint32_t tip_joint = config.chain_joints.back();
    const Vec3 origin_skel = mat4_translation(globals[tip_joint]);
    const Vec3 target_skel = world_to_skeleton_point(entity_world_matrix, safe_vec3(config.target_world_pos));
    const Vec3 to_target = target_skel - origin_skel;
    const float dist = length(to_target);

    const float max_yaw_rad = radians(std::clamp(safe_finite(config.max_yaw_deg, 75.0f), 0.0f, 179.0f));
    const float max_pitch_rad = radians(std::clamp(safe_finite(config.max_pitch_deg, 45.0f), 0.0f, 89.0f));
    const float deadzone_rad = radians(std::clamp(safe_finite(config.deadzone_deg, 2.0f), 0.0f, 45.0f));
    const float behind_start = radians(std::clamp(safe_finite(config.behind_fade_start_deg, 135.0f), 0.0f, 180.0f));
    const float behind_end = radians(std::clamp(safe_finite(config.behind_fade_end_deg, 175.0f), behind_start, 180.0f));

    float goal_yaw = 0.0f;
    float goal_pitch = 0.0f;
    float goal_weight = base_w;

    if (dist > 1e-4f) {
        const Vec3 dir = to_target * (1.0f / dist);
        const float comp_f = dot(dir, fwd);
        const float comp_r = dot(dir, right);
        const float comp_u = std::clamp(dot(dir, up), -1.0f, 1.0f);

        const float raw_yaw = std::atan2(comp_r, comp_f);
        const float raw_pitch = std::asin(comp_u);
        const float total_ang = std::sqrt(raw_yaw * raw_yaw + raw_pitch * raw_pitch);

        // Deadzone fade
        if (deadzone_rad > 1e-6f && total_ang <= deadzone_rad) {
            res.in_deadzone = true;
            goal_yaw = 0.0f;
            goal_pitch = 0.0f;
            goal_weight = 0.0f;
        } else {
            float dz_mult = 1.0f;
            if (deadzone_rad > 1e-6f) {
                const float ramp_end = deadzone_rad + radians(4.0f);
                dz_mult = smoothstep01((total_ang - deadzone_rad) / std::max(ramp_end - deadzone_rad, 1e-4f));
            }
            // Behind-character fade
            float behind_mult = 1.0f;
            const float abs_yaw = std::abs(raw_yaw);
            if (abs_yaw > behind_start && behind_end > behind_start + 1e-5f) {
                behind_mult = 1.0f - smoothstep01((abs_yaw - behind_start) / (behind_end - behind_start));
            } else if (abs_yaw > behind_start && behind_start < radians(179.9f)) {
                behind_mult = 0.0f;
            }

            const float clamped_yaw = std::clamp(raw_yaw, -max_yaw_rad, max_yaw_rad);
            const float clamped_pitch = std::clamp(raw_pitch, -max_pitch_rad, max_pitch_rad);
            res.clamped = (std::abs(raw_yaw) > max_yaw_rad + 1e-5f) ||
                          (std::abs(raw_pitch) > max_pitch_rad + 1e-5f);

            const float mult = dz_mult * behind_mult;
            goal_yaw = clamped_yaw * mult;
            goal_pitch = clamped_pitch * mult;
            goal_weight = base_w * mult;
        }
    } else {
        res.in_deadzone = true;
        goal_weight = 0.0f;
    }

    const float safe_dt = std::isfinite(dt) ? std::max(dt, 0.0f) : 0.0f;
    if (safe_dt > 0.0f) {
        spring_damper_track_f32(state.current_yaw_rad, state.yaw_vel_rad, goal_yaw, config.half_life_sec, safe_dt);
        spring_damper_track_f32(state.current_pitch_rad, state.pitch_vel_rad, goal_pitch, config.half_life_sec, safe_dt);
        state.current_yaw_rad = std::clamp(state.current_yaw_rad, -max_yaw_rad, max_yaw_rad);
        state.current_pitch_rad = std::clamp(state.current_pitch_rad, -max_pitch_rad, max_pitch_rad);
        state.effective_weight = goal_weight;
    }

    const float applied_yaw = std::clamp(state.current_yaw_rad, -max_yaw_rad, max_yaw_rad) * base_w;
    const float applied_pitch = std::clamp(state.current_pitch_rad, -max_pitch_rad, max_pitch_rad) * base_w;

    // Normalize per-bone distribution weights
    const size_t chain_n = config.chain_joints.size();
    std::vector<float> norm_w(chain_n, 1.0f / static_cast<float>(chain_n));
    if (!config.bone_weights.empty()) {
        float sum_w = 0.0f;
        for (size_t i = 0; i < chain_n; ++i) {
            const float wi = (i < config.bone_weights.size())
                ? std::max(safe_finite(config.bone_weights[i], 0.0f), 0.0f)
                : 0.0f;
            norm_w[i] = wi;
            sum_w += wi;
        }
        if (sum_w > 1e-6f) {
            const float inv = 1.0f / sum_w;
            for (float& wi : norm_w) wi *= inv;
        } else {
            std::fill(norm_w.begin(), norm_w.end(), 1.0f / static_cast<float>(chain_n));
        }
    }

    if (std::abs(applied_yaw) > 1e-6f || std::abs(applied_pitch) > 1e-6f) {
        for (size_t i = 0; i < chain_n; ++i) {
            const float wi = norm_w[i];
            if (wi <= 1e-6f) continue;
            const uint32_t ji = config.chain_joints[i];
            const Quat dq_yaw = Quat::from_axis_angle(up, applied_yaw * wi);
            const Quat dq_pitch = Quat::from_axis_angle(right, -applied_pitch * wi);
            const Quat delta_model = (dq_yaw * dq_pitch).normalized();
            apply_model_delta_rotation(skel, ji, delta_model, gspan, local_pose);
            compute_global_transforms(skel, local_pose, gspan);
        }
    }

    res.valid = true;
    res.applied_yaw_deg = degrees(applied_yaw);
    res.applied_pitch_deg = degrees(applied_pitch);
    res.effective_weight = state.effective_weight;
    return res;
}

// --- HandIkState / HandContactSolver ---

uint64_t HandIkState::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_f32(h, blend_alpha);
    mix_f3(h, last_resolved_world_pos);
    mix_quat(h, last_resolved_world_rot);
    mix_f32(h, last_final_error);
    mix_u8(h, clamped ? 1u : 0u);
    return h;
}

HandIkResult HandContactSolver::solve(const Skeleton& skel,
                                      std::span<PoseTrs> local_pose,
                                      const Mat4& entity_world_matrix,
                                      const HandIkConfig& config,
                                      HandIkState& state,
                                      float dt,
                                      const ecs::World* world) {
    HandIkResult res{};
    const uint32_t jcount = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    if (!config.enabled || jcount == 0u ||
        config.shoulder_joint >= jcount ||
        config.elbow_joint >= jcount ||
        config.wrist_joint >= jcount) {
        return res;
    }

    // 1. Resolve target world position & rotation (static world pose OR dynamic target entity socket)
    //    If a dynamic target_entity was specified and is no longer alive/transformable, smoothly
    //    release blend_alpha toward 0 while holding last_resolved_world_pos/rot (never snap to (0,0,0)!).
    bool effective_engage = config.engage;
    Vec3 target_wpos = safe_vec3(config.target_world_pos);
    Quat target_wrot = config.target_world_rot.normalized();
    if (config.target_entity.is_valid()) {
        const ecs::TransformComponent* ttf =
            (world != nullptr && world->is_alive(config.target_entity))
                ? world->get<ecs::TransformComponent>(config.target_entity)
                : nullptr;
        if (ttf != nullptr) {
            const Mat4 target_wm = ttf->dirty
                ? Mat4::trs(Vec3(ttf->position), ttf->rotation, Vec3(ttf->scale))
                : ttf->world_matrix;
            target_wpos = target_wm.transform_point(safe_vec3(config.target_socket_local_pos));
            const Quat target_ent_rot = mat4_to_rotation_quat(target_wm);
            target_wrot = (target_ent_rot * config.target_socket_local_rot.normalized()).normalized();
            state.last_resolved_world_pos = target_wpos.to_float3();
            state.last_resolved_world_rot = target_wrot;
        } else {
            effective_engage = false;
            target_wpos = safe_vec3(state.last_resolved_world_pos);
            target_wrot = state.last_resolved_world_rot.normalized();
        }
    } else {
        state.last_resolved_world_pos = target_wpos.to_float3();
        state.last_resolved_world_rot = target_wrot;
    }

    // 2. Advance engage/release blend alpha smoothly
    const float safe_dt = std::isfinite(dt) ? std::max(dt, 0.0f) : 0.0f;
    if (safe_dt > 0.0f) {
        if (effective_engage) {
            const float dur = std::max(safe_finite(config.engage_blend_sec, 0.14f), 1e-4f);
            state.blend_alpha = std::min(1.0f, state.blend_alpha + safe_dt / dur);
        } else {
            const float dur = std::max(safe_finite(config.release_blend_sec, 0.14f), 1e-4f);
            state.blend_alpha = std::max(0.0f, state.blend_alpha - safe_dt / dur);
        }
    }

    const float base_w = std::clamp(safe_finite(config.weight, 1.0f), 0.0f, 1.0f);
    const float eff_w = smoothstep01(state.blend_alpha) * base_w;

    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), jcount);
    compute_global_transforms(skel, local_pose, gspan);

    if (eff_w <= 1e-5f) {
        const Vec3 wrist_w = entity_world_matrix.transform_point(mat4_translation(globals[config.wrist_joint]));
        state.last_final_error = length(wrist_w - target_wpos);
        state.clamped = false;
        res.valid = true;
        res.effective_weight = 0.0f;
        res.resolved_world_pos = target_wpos;
        res.solved_world_pos = wrist_w;
        res.final_error = state.last_final_error;
        return res;
    }

    Vec3 target_skel = world_to_skeleton_point(entity_world_matrix, target_wpos);

    // Optional clavicle pre-pull toward target when near reach limit
    if (config.clavicle_joint < jcount && config.clavicle_joint != config.shoulder_joint) {
        const Vec3 p_clav = mat4_translation(globals[config.clavicle_joint]);
        const Vec3 p_sh = mat4_translation(globals[config.shoulder_joint]);
        const Vec3 p_el = mat4_translation(globals[config.elbow_joint]);
        const Vec3 p_wr = mat4_translation(globals[config.wrist_joint]);
        const float max_arm = length(p_el - p_sh) + length(p_wr - p_el);
        const float req_dist = length(target_skel - p_sh);
        if (max_arm > 1e-4f && req_dist > max_arm * 0.75f) {
            const float pull_t = std::clamp((req_dist - max_arm * 0.75f) / (max_arm * 0.35f), 0.0f, 1.0f) * eff_w;
            const Vec3 cur_dir = normalize_safe(p_sh - p_clav, Vec3(1.0f, 0.0f, 0.0f));
            const Vec3 dst_dir = normalize_safe(target_skel - p_clav, cur_dir);
            const float d = std::clamp(dot(cur_dir, dst_dir), -1.0f, 1.0f);
            const float ang = std::min(std::acos(d) * 0.25f * pull_t, radians(15.0f));
            const Vec3 axis = cross(cur_dir, dst_dir);
            if (ang > 1e-5f && length_sq(axis) > 1e-10f) {
                const Quat dq = Quat::from_axis_angle(normalize(axis), ang);
                apply_model_delta_rotation(skel, config.clavicle_joint, dq, gspan, local_pose);
                compute_global_transforms(skel, local_pose, gspan);
            }
        }
    }

    // Clamp reach explicitly so TwoBoneIK target stays inside anatomical envelope
    const Vec3 p_sh = mat4_translation(globals[config.shoulder_joint]);
    const Vec3 p_el = mat4_translation(globals[config.elbow_joint]);
    const Vec3 p_wr = mat4_translation(globals[config.wrist_joint]);
    const float L1 = length(p_el - p_sh);
    const float L2 = length(p_wr - p_el);
    const float max_reach = std::max((L1 + L2) * std::clamp(safe_finite(config.max_reach_ratio, 0.985f), 0.5f, 0.999f), 1e-3f);
    const Vec3 to_t = target_skel - p_sh;
    const float d_to_t = length(to_t);
    bool clamped = false;
    if (d_to_t > max_reach && d_to_t > 1e-6f) {
        target_skel = p_sh + to_t * (max_reach / d_to_t);
        clamped = true;
    }

    TwoBoneIkParams ikp{};
    ikp.root_joint = config.shoulder_joint;
    ikp.mid_joint = config.elbow_joint;
    ikp.end_joint = config.wrist_joint;
    ikp.target_pos = target_skel;
    ikp.pole_target = p_sh + safe_vec3(config.elbow_pole_local, Vec3(0.0f, -0.35f, -1.0f));
    ikp.use_pole_target = true;
    ikp.weight = eff_w;
    ikp.max_extension_ratio = std::clamp(safe_finite(config.max_reach_ratio, 0.985f), 0.5f, 0.999f);

    const TwoBoneIkResult ik_res = solve_two_bone_ik(skel, local_pose, ikp);
    clamped = clamped || ik_res.clamped;

    // Optional wrist orientation alignment in skeleton space
    if (config.align_wrist_rotation && ik_res.valid) {
        compute_global_transforms(skel, local_pose, gspan);
        const Quat entity_rot = mat4_to_rotation_quat(entity_world_matrix);
        const Quat target_skel_rot = (entity_rot.conjugate() * target_wrot).normalized();
        const int32_t wrist_parent = skel.joints[config.wrist_joint].parent_index;
        const Quat parent_rot = (wrist_parent >= 0 && static_cast<uint32_t>(wrist_parent) < jcount)
            ? mat4_to_rotation_quat(globals[static_cast<uint32_t>(wrist_parent)])
            : Quat::identity();
        const Quat desired_local_wrist = (parent_rot.conjugate() * target_skel_rot).normalized();
        local_pose[config.wrist_joint].rotation =
            Quat::slerp(local_pose[config.wrist_joint].rotation.normalized(), desired_local_wrist, eff_w).normalized();
    }

    compute_global_transforms(skel, local_pose, gspan);
    const Vec3 solved_w = entity_world_matrix.transform_point(mat4_translation(globals[config.wrist_joint]));
    state.clamped = clamped;
    state.last_final_error = length(solved_w - target_wpos);

    res.valid = ik_res.valid;
    res.clamped = clamped;
    res.effective_weight = eff_w;
    res.resolved_world_pos = target_wpos;
    res.solved_world_pos = solved_w;
    res.final_error = state.last_final_error;
    return res;
}

} // namespace stratum::animation
