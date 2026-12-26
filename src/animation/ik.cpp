#include "stratum/animation/ik.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <unordered_set>

namespace stratum::animation {

namespace {

bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

Vec3 mat4_translation(const Mat4& m) noexcept {
    return Vec3(m.cols[3].x, m.cols[3].y, m.cols[3].z);
}

Vec3 orthogonal_unit(Vec3 n) noexcept {
    const Vec3 ref = (std::abs(n.y) < 0.9f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
    Vec3 c = cross(ref, n);
    const float l2 = length_sq(c);
    if (l2 <= 1e-12f) {
        return Vec3(1.0f, 0.0f, 0.0f);
    }
    return c * (1.0f / std::sqrt(l2));
}

Vec3 normalize_safe(Vec3 v, Vec3 fallback) noexcept {
    const float l2 = length_sq(v);
    if (!std::isfinite(l2) || l2 <= 1e-12f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(l2));
}

// Extracts an orthonormal rotation quaternion from a global Mat4 (handles uniform/positive scale).
Quat mat4_to_rotation_quat(const Mat4& m) noexcept {
    Vec3 c0 = normalize_safe(Vec3(m.cols[0].x, m.cols[0].y, m.cols[0].z), Vec3(1.0f, 0.0f, 0.0f));
    Vec3 c1 = normalize_safe(Vec3(m.cols[1].x, m.cols[1].y, m.cols[1].z), Vec3(0.0f, 1.0f, 0.0f));
    Vec3 c2 = normalize_safe(Vec3(m.cols[2].x, m.cols[2].y, m.cols[2].z), Vec3(0.0f, 0.0f, 1.0f));

    // Re-orthonormalize via Gram-Schmidt
    c1 = normalize_safe(c1 - c0 * dot(c0, c1), orthogonal_unit(c0));
    c2 = normalize_safe(cross(c0, c1), Vec3(0.0f, 0.0f, 1.0f));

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

// Shortest-arc quaternion rotating unit vector `from` onto unit vector `to`, with deterministic 180-deg fallback.
Quat quat_from_to_unit(Vec3 from, Vec3 to, Vec3 hint_axis = Vec3::zero()) noexcept {
    const float d = std::clamp(dot(from, to), -1.0f, 1.0f);
    if (d >= 0.999999f) {
        return Quat::identity();
    }
    if (d <= -0.999999f) {
        Vec3 axis = hint_axis - from * dot(hint_axis, from);
        if (length_sq(axis) <= 1e-8f) {
            axis = orthogonal_unit(from);
        } else {
            axis = normalize(axis);
        }
        return Quat::from_axis_angle(axis, std::numbers::pi_v<float>);
    }
    const Vec3 c = cross(from, to);
    const float s = std::sqrt((1.0f + d) * 2.0f);
    const float inv_s = 1.0f / std::max(s, 1e-8f);
    return Quat(c.x * inv_s, c.y * inv_s, c.z * inv_s, s * 0.5f).normalized();
}

void apply_model_delta_rotation(const Skeleton& skel,
                                uint32_t joint_idx,
                                Quat delta_model_rot,
                                std::span<const Mat4> globals,
                                std::span<PoseTrs> local_pose) noexcept {
    const int32_t parent_idx = skel.joints[joint_idx].parent_index;
    const Quat parent_rot = (parent_idx >= 0 && static_cast<uint32_t>(parent_idx) < globals.size())
        ? mat4_to_rotation_quat(globals[static_cast<uint32_t>(parent_idx)])
        : Quat::identity();
    // G_parent * R_local_new = delta_model_rot * G_parent * R_local_old
    // => R_local_new = (G_parent^-1 * delta_model_rot * G_parent) * R_local_old
    const Quat local_delta = (parent_rot.conjugate() * delta_model_rot * parent_rot).normalized();
    local_pose[joint_idx].rotation = (local_delta * local_pose[joint_idx].rotation.normalized()).normalized();
}

Vec3 constrain_direction_to_cone(Vec3 dir, Vec3 ref_dir, float max_cone_deg) noexcept {
    if (!std::isfinite(max_cone_deg) || max_cone_deg <= 0.0f || max_cone_deg >= 179.9f) {
        return dir;
    }
    const float max_rad = radians(max_cone_deg);
    const float cos_max = std::cos(max_rad);
    const float d = std::clamp(dot(dir, ref_dir), -1.0f, 1.0f);
    if (d >= cos_max) {
        return dir;
    }
    Vec3 perp = dir - ref_dir * d;
    if (length_sq(perp) <= 1e-10f) {
        perp = orthogonal_unit(ref_dir);
    } else {
        perp = normalize(perp);
    }
    return normalize_safe(ref_dir * cos_max + perp * std::sin(max_rad), ref_dir);
}

} // namespace

Vec3 world_to_skeleton_point(const Mat4& entity_world_matrix, Vec3 world_pos) noexcept {
    const Mat4 inv = entity_world_matrix.inverse();
    const Vec4 p = inv * Vec4(world_pos.x, world_pos.y, world_pos.z, 1.0f);
    return Vec3(p.x, p.y, p.z);
}

TwoBoneIkResult solve_two_bone_ik(const Skeleton& skel,
                                  std::span<PoseTrs> local_pose,
                                  const TwoBoneIkParams& params) {
    TwoBoneIkResult res{};
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    if (n == 0u ||
        params.root_joint >= n || params.mid_joint >= n || params.end_joint >= n ||
        params.root_joint == params.mid_joint ||
        params.mid_joint == params.end_joint ||
        params.root_joint == params.end_joint ||
        !is_finite_vec3(params.target_pos)) {
        return res;
    }

    const float weight = std::clamp(params.weight, 0.0f, 1.0f);
    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), n);
    compute_global_transforms(skel, local_pose, gspan);

    const Vec3 p_root = mat4_translation(globals[params.root_joint]);
    const Vec3 p_mid = mat4_translation(globals[params.mid_joint]);
    const Vec3 p_end = mat4_translation(globals[params.end_joint]);

    if (weight <= 1e-6f) {
        res.valid = true;
        res.end_pos = p_end;
        res.final_error = length(p_end - params.target_pos);
        return res;
    }

    const Vec3 v1 = p_mid - p_root;
    const Vec3 v2 = p_end - p_mid;
    const float L1 = length(v1);
    const float L2 = length(v2);
    if (L1 <= 1e-6f || L2 <= 1e-6f) {
        return res;
    }

    const Quat orig_root_rot = local_pose[params.root_joint].rotation.normalized();
    const Quat orig_mid_rot = local_pose[params.mid_joint].rotation.normalized();

    const Vec3 to_target = params.target_pos - p_root;
    const float d_raw = length(to_target);
    const float ext_ratio = std::clamp(params.max_extension_ratio, 0.5f, 0.9999f);
    const float d_min = std::abs(L1 - L2) + 1e-4f;
    const float d_max = std::max((L1 + L2) * ext_ratio, d_min + 1e-4f);
    const float d = std::clamp(d_raw, d_min, d_max);
    res.clamped = (d_raw > d_max || d_raw < d_min);

    const Vec3 cur_root_to_end = normalize_safe(p_end - p_root, normalize_safe(v1, Vec3(0.0f, 1.0f, 0.0f)));
    const Vec3 target_dir = (d_raw > 1e-6f) ? (to_target * (1.0f / d_raw)) : cur_root_to_end;

    // Law of cosines for shoulder/root angle relative to target_dir
    const float cos_root = std::clamp((L1 * L1 + d * d - L2 * L2) / (2.0f * L1 * d), -1.0f, 1.0f);
    const float sin_root = std::sqrt(std::max(0.0f, 1.0f - cos_root * cos_root));

    // Determine bend plane unit vector perpendicular to target_dir pointing toward pole / mid-joint
    Vec3 pole_perp = Vec3::zero();
    if (params.use_pole_target && is_finite_vec3(params.pole_target)) {
        const Vec3 pv = params.pole_target - p_root;
        pole_perp = pv - target_dir * dot(pv, target_dir);
    }
    if (length_sq(pole_perp) <= 1e-8f) {
        // Fallback to current elbow bend direction projected perpendicular to target_dir
        pole_perp = v1 - target_dir * dot(v1, target_dir);
    }
    if (length_sq(pole_perp) <= 1e-8f) {
        // Strictly collinear rest pose and pole: deterministic orthogonal plane
        pole_perp = orthogonal_unit(target_dir);
    } else {
        pole_perp = normalize(pole_perp);
    }

    const Vec3 desired_mid = p_root + target_dir * (L1 * cos_root) + pole_perp * (L1 * sin_root);
    const Vec3 desired_end = p_root + target_dir * d;

    // Step 1: Rotate root joint so upper bone aligns with (desired_mid - p_root)
    const Vec3 cur_u1 = normalize_safe(v1, Vec3(0.0f, 1.0f, 0.0f));
    const Vec3 dst_u1 = normalize_safe(desired_mid - p_root, target_dir);
    const Quat dq_root = quat_from_to_unit(cur_u1, dst_u1, pole_perp);
    apply_model_delta_rotation(skel, params.root_joint, dq_root, gspan, local_pose);

    // Step 2: Recompute globals and rotate mid joint so lower bone aligns with (desired_end - desired_mid)
    compute_global_transforms(skel, local_pose, gspan);
    const Vec3 mid_after_root = mat4_translation(globals[params.mid_joint]);
    const Vec3 end_after_root = mat4_translation(globals[params.end_joint]);
    const Vec3 cur_u2 = normalize_safe(end_after_root - mid_after_root, dst_u1);
    const Vec3 dst_u2 = normalize_safe(desired_end - mid_after_root, target_dir);
    const Quat dq_mid = quat_from_to_unit(cur_u2, dst_u2, pole_perp);
    apply_model_delta_rotation(skel, params.mid_joint, dq_mid, gspan, local_pose);

    // Blend by IK weight if partial
    if (weight < 0.9999f) {
        local_pose[params.root_joint].rotation =
            Quat::slerp(orig_root_rot, local_pose[params.root_joint].rotation.normalized(), weight).normalized();
        local_pose[params.mid_joint].rotation =
            Quat::slerp(orig_mid_rot, local_pose[params.mid_joint].rotation.normalized(), weight).normalized();
    }

    compute_global_transforms(skel, local_pose, gspan);
    res.valid = true;
    res.end_pos = mat4_translation(globals[params.end_joint]);
    res.final_error = length(res.end_pos - params.target_pos);
    return res;
}

FabrikIkResult solve_fabrik_ik(const Skeleton& skel,
                               std::span<PoseTrs> local_pose,
                               const FabrikIkParams& params) {
    FabrikIkResult res{};
    const uint32_t n_skel = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(), local_pose.size(), kMaxSkeletonJoints
    }));
    const size_t chain_len = params.chain_joints.size();
    if (n_skel == 0u || chain_len < 2u || !is_finite_vec3(params.target_pos)) {
        return res;
    }

    std::unordered_set<uint32_t> seen;
    seen.reserve(chain_len);
    for (uint32_t j : params.chain_joints) {
        if (j >= n_skel || !seen.insert(j).second) {
            return res;
        }
    }

    const float weight = std::clamp(params.weight, 0.0f, 1.0f);
    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), n_skel);
    compute_global_transforms(skel, local_pose, gspan);

    std::vector<Vec3> pts(chain_len);
    for (size_t i = 0; i < chain_len; ++i) {
        pts[i] = mat4_translation(globals[params.chain_joints[i]]);
    }

    if (weight <= 1e-6f) {
        res.valid = true;
        res.end_pos = pts.back();
        res.final_error = length(pts.back() - params.target_pos);
        res.converged = (res.final_error <= std::max(params.tolerance, 1e-6f));
        return res;
    }

    std::vector<float> lengths(chain_len - 1u, 0.0f);
    for (size_t i = 0; i + 1u < chain_len; ++i) {
        lengths[i] = length(pts[i + 1u] - pts[i]);
        if (lengths[i] <= 1e-6f) {
            return res;
        }
    }

    std::vector<Quat> orig_rots(chain_len - 1u);
    for (size_t i = 0; i + 1u < chain_len; ++i) {
        orig_rots[i] = local_pose[params.chain_joints[i]].rotation.normalized();
    }

    const Vec3 origin = pts[0];
    Vec3 root_ref_dir = normalize_safe(pts[1] - pts[0], Vec3(0.0f, 1.0f, 0.0f));
    {
        const int32_t p_root = skel.joints[params.chain_joints[0]].parent_index;
        if (p_root >= 0 && static_cast<uint32_t>(p_root) < n_skel) {
            const Vec3 parent_pos = mat4_translation(globals[static_cast<uint32_t>(p_root)]);
            const Vec3 from_parent = origin - parent_pos;
            if (length_sq(from_parent) > 1e-8f) {
                root_ref_dir = normalize(from_parent);
            }
        }
    }

    auto cone_limit_for = [&](size_t i) noexcept -> float {
        if (!params.max_cone_angles_deg.empty()) {
            return (i < params.max_cone_angles_deg.size()) ? params.max_cone_angles_deg[i] : 180.0f;
        }
        return params.default_max_cone_angle_deg;
    };

    const float tol = std::max(params.tolerance, 1e-6f);
    const uint32_t max_iters = std::max(params.max_iterations, 1u);

    // Check if target is already within tolerance
    if (length(pts.back() - params.target_pos) <= tol) {
        res.valid = true;
        res.converged = true;
        res.iterations = 0;
        res.end_pos = pts.back();
        res.final_error = length(pts.back() - params.target_pos);
        return res;
    }

    // If initial chain is strictly collinear with target, perturb mid-point slightly on backward pass
    // so FABRIK can bend smoothly instead of locking at 180 degrees.
    {
        const Vec3 tdir = normalize_safe(params.target_pos - origin, root_ref_dir);
        bool all_collinear = true;
        for (size_t i = 1; i + 1u < chain_len; ++i) {
            const Vec3 offset = (pts[i] - origin) - tdir * dot(pts[i] - origin, tdir);
            if (length_sq(offset) > 1e-6f) {
                all_collinear = false;
                break;
            }
        }
        if (all_collinear && chain_len >= 3u) {
            const Vec3 nudge = orthogonal_unit(tdir) * (lengths[0] * 0.02f);
            pts[1] = pts[1] + nudge;
        }
    }

    uint32_t iter = 0;
    for (; iter < max_iters; ++iter) {
        // Backward reaching (effector -> root)
        pts.back() = params.target_pos;
        for (size_t k = chain_len - 1u; k-- > 0;) {
            const Vec3 dir = normalize_safe(pts[k] - pts[k + 1u], -root_ref_dir);
            pts[k] = pts[k + 1u] + dir * lengths[k];
        }

        // Forward reaching (root -> effector) with angular cone constraints
        pts[0] = origin;
        for (size_t i = 0; i + 1u < chain_len; ++i) {
            const Vec3 ref_dir = (i == 0u)
                ? root_ref_dir
                : normalize_safe(pts[i] - pts[i - 1u], root_ref_dir);
            Vec3 dir = normalize_safe(pts[i + 1u] - pts[i], ref_dir);
            dir = constrain_direction_to_cone(dir, ref_dir, cone_limit_for(i));
            pts[i + 1u] = pts[i] + dir * lengths[i];
        }

        const float err = length(pts.back() - params.target_pos);
        if (err <= tol) {
            res.converged = true;
            ++iter;
            break;
        }
    }

    // Write solved target bone directions back into local joint rotations top-down
    for (size_t i = 0; i + 1u < chain_len; ++i) {
        compute_global_transforms(skel, local_pose, gspan);
        const uint32_t ji = params.chain_joints[i];
        const uint32_t jnext = params.chain_joints[i + 1u];
        const Vec3 cur_start = mat4_translation(globals[ji]);
        const Vec3 cur_end = mat4_translation(globals[jnext]);
        const Vec3 cur_dir = normalize_safe(cur_end - cur_start, root_ref_dir);
        const Vec3 dst_dir = normalize_safe(pts[i + 1u] - pts[i], cur_dir);
        const Quat dq = quat_from_to_unit(cur_dir, dst_dir);
        apply_model_delta_rotation(skel, ji, dq, gspan, local_pose);
    }

    if (weight < 0.9999f) {
        for (size_t i = 0; i + 1u < chain_len; ++i) {
            const uint32_t ji = params.chain_joints[i];
            local_pose[ji].rotation =
                Quat::slerp(orig_rots[i], local_pose[ji].rotation.normalized(), weight).normalized();
        }
    }

    compute_global_transforms(skel, local_pose, gspan);
    res.valid = true;
    res.iterations = iter;
    res.end_pos = mat4_translation(globals[params.chain_joints.back()]);
    res.final_error = length(res.end_pos - params.target_pos);
    if (res.final_error <= tol) {
        res.converged = true;
    }
    return res;
}

} // namespace stratum::animation
