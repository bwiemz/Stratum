#include "stratum/animation/motion_matching.hpp"
#include "stratum/core/hash.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>

namespace stratum::animation {

namespace {

constexpr float kHalfLifeLn2 = 0.69314718055994530942f;

[[nodiscard]] inline float safe_finite(float v, float fallback = 0.0f) noexcept {
    return std::isfinite(v) ? v : fallback;
}

[[nodiscard]] inline Vec3 mat4_translation(const Mat4& m) noexcept {
    return Vec3(m.cols[3].x, m.cols[3].y, m.cols[3].z);
}

[[nodiscard]] inline float extract_yaw_from_quat(Quat q) noexcept {
    const Vec3 fwd = q.normalized().rotate(Vec3(0.0f, 0.0f, 1.0f));
    const float h2 = fwd.x * fwd.x + fwd.z * fwd.z;
    if (h2 <= 1e-10f) {
        return 0.0f;
    }
    return std::atan2(fwd.x, fwd.z);
}

[[nodiscard]] inline float wrap_angle_pi(float a) noexcept {
    while (a > kPi) a -= kTwoPi;
    while (a < -kPi) a += kTwoPi;
    return a;
}

[[nodiscard]] inline Float2 rotate_xz_by_yaw(Float2 v, float yaw_rad) noexcept {
    const float c = std::cos(yaw_rad);
    const float s = std::sin(yaw_rad);
    // Rotation about +Y by +yaw_rad maps (0, 1) -> (sin(yaw), cos(yaw))
    return Float2{v.x * c + v.y * s, -v.x * s + v.y * c};
}

[[nodiscard]] inline Float2 world_to_local_xz(Float2 world_delta, float ref_yaw) noexcept {
    // Inverse yaw rotation (-ref_yaw)
    return rotate_xz_by_yaw(world_delta, -ref_yaw);
}

[[nodiscard]] inline float eval_aabb_lower_bound(
    const std::array<float, kMotionFeatureDim>& box_min,
    const std::array<float, kMotionFeatureDim>& box_max,
    const std::array<float, kMotionFeatureDim>& q,
    const std::array<float, kMotionFeatureDim>& w) noexcept {
    float lb = 0.0f;
    for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
        if (w[d] == 0.0f) {
            continue;
        }
        float diff = 0.0f;
        if (q[d] < box_min[d]) {
            diff = box_min[d] - q[d];
        } else if (q[d] > box_max[d]) {
            diff = q[d] - box_max[d];
        }
        const float sq = diff * diff;
        const float term = sq * w[d];
        lb = lb + term;
    }
    return lb;
}

// Strict IEEE-754 scalar reference kernel for a single 8-wide SoA block.
inline void eval_block_scalar(const MotionFeatureBlock8& blk,
                              const std::array<float, kMotionFeatureDim>& q,
                              const std::array<float, kMotionFeatureDim>& w,
                              float out_costs[8]) noexcept {
    for (uint32_t lane = 0u; lane < blk.valid_count; ++lane) {
        float acc = 0.0f;
        for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
            if (w[d] == 0.0f) {
                continue;
            }
            const float diff = q[d] - blk.ch[d][lane];
            const float sq = diff * diff;
            const float term = sq * w[d];
            acc = acc + term;
        }
        out_costs[lane] = acc;
    }
}

// Strict IEEE-754 AVX2 kernel (NO FMA contraction!) producing bit-exact results vs eval_block_scalar.
inline void eval_block_avx2(const MotionFeatureBlock8& blk,
                            const std::array<float, kMotionFeatureDim>& q,
                            const std::array<float, kMotionFeatureDim>& w,
                            float out_costs[8]) noexcept {
#if STRATUM_HAS_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
        if (w[d] == 0.0f) {
            continue;
        }
        const __m256 qv = _mm256_set1_ps(q[d]);
        const __m256 fv = _mm256_load_ps(blk.ch[d]);
        const __m256 wv = _mm256_set1_ps(w[d]);
        const __m256 diff = _mm256_sub_ps(qv, fv);
        const __m256 sq = _mm256_mul_ps(diff, diff);
        const __m256 term = _mm256_mul_ps(sq, wv);
        acc = _mm256_add_ps(acc, term);
    }
    alignas(32) float tmp[8]{};
    _mm256_store_ps(tmp, acc);
    for (uint32_t lane = 0u; lane < blk.valid_count; ++lane) {
        out_costs[lane] = tmp[lane];
    }
#else
    eval_block_scalar(blk, q, w, out_costs);
#endif
}

[[nodiscard]] inline bool tag_filter_passes(uint32_t frame_tags,
                                            uint32_t required_tags,
                                            uint32_t allowed_tags) noexcept {
    if ((frame_tags & required_tags) != required_tags) {
        return false;
    }
    if (allowed_tags != MotionTag_All && (frame_tags & allowed_tags) == 0u) {
        return false;
    }
    return true;
}

[[nodiscard]] inline bool cluster_tag_passes(uint32_t union_tags,
                                             uint32_t required_tags,
                                             uint32_t allowed_tags) noexcept {
    if ((union_tags & required_tags) != required_tags) {
        return false;
    }
    if (allowed_tags != MotionTag_All && (union_tags & allowed_tags) == 0u) {
        return false;
    }
    return true;
}

[[nodiscard]] inline bool is_better_candidate(float cost,
                                              uint32_t clip_idx,
                                              uint32_t frame_idx,
                                              const MotionSearchResult& best) noexcept {
    if (!best.valid) {
        return true;
    }
    if (cost < best.cost) {
        return true;
    }
    if (cost > best.cost) {
        return false;
    }
    if (clip_idx != best.clip_index) {
        return clip_idx < best.clip_index;
    }
    return frame_idx < best.frame_index;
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

inline void mix_u64(uint64_t& h, uint64_t v) noexcept {
    for (unsigned s = 0u; s < 64u; s += 8u) {
        mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void mix_f32(uint64_t& h, float v) noexcept {
    if (!std::isfinite(v) || v == 0.0f) {
        v = 0.0f;
    }
    mix_u32(h, std::bit_cast<uint32_t>(v));
}

inline void mix_f2(uint64_t& h, Float2 v) noexcept {
    mix_f32(h, v.x);
    mix_f32(h, v.y);
}

inline void mix_f3(uint64_t& h, Float3 v) noexcept {
    mix_f32(h, v.x);
    mix_f32(h, v.y);
    mix_f32(h, v.z);
}

// Recursive deterministic median-split clustering along widest feature extent.
void partition_leaf_ranges(std::vector<uint32_t>& order,
                           size_t begin,
                           size_t end,
                           const std::vector<std::array<float, kMotionFeatureDim>>& norm_feats,
                           const std::vector<MotionDatabaseFrameMeta>& frames,
                           std::vector<std::pair<size_t, size_t>>& out_leaves) {
    const size_t count = end - begin;
    if (count == 0u) {
        return;
    }
    if (count <= kMotionLeafClusterMaxFrames) {
        out_leaves.emplace_back(begin, end);
        return;
    }

    uint32_t best_dim = 0u;
    float best_span = -1.0f;
    for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
        float mn = std::numeric_limits<float>::max();
        float mx = -std::numeric_limits<float>::max();
        for (size_t i = begin; i < end; ++i) {
            const float v = norm_feats[order[i]][d];
            mn = std::min(mn, v);
            mx = std::max(mx, v);
        }
        const float span = mx - mn;
        if (span > best_span) {
            best_span = span;
            best_dim = d;
        }
    }

    // Deterministic full sort on (feature[best_dim], clip_index, frame_index) so cluster layout is STL-invariant.
    std::sort(order.begin() + static_cast<std::ptrdiff_t>(begin),
              order.begin() + static_cast<std::ptrdiff_t>(end),
              [&](uint32_t a, uint32_t b) noexcept {
                  const float va = norm_feats[a][best_dim];
                  const float vb = norm_feats[b][best_dim];
                  if (va != vb) return va < vb;
                  if (frames[a].clip_index != frames[b].clip_index) {
                      return frames[a].clip_index < frames[b].clip_index;
                  }
                  return frames[a].frame_index < frames[b].frame_index;
              });

    const size_t mid = begin + (count / 2u);
    partition_leaf_ranges(order, begin, mid, norm_feats, frames, out_leaves);
    partition_leaf_ranges(order, mid, end, norm_feats, frames, out_leaves);
}

} // namespace

std::array<float, kMotionFeatureDim> MotionFeatureWeights::to_channel_weights() const noexcept {
    std::array<float, kMotionFeatureDim> w{};
    const float w_tpos = std::max(safe_finite(trajectory_pos_w, 1.0f), 0.0f);
    const float w_tdir = std::max(safe_finite(trajectory_dir_w, 1.0f), 0.0f);
    const float w_ppos = std::max(safe_finite(pose_pos_w, 1.0f), 0.0f);
    const float w_pvel = std::max(safe_finite(pose_vel_w, 1.0f), 0.0f);
    const float w_hvel = std::max(safe_finite(hip_vel_w, 1.0f), 0.0f);

    for (uint32_t i = 0u; i < 6u; ++i)  w[i] = w_tpos;
    for (uint32_t i = 6u; i < 12u; ++i) w[i] = w_tdir;
    for (uint32_t i = 12u; i < 15u; ++i) w[i] = w_ppos;
    for (uint32_t i = 15u; i < 18u; ++i) w[i] = w_pvel;
    for (uint32_t i = 18u; i < 21u; ++i) w[i] = w_ppos;
    for (uint32_t i = 21u; i < 24u; ++i) w[i] = w_pvel;
    for (uint32_t i = 24u; i < 27u; ++i) w[i] = w_hvel;
    return w;
}

std::array<float, kMotionFeatureDim> MotionQuery::to_raw_vector() const noexcept {
    std::array<float, kMotionFeatureDim> r{};
    for (uint32_t h = 0u; h < kMotionTrajectoryHorizons; ++h) {
        r[h * 2u + 0u] = safe_finite(future_pos_xz[h].x);
        r[h * 2u + 1u] = safe_finite(future_pos_xz[h].y);
        r[6u + h * 2u + 0u] = safe_finite(future_dir_xz[h].x);
        r[6u + h * 2u + 1u] = safe_finite(future_dir_xz[h].y);
    }
    r[12] = safe_finite(left_foot_pos.x);
    r[13] = safe_finite(left_foot_pos.y);
    r[14] = safe_finite(left_foot_pos.z);
    r[15] = safe_finite(left_foot_vel.x);
    r[16] = safe_finite(left_foot_vel.y);
    r[17] = safe_finite(left_foot_vel.z);
    r[18] = safe_finite(right_foot_pos.x);
    r[19] = safe_finite(right_foot_pos.y);
    r[20] = safe_finite(right_foot_pos.z);
    r[21] = safe_finite(right_foot_vel.x);
    r[22] = safe_finite(right_foot_vel.y);
    r[23] = safe_finite(right_foot_vel.z);
    r[24] = safe_finite(hip_vel.x);
    r[25] = safe_finite(hip_vel.y);
    r[26] = safe_finite(hip_vel.z);
    return r;
}

void MotionDatabase::clear() noexcept {
    frames_.clear();
    norm_features_.clear();
    blocks_.clear();
    leaf_clusters_.clear();
    super_clusters_.clear();
    mean_.fill(0.0f);
    inv_std_.fill(1.0f);
    db_hash_ = 0ULL;
    root_joint_ = -1;
    hips_joint_ = -1;
    left_foot_joint_ = -1;
    right_foot_joint_ = -1;
}

Status MotionDatabase::bake(const Skeleton& skeleton,
                            std::span<const AnimationClip> clips,
                            std::span<const MotionClipEntry> entries,
                            const MotionFeatureSchema& schema) {
    clear();
    if (!skeleton.is_valid() || skeleton.joints.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "MotionDatabase::bake requires valid skeleton"));
    }
    if (clips.empty() || entries.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "MotionDatabase::bake requires non-empty clips and entries"));
    }
    if (!std::isfinite(schema.sample_rate_hz) || schema.sample_rate_hz < 1.0f || schema.sample_rate_hz > 240.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "MotionDatabase::bake invalid sample_rate_hz"));
    }

    schema_ = schema;
    root_joint_ = skeleton.find_joint(schema.root_joint_name);
    if (root_joint_ < 0) root_joint_ = 0;
    hips_joint_ = skeleton.find_joint(schema.hips_joint_name);
    if (hips_joint_ < 0) hips_joint_ = root_joint_;
    left_foot_joint_ = skeleton.find_joint(schema.left_foot_joint_name);
    right_foot_joint_ = skeleton.find_joint(schema.right_foot_joint_name);

    const uint32_t jcount = skeleton.joint_count();
    const float sample_dt = 1.0f / schema.sample_rate_hz;
    std::vector<PoseTrs> pose_cur(jcount);
    std::vector<PoseTrs> pose_prev(jcount);
    std::vector<PoseTrs> pose_fut(jcount);
    std::vector<Mat4> globals_cur(jcount);
    std::vector<Mat4> globals_prev(jcount);

    std::vector<std::array<float, kMotionFeatureDim>> raw_features;
    std::vector<float> left_speeds;
    std::vector<float> right_speeds;
    std::vector<float> left_heights;
    std::vector<float> right_heights;
    float min_left_y = std::numeric_limits<float>::max();
    float min_right_y = std::numeric_limits<float>::max();

    auto sample_root_pos_yaw = [&](const AnimationClip& clip,
                                   const MotionClipEntry& entry,
                                   float t_raw,
                                   Vec3& out_root_pos,
                                   float& out_yaw) {
        const float dur = std::max(clip.duration_sec, 1e-5f);
        int32_t wraps = 0;
        float t_mod = t_raw;
        if (entry.looping && dur > 1e-5f) {
            wraps = static_cast<int32_t>(std::floor(t_raw / dur));
            t_mod = t_raw - static_cast<float>(wraps) * dur;
        } else {
            t_mod = std::clamp(t_raw, 0.0f, dur);
        }

        const PoseTrs rest = skeleton.joints[static_cast<size_t>(root_joint_)].rest_trs();
        const PoseTrs p_t = clip.sample_joint_clamped(static_cast<uint32_t>(root_joint_), t_mod, rest);
        const PoseTrs p_0 = clip.sample_joint_clamped(static_cast<uint32_t>(root_joint_), 0.0f, rest);
        const PoseTrs p_end = clip.sample_joint_clamped(static_cast<uint32_t>(root_joint_), dur, rest);

        const Vec3 loop_disp = Vec3(p_end.position) - Vec3(p_0.position);
        const float loop_yaw = wrap_angle_pi(extract_yaw_from_quat(p_end.rotation) - extract_yaw_from_quat(p_0.rotation));

        Vec3 pos = Vec3(p_t.position) + loop_disp * static_cast<float>(wraps);
        float yaw = extract_yaw_from_quat(p_t.rotation) + loop_yaw * static_cast<float>(wraps);

        // Apply optional synthetic root locomotion for in-place clips
        const Vec3 syn_v(entry.synthetic_root_velocity);
        const float syn_w = safe_finite(entry.synthetic_yaw_rate_rad);
        if (length_sq(syn_v) > 1e-10f || std::abs(syn_w) > 1e-6f) {
            if (std::abs(syn_w) > 1e-5f) {
                const float angle = syn_w * t_raw;
                const float speed_x = syn_v.x;
                const float speed_z = syn_v.z;
                // Integrate velocity rotating at constant yaw rate syn_w
                const float s = std::sin(angle);
                const float c = std::cos(angle);
                const float dx = (speed_x * s + speed_z * (1.0f - c)) / syn_w;
                const float dz = (speed_z * s - speed_x * (1.0f - c)) / syn_w;
                pos = pos + Vec3(dx, syn_v.y * t_raw, dz);
                yaw += angle;
            } else {
                pos = pos + syn_v * t_raw;
            }
        }
        out_root_pos = pos;
        out_yaw = yaw;
    };

    for (const MotionClipEntry& entry : entries) {
        if (entry.clip_index >= clips.size()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "MotionClipEntry references out-of-range clip_index"));
        }
        if (!std::isfinite(entry.trim_start_sec) || !std::isfinite(entry.trim_end_sec) ||
            !std::isfinite(entry.synthetic_root_velocity.x) ||
            !std::isfinite(entry.synthetic_root_velocity.y) ||
            !std::isfinite(entry.synthetic_root_velocity.z) ||
            !std::isfinite(entry.synthetic_yaw_rate_rad)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "MotionClipEntry contains non-finite trim or velocity parameters"));
        }
        const AnimationClip& clip = clips[entry.clip_index];
        const float dur = std::max(clip.duration_sec, 0.0f);
        const float t_start = std::clamp(safe_finite(entry.trim_start_sec), 0.0f, dur);
        const float t_end = std::clamp(dur - std::max(safe_finite(entry.trim_end_sec), 0.0f), t_start, dur);
        const float span = std::max(t_end - t_start, 0.0f);
        const uint32_t n_frames = std::max(1u, static_cast<uint32_t>(std::floor(span * schema.sample_rate_hz + 1e-4f)) + 1u);

        for (uint32_t fi = 0u; fi < n_frames; ++fi) {
            const float t = std::min(t_start + static_cast<float>(fi) * sample_dt, t_end);
            const float t_prev = entry.looping ? (t - sample_dt) : std::max(t - sample_dt, 0.0f);
            const float dt_fd = std::max(t - t_prev, 1e-4f);

            skeleton.fill_rest_pose(pose_cur);
            clip.sample_pose(t, entry.looping, pose_cur);
            compute_global_transforms(skeleton, pose_cur, globals_cur);

            skeleton.fill_rest_pose(pose_prev);
            clip.sample_pose(t_prev, entry.looping, pose_prev);
            compute_global_transforms(skeleton, pose_prev, globals_prev);

            Vec3 root_pos_cur = Vec3::zero();
            float root_yaw_cur = 0.0f;
            sample_root_pos_yaw(clip, entry, t, root_pos_cur, root_yaw_cur);

            Vec3 root_pos_prev = Vec3::zero();
            float root_yaw_prev = 0.0f;
            sample_root_pos_yaw(clip, entry, t_prev, root_pos_prev, root_yaw_prev);

            const Vec3 root_vel_world = (root_pos_cur - root_pos_prev) * (1.0f / dt_fd);
            const Float2 root_vel_local_xz = world_to_local_xz(Float2{root_vel_world.x, root_vel_world.z}, root_yaw_cur);
            const float root_yaw_rate = wrap_angle_pi(root_yaw_cur - root_yaw_prev) / dt_fd;

            std::array<float, kMotionFeatureDim> feat{};

            // 1. Future root trajectory XZ positions & facing directions in character-local space
            for (uint32_t hi = 0u; hi < kMotionTrajectoryHorizons; ++hi) {
                const float horizon = std::max(safe_finite(schema.trajectory_horizons[hi], 0.2f * static_cast<float>(hi + 1u)), 0.0f);
                Vec3 fut_pos = Vec3::zero();
                float fut_yaw = 0.0f;
                sample_root_pos_yaw(clip, entry, t + horizon, fut_pos, fut_yaw);

                const Float2 local_p = world_to_local_xz(
                    Float2{fut_pos.x - root_pos_cur.x, fut_pos.z - root_pos_cur.z}, root_yaw_cur);
                const float rel_yaw = wrap_angle_pi(fut_yaw - root_yaw_cur);
                feat[hi * 2u + 0u] = local_p.x;
                feat[hi * 2u + 1u] = local_p.y;
                feat[6u + hi * 2u + 0u] = std::sin(rel_yaw);
                feat[6u + hi * 2u + 1u] = std::cos(rel_yaw);
            }

            // 2. Character-local left/right foot positions & velocities + hip velocity
            const Vec3 root_m_cur = mat4_translation(globals_cur[static_cast<size_t>(root_joint_)]);
            const Vec3 root_m_prev = mat4_translation(globals_prev[static_cast<size_t>(root_joint_)]);

            Vec3 lf_pos = Vec3::zero(), lf_vel = Vec3::zero();
            float lf_world_speed = 999.0f;
            float lf_height = 0.0f;
            if (left_foot_joint_ >= 0 && static_cast<uint32_t>(left_foot_joint_) < jcount) {
                const Vec3 g_cur = mat4_translation(globals_cur[static_cast<size_t>(left_foot_joint_)]);
                const Vec3 g_prev = mat4_translation(globals_prev[static_cast<size_t>(left_foot_joint_)]);
                const Vec3 rel_cur = g_cur - root_m_cur;
                const Vec3 rel_prev = g_prev - root_m_prev;
                const Float2 p_xz = world_to_local_xz(Float2{rel_cur.x, rel_cur.z}, root_yaw_cur);
                lf_pos = Vec3(p_xz.x, rel_cur.y, p_xz.y);
                const Vec3 rel_vel = (rel_cur - rel_prev) * (1.0f / dt_fd);
                const Float2 v_xz = world_to_local_xz(Float2{rel_vel.x, rel_vel.z}, root_yaw_cur);
                lf_vel = Vec3(v_xz.x, rel_vel.y, v_xz.y);

                // World-space ankle velocity (including root motion!) for accurate foot-plant contact detection
                const Vec3 foot_world_vel = Vec3(
                    lf_vel.x + root_vel_local_xz.x,
                    lf_vel.y + root_vel_world.y,
                    lf_vel.z + root_vel_local_xz.y);
                lf_world_speed = length(foot_world_vel);
                lf_height = lf_pos.y;
                min_left_y = std::min(min_left_y, lf_height);
            }

            Vec3 rf_pos = Vec3::zero(), rf_vel = Vec3::zero();
            float rf_world_speed = 999.0f;
            float rf_height = 0.0f;
            if (right_foot_joint_ >= 0 && static_cast<uint32_t>(right_foot_joint_) < jcount) {
                const Vec3 g_cur = mat4_translation(globals_cur[static_cast<size_t>(right_foot_joint_)]);
                const Vec3 g_prev = mat4_translation(globals_prev[static_cast<size_t>(right_foot_joint_)]);
                const Vec3 rel_cur = g_cur - root_m_cur;
                const Vec3 rel_prev = g_prev - root_m_prev;
                const Float2 p_xz = world_to_local_xz(Float2{rel_cur.x, rel_cur.z}, root_yaw_cur);
                rf_pos = Vec3(p_xz.x, rel_cur.y, p_xz.y);
                const Vec3 rel_vel = (rel_cur - rel_prev) * (1.0f / dt_fd);
                const Float2 v_xz = world_to_local_xz(Float2{rel_vel.x, rel_vel.z}, root_yaw_cur);
                rf_vel = Vec3(v_xz.x, rel_vel.y, v_xz.y);

                const Vec3 foot_world_vel = Vec3(
                    rf_vel.x + root_vel_local_xz.x,
                    rf_vel.y + root_vel_world.y,
                    rf_vel.z + root_vel_local_xz.y);
                rf_world_speed = length(foot_world_vel);
                rf_height = rf_pos.y;
                min_right_y = std::min(min_right_y, rf_height);
            }

            Vec3 hip_vel = Vec3(root_vel_local_xz.x, root_vel_world.y, root_vel_local_xz.y);
            if (hips_joint_ >= 0 && hips_joint_ != root_joint_ && static_cast<uint32_t>(hips_joint_) < jcount) {
                const Vec3 h_cur = mat4_translation(globals_cur[static_cast<size_t>(hips_joint_)]) - root_m_cur;
                const Vec3 h_prev = mat4_translation(globals_prev[static_cast<size_t>(hips_joint_)]) - root_m_prev;
                const Vec3 hv = (h_cur - h_prev) * (1.0f / dt_fd);
                const Float2 hv_xz = world_to_local_xz(Float2{hv.x, hv.z}, root_yaw_cur);
                hip_vel = Vec3(hip_vel.x + hv_xz.x, hip_vel.y + hv.y, hip_vel.z + hv_xz.y);
            }

            feat[12] = lf_pos.x; feat[13] = lf_pos.y; feat[14] = lf_pos.z;
            feat[15] = lf_vel.x; feat[16] = lf_vel.y; feat[17] = lf_vel.z;
            feat[18] = rf_pos.x; feat[19] = rf_pos.y; feat[20] = rf_pos.z;
            feat[21] = rf_vel.x; feat[22] = rf_vel.y; feat[23] = rf_vel.z;
            feat[24] = hip_vel.x; feat[25] = hip_vel.y; feat[26] = hip_vel.z;

            raw_features.push_back(feat);
            left_speeds.push_back(lf_world_speed);
            right_speeds.push_back(rf_world_speed);
            left_heights.push_back(lf_height);
            right_heights.push_back(rf_height);

            MotionDatabaseFrameMeta meta{};
            meta.clip_index = entry.clip_index;
            meta.frame_index = fi;
            meta.time_sec = t;
            meta.tag_mask = entry.tag_mask;
            meta.looping = entry.looping;
            meta.root_velocity_local = Float3{root_vel_local_xz.x, root_vel_world.y, root_vel_local_xz.y};
            meta.root_yaw_rate_rad = root_yaw_rate;
            frames_.push_back(meta);
        }
    }

    if (frames_.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "MotionDatabase::bake produced zero frames"));
    }

    // Finalize auto-baked foot contact flags from ankle speed & height thresholds
    const float speed_thresh = std::max(safe_finite(schema.foot_plant_speed_threshold, 0.35f), 0.0f);
    const float height_thresh = std::max(safe_finite(schema.foot_plant_height_threshold, 0.14f), 0.0f);

    auto percentile_y = [](const std::vector<float>& heights) -> float {
        if (heights.empty()) return 0.0f;
        std::vector<float> sorted = heights;
        std::sort(sorted.begin(), sorted.end());
        const size_t idx = (sorted.size() * 5u) / 100u;
        return sorted[std::min(idx, sorted.size() - 1u)];
    };
    const float ref_left_y = (left_foot_joint_ >= 0) ? percentile_y(left_heights) : 0.0f;
    const float ref_right_y = (right_foot_joint_ >= 0) ? percentile_y(right_heights) : 0.0f;
    (void)min_left_y;
    (void)min_right_y;

    for (size_t i = 0; i < frames_.size(); ++i) {
        if (left_foot_joint_ >= 0) {
            frames_[i].left_planted =
                (left_speeds[i] <= speed_thresh) &&
                (left_heights[i] <= ref_left_y + height_thresh);
        }
        if (right_foot_joint_ >= 0) {
            frames_[i].right_planted =
                (right_speeds[i] <= speed_thresh) &&
                (right_heights[i] <= ref_right_y + height_thresh);
        }
    }

    // Per-channel mean & std-dev normalization
    const size_t n = raw_features.size();
    const double inv_n = 1.0 / static_cast<double>(n);
    std::array<double, kMotionFeatureDim> sum{};
    std::array<double, kMotionFeatureDim> sq_sum{};
    for (const auto& rf : raw_features) {
        for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
            const double v = static_cast<double>(rf[d]);
            sum[d] += v;
        }
    }
    for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
        mean_[d] = static_cast<float>(sum[d] * inv_n);
    }
    for (const auto& rf : raw_features) {
        for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
            const double diff = static_cast<double>(rf[d]) - static_cast<double>(mean_[d]);
            sq_sum[d] += diff * diff;
        }
    }
    for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
        const float std_dev = static_cast<float>(std::sqrt(sq_sum[d] * inv_n));
        inv_std_[d] = (std_dev >= 1e-3f) ? (1.0f / std_dev) : 1.0f;
    }

    norm_features_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
            norm_features_[i][d] = (raw_features[i][d] - mean_[d]) * inv_std_[d];
        }
    }

    // Build 2-level AABB Cluster BVH + 8-wide SoA blocks
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::vector<std::pair<size_t, size_t>> leaf_ranges;
    leaf_ranges.reserve((n + kMotionLeafClusterMaxFrames - 1u) / kMotionLeafClusterMaxFrames);
    partition_leaf_ranges(order, 0u, n, norm_features_, frames_, leaf_ranges);

    leaf_clusters_.reserve(leaf_ranges.size());
    for (const auto& [rbeg, rend] : leaf_ranges) {
        MotionLeafCluster leaf{};
        leaf.aabb_min.fill(std::numeric_limits<float>::max());
        leaf.aabb_max.fill(-std::numeric_limits<float>::max());
        leaf.tag_union_mask = 0u;
        leaf.block_begin = static_cast<uint32_t>(blocks_.size());

        for (size_t p = rbeg; p < rend; p += 8u) {
            MotionFeatureBlock8 blk{};
            const uint32_t lane_n = static_cast<uint32_t>(std::min<size_t>(8u, rend - p));
            blk.valid_count = lane_n;
            for (uint32_t lane = 0u; lane < lane_n; ++lane) {
                const uint32_t fi = order[p + lane];
                const auto& nf = norm_features_[fi];
                const MotionDatabaseFrameMeta& fm = frames_[fi];
                blk.meta_indices[lane] = fi;
                blk.clip_indices[lane] = fm.clip_index;
                blk.frame_indices[lane] = fm.frame_index;
                blk.tag_masks[lane] = fm.tag_mask;
                leaf.tag_union_mask |= fm.tag_mask;
                for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
                    const float v = nf[d];
                    blk.ch[d][lane] = v;
                    leaf.aabb_min[d] = std::min(leaf.aabb_min[d], v);
                    leaf.aabb_max[d] = std::max(leaf.aabb_max[d], v);
                }
            }
            blocks_.push_back(blk);
        }
        leaf.block_count = static_cast<uint32_t>(blocks_.size()) - leaf.block_begin;
        leaf_clusters_.push_back(leaf);
    }

    // Group consecutive leaves into Level-1 Super Clusters
    const size_t num_leaves = leaf_clusters_.size();
    super_clusters_.reserve((num_leaves + kMotionSuperClusterFanout - 1u) / kMotionSuperClusterFanout);
    for (size_t lb = 0u; lb < num_leaves; lb += kMotionSuperClusterFanout) {
        const size_t le = std::min(lb + kMotionSuperClusterFanout, num_leaves);
        MotionSuperCluster sc{};
        sc.aabb_min.fill(std::numeric_limits<float>::max());
        sc.aabb_max.fill(-std::numeric_limits<float>::max());
        sc.tag_union_mask = 0u;
        sc.leaf_begin = static_cast<uint32_t>(lb);
        sc.leaf_count = static_cast<uint32_t>(le - lb);
        for (size_t li = lb; li < le; ++li) {
            const MotionLeafCluster& lf = leaf_clusters_[li];
            sc.tag_union_mask |= lf.tag_union_mask;
            for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
                sc.aabb_min[d] = std::min(sc.aabb_min[d], lf.aabb_min[d]);
                sc.aabb_max[d] = std::max(sc.aabb_max[d], lf.aabb_max[d]);
            }
        }
        super_clusters_.push_back(sc);
    }

    // Deterministic database hash
    uint64_t h = kFnv1a64OffsetBasis;
    mix_u64(h, static_cast<uint64_t>(frames_.size()));
    mix_f32(h, schema_.sample_rate_hz);
    for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
        mix_f32(h, mean_[d]);
        mix_f32(h, inv_std_[d]);
    }
    for (size_t i = 0; i < frames_.size(); ++i) {
        mix_u32(h, frames_[i].clip_index);
        mix_u32(h, frames_[i].frame_index);
        mix_u32(h, frames_[i].tag_mask);
        mix_u8(h, frames_[i].left_planted ? 1u : 0u);
        mix_u8(h, frames_[i].right_planted ? 1u : 0u);
    }
    db_hash_ = (h == 0ULL) ? 1ULL : h;
    return {};
}

const MotionDatabaseFrameMeta* MotionDatabase::frame_meta(uint32_t db_frame_index) const noexcept {
    if (db_frame_index >= frames_.size()) {
        return nullptr;
    }
    return &frames_[db_frame_index];
}

uint32_t MotionDatabase::find_db_frame_for_clip_time(uint32_t clip_index, float time_sec) const noexcept {
    uint32_t best = UINT32_MAX;
    float best_dt = std::numeric_limits<float>::max();
    for (uint32_t i = 0u; i < static_cast<uint32_t>(frames_.size()); ++i) {
        if (frames_[i].clip_index != clip_index) {
            continue;
        }
        const float dt = std::abs(frames_[i].time_sec - time_sec);
        if (dt < best_dt) {
            best_dt = dt;
            best = i;
        }
    }
    return best;
}

std::array<float, kMotionFeatureDim> MotionDatabase::normalize_query(
    const std::array<float, kMotionFeatureDim>& raw) const noexcept {
    constexpr float kMaxNormCoord = 1e15f;
    std::array<float, kMotionFeatureDim> q{};
    for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
        const float r = safe_finite(raw[d], mean_[d]);
        const float norm = (r - mean_[d]) * inv_std_[d];
        q[d] = std::isfinite(norm) ? std::clamp(norm, -kMaxNormCoord, kMaxNormCoord)
                                   : ((r >= mean_[d]) ? kMaxNormCoord : -kMaxNormCoord);
    }
    return q;
}

bool MotionDatabase::get_normalized_frame_features(
    uint32_t db_frame_index,
    std::array<float, kMotionFeatureDim>& out_norm) const noexcept {
    if (db_frame_index >= norm_features_.size()) {
        return false;
    }
    out_norm = norm_features_[db_frame_index];
    return true;
}

MotionSearchResult MotionDatabase::search(const MotionQuery& query) const noexcept {
    MotionSearchResult best{};
    if (!is_valid()) {
        return best;
    }

    const std::array<float, kMotionFeatureDim> q_norm = normalize_query(query.to_raw_vector());
    const std::array<float, kMotionFeatureDim> w = query.weights.to_channel_weights();
    const uint32_t req_tags = query.required_tag_mask;
    const uint32_t allow_tags = query.allowed_tag_mask;
    const uint32_t cont_idx = query.continue_db_frame_index;
    const float cont_bias = safe_finite(query.continue_cost_bias, 0.0f);

    const bool use_avx2 =
        (query.backend == MotionSearchBackend::Auto) ||
        (query.backend == MotionSearchBackend::BvhAvx2) ||
        (query.backend == MotionSearchBackend::BruteForceAvx2);
    const bool use_bvh =
        (query.backend == MotionSearchBackend::Auto) ||
        (query.backend == MotionSearchBackend::BvhAvx2) ||
        (query.backend == MotionSearchBackend::BvhScalar);

    auto eval_single_frame_exact = [&](uint32_t fi) noexcept -> float {
        const auto& nf = norm_features_[fi];
        float acc = 0.0f;
        for (uint32_t d = 0u; d < kMotionFeatureDim; ++d) {
            if (w[d] == 0.0f) {
                continue;
            }
            const float diff = q_norm[d] - nf[d];
            const float sq = diff * diff;
            const float term = sq * w[d];
            acc = acc + term;
        }
        return acc;
    };

    auto commit_candidate = [&](uint32_t fi, float cost) noexcept {
        const MotionDatabaseFrameMeta& fm = frames_[fi];
        if (is_better_candidate(cost, fm.clip_index, fm.frame_index, best)) {
            best.valid = true;
            best.db_frame_index = fi;
            best.clip_index = fm.clip_index;
            best.frame_index = fm.frame_index;
            best.time_sec = fm.time_sec;
            best.cost = cost;
            best.tag_mask = fm.tag_mask;
            best.left_planted = fm.left_planted;
            best.right_planted = fm.right_planted;
        }
    };

    // Evaluate continuation frame first (O(1)) so BVH has a tight initial upper bound and
    // handles any sign of `continue_cost_bias` with exact mathematical parity vs brute-force!
    if (cont_idx < frames_.size()) {
        const MotionDatabaseFrameMeta& fm = frames_[cont_idx];
        if (tag_filter_passes(fm.tag_mask, req_tags, allow_tags)) {
            const float c = eval_single_frame_exact(cont_idx) + cont_bias;
            ++best.frames_evaluated;
            commit_candidate(cont_idx, c);
        }
    }

    auto scan_block = [&](const MotionFeatureBlock8& blk) noexcept {
        float costs[8]{};
        if (use_avx2) {
            eval_block_avx2(blk, q_norm, w, costs);
        } else {
            eval_block_scalar(blk, q_norm, w, costs);
        }
        for (uint32_t lane = 0u; lane < blk.valid_count; ++lane) {
            const uint32_t fi = blk.meta_indices[lane];
            if (fi == cont_idx) {
                continue; // Already evaluated with exact continuation bias
            }
            if (!tag_filter_passes(blk.tag_masks[lane], req_tags, allow_tags)) {
                continue;
            }
            ++best.frames_evaluated;
            commit_candidate(fi, costs[lane]);
        }
    };

    if (!use_bvh) {
        best.super_clusters_visited = static_cast<uint32_t>(super_clusters_.size());
        best.leaf_clusters_visited = static_cast<uint32_t>(leaf_clusters_.size());
        for (const MotionFeatureBlock8& blk : blocks_) {
            scan_block(blk);
        }
        return best;
    }

    // 2-Level AABB Cluster BVH Traversal (visit super-clusters in ascending lower-bound order!)
    struct ScoredCluster {
        uint32_t idx;
        float lb;
    };
    // Stack buffer for common DB sizes (avoids heap allocations in search hot path!)
    constexpr size_t kInlineSuperCap = 128u;
    std::array<ScoredCluster, kInlineSuperCap> inline_sc{};
    std::vector<ScoredCluster> heap_sc;
    ScoredCluster* sc_list = inline_sc.data();
    size_t sc_count = 0u;
    if (super_clusters_.size() > kInlineSuperCap) {
        heap_sc.resize(super_clusters_.size());
        sc_list = heap_sc.data();
    }

    for (uint32_t si = 0u; si < static_cast<uint32_t>(super_clusters_.size()); ++si) {
        const MotionSuperCluster& sc = super_clusters_[si];
        if (!cluster_tag_passes(sc.tag_union_mask, req_tags, allow_tags)) {
            ++best.clusters_pruned;
            continue;
        }
        const float lb = eval_aabb_lower_bound(sc.aabb_min, sc.aabb_max, q_norm, w);
        if (best.valid && lb > best.cost) {
            ++best.clusters_pruned;
            continue;
        }
        sc_list[sc_count++] = ScoredCluster{si, lb};
    }

    std::sort(sc_list, sc_list + sc_count, [](const ScoredCluster& a, const ScoredCluster& b) noexcept {
        if (a.lb != b.lb) return a.lb < b.lb;
        return a.idx < b.idx;
    });

    for (size_t k = 0u; k < sc_count; ++k) {
        if (best.valid && sc_list[k].lb > best.cost) {
            best.clusters_pruned += static_cast<uint32_t>(sc_count - k);
            break;
        }
        const MotionSuperCluster& sc = super_clusters_[sc_list[k].idx];
        ++best.super_clusters_visited;

        // Score & order leaves inside this super-cluster (fanout <= 8)
        std::array<ScoredCluster, kMotionSuperClusterFanout> leaves{};
        size_t leaf_n = 0u;
        const uint32_t max_leaves = std::min(sc.leaf_count, kMotionSuperClusterFanout);
        for (uint32_t l_off = 0u; l_off < max_leaves; ++l_off) {
            const uint32_t li = sc.leaf_begin + l_off;
            const MotionLeafCluster& lf = leaf_clusters_[li];
            if (!cluster_tag_passes(lf.tag_union_mask, req_tags, allow_tags)) {
                ++best.clusters_pruned;
                continue;
            }
            const float lb = eval_aabb_lower_bound(lf.aabb_min, lf.aabb_max, q_norm, w);
            if (best.valid && lb > best.cost) {
                ++best.clusters_pruned;
                continue;
            }
            leaves[leaf_n++] = ScoredCluster{li, lb};
        }
        // Small inline insertion sort (n <= 8): faster than introsort and avoids small-array bounds warnings
        for (size_t a = 1u; a < leaf_n; ++a) {
            const ScoredCluster key = leaves[a];
            size_t b = a;
            while (b > 0u && (key.lb < leaves[b - 1u].lb ||
                              (key.lb == leaves[b - 1u].lb && key.idx < leaves[b - 1u].idx))) {
                leaves[b] = leaves[b - 1u];
                --b;
            }
            leaves[b] = key;
        }

        for (size_t j = 0u; j < leaf_n; ++j) {
            if (best.valid && leaves[j].lb > best.cost) {
                best.clusters_pruned += static_cast<uint32_t>(leaf_n - j);
                break;
            }
            const MotionLeafCluster& lf = leaf_clusters_[leaves[j].idx];
            ++best.leaf_clusters_visited;
            for (uint32_t bi = 0u; bi < lf.block_count; ++bi) {
                scan_block(blocks_[lf.block_begin + bi]);
            }
        }
    }

    return best;
}

void MotionDatabase::extract_pose_query_features(const Skeleton& skeleton,
                                                 std::span<const PoseTrs> prev_pose,
                                                 std::span<const PoseTrs> curr_pose,
                                                 float dt,
                                                 MotionQuery& io_query) const noexcept {
    const uint32_t jcount = static_cast<uint32_t>(std::min<size_t>({
        skeleton.joints.size(), curr_pose.size(), kMaxSkeletonJoints
    }));
    if (jcount == 0u || root_joint_ < 0 || static_cast<uint32_t>(root_joint_) >= jcount) {
        return;
    }

    std::array<Mat4, kMaxSkeletonJoints> g_cur{};
    compute_global_transforms(skeleton, curr_pose, std::span<Mat4>(g_cur.data(), jcount));

    const bool has_prev = (prev_pose.size() >= jcount && std::isfinite(dt) && dt > 1e-6f);
    std::array<Mat4, kMaxSkeletonJoints> g_prev{};
    if (has_prev) {
        compute_global_transforms(skeleton, prev_pose, std::span<Mat4>(g_prev.data(), jcount));
    }

    const Vec3 root_cur = mat4_translation(g_cur[static_cast<size_t>(root_joint_)]);
    const Vec3 root_prev = has_prev ? mat4_translation(g_prev[static_cast<size_t>(root_joint_)]) : root_cur;
    const float inv_dt = has_prev ? (1.0f / dt) : 0.0f;

    if (left_foot_joint_ >= 0 && static_cast<uint32_t>(left_foot_joint_) < jcount) {
        const Vec3 p_cur = mat4_translation(g_cur[static_cast<size_t>(left_foot_joint_)]) - root_cur;
        io_query.left_foot_pos = p_cur.to_float3();
        if (has_prev) {
            const Vec3 p_prev = mat4_translation(g_prev[static_cast<size_t>(left_foot_joint_)]) - root_prev;
            io_query.left_foot_vel = ((p_cur - p_prev) * inv_dt).to_float3();
        }
    }
    if (right_foot_joint_ >= 0 && static_cast<uint32_t>(right_foot_joint_) < jcount) {
        const Vec3 p_cur = mat4_translation(g_cur[static_cast<size_t>(right_foot_joint_)]) - root_cur;
        io_query.right_foot_pos = p_cur.to_float3();
        if (has_prev) {
            const Vec3 p_prev = mat4_translation(g_prev[static_cast<size_t>(right_foot_joint_)]) - root_prev;
            io_query.right_foot_vel = ((p_cur - p_prev) * inv_dt).to_float3();
        }
    }
    if (hips_joint_ >= 0 && static_cast<uint32_t>(hips_joint_) < jcount && has_prev) {
        const Vec3 h_cur = mat4_translation(g_cur[static_cast<size_t>(hips_joint_)]) - root_cur;
        const Vec3 h_prev = mat4_translation(g_prev[static_cast<size_t>(hips_joint_)]) - root_prev;
        const Vec3 hv = (h_cur - h_prev) * inv_dt;
        io_query.hip_vel = Float3{
            io_query.hip_vel.x + hv.x,
            io_query.hip_vel.y + hv.y,
            io_query.hip_vel.z + hv.z
        };
    }
}

uint64_t MotionDatabase::estimated_bytes() const noexcept {
    return static_cast<uint64_t>(frames_.size()) * sizeof(MotionDatabaseFrameMeta) +
           static_cast<uint64_t>(norm_features_.size()) * sizeof(std::array<float, kMotionFeatureDim>) +
           static_cast<uint64_t>(blocks_.size()) * sizeof(MotionFeatureBlock8) +
           static_cast<uint64_t>(leaf_clusters_.size()) * sizeof(MotionLeafCluster) +
           static_cast<uint64_t>(super_clusters_.size()) * sizeof(MotionSuperCluster);
}

// --- LocomotionTrajectoryPredictor ---

void LocomotionTrajectoryPredictor::reset(float initial_facing_yaw) noexcept {
    current_vel_xz = {0.0f, 0.0f};
    current_acc_xz = {0.0f, 0.0f};
    current_facing_yaw = wrap_angle_pi(safe_finite(initial_facing_yaw));
    current_yaw_vel = 0.0f;
}

void LocomotionTrajectoryPredictor::update(float dt,
                                           Vec3 desired_vel_world,
                                           Vec3 desired_facing_dir_world) noexcept {
    if (!std::isfinite(dt) || dt <= 0.0f) {
        return;
    }
    const float goal_vx = safe_finite(desired_vel_world.x);
    const float goal_vz = safe_finite(desired_vel_world.z);
    spring_damper_track_f32(current_vel_xz.x, current_acc_xz.x, goal_vx, velocity_half_life_sec, dt);
    spring_damper_track_f32(current_vel_xz.y, current_acc_xz.y, goal_vz, velocity_half_life_sec, dt);

    const float fx = safe_finite(desired_facing_dir_world.x);
    const float fz = safe_finite(desired_facing_dir_world.z);
    if (fx * fx + fz * fz > 1e-8f) {
        const float goal_yaw = std::atan2(fx, fz);
        float yaw_diff = wrap_angle_pi(current_facing_yaw - goal_yaw);
        spring_damper_decay_f32(yaw_diff, current_yaw_vel, facing_half_life_sec, dt);
        current_facing_yaw = wrap_angle_pi(goal_yaw + yaw_diff);
    }
}

void LocomotionTrajectoryPredictor::predict_character_local(
    const MotionFeatureSchema& schema,
    Vec3 desired_vel_world,
    Vec3 desired_facing_dir_world,
    std::array<Float2, kMotionTrajectoryHorizons>& out_pos_xz,
    std::array<Float2, kMotionTrajectoryHorizons>& out_dir_xz) const noexcept {
    const float goal_vx = safe_finite(desired_vel_world.x);
    const float goal_vz = safe_finite(desired_vel_world.z);
    const float hl_v = std::max(safe_finite(velocity_half_life_sec, 0.14f), 1e-4f);
    const float yv = (2.0f * kHalfLifeLn2) / hl_v;

    const float j0x = current_vel_xz.x - goal_vx;
    const float j0z = current_vel_xz.y - goal_vz;
    const float j1x = current_acc_xz.x + j0x * yv;
    const float j1z = current_acc_xz.y + j0z * yv;

    const float fx = safe_finite(desired_facing_dir_world.x);
    const float fz = safe_finite(desired_facing_dir_world.z);
    const bool has_goal_dir = (fx * fx + fz * fz > 1e-8f);
    const float goal_yaw = has_goal_dir ? std::atan2(fx, fz) : current_facing_yaw;
    const float hl_f = std::max(safe_finite(facing_half_life_sec, 0.10f), 1e-4f);
    const float yf = (2.0f * kHalfLifeLn2) / hl_f;
    const float y0 = wrap_angle_pi(current_facing_yaw - goal_yaw);
    const float y1 = current_yaw_vel + y0 * yf;

    // Exact analytical integral of critically-damped velocity v(t) = v_goal + (j0 + j1*t)*e^(-y*t):
    //   x(T) = v_goal*T - e^(-y*T) * (j0/y + j1/y^2 + j1*T/y) + (j0/y + j1/y^2)
    const float inv_yv = 1.0f / yv;
    const float inv_yv2 = inv_yv * inv_yv;
    const float c0x = j0x * inv_yv + j1x * inv_yv2;
    const float c0z = j0z * inv_yv + j1z * inv_yv2;

    for (uint32_t hi = 0u; hi < kMotionTrajectoryHorizons; ++hi) {
        const float T = std::max(safe_finite(schema.trajectory_horizons[hi], 0.2f * static_cast<float>(hi + 1u)), 0.0f);
        const float ev = std::exp(-yv * T);
        const float dx_world = goal_vx * T + c0x - ev * (c0x + j1x * T * inv_yv);
        const float dz_world = goal_vz * T + c0z - ev * (c0z + j1z * T * inv_yv);

        out_pos_xz[hi] = world_to_local_xz(Float2{dx_world, dz_world}, current_facing_yaw);

        const float ef = std::exp(-yf * T);
        const float pred_yaw = wrap_angle_pi(goal_yaw + ef * (y0 + y1 * T));
        const float rel_yaw = wrap_angle_pi(pred_yaw - current_facing_yaw);
        out_dir_xz[hi] = Float2{std::sin(rel_yaw), std::cos(rel_yaw)};
    }
}

uint64_t LocomotionTrajectoryPredictor::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_f2(h, current_vel_xz);
    mix_f2(h, current_acc_xz);
    mix_f32(h, current_facing_yaw);
    mix_f32(h, current_yaw_vel);
    mix_f32(h, velocity_half_life_sec);
    mix_f32(h, facing_half_life_sec);
    return h;
}

// --- FootLockSolver ---

void FootLockSolver::reset() noexcept {
    left = FootLockChannel{};
    right = FootLockChannel{};
    max_planted_skate_m = 0.0f;
    lock_engagements = 0u;
}

void FootLockSolver::update_and_solve(float dt,
                                      bool left_planted,
                                      bool right_planted,
                                      const Mat4& entity_world_matrix,
                                      const Skeleton& skel,
                                      std::span<PoseTrs> local_pose,
                                      bool apply_ik) {
    if (!config.enabled || skel.joints.empty() || local_pose.size() < skel.joints.size()) {
        return;
    }
    const uint32_t jcount = static_cast<uint32_t>(std::min<size_t>(skel.joints.size(), kMaxSkeletonJoints));
    std::array<Mat4, kMaxSkeletonJoints> globals{};
    const auto gspan = std::span<Mat4>(globals.data(), jcount);
    compute_global_transforms(skel, local_pose, gspan);

    const float safe_dt = std::isfinite(dt) ? std::max(dt, 0.0f) : 0.0f;
    const float blend_sec = std::max(safe_finite(config.unlock_blend_sec, 0.10f), 1e-4f);
    const float max_stretch = std::max(safe_finite(config.max_lock_stretch_m, 0.45f), 0.05f);

    auto process_foot = [&](FootLockChannel& ch,
                            bool planted,
                            uint32_t hip_j,
                            uint32_t knee_j,
                            uint32_t ankle_j,
                            Float3 knee_pole_local) {
        if (hip_j >= jcount || knee_j >= jcount || ankle_j >= jcount) {
            ch.locked = false;
            ch.lock_weight = 0.0f;
            ch.prev_planted = planted;
            return;
        }

        const Vec3 anim_ankle_skel = mat4_translation(globals[ankle_j]);
        const Vec3 anim_ankle_world = entity_world_matrix.transform_point(anim_ankle_skel);

        if (planted && !ch.prev_planted) {
            // Rising edge: latch exact world-space foot anchor
            ch.locked_world_pos = anim_ankle_world.to_float3();
            ch.lock_weight = 1.0f;
            ch.locked = true;
            ++lock_engagements;
        } else if (planted) {
            if (!ch.locked) {
                ch.locked_world_pos = anim_ankle_world.to_float3();
                ch.locked = true;
            }
            ch.lock_weight = 1.0f;
            // Safety clamp if character teleported far away
            const Vec3 delta = Vec3(ch.locked_world_pos) - anim_ankle_world;
            const float dist = length(delta);
            if (dist > max_stretch) {
                ch.locked_world_pos = (anim_ankle_world + delta * (max_stretch / dist)).to_float3();
            }
        } else {
            // Smoothly release lock over unlock_blend_sec, but drop immediately on teleport discontinuity
            const Vec3 delta = Vec3(ch.locked_world_pos) - anim_ankle_world;
            if (length(delta) > max_stretch) {
                ch.lock_weight = 0.0f;
                ch.locked = false;
            } else {
                if (safe_dt > 0.0f && ch.lock_weight > 0.0f) {
                    ch.lock_weight = std::max(0.0f, ch.lock_weight - safe_dt / blend_sec);
                }
                ch.locked = (ch.lock_weight > 1e-5f);
            }
        }
        ch.prev_planted = planted;

        if (!apply_ik || ch.lock_weight <= 1e-5f) {
            ch.last_skate_m = 0.0f;
            return;
        }

        const Vec3 locked_skel = world_to_skeleton_point(entity_world_matrix, Vec3(ch.locked_world_pos));
        const Vec3 target_skel = lerp(anim_ankle_skel, locked_skel, ch.lock_weight);
        const Vec3 hip_skel = mat4_translation(globals[hip_j]);

        TwoBoneIkParams ikp{};
        ikp.root_joint = hip_j;
        ikp.mid_joint = knee_j;
        ikp.end_joint = ankle_j;
        ikp.target_pos = target_skel;
        ikp.pole_target = hip_skel + Vec3(knee_pole_local);
        ikp.use_pole_target = true;
        ikp.weight = ch.lock_weight;
        ikp.max_extension_ratio = 0.998f;

        const TwoBoneIkResult res = solve_two_bone_ik(skel, local_pose, ikp);
        if (res.valid && planted && !res.clamped) {
            const Vec3 solved_world = entity_world_matrix.transform_point(res.end_pos);
            ch.last_skate_m = length(solved_world - Vec3(ch.locked_world_pos));
            max_planted_skate_m = std::max(max_planted_skate_m, ch.last_skate_m);
        } else {
            ch.last_skate_m = 0.0f;
        }
    };

    process_foot(left, left_planted,
                 config.left_hip_joint, config.left_knee_joint, config.left_ankle_joint,
                 config.left_knee_pole_local);
    // Recompute globals if left foot moved (independent leg chains under pelvis, safe to reuse)
    process_foot(right, right_planted,
                 config.right_hip_joint, config.right_knee_joint, config.right_ankle_joint,
                 config.right_knee_pole_local);
}

uint64_t FootLockSolver::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_u8(h, config.enabled ? 1u : 0u);
    mix_u32(h, config.left_hip_joint);
    mix_u32(h, config.left_knee_joint);
    mix_u32(h, config.left_ankle_joint);
    mix_u32(h, config.right_hip_joint);
    mix_u32(h, config.right_knee_joint);
    mix_u32(h, config.right_ankle_joint);
    mix_f3(h, config.left_knee_pole_local);
    mix_f3(h, config.right_knee_pole_local);
    mix_f32(h, config.unlock_blend_sec);
    mix_f32(h, config.max_lock_stretch_m);

    auto mix_ch = [&](const FootLockChannel& ch) noexcept {
        mix_u8(h, ch.locked ? 1u : 0u);
        mix_u8(h, ch.prev_planted ? 1u : 0u);
        mix_f3(h, ch.locked_world_pos);
        mix_f32(h, ch.lock_weight);
        mix_f32(h, ch.last_skate_m);
    };
    mix_ch(left);
    mix_ch(right);
    mix_f32(h, max_planted_skate_m);
    mix_u32(h, lock_engagements);
    return h;
}

// --- MotionMatcherInstance ---

MotionMatcherInstance::MotionMatcherInstance(std::shared_ptr<const MotionDatabase> db) {
    set_database(std::move(db));
}

void MotionMatcherInstance::set_database(std::shared_ptr<const MotionDatabase> db) {
    db_ = std::move(db);
    if (db_ && db_->is_valid()) {
        const MotionDatabaseFrameMeta* fm = db_->frame_meta(0u);
        if (fm) {
            state_.current_db_frame_index = 0u;
            state_.current_clip_index = fm->clip_index;
            state_.current_time_sec = fm->time_sec;
            state_.current_looping = fm->looping;
            state_.current_left_planted = fm->left_planted;
            state_.current_right_planted = fm->right_planted;
        }
        state_.weights = db_->schema().default_weights;
        state_.time_since_last_search = state_.search_interval_sec; // trigger immediate first match
    }
}

void MotionMatcherInstance::set_desired_motion(Vec3 desired_vel_world,
                                               Vec3 desired_facing_world,
                                               uint32_t required_tags,
                                               uint32_t allowed_tags) noexcept {
    state_.desired_velocity_world = desired_vel_world.to_float3();
    state_.desired_facing_world = desired_facing_world.to_float3();
    state_.required_tag_mask = required_tags;
    state_.allowed_tag_mask = allowed_tags;
}

void MotionMatcherInstance::step(float dt,
                                 const Skeleton& skel,
                                 std::span<const AnimationClip> clips,
                                 const Mat4& entity_world_matrix,
                                 std::span<PoseTrs> out_pose,
                                 InertializerState* inertializer,
                                 bool apply_foot_lock_ik,
                                 bool force_inertial_cut) {
    if (!state_.enabled || !is_valid() || skel.joints.empty() || out_pose.size() < skel.joints.size()) {
        return;
    }
    const float safe_dt = std::isfinite(dt) ? std::max(dt, 0.0f) : 0.0f;
    const uint32_t jcount = skel.joint_count();
    const Vec3 des_vel(state_.desired_velocity_world);
    const Vec3 des_facing(state_.desired_facing_world);

    // 1. Update critically-damped trajectory predictor
    state_.predictor.update(safe_dt, des_vel, des_facing);

    // 2. Advance current playback time
    const float prev_time = state_.current_time_sec;
    const uint32_t prev_clip = state_.current_clip_index;
    state_.current_time_sec += safe_dt;
    if (state_.current_clip_index < clips.size()) {
        const float dur = clips[state_.current_clip_index].duration_sec;
        if (dur > 1e-5f) {
            if (state_.current_looping) {
                state_.current_time_sec = std::fmod(state_.current_time_sec, dur);
                if (state_.current_time_sec < 0.0f) state_.current_time_sec += dur;
            } else {
                state_.current_time_sec = std::clamp(state_.current_time_sec, 0.0f, dur);
            }
        }
    }

    auto strip_clip_root_motion = [&](std::span<PoseTrs> pose) noexcept {
        const int32_t rj = db_->root_joint();
        const int32_t hj = db_->hips_joint();
        if (rj < 0 || static_cast<size_t>(rj) >= pose.size() || static_cast<size_t>(rj) >= skel.joints.size()) {
            return;
        }
        const PoseTrs rest = skel.joints[static_cast<size_t>(rj)].rest_trs();
        if (rj != hj) {
            pose[static_cast<size_t>(rj)] = rest;
        } else {
            pose[static_cast<size_t>(rj)].position.x = rest.position.x;
            pose[static_cast<size_t>(rj)].position.z = rest.position.z;
            const float yaw = extract_yaw_from_quat(pose[static_cast<size_t>(rj)].rotation);
            const Quat inv_yaw = Quat::from_axis_angle(Vec3::unit_y(), -yaw).normalized();
            pose[static_cast<size_t>(rj)].rotation = (inv_yaw * pose[static_cast<size_t>(rj)].rotation).normalized();
        }
    };

    // Evaluate pre-search continuation pose for live pose features & inertializer history
    scratch_prev_.resize(jcount);
    scratch_next_.resize(jcount);
    skel.fill_rest_pose(scratch_prev_);
    skel.fill_rest_pose(scratch_next_);
    if (prev_clip < clips.size()) {
        clips[prev_clip].sample_pose(prev_time, state_.current_looping, scratch_prev_);
        clips[prev_clip].sample_pose(state_.current_time_sec, state_.current_looping, scratch_next_);
        strip_clip_root_motion(scratch_prev_);
        strip_clip_root_motion(scratch_next_);
    }

    // Refresh continuation DB frame index & contact flags
    const uint32_t cont_db_frame = db_->find_db_frame_for_clip_time(state_.current_clip_index, state_.current_time_sec);
    state_.current_db_frame_index = cont_db_frame;
    if (const MotionDatabaseFrameMeta* fm = db_->frame_meta(cont_db_frame)) {
        state_.current_left_planted = fm->left_planted;
        state_.current_right_planted = fm->right_planted;
    }

    // 3. Periodically search MotionDatabase
    state_.time_since_last_search += safe_dt;
    const bool do_search = (state_.total_searches == 0u) ||
                           (state_.time_since_last_search >= state_.search_interval_sec);
    bool did_cut = false;

    if (do_search) {
        state_.time_since_last_search = 0.0f;

        MotionQuery q{};
        state_.predictor.predict_character_local(
            db_->schema(), des_vel, des_facing, q.future_pos_xz, q.future_dir_xz);

        // Character-local hip velocity from predictor
        const Float2 local_v = world_to_local_xz(state_.predictor.current_vel_xz, state_.predictor.current_facing_yaw);
        q.hip_vel = Float3{local_v.x, 0.0f, local_v.y};
        db_->extract_pose_query_features(skel, scratch_prev_, scratch_next_,
                                         (safe_dt > 1e-6f) ? safe_dt : (1.0f / 60.0f), q);

        q.required_tag_mask = state_.required_tag_mask;
        q.allowed_tag_mask = state_.allowed_tag_mask;
        q.continue_db_frame_index = cont_db_frame;
        q.continue_cost_bias = state_.continue_cost_bias;
        q.weights = state_.weights;
        q.backend = MotionSearchBackend::Auto;

        const MotionSearchResult res = db_->search(q);
        ++state_.total_searches;
        if (res.valid) {
            state_.last_search_cost = res.cost;
            const uint32_t total_clusters = db_->super_cluster_count() + db_->leaf_cluster_count();
            state_.last_pruned_ratio = (total_clusters > 0u)
                ? static_cast<float>(res.clusters_pruned) / static_cast<float>(total_clusters)
                : 0.0f;

            const bool is_different_clip = (res.clip_index != state_.current_clip_index);
            const float time_jump = std::abs(res.time_sec - state_.current_time_sec);
            const float min_jump_sec = 1.5f / std::max(db_->schema().sample_rate_hz, 1.0f);
            if (is_different_clip || time_jump > min_jump_sec) {
                did_cut = true;
                state_.current_db_frame_index = res.db_frame_index;
                state_.current_clip_index = res.clip_index;
                state_.current_time_sec = res.time_sec;
                state_.current_left_planted = res.left_planted;
                state_.current_right_planted = res.right_planted;
                if (const MotionDatabaseFrameMeta* fm = db_->frame_meta(res.db_frame_index)) {
                    state_.current_looping = fm->looping;
                }
                ++state_.total_cuts;
            }
        }
    }

    // 4. Sample target clip pose (strip clip-space root motion; entity_world_matrix owns world locomotion)
    skel.fill_rest_pose(out_pose);
    if (state_.current_clip_index < clips.size()) {
        clips[state_.current_clip_index].sample_pose(state_.current_time_sec, state_.current_looping, out_pose);
        strip_clip_root_motion(out_pose);
    }

    // 5. Trigger C1 Inertializer cut if we jumped clips/frames or entered MotionMatch via state transition
    if (inertializer != nullptr && state_.use_inertialization) {
        if ((did_cut || force_inertial_cut) && inertializer->has_prev_pose) {
            // Estimate incoming new clip velocity at (current_clip_index, current_time_sec)
            const float vel_dt = (safe_dt > 1e-6f) ? safe_dt : (1.0f / 60.0f);
            scratch_prev_.resize(jcount);
            skel.fill_rest_pose(scratch_prev_);
            if (state_.current_clip_index < clips.size()) {
                const float t_back = state_.current_looping
                    ? (state_.current_time_sec - vel_dt)
                    : std::max(state_.current_time_sec - vel_dt, 0.0f);
                clips[state_.current_clip_index].sample_pose(t_back, state_.current_looping, scratch_prev_);
                strip_clip_root_motion(scratch_prev_);
            }
            estimate_pose_velocities(scratch_prev_, out_pose, vel_dt, scratch_vel_new_);
            inertializer->inertialize_cut_from_history(out_pose, scratch_vel_new_, state_.inertialize_half_life_sec);
        }
        inertializer->update_and_apply(safe_dt, out_pose);
    }

    // 6. Update FootLockSolver (latches world anchor on planted rising edge, smooth release on lift-off)
    if (state_.foot_lock.config.enabled) {
        state_.foot_lock.update_and_solve(
            safe_dt,
            state_.current_left_planted,
            state_.current_right_planted,
            entity_world_matrix,
            skel,
            out_pose,
            apply_foot_lock_ik);
    }
}

void MotionMatcherInstance::evaluate_current_pose(const Skeleton& skel,
                                                  std::span<const AnimationClip> clips,
                                                  std::span<PoseTrs> out_pose,
                                                  const Mat4& entity_world_matrix,
                                                  bool apply_foot_lock_ik) const {
    if (!state_.enabled || !is_valid() || skel.joints.empty() || out_pose.size() < skel.joints.size()) {
        return;
    }
    skel.fill_rest_pose(out_pose);
    if (state_.current_clip_index < clips.size()) {
        clips[state_.current_clip_index].sample_pose(state_.current_time_sec, state_.current_looping, out_pose);
        const int32_t rj = db_->root_joint();
        const int32_t hj = db_->hips_joint();
        if (rj >= 0 && static_cast<size_t>(rj) < out_pose.size() && static_cast<size_t>(rj) < skel.joints.size()) {
            const PoseTrs rest = skel.joints[static_cast<size_t>(rj)].rest_trs();
            if (rj != hj) {
                out_pose[static_cast<size_t>(rj)] = rest;
            } else {
                out_pose[static_cast<size_t>(rj)].position.x = rest.position.x;
                out_pose[static_cast<size_t>(rj)].position.z = rest.position.z;
                const float yaw = extract_yaw_from_quat(out_pose[static_cast<size_t>(rj)].rotation);
                const Quat inv_yaw = Quat::from_axis_angle(Vec3::unit_y(), -yaw).normalized();
                out_pose[static_cast<size_t>(rj)].rotation = (inv_yaw * out_pose[static_cast<size_t>(rj)].rotation).normalized();
            }
        }
    }
    if (apply_foot_lock_ik && state_.foot_lock.config.enabled) {
        FootLockSolver fl_copy = state_.foot_lock;
        fl_copy.update_and_solve(
            0.0f, state_.current_left_planted, state_.current_right_planted,
            entity_world_matrix, skel, out_pose, true);
    }
}

uint64_t MotionMatcherInstance::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_u64(h, db_ ? db_->database_hash() : 0ULL);
    mix_u8(h, state_.enabled ? 1u : 0u);
    mix_f32(h, state_.blend_weight);
    mix_u32(h, state_.current_clip_index);
    mix_u32(h, state_.current_db_frame_index);
    mix_f32(h, state_.current_time_sec);
    mix_u8(h, state_.current_looping ? 1u : 0u);
    mix_u8(h, state_.current_left_planted ? 1u : 0u);
    mix_u8(h, state_.current_right_planted ? 1u : 0u);
    mix_f32(h, state_.time_since_last_search);
    mix_f32(h, state_.search_interval_sec);
    mix_f32(h, state_.continue_cost_bias);
    mix_u32(h, state_.required_tag_mask);
    mix_u32(h, state_.allowed_tag_mask);
    mix_f3(h, state_.desired_velocity_world);
    mix_f3(h, state_.desired_facing_world);
    mix_f32(h, state_.weights.trajectory_pos_w);
    mix_f32(h, state_.weights.trajectory_dir_w);
    mix_f32(h, state_.weights.pose_pos_w);
    mix_f32(h, state_.weights.pose_vel_w);
    mix_f32(h, state_.weights.hip_vel_w);
    mix_u8(h, state_.use_inertialization ? 1u : 0u);
    mix_f32(h, state_.inertialize_half_life_sec);
    mix_u32(h, state_.total_searches);
    mix_u32(h, state_.total_cuts);
    mix_f32(h, state_.last_search_cost);
    mix_f32(h, state_.last_pruned_ratio);
    mix_u64(h, state_.predictor.compute_state_hash());
    mix_u64(h, state_.foot_lock.compute_state_hash());
    return h;
}

} // namespace stratum::animation
