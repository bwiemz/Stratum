#include "stratum/animation/inertializer.hpp"
#include "stratum/core/hash.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace stratum::animation {

namespace {

constexpr float kHalfLifeLn2 = 0.69314718055994530942f;
constexpr float kSpringSettleEps = 1e-6f;

[[nodiscard]] inline float safe_finite(float v, float fallback = 0.0f) noexcept {
    return std::isfinite(v) ? v : fallback;
}

[[nodiscard]] inline Vec3 safe_vec3(Float3 v) noexcept {
    return Vec3(safe_finite(v.x), safe_finite(v.y), safe_finite(v.z));
}

[[nodiscard]] inline Quat safe_quat(Quat q) noexcept {
    if (!std::isfinite(q.x) || !std::isfinite(q.y) ||
        !std::isfinite(q.z) || !std::isfinite(q.w)) {
        return Quat::identity();
    }
    const float len2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (!std::isfinite(len2) || len2 <= 1e-12f) {
        return Quat::identity();
    }
    return q.normalized();
}

// Quintic Hermite polynomial satisfying:
//   p(0) = x0, p'(0) = v0, p''(0) = a0
//   p(T) = 0,  p'(T) = 0,  p''(T) = 0
// With natural initial acceleration a0 = 0 (or critically damped heuristic clamped to avoid overshoot).
inline void eval_quintic_decay_scalar(float x0, float v0, float duration, float t,
                                      float& out_x, float& out_v) noexcept {
    if (duration <= 1e-5f || t >= duration) {
        out_x = 0.0f;
        out_v = 0.0f;
        return;
    }
    if (t <= 0.0f) {
        out_x = x0;
        out_v = v0;
        return;
    }
    const float T = duration;
    const float T2 = T * T;
    const float T3 = T2 * T;
    const float T4 = T3 * T;
    const float T5 = T4 * T;

    // Choose initial acceleration a0 = 0 for clean smooth C2 boundary without overshoot spike.
    const float a0 = 0.0f;
    const float A = -(10.0f * x0 + 6.0f * v0 * T + 1.5f * a0 * T2) / T3;
    const float B =  (15.0f * x0 + 8.0f * v0 * T + 1.5f * a0 * T2) / T4;
    const float C = -( 6.0f * x0 + 3.0f * v0 * T + 0.5f * a0 * T2) / T5;

    const float t2 = t * t;
    const float t3 = t2 * t;
    const float t4 = t3 * t;
    const float t5 = t4 * t;

    out_x = x0 + v0 * t + 0.5f * a0 * t2 + A * t3 + B * t4 + C * t5;
    out_v = v0 + a0 * t + 3.0f * A * t2 + 4.0f * B * t3 + 5.0f * C * t4;
}

inline void eval_quintic_decay_vec3(Vec3 x0, Vec3 v0, float duration, float t,
                                    Float3& out_x, Float3& out_v) noexcept {
    eval_quintic_decay_scalar(x0.x, v0.x, duration, t, out_x.x, out_v.x);
    eval_quintic_decay_scalar(x0.y, v0.y, duration, t, out_x.y, out_v.y);
    eval_quintic_decay_scalar(x0.z, v0.z, duration, t, out_x.z, out_v.z);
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

inline void mix_f3(uint64_t& h, Float3 v) noexcept {
    mix_f32(h, v.x);
    mix_f32(h, v.y);
    mix_f32(h, v.z);
}

} // namespace

Vec3 quat_log_rotvec(Quat q) noexcept {
    q = safe_quat(q);
    if (q.w < 0.0f) {
        q = Quat(-q.x, -q.y, -q.z, -q.w);
    }
    const Vec3 v(q.x, q.y, q.z);
    const float vlen = length(v);
    if (vlen <= 1e-6f) {
        return v * 2.0f;
    }
    const float angle = 2.0f * std::atan2(vlen, std::clamp(q.w, -1.0f, 1.0f));
    return v * (angle / vlen);
}

Quat quat_exp_rotvec(Vec3 rot_vec) noexcept {
    const float rx = safe_finite(rot_vec.x);
    const float ry = safe_finite(rot_vec.y);
    const float rz = safe_finite(rot_vec.z);
    const float angle = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (angle <= 1e-6f) {
        return Quat(0.5f * rx, 0.5f * ry, 0.5f * rz, 1.0f).normalized();
    }
    const float half = 0.5f * angle;
    const float k = std::sin(half) / angle;
    return Quat(rx * k, ry * k, rz * k, std::cos(half)).normalized();
}

void spring_damper_decay_f32(float& x, float& v, float half_life_sec, float dt) noexcept {
    if (!std::isfinite(dt) || dt <= 0.0f) {
        return;
    }
    if (!std::isfinite(x)) x = 0.0f;
    if (!std::isfinite(v)) v = 0.0f;
    if (!std::isfinite(half_life_sec) || half_life_sec <= 1e-5f) {
        x = 0.0f;
        v = 0.0f;
        return;
    }
    // Critically-damped spring: x'' + 2*y*x' + y^2*x = 0 with damping rate y = 2*ln(2) / half_life
    const float y = (2.0f * kHalfLifeLn2) / half_life_sec;
    const float j1 = v + x * y;
    const float eydt = std::exp(-y * dt);
    x = eydt * (x + j1 * dt);
    v = eydt * (v - j1 * y * dt);
    if (std::abs(x) < kSpringSettleEps && std::abs(v) < kSpringSettleEps) {
        x = 0.0f;
        v = 0.0f;
    }
}

void spring_damper_decay_vec3(Vec3& x, Vec3& v, float half_life_sec, float dt) noexcept {
    spring_damper_decay_f32(x.x, v.x, half_life_sec, dt);
    spring_damper_decay_f32(x.y, v.y, half_life_sec, dt);
    spring_damper_decay_f32(x.z, v.z, half_life_sec, dt);
}

void spring_damper_track_f32(float& x, float& v, float goal, float half_life_sec, float dt) noexcept {
    if (!std::isfinite(goal)) {
        return;
    }
    float diff = safe_finite(x, goal) - goal;
    spring_damper_decay_f32(diff, v, half_life_sec, dt);
    x = goal + diff;
}

void spring_damper_track_vec3(Vec3& x, Vec3& v, Vec3 goal, float half_life_sec, float dt) noexcept {
    spring_damper_track_f32(x.x, v.x, goal.x, half_life_sec, dt);
    spring_damper_track_f32(x.y, v.y, goal.y, half_life_sec, dt);
    spring_damper_track_f32(x.z, v.z, goal.z, half_life_sec, dt);
}

void estimate_pose_velocities(std::span<const PoseTrs> prev_pose,
                              std::span<const PoseTrs> curr_pose,
                              float dt,
                              std::vector<JointVelocity>& out_vel) {
    const size_t n = std::min(prev_pose.size(), curr_pose.size());
    out_vel.assign(n, JointVelocity{});
    if (!std::isfinite(dt) || dt <= 1e-6f || n == 0u) {
        return;
    }
    const float inv_dt = 1.0f / dt;
    for (size_t i = 0; i < n; ++i) {
        const Vec3 dp = (safe_vec3(curr_pose[i].position) - safe_vec3(prev_pose[i].position)) * inv_dt;
        const Vec3 ds = (safe_vec3(curr_pose[i].scale) - safe_vec3(prev_pose[i].scale)) * inv_dt;
        const Quat q_prev = safe_quat(prev_pose[i].rotation);
        const Quat q_curr = safe_quat(curr_pose[i].rotation);
        const Quat dq = safe_quat(q_curr * q_prev.conjugate());
        const Vec3 dw = quat_log_rotvec(dq) * inv_dt;
        out_vel[i].linear_vel = dp.to_float3();
        out_vel[i].angular_vel = dw.to_float3();
        out_vel[i].scale_vel = ds.to_float3();
    }
}

void InertializerState::reset(uint32_t joint_count) {
    elapsed_sec = 0.0f;
    active = false;
    has_prev_pose = false;
    prev_dt = 1.0f / 60.0f;
    cut_count = 0u;
    offsets.assign(joint_count, InertializerJointOffset{});
    prev_output_pose.clear();
    prev_output_vel.clear();
}

void InertializerState::clear_offsets() noexcept {
    elapsed_sec = 0.0f;
    active = false;
    for (InertializerJointOffset& o : offsets) {
        o = InertializerJointOffset{};
    }
}

void InertializerState::inertialize_cut(std::span<const PoseTrs> prev_pose,
                                        std::span<const JointVelocity> prev_vel,
                                        std::span<const PoseTrs> new_pose,
                                        std::span<const JointVelocity> new_vel,
                                        float cut_half_life_sec) {
    const size_t n = std::min(prev_pose.size(), new_pose.size());
    if (n == 0u) {
        active = false;
        offsets.clear();
        return;
    }
    if (std::isfinite(cut_half_life_sec) && cut_half_life_sec > 0.0f) {
        half_life_sec = cut_half_life_sec;
        duration_sec = std::max(cut_half_life_sec * 2.5f, 0.05f);
    }
    offsets.resize(n);
    elapsed_sec = 0.0f;

    bool any_nonzero = false;
    for (size_t i = 0; i < n; ++i) {
        InertializerJointOffset& o = offsets[i];

        const Vec3 p_off = safe_vec3(prev_pose[i].position) - safe_vec3(new_pose[i].position);
        const Vec3 s_off = safe_vec3(prev_pose[i].scale) - safe_vec3(new_pose[i].scale);

        const Quat q_prev = safe_quat(prev_pose[i].rotation);
        const Quat q_new = safe_quat(new_pose[i].rotation);
        // Shortest-arc difference q_off such that q_off * q_new == q_prev
        const Quat q_off = safe_quat(q_prev * q_new.conjugate());
        const Vec3 r_off = quat_log_rotvec(q_off);

        const Vec3 pv_prev = (i < prev_vel.size()) ? safe_vec3(prev_vel[i].linear_vel) : Vec3::zero();
        const Vec3 pv_new  = (i < new_vel.size())  ? safe_vec3(new_vel[i].linear_vel)  : Vec3::zero();
        const Vec3 rv_prev = (i < prev_vel.size()) ? safe_vec3(prev_vel[i].angular_vel) : Vec3::zero();
        const Vec3 rv_new  = (i < new_vel.size())  ? safe_vec3(new_vel[i].angular_vel)  : Vec3::zero();
        const Vec3 sv_prev = (i < prev_vel.size()) ? safe_vec3(prev_vel[i].scale_vel) : Vec3::zero();
        const Vec3 sv_new  = (i < new_vel.size())  ? safe_vec3(new_vel[i].scale_vel)  : Vec3::zero();

        const Vec3 pv_off = pv_prev - pv_new;
        const Vec3 rv_off = rv_prev - rv_new;
        const Vec3 sv_off = sv_prev - sv_new;

        o.pos = p_off.to_float3();
        o.pos_vel = pv_off.to_float3();
        o.rot_vec = r_off.to_float3();
        o.rot_vel = rv_off.to_float3();
        o.scale = s_off.to_float3();
        o.scale_vel = sv_off.to_float3();

        o.pos_x0 = o.pos;
        o.pos_v0 = o.pos_vel;
        o.rot_x0 = o.rot_vec;
        o.rot_v0 = o.rot_vel;
        o.scale_x0 = o.scale;
        o.scale_v0 = o.scale_vel;

        if (length_sq(p_off) > 1e-12f || length_sq(pv_off) > 1e-12f ||
            length_sq(r_off) > 1e-12f || length_sq(rv_off) > 1e-12f ||
            length_sq(s_off) > 1e-12f || length_sq(sv_off) > 1e-12f) {
            any_nonzero = true;
        }
    }

    active = any_nonzero;
    ++cut_count;
}

void InertializerState::inertialize_cut_from_history(std::span<const PoseTrs> new_pose,
                                                     std::span<const JointVelocity> new_vel,
                                                     float cut_half_life_sec) {
    if (!has_prev_pose || prev_output_pose.size() != new_pose.size()) {
        return;
    }
    inertialize_cut(prev_output_pose, prev_output_vel, new_pose, new_vel, cut_half_life_sec);
}

void InertializerState::advance(float dt) noexcept {
    if (!active || !std::isfinite(dt) || dt <= 0.0f) {
        return;
    }
    elapsed_sec = safe_finite(elapsed_sec, 0.0f) + dt;
    bool any_active = false;

    if (mode == InertializeMode::QuinticPolynomial) {
        const float dur = std::max(safe_finite(duration_sec, 0.25f), 1e-4f);
        if (elapsed_sec >= dur) {
            clear_offsets();
            return;
        }
        for (InertializerJointOffset& o : offsets) {
            eval_quintic_decay_vec3(safe_vec3(o.pos_x0), safe_vec3(o.pos_v0), dur, elapsed_sec, o.pos, o.pos_vel);
            eval_quintic_decay_vec3(safe_vec3(o.rot_x0), safe_vec3(o.rot_v0), dur, elapsed_sec, o.rot_vec, o.rot_vel);
            eval_quintic_decay_vec3(safe_vec3(o.scale_x0), safe_vec3(o.scale_v0), dur, elapsed_sec, o.scale, o.scale_vel);
        }
        active = true;
        return;
    }

    const float hl = std::max(safe_finite(half_life_sec, 0.12f), 1e-4f);
    for (InertializerJointOffset& o : offsets) {
        Vec3 p = safe_vec3(o.pos);
        Vec3 pv = safe_vec3(o.pos_vel);
        spring_damper_decay_vec3(p, pv, hl, dt);
        o.pos = p.to_float3();
        o.pos_vel = pv.to_float3();

        Vec3 r = safe_vec3(o.rot_vec);
        Vec3 rv = safe_vec3(o.rot_vel);
        spring_damper_decay_vec3(r, rv, hl, dt);
        o.rot_vec = r.to_float3();
        o.rot_vel = rv.to_float3();

        Vec3 s = safe_vec3(o.scale);
        Vec3 sv = safe_vec3(o.scale_vel);
        spring_damper_decay_vec3(s, sv, hl, dt);
        o.scale = s.to_float3();
        o.scale_vel = sv.to_float3();

        if (length_sq(p) > 0.0f || length_sq(pv) > 0.0f ||
            length_sq(r) > 0.0f || length_sq(rv) > 0.0f ||
            length_sq(s) > 0.0f || length_sq(sv) > 0.0f) {
            any_active = true;
        }
    }
    active = any_active;
}

void InertializerState::apply_offsets(std::span<PoseTrs> in_out_pose) const noexcept {
    if (!active || offsets.empty()) {
        return;
    }
    const size_t n = std::min(in_out_pose.size(), offsets.size());
    for (size_t i = 0; i < n; ++i) {
        const InertializerJointOffset& o = offsets[i];
        PoseTrs& dst = in_out_pose[i];
        dst.position = (safe_vec3(dst.position) + safe_vec3(o.pos)).to_float3();
        const Quat dq = quat_exp_rotvec(safe_vec3(o.rot_vec));
        dst.rotation = safe_quat(dq * safe_quat(dst.rotation));
        Vec3 sc = safe_vec3(dst.scale) + safe_vec3(o.scale);
        sc.x = std::max(sc.x, 1e-4f);
        sc.y = std::max(sc.y, 1e-4f);
        sc.z = std::max(sc.z, 1e-4f);
        dst.scale = sc.to_float3();
    }
}

void InertializerState::record_output_pose(std::span<const PoseTrs> output_pose, float dt) {
    if (output_pose.empty()) {
        return;
    }
    if (has_prev_pose && prev_output_pose.size() == output_pose.size() &&
        std::isfinite(dt) && dt > 1e-6f) {
        estimate_pose_velocities(prev_output_pose, output_pose, dt, prev_output_vel);
        prev_dt = dt;
    } else if (prev_output_vel.size() != output_pose.size()) {
        prev_output_vel.assign(output_pose.size(), JointVelocity{});
    }
    prev_output_pose.assign(output_pose.begin(), output_pose.end());
    has_prev_pose = true;
}

void InertializerState::update_and_apply(float dt, std::span<PoseTrs> in_out_pose) {
    if (active && dt > 0.0f) {
        advance(dt);
    }
    if (active) {
        apply_offsets(in_out_pose);
    }
    record_output_pose(in_out_pose, dt);
}

float InertializerState::max_position_offset_magnitude() const noexcept {
    if (!active) return 0.0f;
    float best = 0.0f;
    for (const InertializerJointOffset& o : offsets) {
        best = std::max(best, length(safe_vec3(o.pos)));
    }
    return best;
}

float InertializerState::max_rotation_offset_rad() const noexcept {
    if (!active) return 0.0f;
    float best = 0.0f;
    for (const InertializerJointOffset& o : offsets) {
        best = std::max(best, length(safe_vec3(o.rot_vec)));
    }
    return best;
}

uint64_t InertializerState::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    mix_u8(h, enabled ? 1u : 0u);
    mix_u8(h, static_cast<uint8_t>(mode));
    mix_f32(h, half_life_sec);
    mix_f32(h, duration_sec);
    mix_f32(h, elapsed_sec);
    mix_u8(h, active ? 1u : 0u);
    mix_u8(h, has_prev_pose ? 1u : 0u);
    mix_f32(h, prev_dt);
    mix_u32(h, cut_count);

    mix_u64(h, static_cast<uint64_t>(offsets.size()));
    for (const InertializerJointOffset& o : offsets) {
        mix_f3(h, o.pos);
        mix_f3(h, o.pos_vel);
        mix_f3(h, o.rot_vec);
        mix_f3(h, o.rot_vel);
        mix_f3(h, o.scale);
        mix_f3(h, o.scale_vel);
        mix_f3(h, o.pos_x0);
        mix_f3(h, o.pos_v0);
        mix_f3(h, o.rot_x0);
        mix_f3(h, o.rot_v0);
        mix_f3(h, o.scale_x0);
        mix_f3(h, o.scale_v0);
    }

    mix_u64(h, static_cast<uint64_t>(prev_output_pose.size()));
    for (const PoseTrs& p : prev_output_pose) {
        mix_f3(h, p.position);
        mix_f32(h, p.rotation.x);
        mix_f32(h, p.rotation.y);
        mix_f32(h, p.rotation.z);
        mix_f32(h, p.rotation.w);
        mix_f3(h, p.scale);
    }

    mix_u64(h, static_cast<uint64_t>(prev_output_vel.size()));
    for (const JointVelocity& v : prev_output_vel) {
        mix_f3(h, v.linear_vel);
        mix_f3(h, v.angular_vel);
        mix_f3(h, v.scale_vel);
    }
    return h;
}

} // namespace stratum::animation
