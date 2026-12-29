#include "stratum/physics/physics_world.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stratum::physics {

namespace {

Vec3 safe_norm_j(Vec3 v, Vec3 fallback = Vec3::unit_y()) noexcept {
    const float l2 = length_sq(v);
    if (l2 <= 1e-20f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(l2));
}

void orthonormal_basis_j(Vec3 n, Vec3& out_t1, Vec3& out_t2) noexcept {
    if (std::abs(n.x) < 0.57735f) {
        out_t1 = safe_norm_j(cross(n, Vec3::unit_x()), Vec3::unit_y());
    } else {
        out_t1 = safe_norm_j(cross(n, Vec3::unit_y()), Vec3::unit_z());
    }
    out_t2 = cross(n, out_t1);
}

Vec3 quat_error_rotvec(Quat q_err) noexcept {
    if (q_err.w < 0.0f) {
        q_err = Quat(-q_err.x, -q_err.y, -q_err.z, -q_err.w);
    }
    const Vec3 v(q_err.x, q_err.y, q_err.z);
    const float sin_half = length(v);
    if (sin_half <= 1e-6f) {
        return v * 2.0f;
    }
    const float angle = 2.0f * std::atan2(sin_half, std::clamp(q_err.w, -1.0f, 1.0f));
    return v * (angle / sin_half);
}

void compute_softness_and_bias(float error, float dt, float compliance, float damping,
                               float baumgarte, float& out_bias, float& out_gamma) noexcept {
    if (compliance > 1e-9f) {
        const float k = 1.0f / compliance;
        const float c = std::max(damping, 0.0f);
        const float denom = dt * (c + dt * k);
        out_gamma = (denom > 1e-12f) ? (1.0f / denom) : 0.0f;
        out_bias = error * (dt * k * out_gamma);
    } else {
        out_gamma = 0.0f;
        out_bias = (baumgarte / dt) * error;
    }
}

} // namespace

int32_t PhysicsWorld::resolve_joint_index(JointHandle handle) const noexcept {
    if (handle == kInvalidJoint) {
        return -1;
    }
    const uint32_t idx = handle & kIndexMask;
    const uint32_t gen = handle >> kIndexBits;
    if (idx >= joint_slots_.size()) {
        return -1;
    }
    const JointSlot& slot = joint_slots_[idx];
    if (!slot.alive || slot.generation != gen) {
        return -1;
    }
    return static_cast<int32_t>(idx);
}

JointHandle PhysicsWorld::create_joint(const JointDesc& desc) {
    return create_joint_internal(desc, true);
}

JointHandle PhysicsWorld::create_joint_internal(const JointDesc& desc, bool wake_bodies) {
    const int32_t ia_i = (desc.body_a != kInvalidBody) ? resolve_index(desc.body_a) : -1;
    const int32_t ib_i = (desc.body_b != kInvalidBody) ? resolve_index(desc.body_b) : -1;

    // Require at least one valid body; if a non-invalid handle was given, it must resolve cleanly.
    if (desc.body_a != kInvalidBody && ia_i < 0) {
        return kInvalidJoint;
    }
    if (desc.body_b != kInvalidBody && ib_i < 0) {
        return kInvalidJoint;
    }
    if (ia_i < 0 && ib_i < 0) {
        return kInvalidJoint;
    }
    if (ia_i >= 0 && ia_i == ib_i) {
        return kInvalidJoint;
    }

    uint32_t j_idx = 0;
    if (!free_joint_indices_.empty()) {
        j_idx = free_joint_indices_.back();
        free_joint_indices_.pop_back();
    } else {
        j_idx = static_cast<uint32_t>(joint_slots_.size());
        joint_slots_.push_back(JointSlot{});
    }

    JointSlot& slot = joint_slots_[j_idx];
    slot.alive = true;
    if (slot.generation == 0 || slot.generation > kMaxGeneration) {
        slot.generation = 1;
    }

    JointRecord& jr = slot.joint;
    jr = JointRecord{};
    jr.desc = desc;
    jr.desc.local_axis_a = safe_norm_j(desc.local_axis_a, Vec3::unit_y());
    jr.desc.local_axis_b = safe_norm_j(desc.local_axis_b, Vec3::unit_y());
    jr.idx_a = (ia_i >= 0) ? static_cast<uint32_t>(ia_i) : UINT32_MAX;
    jr.idx_b = (ib_i >= 0) ? static_cast<uint32_t>(ib_i) : UINT32_MAX;

    const Vec3 pos_a = (jr.idx_a != UINT32_MAX) ? slots_[jr.idx_a].body.position : Vec3::zero();
    const Quat rot_a = (jr.idx_a != UINT32_MAX) ? slots_[jr.idx_a].body.rotation : Quat::identity();
    const Vec3 pos_b = (jr.idx_b != UINT32_MAX) ? slots_[jr.idx_b].body.position : Vec3::zero();
    const Quat rot_b = (jr.idx_b != UINT32_MAX) ? slots_[jr.idx_b].body.rotation : Quat::identity();

    if (desc.use_current_relative_rotation) {
        jr.q_ref = (rot_a.conjugate() * rot_b).normalized();
    } else {
        jr.q_ref = desc.reference_rotation.normalized();
    }

    const Vec3 wa = pos_a + rot_a.rotate(desc.local_anchor_a);
    const Vec3 wb = pos_b + rot_b.rotate(desc.local_anchor_b);
    if (desc.rest_length < 0.0f) {
        jr.rest_length = length(wb - wa);
    } else {
        jr.rest_length = desc.rest_length;
    }

    if (wake_bodies) {
        if (jr.idx_a != UINT32_MAX) {
            wake_index(jr.idx_a);
        }
        if (jr.idx_b != UINT32_MAX) {
            wake_index(jr.idx_b);
        }
    }

    ++stats_.joint_count;
    return pack_handle(j_idx, slot.generation);
}

void PhysicsWorld::destroy_joint(JointHandle handle) {
    const int32_t idx_i = resolve_joint_index(handle);
    if (idx_i < 0) {
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(idx_i);
    JointSlot& slot = joint_slots_[idx];
    const uint32_t ia = slot.joint.idx_a;
    const uint32_t ib = slot.joint.idx_b;

    slot.alive = false;
    slot.joint = JointRecord{};
    slot.generation = (slot.generation >= kMaxGeneration) ? 1u : (slot.generation + 1u);
    free_joint_indices_.push_back(idx);
    if (stats_.joint_count > 0) {
        --stats_.joint_count;
    }

    if (ia != UINT32_MAX && ia < slots_.size() && slots_[ia].alive) {
        wake_index(ia);
    }
    if (ib != UINT32_MAX && ib < slots_.size() && slots_[ib].alive) {
        wake_index(ib);
    }
}

bool PhysicsWorld::is_valid_joint(JointHandle handle) const noexcept {
    return resolve_joint_index(handle) >= 0;
}

bool PhysicsWorld::is_joint_broken(JointHandle handle) const noexcept {
    const int32_t idx = resolve_joint_index(handle);
    if (idx < 0) {
        return true;
    }
    return joint_slots_[static_cast<uint32_t>(idx)].joint.broken;
}

void PhysicsWorld::set_joint_motor(JointHandle handle, bool enable, float target_velocity, float max_force) {
    const int32_t idx_i = resolve_joint_index(handle);
    if (idx_i < 0) {
        return;
    }
    JointRecord& jr = joint_slots_[static_cast<uint32_t>(idx_i)].joint;
    jr.desc.enable_motor = enable;
    jr.desc.motor_target_velocity = target_velocity;
    jr.desc.max_motor_force = std::max(max_force, 0.0f);
    if (jr.idx_a != UINT32_MAX) wake_index(jr.idx_a);
    if (jr.idx_b != UINT32_MAX) wake_index(jr.idx_b);
}

void PhysicsWorld::set_joint_limits(JointHandle handle, bool enable, float lower, float upper) {
    const int32_t idx_i = resolve_joint_index(handle);
    if (idx_i < 0) {
        return;
    }
    JointRecord& jr = joint_slots_[static_cast<uint32_t>(idx_i)].joint;
    jr.desc.enable_limits = enable;
    jr.desc.lower_limit = lower;
    jr.desc.upper_limit = upper;
    if (jr.desc.type == JointType::Distance) {
        jr.desc.min_distance = std::max(0.0f, lower);
        jr.desc.max_distance = std::max(jr.desc.min_distance, upper);
    }
    if (jr.idx_a != UINT32_MAX) wake_index(jr.idx_a);
    if (jr.idx_b != UINT32_MAX) wake_index(jr.idx_b);
}

bool PhysicsWorld::are_joint_non_colliding(uint32_t ia, uint32_t ib) const noexcept {
    if (stats_.joint_count == 0) {
        return false;
    }
    for (const JointSlot& slot : joint_slots_) {
        if (!slot.alive || slot.joint.broken || slot.joint.desc.collide_connected) {
            continue;
        }
        const uint32_t ja = slot.joint.idx_a;
        const uint32_t jb = slot.joint.idx_b;
        if ((ja == ia && jb == ib) || (ja == ib && jb == ia)) {
            return true;
        }
    }
    return false;
}

bool PhysicsWorld::are_joint_non_colliding_handles(BodyHandle a, BodyHandle b) const noexcept {
    if (stats_.joint_count == 0) {
        return false;
    }
    const int32_t ia = resolve_index(a);
    const int32_t ib = resolve_index(b);
    if (ia < 0 || ib < 0) {
        return false;
    }
    return are_joint_non_colliding(static_cast<uint32_t>(ia), static_cast<uint32_t>(ib));
}

void PhysicsWorld::destroy_joints_for_body(uint32_t body_idx) noexcept {
    if (stats_.joint_count == 0) {
        return;
    }
    for (uint32_t j = 0; j < static_cast<uint32_t>(joint_slots_.size()); ++j) {
        JointSlot& slot = joint_slots_[j];
        if (!slot.alive) {
            continue;
        }
        if (slot.joint.idx_a == body_idx || slot.joint.idx_b == body_idx) {
            const uint32_t other = (slot.joint.idx_a == body_idx) ? slot.joint.idx_b : slot.joint.idx_a;
            slot.alive = false;
            slot.joint = JointRecord{};
            slot.generation = (slot.generation >= kMaxGeneration) ? 1u : (slot.generation + 1u);
            free_joint_indices_.push_back(j);
            if (stats_.joint_count > 0) {
                --stats_.joint_count;
            }
            if (other != UINT32_MAX && other < slots_.size() && slots_[other].alive) {
                wake_index(other);
            }
        }
    }
}

void PhysicsWorld::prepare_joints(float dt) {
    active_joint_indices_.clear();
    active_joint_rows_.clear();

    if (stats_.joint_count == 0) {
        return;
    }

    constexpr float kBaumgarte = 0.2f;
    constexpr float kUnbounded = 1e30f;

    for (uint32_t j = 0; j < static_cast<uint32_t>(joint_slots_.size()); ++j) {
        JointSlot& slot = joint_slots_[j];
        if (!slot.alive || slot.joint.broken) {
            continue;
        }
        JointRecord& jr = slot.joint;
        const uint32_t ia = jr.idx_a;
        const uint32_t ib = jr.idx_b;

        const bool valid_a = (ia != UINT32_MAX && ia < slots_.size() && slots_[ia].alive);
        const bool valid_b = (ib != UINT32_MAX && ib < slots_.size() && slots_[ib].alive);
        if ((ia != UINT32_MAX && !valid_a) || (ib != UINT32_MAX && !valid_b)) {
            continue;
        }

        const bool dyn_a = valid_a && slots_[ia].body.type == ecs::BodyType::Dynamic;
        const bool dyn_b = valid_b && slots_[ib].body.type == ecs::BodyType::Dynamic;
        if (!dyn_a && !dyn_b) {
            continue;
        }

        // Wake attached bodies if motor is active or partner is awake
        const bool active_motor = jr.desc.enable_motor &&
                                  std::abs(jr.desc.motor_target_velocity) > 1e-4f &&
                                  jr.desc.max_motor_force > 0.0f;
        const bool a_awake = dyn_a && !slots_[ia].body.sleeping;
        const bool b_awake = dyn_b && !slots_[ib].body.sleeping;
        if (!a_awake && !b_awake && !active_motor) {
            continue;
        }
        if (dyn_a && slots_[ia].body.sleeping) {
            wake_index(ia);
            update_world_inertia(slots_[ia].body);
            solver_vels_[ia] = SolverVel{slots_[ia].body.linear_velocity, slots_[ia].body.angular_velocity};
            awake_dynamic_indices_.push_back(ia);
        }
        if (dyn_b && slots_[ib].body.sleeping) {
            wake_index(ib);
            update_world_inertia(slots_[ib].body);
            solver_vels_[ib] = SolverVel{slots_[ib].body.linear_velocity, slots_[ib].body.angular_velocity};
            awake_dynamic_indices_.push_back(ib);
        }

        const Vec3 pos_a = valid_a ? slots_[ia].body.position : Vec3::zero();
        const Quat rot_a = valid_a ? slots_[ia].body.rotation : Quat::identity();
        const float inv_ma = valid_a ? slots_[ia].body.inv_mass : 0.0f;
        const Mat3 inv_ia = valid_a ? slots_[ia].body.inv_inertia_world : Mat3::zero();

        const Vec3 pos_b = valid_b ? slots_[ib].body.position : Vec3::zero();
        const Quat rot_b = valid_b ? slots_[ib].body.rotation : Quat::identity();
        const float inv_mb = valid_b ? slots_[ib].body.inv_mass : 0.0f;
        const Mat3 inv_ib = valid_b ? slots_[ib].body.inv_inertia_world : Mat3::zero();

        const Vec3 r_a = rot_a.rotate(jr.desc.local_anchor_a);
        const Vec3 r_b = rot_b.rotate(jr.desc.local_anchor_b);
        const Vec3 p_a = pos_a + r_a;
        const Vec3 p_b = pos_b + r_b;

        jr.row_offset = static_cast<uint32_t>(active_joint_rows_.size());
        jr.row_count = 0;

        auto push_linear_row = [&](Vec3 dir, Vec3 lever_a, Vec3 lever_b, float error,
                                   float min_lam, float max_lam, float* lambda_ptr,
                                   float compliance, float damping, bool counts_for_break) {
            const Vec3 u = safe_norm_j(dir);
            const Vec3 rxa = cross(lever_a, u);
            const Vec3 rxb = cross(lever_b, u);
            const Vec3 i_a_ang = inv_ia * rxa;
            const Vec3 i_b_ang = inv_ib * rxb;

            float bias = 0.0f;
            float gamma = 0.0f;
            compute_softness_and_bias(error, dt, compliance, damping, kBaumgarte, bias, gamma);

            const float k = inv_ma + inv_mb + dot(rxa, i_a_ang) + dot(rxb, i_b_ang) + gamma;
            JointRow row{};
            row.dir = u;
            row.r_a = lever_a;
            row.r_b = lever_b;
            row.i_a_ang = i_a_ang;
            row.i_b_ang = i_b_ang;
            row.eff_mass = (k > 1e-10f) ? (1.0f / k) : 0.0f;
            row.bias = bias;
            row.gamma = gamma;
            row.min_lambda = min_lam;
            row.max_lambda = max_lam;
            row.lambda_ptr = lambda_ptr;
            row.is_angular = false;
            row.counts_for_break = counts_for_break;
            active_joint_rows_.push_back(row);
            ++jr.row_count;
        };

        auto push_angular_row = [&](Vec3 axis, float error, float target_vel,
                                    float min_lam, float max_lam, float* lambda_ptr,
                                    float compliance, float damping, bool counts_for_break) {
            const Vec3 u = safe_norm_j(axis);
            const Vec3 i_a_ang = inv_ia * u;
            const Vec3 i_b_ang = inv_ib * u;

            float bias = 0.0f;
            float gamma = 0.0f;
            if (target_vel != 0.0f) {
                // Velocity-driven motor row: C_dot = (wb - wa)·u - target_vel
                bias = -target_vel;
                gamma = 0.0f;
            } else {
                compute_softness_and_bias(error, dt, compliance, damping, kBaumgarte, bias, gamma);
            }

            const float k = dot(u, i_a_ang) + dot(u, i_b_ang) + gamma;
            JointRow row{};
            row.dir = u;
            row.i_a_ang = i_a_ang;
            row.i_b_ang = i_b_ang;
            row.eff_mass = (k > 1e-10f) ? (1.0f / k) : 0.0f;
            row.bias = bias;
            row.gamma = gamma;
            row.min_lambda = min_lam;
            row.max_lambda = max_lam;
            row.lambda_ptr = lambda_ptr;
            row.is_angular = true;
            row.counts_for_break = counts_for_break;
            active_joint_rows_.push_back(row);
            ++jr.row_count;
        };

        const Vec3 world_axes[3] = {Vec3::unit_x(), Vec3::unit_y(), Vec3::unit_z()};

        switch (jr.desc.type) {
        case JointType::BallSocket: {
            const Vec3 err = p_b - p_a;
            for (int k = 0; k < 3; ++k) {
                push_linear_row(world_axes[k], r_a, r_b, err[k], -kUnbounded, kUnbounded,
                                &jr.lambda_lin[k], jr.desc.compliance, jr.desc.damping, true);
            }
            break;
        }
        case JointType::Fixed: {
            const Vec3 err = p_b - p_a;
            for (int k = 0; k < 3; ++k) {
                push_linear_row(world_axes[k], r_a, r_b, err[k], -kUnbounded, kUnbounded,
                                &jr.lambda_lin[k], jr.desc.compliance, jr.desc.damping, true);
            }
            const Quat q_target = (rot_a * jr.q_ref).normalized();
            const Quat q_err = (rot_b * q_target.conjugate()).normalized();
            const Vec3 ang_err = quat_error_rotvec(q_err);
            for (int k = 0; k < 3; ++k) {
                push_angular_row(world_axes[k], ang_err[k], 0.0f, -kUnbounded, kUnbounded,
                                 &jr.lambda_ang[k], jr.desc.compliance, jr.desc.damping, true);
            }
            break;
        }
        case JointType::Distance: {
            const Vec3 d = p_b - p_a;
            const float dist = length(d);
            const Vec3 u = (dist > 1e-6f) ? (d / dist) : Vec3::unit_y();
            if (!jr.desc.enable_limits) {
                push_linear_row(u, r_a, r_b, dist - jr.rest_length, -kUnbounded, kUnbounded,
                                &jr.lambda_lin[0], jr.desc.compliance, jr.desc.damping, true);
            } else {
                float lo = jr.desc.min_distance;
                float hi = jr.desc.max_distance;
                if (hi <= 0.0f && jr.desc.upper_limit > 0.0f) {
                    lo = std::max(0.0f, jr.desc.lower_limit);
                    hi = jr.desc.upper_limit;
                }
                if (hi < lo) {
                    std::swap(lo, hi);
                }
                if (dist < lo) {
                    push_linear_row(u, r_a, r_b, dist - lo, 0.0f, kUnbounded,
                                    &jr.lambda_lin[0], jr.desc.compliance, jr.desc.damping, true);
                } else if (dist > hi) {
                    push_linear_row(u, r_a, r_b, dist - hi, -kUnbounded, 0.0f,
                                    &jr.lambda_lin[0], jr.desc.compliance, jr.desc.damping, true);
                } else {
                    jr.lambda_lin[0] = 0.0f;
                }
            }
            break;
        }
        case JointType::Hinge: {
            // 3 positional anchor rows
            const Vec3 err = p_b - p_a;
            for (int k = 0; k < 3; ++k) {
                push_linear_row(world_axes[k], r_a, r_b, err[k], -kUnbounded, kUnbounded,
                                &jr.lambda_lin[k], jr.desc.compliance, jr.desc.damping, true);
            }

            // 2 perpendicular angular alignment rows locking axis_b onto axis_a
            const Vec3 a1 = safe_norm_j(rot_a.rotate(jr.desc.local_axis_a));
            const Vec3 a2 = safe_norm_j(rot_b.rotate(jr.desc.local_axis_b));
            Vec3 t1, t2;
            orthonormal_basis_j(a1, t1, t2);
            const Vec3 align_err = cross(a1, a2);
            push_angular_row(t1, dot(align_err, t1), 0.0f, -kUnbounded, kUnbounded,
                             &jr.lambda_ang[0], jr.desc.compliance, jr.desc.damping, true);
            push_angular_row(t2, dot(align_err, t2), 0.0f, -kUnbounded, kUnbounded,
                             &jr.lambda_ang[1], jr.desc.compliance, jr.desc.damping, true);

            // Optional motor row (solved before limits so hard limits win)
            if (jr.desc.enable_motor && jr.desc.max_motor_force > 0.0f) {
                const float max_imp = jr.desc.max_motor_force * dt;
                push_angular_row(a1, 0.0f, jr.desc.motor_target_velocity, -max_imp, max_imp,
                                 &jr.lambda_motor, 0.0f, 0.0f, false);
            } else {
                jr.lambda_motor = 0.0f;
            }

            // Optional angular limits (angle of B relative to A around a1)
            if (jr.desc.enable_limits) {
                const Quat q_target = (rot_a * jr.q_ref).normalized();
                Quat q_err = (rot_b * q_target.conjugate()).normalized();
                if (q_err.w < 0.0f) {
                    q_err = Quat(-q_err.x, -q_err.y, -q_err.z, -q_err.w);
                }
                const float sin_half = dot(Vec3(q_err.x, q_err.y, q_err.z), a1);
                const float angle = 2.0f * std::atan2(sin_half, std::clamp(q_err.w, -1.0f, 1.0f));
                const float lo = std::min(jr.desc.lower_limit, jr.desc.upper_limit);
                const float hi = std::max(jr.desc.lower_limit, jr.desc.upper_limit);
                if (angle < lo) {
                    push_angular_row(a1, angle - lo, 0.0f, 0.0f, kUnbounded,
                                     &jr.lambda_limit, 0.0f, 0.0f, true);
                } else if (angle > hi) {
                    push_angular_row(a1, angle - hi, 0.0f, -kUnbounded, 0.0f,
                                     &jr.lambda_limit, 0.0f, 0.0f, true);
                } else {
                    jr.lambda_limit = 0.0f;
                }
            } else {
                jr.lambda_limit = 0.0f;
            }
            break;
        }
        case JointType::Slider: {
            const Vec3 d = p_b - p_a;
            const Vec3 a1 = safe_norm_j(rot_a.rotate(jr.desc.local_axis_a));
            Vec3 t1, t2;
            orthonormal_basis_j(a1, t1, t2);
            // Exact prismatic lever arm on A: r_a + d
            const Vec3 r_a_eff = r_a + d;

            // 2 perpendicular translation lock rows
            push_linear_row(t1, r_a_eff, r_b, dot(d, t1), -kUnbounded, kUnbounded,
                            &jr.lambda_lin[0], jr.desc.compliance, jr.desc.damping, true);
            push_linear_row(t2, r_a_eff, r_b, dot(d, t2), -kUnbounded, kUnbounded,
                            &jr.lambda_lin[1], jr.desc.compliance, jr.desc.damping, true);

            // 3 orientation lock rows
            const Quat q_target = (rot_a * jr.q_ref).normalized();
            const Quat q_err = (rot_b * q_target.conjugate()).normalized();
            const Vec3 ang_err = quat_error_rotvec(q_err);
            for (int k = 0; k < 3; ++k) {
                push_angular_row(world_axes[k], ang_err[k], 0.0f, -kUnbounded, kUnbounded,
                                 &jr.lambda_ang[k], jr.desc.compliance, jr.desc.damping, true);
            }

            // Optional linear motor along a1
            if (jr.desc.enable_motor && jr.desc.max_motor_force > 0.0f) {
                const float max_imp = jr.desc.max_motor_force * dt;
                const Vec3 rxa = cross(r_a_eff, a1);
                const Vec3 rxb = cross(r_b, a1);
                const Vec3 i_a_ang = inv_ia * rxa;
                const Vec3 i_b_ang = inv_ib * rxb;
                const float k = inv_ma + inv_mb + dot(rxa, i_a_ang) + dot(rxb, i_b_ang);
                JointRow row{};
                row.dir = a1;
                row.r_a = r_a_eff;
                row.r_b = r_b;
                row.i_a_ang = i_a_ang;
                row.i_b_ang = i_b_ang;
                row.eff_mass = (k > 1e-10f) ? (1.0f / k) : 0.0f;
                row.bias = -jr.desc.motor_target_velocity;
                row.gamma = 0.0f;
                row.min_lambda = -max_imp;
                row.max_lambda = max_imp;
                row.lambda_ptr = &jr.lambda_motor;
                row.is_angular = false;
                row.counts_for_break = false;
                active_joint_rows_.push_back(row);
                ++jr.row_count;
            } else {
                jr.lambda_motor = 0.0f;
            }

            // Optional linear limits along a1
            if (jr.desc.enable_limits) {
                const float slide = dot(d, a1);
                const float lo = std::min(jr.desc.lower_limit, jr.desc.upper_limit);
                const float hi = std::max(jr.desc.lower_limit, jr.desc.upper_limit);
                if (slide < lo) {
                    push_linear_row(a1, r_a_eff, r_b, slide - lo, 0.0f, kUnbounded,
                                    &jr.lambda_limit, 0.0f, 0.0f, true);
                } else if (slide > hi) {
                    push_linear_row(a1, r_a_eff, r_b, slide - hi, -kUnbounded, 0.0f,
                                    &jr.lambda_limit, 0.0f, 0.0f, true);
                } else {
                    jr.lambda_limit = 0.0f;
                }
            } else {
                jr.lambda_limit = 0.0f;
            }
            break;
        }
        }

        if (jr.row_count > 0) {
            active_joint_indices_.push_back(j);
        }
    }
}

void PhysicsWorld::warm_start_joints() {
    if (active_joint_indices_.empty()) {
        return;
    }
    SolverVel* const vels = solver_vels_.data();
    const JointRow* const rows = active_joint_rows_.data();

    for (uint32_t j_idx : active_joint_indices_) {
        const JointRecord& jr = joint_slots_[j_idx].joint;
        const uint32_t ia = jr.idx_a;
        const uint32_t ib = jr.idx_b;
        const bool has_a = (ia != UINT32_MAX);
        const bool has_b = (ib != UINT32_MAX);
        const float inv_ma = has_a ? slots_[ia].body.inv_mass : 0.0f;
        const float inv_mb = has_b ? slots_[ib].body.inv_mass : 0.0f;

        Vec3 va = has_a ? vels[ia].v : Vec3::zero();
        Vec3 wa = has_a ? vels[ia].w : Vec3::zero();
        Vec3 vb = has_b ? vels[ib].v : Vec3::zero();
        Vec3 wb = has_b ? vels[ib].w : Vec3::zero();

        for (uint32_t r = 0; r < jr.row_count; ++r) {
            const JointRow& row = rows[jr.row_offset + r];
            float lam = std::clamp(*row.lambda_ptr, row.min_lambda, row.max_lambda);
            *row.lambda_ptr = lam;
            if (lam == 0.0f) {
                continue;
            }
            if (row.is_angular) {
                wa -= row.i_a_ang * lam;
                wb += row.i_b_ang * lam;
            } else {
                const Vec3 imp = row.dir * lam;
                va -= imp * inv_ma;
                wa -= row.i_a_ang * lam;
                vb += imp * inv_mb;
                wb += row.i_b_ang * lam;
            }
        }

        if (has_a) {
            vels[ia].v = va;
            vels[ia].w = wa;
        }
        if (has_b) {
            vels[ib].v = vb;
            vels[ib].w = wb;
        }
    }
}

void PhysicsWorld::solve_joints_velocity() {
    if (active_joint_indices_.empty()) {
        return;
    }
    SolverVel* const vels = solver_vels_.data();
    const JointRow* const rows = active_joint_rows_.data();

    for (uint32_t j_idx : active_joint_indices_) {
        const JointRecord& jr = joint_slots_[j_idx].joint;
        const uint32_t ia = jr.idx_a;
        const uint32_t ib = jr.idx_b;
        const bool has_a = (ia != UINT32_MAX);
        const bool has_b = (ib != UINT32_MAX);
        const float inv_ma = has_a ? slots_[ia].body.inv_mass : 0.0f;
        const float inv_mb = has_b ? slots_[ib].body.inv_mass : 0.0f;

        Vec3 va = has_a ? vels[ia].v : Vec3::zero();
        Vec3 wa = has_a ? vels[ia].w : Vec3::zero();
        Vec3 vb = has_b ? vels[ib].v : Vec3::zero();
        Vec3 wb = has_b ? vels[ib].w : Vec3::zero();

        for (uint32_t r = 0; r < jr.row_count; ++r) {
            const JointRow& row = rows[jr.row_offset + r];
            if (row.eff_mass <= 0.0f) {
                continue;
            }
            const float old_lam = *row.lambda_ptr;
            float jv = 0.0f;
            if (row.is_angular) {
                jv = dot(wb - wa, row.dir);
            } else {
                const Vec3 v_rel = (vb + cross(wb, row.r_b)) - (va + cross(wa, row.r_a));
                jv = dot(v_rel, row.dir);
            }

            const float dlam_raw = -(jv + row.bias + row.gamma * old_lam) * row.eff_mass;
            const float new_lam = std::clamp(old_lam + dlam_raw, row.min_lambda, row.max_lambda);
            const float dlam = new_lam - old_lam;
            *row.lambda_ptr = new_lam;

            if (dlam == 0.0f) {
                continue;
            }

            if (row.is_angular) {
                wa -= row.i_a_ang * dlam;
                wb += row.i_b_ang * dlam;
            } else {
                const Vec3 imp = row.dir * dlam;
                va -= imp * inv_ma;
                wa -= row.i_a_ang * dlam;
                vb += imp * inv_mb;
                wb += row.i_b_ang * dlam;
            }
        }

        if (has_a) {
            vels[ia].v = va;
            vels[ia].w = wa;
        }
        if (has_b) {
            vels[ib].v = vb;
            vels[ib].w = wb;
        }
    }
}

void PhysicsWorld::evaluate_joint_breakage(float dt) {
    if (active_joint_indices_.empty() || dt <= 1e-8f) {
        return;
    }
    const float inv_dt = 1.0f / dt;
    for (uint32_t j_idx : active_joint_indices_) {
        JointRecord& jr = joint_slots_[j_idx].joint;
        if (jr.broken || jr.desc.break_force <= 0.0f) {
            continue;
        }
        const float lin_force =
            length(Vec3(jr.lambda_lin[0], jr.lambda_lin[1], jr.lambda_lin[2])) * inv_dt;
        const float ang_torque =
            length(Vec3(jr.lambda_ang[0], jr.lambda_ang[1], jr.lambda_ang[2])) * inv_dt;
        const float lim_force = std::abs(jr.lambda_limit) * inv_dt;
        const float peak = std::max({lin_force, ang_torque, lim_force});
        if (peak > jr.desc.break_force) {
            jr.broken = true;
            jr.lambda_lin[0] = jr.lambda_lin[1] = jr.lambda_lin[2] = 0.0f;
            jr.lambda_ang[0] = jr.lambda_ang[1] = jr.lambda_ang[2] = 0.0f;
            jr.lambda_limit = 0.0f;
            jr.lambda_motor = 0.0f;
            if (jr.idx_a != UINT32_MAX) wake_index(jr.idx_a);
            if (jr.idx_b != UINT32_MAX) wake_index(jr.idx_b);
        }
    }
}

} // namespace stratum::physics
