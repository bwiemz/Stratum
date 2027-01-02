#include "stratum/runtime/simulation_session.hpp"

#include "stratum/animation/gltf_skin.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scripting/script_host.hpp"
#include "stratum/scripting/script_vm.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stratum::runtime {

namespace {

std::filesystem::path resolve_save_asset_root(const std::filesystem::path& dir_or_file) {
    if (dir_or_file.empty()) {
        return {};
    }
    std::error_code ec;
    std::filesystem::path base = std::filesystem::is_directory(dir_or_file, ec)
        ? dir_or_file
        : dir_or_file.parent_path();
    if (base.empty()) {
        base = std::filesystem::current_path(ec);
    }
    const std::filesystem::path canon = std::filesystem::weakly_canonical(base, ec);
    if (!ec) {
        base = canon;
    }
    const std::filesystem::path tmp_root = std::filesystem::weakly_canonical(
        std::filesystem::temp_directory_path(ec), ec);
    if (base.filename() == "scenes" && base.has_parent_path()) {
        const std::filesystem::path parent = base.parent_path();
        if (parent != parent.root_path() && parent != tmp_root) {
            return parent;
        }
    }
    return base;
}

ecs::Entity unpack_entity(uint64_t packed) noexcept {
    return ecs::Entity{
        static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
        static_cast<uint32_t>(packed >> 32u)
    };
}

scene::EntityId entity_to_pid(const ecs::World& world, ecs::Entity e) noexcept {
    if (!e.is_valid() || !world.is_alive(e)) {
        return scene::EntityId{};
    }
    if (const auto* pid = world.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
        return scene::EntityId{pid->hi, pid->lo};
    }
    return scene::EntityId{};
}

ecs::Entity pid_to_entity(const ecs::World& world,
                          const scene::EntityMap& emap,
                          scene::EntityId pid) noexcept {
    if (!pid.is_valid()) {
        return ecs::Entity::null();
    }
    if (auto it = emap.by_id.find(pid); it != emap.by_id.end() && world.is_alive(it->second)) {
        return it->second;
    }
    return ecs::Entity::null();
}

physics::BodyHandle resolve_entity_body(const ecs::World& world,
                                        const physics::PhysicsWorld& physics,
                                        ecs::Entity e) noexcept {
    if (!e.is_valid() || !world.is_alive(e)) {
        return physics::kInvalidBody;
    }
    if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(e);
        rb && physics.is_valid_body(rb->body_handle)) {
        return rb->body_handle;
    }
    if (const auto* tc = world.get<ecs::TerrainComponent>(e);
        tc && physics.is_valid_body(tc->physics_body_handle)) {
        return tc->physics_body_handle;
    }
    return physics::kInvalidBody;
}

scene::SaveAnimSmState to_save_sm(const animation::AnimationStateMachine::StateSnapshot& s) {
    scene::SaveAnimSmState out{};
    out.current_state = s.current_state;
    out.current_time = s.current_time;
    out.in_transition = s.in_transition;
    out.next_state = s.next_state;
    out.next_time = s.next_time;
    out.transition_duration = s.transition_duration;
    out.transition_elapsed = s.transition_elapsed;
    out.params.reserve(s.params.size());
    for (const auto& p : s.params) {
        out.params.push_back(scene::SaveAnimSmParam{
            p.name, static_cast<uint8_t>(p.type), p.bool_val, p.float_val, p.trigger_pending
        });
    }
    return out;
}

scene::SaveMotionMatcherState to_save_mm(const animation::MotionMatcherSnapshot& s) {
    scene::SaveMotionMatcherState o{};
    o.enabled = s.enabled;
    o.blend_weight = s.blend_weight;
    o.current_clip_index = s.current_clip_index;
    o.current_db_frame_index = s.current_db_frame_index;
    o.current_time_sec = s.current_time_sec;
    o.current_looping = s.current_looping;
    o.current_left_planted = s.current_left_planted;
    o.current_right_planted = s.current_right_planted;
    o.time_since_last_search = s.time_since_last_search;
    o.search_interval_sec = s.search_interval_sec;
    o.continue_cost_bias = s.continue_cost_bias;
    o.required_tag_mask = s.required_tag_mask;
    o.allowed_tag_mask = s.allowed_tag_mask;
    o.desired_velocity_world = s.desired_velocity_world;
    o.desired_facing_world = s.desired_facing_world;
    o.weight_traj_pos = s.weights.trajectory_pos_w;
    o.weight_traj_dir = s.weights.trajectory_dir_w;
    o.weight_pose_pos = s.weights.pose_pos_w;
    o.weight_pose_vel = s.weights.pose_vel_w;
    o.weight_hip_vel = s.weights.hip_vel_w;
    o.use_inertialization = s.use_inertialization;
    o.inertialize_half_life_sec = s.inertialize_half_life_sec;
    o.total_searches = s.total_searches;
    o.total_cuts = s.total_cuts;
    o.last_search_cost = s.last_search_cost;
    o.last_pruned_ratio = s.last_pruned_ratio;
    o.pred_vel_xz = s.predictor.current_vel_xz;
    o.pred_acc_xz = s.predictor.current_acc_xz;
    o.pred_facing_yaw = s.predictor.current_facing_yaw;
    o.pred_yaw_vel = s.predictor.current_yaw_vel;
    o.pred_vel_half_life = s.predictor.velocity_half_life_sec;
    o.pred_facing_half_life = s.predictor.facing_half_life_sec;
    o.foot_lock_enabled = s.foot_lock.config.enabled;
    o.fl_left_hip = s.foot_lock.config.left_hip_joint;
    o.fl_left_knee = s.foot_lock.config.left_knee_joint;
    o.fl_left_ankle = s.foot_lock.config.left_ankle_joint;
    o.fl_right_hip = s.foot_lock.config.right_hip_joint;
    o.fl_right_knee = s.foot_lock.config.right_knee_joint;
    o.fl_right_ankle = s.foot_lock.config.right_ankle_joint;
    o.fl_left_pole = s.foot_lock.config.left_knee_pole_local;
    o.fl_right_pole = s.foot_lock.config.right_knee_pole_local;
    o.fl_unlock_blend_sec = s.foot_lock.config.unlock_blend_sec;
    o.fl_max_stretch_m = s.foot_lock.config.max_lock_stretch_m;
    o.fl_left = scene::SaveFootLockChannel{
        s.foot_lock.left.locked, s.foot_lock.left.prev_planted,
        s.foot_lock.left.locked_world_pos, s.foot_lock.left.lock_weight, s.foot_lock.left.last_skate_m
    };
    o.fl_right = scene::SaveFootLockChannel{
        s.foot_lock.right.locked, s.foot_lock.right.prev_planted,
        s.foot_lock.right.locked_world_pos, s.foot_lock.right.lock_weight, s.foot_lock.right.last_skate_m
    };
    o.fl_max_skate_m = s.foot_lock.max_planted_skate_m;
    o.fl_engagements = s.foot_lock.lock_engagements;
    return o;
}

animation::MotionMatcherSnapshot from_save_mm(const scene::SaveMotionMatcherState& s) {
    animation::MotionMatcherSnapshot o{};
    o.enabled = s.enabled;
    o.blend_weight = s.blend_weight;
    o.current_clip_index = s.current_clip_index;
    o.current_db_frame_index = s.current_db_frame_index;
    o.current_time_sec = s.current_time_sec;
    o.current_looping = s.current_looping;
    o.current_left_planted = s.current_left_planted;
    o.current_right_planted = s.current_right_planted;
    o.time_since_last_search = s.time_since_last_search;
    o.search_interval_sec = s.search_interval_sec;
    o.continue_cost_bias = s.continue_cost_bias;
    o.required_tag_mask = s.required_tag_mask;
    o.allowed_tag_mask = s.allowed_tag_mask;
    o.desired_velocity_world = s.desired_velocity_world;
    o.desired_facing_world = s.desired_facing_world;
    o.weights.trajectory_pos_w = s.weight_traj_pos;
    o.weights.trajectory_dir_w = s.weight_traj_dir;
    o.weights.pose_pos_w = s.weight_pose_pos;
    o.weights.pose_vel_w = s.weight_pose_vel;
    o.weights.hip_vel_w = s.weight_hip_vel;
    o.use_inertialization = s.use_inertialization;
    o.inertialize_half_life_sec = s.inertialize_half_life_sec;
    o.total_searches = s.total_searches;
    o.total_cuts = s.total_cuts;
    o.last_search_cost = s.last_search_cost;
    o.last_pruned_ratio = s.last_pruned_ratio;
    o.predictor.current_vel_xz = s.pred_vel_xz;
    o.predictor.current_acc_xz = s.pred_acc_xz;
    o.predictor.current_facing_yaw = s.pred_facing_yaw;
    o.predictor.current_yaw_vel = s.pred_yaw_vel;
    o.predictor.velocity_half_life_sec = s.pred_vel_half_life;
    o.predictor.facing_half_life_sec = s.pred_facing_half_life;
    o.foot_lock.config.enabled = s.foot_lock_enabled;
    o.foot_lock.config.left_hip_joint = s.fl_left_hip;
    o.foot_lock.config.left_knee_joint = s.fl_left_knee;
    o.foot_lock.config.left_ankle_joint = s.fl_left_ankle;
    o.foot_lock.config.right_hip_joint = s.fl_right_hip;
    o.foot_lock.config.right_knee_joint = s.fl_right_knee;
    o.foot_lock.config.right_ankle_joint = s.fl_right_ankle;
    o.foot_lock.config.left_knee_pole_local = s.fl_left_pole;
    o.foot_lock.config.right_knee_pole_local = s.fl_right_pole;
    o.foot_lock.config.unlock_blend_sec = s.fl_unlock_blend_sec;
    o.foot_lock.config.max_lock_stretch_m = s.fl_max_stretch_m;
    o.foot_lock.left = animation::FootLockChannel{
        s.fl_left.locked, s.fl_left.prev_planted,
        s.fl_left.locked_world_pos, s.fl_left.lock_weight, s.fl_left.last_skate_m
    };
    o.foot_lock.right = animation::FootLockChannel{
        s.fl_right.locked, s.fl_right.prev_planted,
        s.fl_right.locked_world_pos, s.fl_right.lock_weight, s.fl_right.last_skate_m
    };
    o.foot_lock.max_planted_skate_m = s.fl_max_skate_m;
    o.foot_lock.lock_engagements = s.fl_engagements;
    return o;
}

scene::SaveInertializerState to_save_in(const animation::InertializerState& in) {
    scene::SaveInertializerState o{};
    o.enabled = in.enabled;
    o.mode = static_cast<uint8_t>(in.mode);
    o.half_life_sec = in.half_life_sec;
    o.duration_sec = in.duration_sec;
    o.elapsed_sec = in.elapsed_sec;
    o.active = in.active;
    o.has_prev_pose = in.has_prev_pose;
    o.prev_dt = in.prev_dt;
    o.cut_count = in.cut_count;
    o.offsets.reserve(in.offsets.size());
    for (const auto& j : in.offsets) {
        o.offsets.push_back(scene::SaveInertializerJointOffset{
            j.pos, j.pos_vel, j.rot_vec, j.rot_vel, j.scale, j.scale_vel,
            j.pos_x0, j.pos_v0, j.rot_x0, j.rot_v0, j.scale_x0, j.scale_v0
        });
    }
    o.prev_output_pose.reserve(in.prev_output_pose.size());
    for (const auto& p : in.prev_output_pose) {
        o.prev_output_pose.push_back(scene::SavePoseTrs{p.position, p.rotation, p.scale});
    }
    o.prev_output_vel.reserve(in.prev_output_vel.size());
    for (const auto& v : in.prev_output_vel) {
        o.prev_output_vel.push_back(scene::SaveJointVelocity{v.linear_vel, v.angular_vel, v.scale_vel});
    }
    return o;
}

animation::InertializerState from_save_in(const scene::SaveInertializerState& in) {
    animation::InertializerState o{};
    o.enabled = in.enabled;
    o.mode = (in.mode == 1u) ? animation::InertializeMode::QuinticPolynomial
                             : animation::InertializeMode::CriticallyDampedSpring;
    o.half_life_sec = in.half_life_sec;
    o.duration_sec = in.duration_sec;
    o.elapsed_sec = in.elapsed_sec;
    o.active = in.active;
    o.has_prev_pose = in.has_prev_pose;
    o.prev_dt = in.prev_dt;
    o.cut_count = in.cut_count;
    o.offsets.reserve(in.offsets.size());
    for (const auto& j : in.offsets) {
        o.offsets.push_back(animation::InertializerJointOffset{
            j.pos, j.pos_vel, j.rot_vec, j.rot_vel, j.scale, j.scale_vel,
            j.pos_x0, j.pos_v0, j.rot_x0, j.rot_v0, j.scale_x0, j.scale_v0
        });
    }
    o.prev_output_pose.reserve(in.prev_output_pose.size());
    for (const auto& p : in.prev_output_pose) {
        o.prev_output_pose.push_back(animation::PoseTrs{p.position, p.rotation, p.scale});
    }
    o.prev_output_vel.reserve(in.prev_output_vel.size());
    for (const auto& v : in.prev_output_vel) {
        o.prev_output_vel.push_back(animation::JointVelocity{v.linear_vel, v.angular_vel, v.scale_vel});
    }
    return o;
}

scene::SaveFootPlacementState to_save_fp(const animation::FootPlacementConfig& cfg,
                                         const animation::FootPlacementState& st) {
    scene::SaveFootPlacementState o{};
    o.enabled = cfg.enabled;
    o.pelvis_joint = cfg.pelvis_joint;
    o.left_hip_joint = cfg.left_hip_joint;
    o.left_knee_joint = cfg.left_knee_joint;
    o.left_ankle_joint = cfg.left_ankle_joint;
    o.right_hip_joint = cfg.right_hip_joint;
    o.right_knee_joint = cfg.right_knee_joint;
    o.right_ankle_joint = cfg.right_ankle_joint;
    o.left_knee_pole_local = cfg.left_knee_pole_local;
    o.right_knee_pole_local = cfg.right_knee_pole_local;
    o.foot_height_offset = cfg.foot_height_offset;
    o.ray_start_height = cfg.ray_start_height;
    o.ray_length = cfg.ray_length;
    o.max_step_up = cfg.max_step_up;
    o.max_step_down = cfg.max_step_down;
    o.pelvis_half_life_sec = cfg.pelvis_half_life_sec;
    o.foot_offset_half_life_sec = cfg.foot_offset_half_life_sec;
    o.ankle_align_half_life_sec = cfg.ankle_align_half_life_sec;
    o.max_ankle_pitch_deg = cfg.max_ankle_pitch_deg;
    o.max_ankle_roll_deg = cfg.max_ankle_roll_deg;
    o.weight = cfg.weight;
    o.pelvis_offset_y = st.pelvis_offset_y;
    o.pelvis_offset_vel_y = st.pelvis_offset_vel_y;
    o.left_foot_offset_y = st.left_foot_offset_y;
    o.left_foot_vel_y = st.left_foot_vel_y;
    o.right_foot_offset_y = st.right_foot_offset_y;
    o.right_foot_vel_y = st.right_foot_vel_y;
    o.left_ground_normal = st.left_ground_normal;
    o.right_ground_normal = st.right_ground_normal;
    o.left_ankle_pitch_rad = st.left_ankle_pitch_rad;
    o.left_ankle_pitch_vel = st.left_ankle_pitch_vel;
    o.left_ankle_roll_rad = st.left_ankle_roll_rad;
    o.left_ankle_roll_vel = st.left_ankle_roll_vel;
    o.right_ankle_pitch_rad = st.right_ankle_pitch_rad;
    o.right_ankle_pitch_vel = st.right_ankle_pitch_vel;
    o.right_ankle_roll_rad = st.right_ankle_roll_rad;
    o.right_ankle_roll_vel = st.right_ankle_roll_vel;
    o.left_grounded = st.left_grounded;
    o.right_grounded = st.right_grounded;
    return o;
}

void from_save_fp(const scene::SaveFootPlacementState& s,
                  animation::FootPlacementConfig& cfg,
                  animation::FootPlacementState& st) {
    cfg.enabled = s.enabled;
    cfg.pelvis_joint = s.pelvis_joint;
    cfg.left_hip_joint = s.left_hip_joint;
    cfg.left_knee_joint = s.left_knee_joint;
    cfg.left_ankle_joint = s.left_ankle_joint;
    cfg.right_hip_joint = s.right_hip_joint;
    cfg.right_knee_joint = s.right_knee_joint;
    cfg.right_ankle_joint = s.right_ankle_joint;
    cfg.left_knee_pole_local = s.left_knee_pole_local;
    cfg.right_knee_pole_local = s.right_knee_pole_local;
    cfg.foot_height_offset = s.foot_height_offset;
    cfg.ray_start_height = s.ray_start_height;
    cfg.ray_length = s.ray_length;
    cfg.max_step_up = s.max_step_up;
    cfg.max_step_down = s.max_step_down;
    cfg.pelvis_half_life_sec = s.pelvis_half_life_sec;
    cfg.foot_offset_half_life_sec = s.foot_offset_half_life_sec;
    cfg.ankle_align_half_life_sec = s.ankle_align_half_life_sec;
    cfg.max_ankle_pitch_deg = s.max_ankle_pitch_deg;
    cfg.max_ankle_roll_deg = s.max_ankle_roll_deg;
    cfg.weight = s.weight;
    st.pelvis_offset_y = s.pelvis_offset_y;
    st.pelvis_offset_vel_y = s.pelvis_offset_vel_y;
    st.left_foot_offset_y = s.left_foot_offset_y;
    st.left_foot_vel_y = s.left_foot_vel_y;
    st.right_foot_offset_y = s.right_foot_offset_y;
    st.right_foot_vel_y = s.right_foot_vel_y;
    st.left_ground_normal = s.left_ground_normal;
    st.right_ground_normal = s.right_ground_normal;
    st.left_ankle_pitch_rad = s.left_ankle_pitch_rad;
    st.left_ankle_pitch_vel = s.left_ankle_pitch_vel;
    st.left_ankle_roll_rad = s.left_ankle_roll_rad;
    st.left_ankle_roll_vel = s.left_ankle_roll_vel;
    st.right_ankle_pitch_rad = s.right_ankle_pitch_rad;
    st.right_ankle_pitch_vel = s.right_ankle_pitch_vel;
    st.right_ankle_roll_rad = s.right_ankle_roll_rad;
    st.right_ankle_roll_vel = s.right_ankle_roll_vel;
    st.left_grounded = s.left_grounded;
    st.right_grounded = s.right_grounded;
}

scene::SaveAimIkEntry to_save_aim(const animation::AimIkConfig& cfg,
                                  const animation::AimIkState& st) {
    scene::SaveAimIkEntry o{};
    o.enabled = cfg.enabled;
    o.chain_joints = cfg.chain_joints;
    o.bone_weights = cfg.bone_weights;
    o.local_aim_axis = cfg.local_aim_axis;
    o.local_up_axis = cfg.local_up_axis;
    o.target_world_pos = cfg.target_world_pos;
    o.max_yaw_deg = cfg.max_yaw_deg;
    o.max_pitch_deg = cfg.max_pitch_deg;
    o.deadzone_deg = cfg.deadzone_deg;
    o.behind_fade_start_deg = cfg.behind_fade_start_deg;
    o.behind_fade_end_deg = cfg.behind_fade_end_deg;
    o.half_life_sec = cfg.half_life_sec;
    o.weight = cfg.weight;
    o.current_yaw_rad = st.current_yaw_rad;
    o.yaw_vel_rad = st.yaw_vel_rad;
    o.current_pitch_rad = st.current_pitch_rad;
    o.pitch_vel_rad = st.pitch_vel_rad;
    o.effective_weight = st.effective_weight;
    return o;
}

void from_save_aim(const scene::SaveAimIkEntry& s,
                   animation::AimIkConfig& cfg,
                   animation::AimIkState& st) {
    cfg.enabled = s.enabled;
    cfg.chain_joints = s.chain_joints;
    cfg.bone_weights = s.bone_weights;
    cfg.local_aim_axis = s.local_aim_axis;
    cfg.local_up_axis = s.local_up_axis;
    cfg.target_world_pos = s.target_world_pos;
    cfg.max_yaw_deg = s.max_yaw_deg;
    cfg.max_pitch_deg = s.max_pitch_deg;
    cfg.deadzone_deg = s.deadzone_deg;
    cfg.behind_fade_start_deg = s.behind_fade_start_deg;
    cfg.behind_fade_end_deg = s.behind_fade_end_deg;
    cfg.half_life_sec = s.half_life_sec;
    cfg.weight = s.weight;
    st.current_yaw_rad = s.current_yaw_rad;
    st.yaw_vel_rad = s.yaw_vel_rad;
    st.current_pitch_rad = s.current_pitch_rad;
    st.pitch_vel_rad = s.pitch_vel_rad;
    st.effective_weight = s.effective_weight;
}

scene::SaveHandIkEntry to_save_hand(const animation::HandIkConfig& cfg,
                                    const animation::HandIkState& st,
                                    const ecs::World& world) {
    scene::SaveHandIkEntry o{};
    o.enabled = cfg.enabled;
    o.shoulder_joint = cfg.shoulder_joint;
    o.elbow_joint = cfg.elbow_joint;
    o.wrist_joint = cfg.wrist_joint;
    o.clavicle_joint = cfg.clavicle_joint;
    o.target_world_pos = cfg.target_world_pos;
    o.target_world_rot = cfg.target_world_rot;
    o.align_wrist_rotation = cfg.align_wrist_rotation;
    o.elbow_pole_local = cfg.elbow_pole_local;
    o.target_entity_id = entity_to_pid(world, cfg.target_entity);
    o.target_socket_local_pos = cfg.target_socket_local_pos;
    o.target_socket_local_rot = cfg.target_socket_local_rot;
    o.max_reach_ratio = cfg.max_reach_ratio;
    o.engage_blend_sec = cfg.engage_blend_sec;
    o.release_blend_sec = cfg.release_blend_sec;
    o.engage = cfg.engage;
    o.weight = cfg.weight;
    o.blend_alpha = st.blend_alpha;
    o.last_resolved_world_pos = st.last_resolved_world_pos;
    o.last_resolved_world_rot = st.last_resolved_world_rot;
    o.last_final_error = st.last_final_error;
    o.clamped = st.clamped;
    return o;
}

void from_save_hand(const scene::SaveHandIkEntry& s,
                    animation::HandIkConfig& cfg,
                    animation::HandIkState& st,
                    const ecs::World& world,
                    const scene::EntityMap& emap) {
    cfg.enabled = s.enabled;
    cfg.shoulder_joint = s.shoulder_joint;
    cfg.elbow_joint = s.elbow_joint;
    cfg.wrist_joint = s.wrist_joint;
    cfg.clavicle_joint = s.clavicle_joint;
    cfg.target_world_pos = s.target_world_pos;
    cfg.target_world_rot = s.target_world_rot;
    cfg.align_wrist_rotation = s.align_wrist_rotation;
    cfg.elbow_pole_local = s.elbow_pole_local;
    cfg.target_entity = pid_to_entity(world, emap, s.target_entity_id);
    cfg.target_socket_local_pos = s.target_socket_local_pos;
    cfg.target_socket_local_rot = s.target_socket_local_rot;
    cfg.max_reach_ratio = s.max_reach_ratio;
    cfg.engage_blend_sec = s.engage_blend_sec;
    cfg.release_blend_sec = s.release_blend_sec;
    cfg.engage = s.engage;
    cfg.weight = s.weight;
    st.blend_alpha = s.blend_alpha;
    st.last_resolved_world_pos = s.last_resolved_world_pos;
    st.last_resolved_world_rot = s.last_resolved_world_rot;
    st.last_final_error = s.last_final_error;
    st.clamped = s.clamped;
}

scene::SaveControlRigState to_save_cr(const animation::ControlRigRuntimeState& s) {
    scene::SaveControlRigState o{};
    o.graph_hash = s.graph_hash;
    o.enabled = s.enabled;
    o.springs.reserve(s.springs.size());
    for (const auto& sp : s.springs) {
        o.springs.push_back(scene::SaveControlRigSpringState{
            sp.node_id, sp.initialized, sp.tip_pos, sp.tip_vel, sp.last_anchor_pos, sp.accum_ticks, sp.step_count
        });
    }
    o.aims.reserve(s.aims.size());
    for (const auto& a : s.aims) {
        o.aims.push_back(scene::SaveControlRigAimState{
            a.node_id, a.initialized, a.current_yaw_rad, a.current_pitch_rad
        });
    }
    o.overrides.reserve(s.overrides.size());
    for (const auto& ov : s.overrides) {
        o.overrides.push_back(scene::SaveControlRigOverride{
            ov.node_id, ov.has_target_pos, ov.target_pos, ov.has_pole_vector, ov.pole_vector,
            ov.has_weight, ov.weight, ov.has_floor_height, ov.floor_height
        });
    }
    return o;
}

animation::ControlRigRuntimeState from_save_cr(const scene::SaveControlRigState& s) {
    animation::ControlRigRuntimeState o{};
    o.graph_hash = s.graph_hash;
    o.enabled = s.enabled;
    o.springs.reserve(s.springs.size());
    for (const auto& sp : s.springs) {
        o.springs.push_back(animation::ControlRigSpringBoneState{
            sp.node_id, sp.initialized, sp.tip_pos, sp.tip_vel, sp.last_anchor_pos, sp.accum_ticks, sp.step_count
        });
    }
    o.aims.reserve(s.aims.size());
    for (const auto& a : s.aims) {
        o.aims.push_back(animation::ControlRigAimState{
            a.node_id, a.initialized, a.current_yaw_rad, a.current_pitch_rad
        });
    }
    o.overrides.reserve(s.overrides.size());
    for (const auto& ov : s.overrides) {
        o.overrides.push_back(animation::ControlRigTargetOverride{
            ov.node_id, ov.has_target_pos, ov.target_pos, ov.has_pole_vector, ov.pole_vector,
            ov.has_weight, ov.weight, ov.has_floor_height, ov.floor_height
        });
    }
    return o;
}

scene::SaveMotionWarpState to_save_mw(const animation::MotionWarpRuntimeState& s,
                                      const ecs::World& world) {
    scene::SaveMotionWarpState o{};
    o.track_hash = s.track_hash;
    o.enabled = s.enabled;
    o.active = s.active;
    o.auto_warp_root_motion = s.auto_warp_root_motion;
    o.active_window_index = s.active_window_index;
    o.current_time_sec = s.current_time_sec;
    o.prev_time_sec = s.prev_time_sec;
    o.ticks_in_window = s.ticks_in_window;
    o.completed_warps = s.completed_warps;
    o.obstructed_warps = s.obstructed_warps;
    o.last_status = static_cast<uint8_t>(s.last_status);
    o.last_collision_status = static_cast<uint8_t>(s.last_collision_status);
    o.window_start_pos = s.window_start_pos;
    o.window_start_rot = s.window_start_rot;
    o.last_resolved_target_pos = s.last_resolved_target_pos;
    o.last_resolved_target_rot = s.last_resolved_target_rot;
    o.last_warped_delta_pos = s.last_warped_delta_pos;
    o.last_warped_delta_rot = s.last_warped_delta_rot;
    o.accumulated_warp_offset = s.accumulated_warp_offset;
    o.has_last_hand_ik = s.has_last_hand_ik;
    o.last_hand_ik_world_pos = s.last_hand_ik_world_pos;
    o.targets.reserve(s.targets.size());
    for (const animation::MotionWarpTarget& t : s.targets) {
        o.targets.push_back(scene::SaveMotionWarpTarget{
            t.name, t.position, t.rotation, entity_to_pid(world, t.follow_entity),
            t.local_offset, t.local_rot_offset, t.offset_in_target_space,
            t.use_approach_offset, t.approach_distance, t.has_facing_pos, t.facing_pos,
            t.has_hand_ik_anchor, t.hand_ik_world_pos, t.active
        });
    }
    return o;
}

animation::MotionWarpRuntimeState from_save_mw(const scene::SaveMotionWarpState& s,
                                               const ecs::World& world,
                                               const scene::EntityMap& emap) {
    animation::MotionWarpRuntimeState o{};
    o.track_hash = s.track_hash;
    o.enabled = s.enabled;
    o.active = s.active;
    o.auto_warp_root_motion = s.auto_warp_root_motion;
    o.active_window_index = s.active_window_index;
    o.current_time_sec = s.current_time_sec;
    o.prev_time_sec = s.prev_time_sec;
    o.ticks_in_window = s.ticks_in_window;
    o.completed_warps = s.completed_warps;
    o.obstructed_warps = s.obstructed_warps;
    o.last_status = static_cast<animation::WarpEvaluationStatus>(s.last_status);
    o.last_collision_status = static_cast<animation::WarpCollisionAdjustment>(s.last_collision_status);
    o.window_start_pos = s.window_start_pos;
    o.window_start_rot = s.window_start_rot;
    o.last_resolved_target_pos = s.last_resolved_target_pos;
    o.last_resolved_target_rot = s.last_resolved_target_rot;
    o.last_warped_delta_pos = s.last_warped_delta_pos;
    o.last_warped_delta_rot = s.last_warped_delta_rot;
    o.accumulated_warp_offset = s.accumulated_warp_offset;
    o.has_last_hand_ik = s.has_last_hand_ik;
    o.last_hand_ik_world_pos = s.last_hand_ik_world_pos;
    o.targets.reserve(s.targets.size());
    for (const scene::SaveMotionWarpTarget& t : s.targets) {
        o.targets.push_back(animation::MotionWarpTarget{
            t.name, t.position, t.rotation, pid_to_entity(world, emap, t.follow_entity_id),
            t.local_offset, t.local_rot_offset, t.offset_in_target_space,
            t.use_approach_offset, t.approach_distance, t.has_facing_pos, t.facing_pos,
            t.has_hand_ik_anchor, t.hand_ik_world_pos, t.active
        });
    }
    return o;
}

animation::AnimationStateMachine::StateSnapshot from_save_sm(const scene::SaveAnimSmState& s) {
    animation::AnimationStateMachine::StateSnapshot out{};
    out.current_state = s.current_state;
    out.current_time = s.current_time;
    out.in_transition = s.in_transition;
    out.next_state = s.next_state;
    out.next_time = s.next_time;
    out.transition_duration = s.transition_duration;
    out.transition_elapsed = s.transition_elapsed;
    out.params.reserve(s.params.size());
    for (const auto& p : s.params) {
        out.params.push_back(animation::AnimationStateMachine::ParamSnapshot{
            p.name, static_cast<animation::AnimParamType>(p.type), p.bool_val, p.float_val, p.trigger_pending
        });
    }
    return out;
}

scene::SaveParticleSystemState to_save_particles(const particles::ParticleSystemSnapshot& snap) {
    scene::SaveParticleSystemState out{};
    out.session_rng_seed = snap.session_rng_seed;
    out.emitters.reserve(snap.emitters.size());
    for (const auto& se : snap.emitters) {
        const auto& em = se.runtime;
        scene::SaveParticleEmitterRuntime dst{};
        dst.entity_id = scene::EntityId{se.pid_hi, se.pid_lo};
        dst.entity_name = em.entity_name;
        dst.parent_cap = em.parent_cap;
        dst.sub_slots = em.sub_slots;
        dst.ring_cursor = em.ring_cursor;
        dst.tick_index = em.tick_index;
        dst.spawn_accum = em.spawn_accum;
        dst.burst_timer = em.burst_timer;
        dst.initial_burst_done = em.initial_burst_done;
        dst.total_spawned = em.total_spawned;
        dst.sub_emits = em.sub_emits;
        dst.alive_count = em.alive_count;
        dst.particles.reserve(em.particles.size());
        for (const auto& p : em.particles) {
            dst.particles.push_back(scene::SaveParticleRecord{
                p.pos_age, p.vel_lifetime, p.color, p.size_rot_ang_flags
            });
        }
        dst.pending_bursts.reserve(em.pending_bursts.size());
        for (const auto& b : em.pending_bursts) {
            dst.pending_bursts.push_back(scene::SaveParticleBurst{
                b.count, b.has_override_pos, b.override_pos.to_float3()
            });
        }
        const auto& rpts = em.ribbon.points();
        dst.ribbon_points.reserve(rpts.size());
        for (const auto& rp : rpts) {
            dst.ribbon_points.push_back(scene::SaveParticleRibbonPoint{
                rp.position.to_float3(), rp.age, rp.max_age
            });
        }
        out.emitters.push_back(std::move(dst));
    }
    out.pre_sync_entity_bursts.reserve(snap.pre_sync_entity_bursts.size());
    for (const auto& eb : snap.pre_sync_entity_bursts) {
        out.pre_sync_entity_bursts.push_back(scene::SaveParticleEntityBurst{
            scene::EntityId{eb.pid_hi, eb.pid_lo},
            scene::SaveParticleBurst{eb.burst.count, eb.burst.has_override_pos, eb.burst.override_pos.to_float3()}
        });
    }
    out.pre_sync_name_bursts.reserve(snap.pre_sync_name_bursts.size());
    for (const auto& [name, b] : snap.pre_sync_name_bursts) {
        out.pre_sync_name_bursts.push_back(scene::SaveParticleNameBurst{
            name,
            scene::SaveParticleBurst{b.count, b.has_override_pos, b.override_pos.to_float3()}
        });
    }
    out.vfx_graphs.reserve(snap.vfx_graphs.size());
    for (const auto& sg : snap.vfx_graphs) {
        if (!sg.graph_snapshot) continue;
        const auto& gs = *std::static_pointer_cast<const particles::VfxGraphInstance::Snapshot>(sg.graph_snapshot);
        scene::SaveVfxGraphBinding dst{};
        dst.entity_id = scene::EntityId{sg.pid_hi, sg.pid_lo};
        dst.entity_name = sg.entity_name;
        dst.source_uri = sg.source_uri;
        dst.asset_json = gs.initialized ? particles::serialize_stvfx_json(gs.asset, false) : std::string{};
        dst.origin_pos = gs.origin_pos.to_float3();
        dst.origin_rot = gs.origin_rot;
        dst.elapsed_sec = gs.elapsed_sec;
        dst.reload_generation = gs.reload_generation;
        dst.failed_reload_count = gs.failed_reload_count;
        dst.last_reload_error = gs.last_reload_error;
        dst.initialized = gs.initialized;
        dst.stages.reserve(gs.stages.size());
        for (const auto& rt : gs.stages) {
            scene::SaveVfxStageRuntime s{};
            s.live_override.has_spawn_rate_scale = rt.live_override.spawn_rate_scale.has_value();
            s.live_override.spawn_rate_scale = rt.live_override.spawn_rate_scale.value_or(1.0f);
            s.live_override.has_curl_strength = rt.live_override.curl_strength.has_value();
            s.live_override.curl_strength = rt.live_override.curl_strength.value_or(0.0f);
            s.live_override.has_soft_fade_dist = rt.live_override.soft_fade_dist.has_value();
            s.live_override.soft_fade_dist = rt.live_override.soft_fade_dist.value_or(0.0f);
            s.live_override.has_sub_emitters_enabled = rt.live_override.sub_emitters_enabled.has_value();
            s.live_override.sub_emitters_enabled = rt.live_override.sub_emitters_enabled.value_or(true);
            s.ring_cursor = rt.ring_cursor;
            s.tick_index = rt.tick_index;
            s.elapsed_sec = rt.elapsed_sec;
            s.spawn_accum = rt.spawn_accum;
            s.uv_scroll_offset = rt.uv_scroll_offset;
            s.total_spawned = rt.total_spawned;
            s.collision_count = rt.collision_count;
            s.sub_emit_count = rt.sub_emit_count;
            s.alive_count = rt.alive_count;
            s.fired_burst_mask = rt.fired_burst_mask;
            s.texture_bindless_id = rt.texture_bindless_id;
            s.mesh_asset_id = rt.mesh_asset_id;
            s.particles.reserve(rt.particles.size());
            for (const auto& p : rt.particles) {
                s.particles.push_back(scene::SaveParticleRecord{
                    p.pos_age, p.vel_lifetime, p.color, p.size_rot_ang_flags
                });
            }
            s.particle_depths.assign(rt.particle_depths.begin(), rt.particle_depths.end());
            s.mesh_states.reserve(rt.mesh_states.size());
            for (const auto& ms : rt.mesh_states) {
                s.mesh_states.push_back(scene::SaveVfxMeshParticleState{
                    ms.rotation, ms.angular_vel.to_float3(), ms.scale
                });
            }
            s.pending_bursts.reserve(rt.pending_bursts.size());
            for (const auto& pb : rt.pending_bursts) {
                s.pending_bursts.push_back(scene::SaveVfxPendingBurst{
                    pb.count, pb.depth, pb.has_override_pos, pb.override_pos.to_float3(),
                    pb.has_inherited_vel, pb.inherited_vel.to_float3(), pb.speed_scale
                });
            }
            const auto& rpts = rt.ribbon.points();
            s.ribbon_points.reserve(rpts.size());
            for (const auto& rp : rpts) {
                s.ribbon_points.push_back(scene::SaveParticleRibbonPoint{
                    rp.position.to_float3(), rp.age, rp.max_age
                });
            }
            dst.stages.push_back(std::move(s));
        }
        out.vfx_graphs.push_back(std::move(dst));
    }
    return out;
}

Result<particles::ParticleSystemSnapshot> from_save_particles(const scene::SaveParticleSystemState& src,
                                                              const ecs::World& world,
                                                              const scene::EntityMap& emap) {
    particles::ParticleSystemSnapshot out{};
    out.session_rng_seed = src.session_rng_seed;
    out.emitters.reserve(src.emitters.size());
    for (const auto& se : src.emitters) {
        particles::ParticleSystemSnapshot::SavedEmitter dst{};
        dst.pid_hi = se.entity_id.hi;
        dst.pid_lo = se.entity_id.lo;
        auto& em = dst.runtime;
        em.pid_hi = se.entity_id.hi;
        em.pid_lo = se.entity_id.lo;
        em.entity_name = se.entity_name;
        em.entity = pid_to_entity(world, emap, se.entity_id);
        if (!em.entity.is_valid() && !se.entity_name.empty()) {
            if (auto it = emap.entities.find(se.entity_name);
                it != emap.entities.end() && world.is_alive(it->second)) {
                em.entity = it->second;
            }
        }
        em.parent_cap = se.parent_cap;
        em.sub_slots = se.sub_slots;
        em.ring_cursor = se.ring_cursor;
        em.tick_index = se.tick_index;
        em.spawn_accum = se.spawn_accum;
        em.burst_timer = se.burst_timer;
        em.initial_burst_done = se.initial_burst_done;
        em.total_spawned = se.total_spawned;
        em.sub_emits = se.sub_emits;
        em.alive_count = se.alive_count;
        em.particles.reserve(se.particles.size());
        for (const auto& p : se.particles) {
            particles::GpuParticle gp{};
            gp.pos_age = p.pos_age;
            gp.vel_lifetime = p.vel_lifetime;
            gp.color = p.color;
            gp.size_rot_ang_flags = p.size_rot_ang_flags;
            em.particles.push_back(gp);
        }
        em.pending_bursts.reserve(se.pending_bursts.size());
        for (const auto& b : se.pending_bursts) {
            em.pending_bursts.push_back(particles::PendingBurst{
                b.count, b.has_override_pos, Vec3(b.override_pos)
            });
        }
        if (!se.ribbon_points.empty()) {
            std::vector<particles::RibbonPoint> rpts;
            rpts.reserve(se.ribbon_points.size());
            for (const auto& rp : se.ribbon_points) {
                rpts.push_back(particles::RibbonPoint{Vec3(rp.position), rp.age, rp.max_age});
            }
            em.ribbon.set_points(rpts);
        }
        out.emitters.push_back(std::move(dst));
    }
    out.pre_sync_entity_bursts.reserve(src.pre_sync_entity_bursts.size());
    for (const auto& eb : src.pre_sync_entity_bursts) {
        out.pre_sync_entity_bursts.push_back(particles::ParticleSystemSnapshot::SavedEntityBurst{
            pid_to_entity(world, emap, eb.entity_id),
            eb.entity_id.hi,
            eb.entity_id.lo,
            particles::PendingBurst{eb.burst.count, eb.burst.has_override_pos, Vec3(eb.burst.override_pos)}
        });
    }
    out.pre_sync_name_bursts.reserve(src.pre_sync_name_bursts.size());
    for (const auto& nb : src.pre_sync_name_bursts) {
        out.pre_sync_name_bursts.emplace_back(
            nb.entity_name,
            particles::PendingBurst{nb.burst.count, nb.burst.has_override_pos, Vec3(nb.burst.override_pos)});
    }
    out.vfx_graphs.reserve(src.vfx_graphs.size());
    for (const auto& sv : src.vfx_graphs) {
        if (!sv.initialized) {
            continue;
        }
        if (sv.asset_json.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "Initialized saved vfx_graph missing asset_json"));
        }
        auto parsed_asset = particles::parse_stvfx_json(sv.asset_json);
        if (!parsed_asset) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Corrupt saved vfx_graph asset_json: " + parsed_asset.error().message));
        }
        if (sv.stages.size() != parsed_asset->stages.size()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Saved vfx_graph stage count does not match asset definition"));
        }
        particles::ParticleSystemSnapshot::SavedVfxGraph sg{};
        sg.pid_hi = sv.entity_id.hi;
        sg.pid_lo = sv.entity_id.lo;
        sg.entity_name = sv.entity_name;
        sg.source_uri = sv.source_uri;
        sg.entity = pid_to_entity(world, emap, sv.entity_id);
        if (!sg.entity.is_valid() && !sv.entity_name.empty()) {
            if (auto it = emap.entities.find(sv.entity_name);
                it != emap.entities.end() && world.is_alive(it->second)) {
                sg.entity = it->second;
            }
        }
        auto gs = std::make_shared<particles::VfxGraphInstance::Snapshot>();
        gs->asset = std::move(*parsed_asset);
        gs->origin_pos = Vec3(sv.origin_pos);
        gs->origin_rot = sv.origin_rot;
        gs->elapsed_sec = sv.elapsed_sec;
        gs->reload_generation = sv.reload_generation;
        gs->failed_reload_count = sv.failed_reload_count;
        gs->last_reload_error = sv.last_reload_error;
        gs->initialized = sv.initialized;
        gs->stages.reserve(sv.stages.size());
        for (size_t si = 0u; si < sv.stages.size(); ++si) {
            const auto& ss = sv.stages[si];
            const auto& stage_cfg = gs->asset.stages[si];
            const uint32_t cap = stage_cfg.max_particles;
            if (ss.particles.size() != cap ||
                ss.particle_depths.size() != cap ||
                (stage_cfg.render_mode == particles::VfxRenderMode::Mesh && ss.mesh_states.size() != cap) ||
                ss.alive_count > cap ||
                !std::isfinite(ss.elapsed_sec) || ss.elapsed_sec < 0.0f ||
                !std::isfinite(ss.spawn_accum) || ss.spawn_accum < 0.0f ||
                !std::isfinite(ss.uv_scroll_offset)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Saved vfx_graph stage state violates capacity or numeric bounds"));
            }
            particles::VfxStageRuntime rt{};
            rt.stage = stage_cfg;
            if (ss.live_override.has_spawn_rate_scale) rt.live_override.spawn_rate_scale = ss.live_override.spawn_rate_scale;
            if (ss.live_override.has_curl_strength) rt.live_override.curl_strength = ss.live_override.curl_strength;
            if (ss.live_override.has_soft_fade_dist) rt.live_override.soft_fade_dist = ss.live_override.soft_fade_dist;
            if (ss.live_override.has_sub_emitters_enabled) rt.live_override.sub_emitters_enabled = ss.live_override.sub_emitters_enabled;
            rt.ring_cursor = ss.ring_cursor;
            rt.tick_index = ss.tick_index;
            rt.elapsed_sec = ss.elapsed_sec;
            rt.spawn_accum = ss.spawn_accum;
            rt.uv_scroll_offset = ss.uv_scroll_offset;
            rt.total_spawned = ss.total_spawned;
            rt.collision_count = ss.collision_count;
            rt.sub_emit_count = ss.sub_emit_count;
            rt.alive_count = ss.alive_count;
            rt.fired_burst_mask = ss.fired_burst_mask;
            rt.texture_bindless_id = ss.texture_bindless_id;
            rt.mesh_asset_id = ss.mesh_asset_id;
            rt.particles.reserve(ss.particles.size());
            for (const auto& p : ss.particles) {
                particles::GpuParticle gp{};
                gp.pos_age = p.pos_age;
                gp.vel_lifetime = p.vel_lifetime;
                gp.color = p.color;
                gp.size_rot_ang_flags = p.size_rot_ang_flags;
                rt.particles.push_back(gp);
            }
            rt.particle_depths.assign(ss.particle_depths.begin(), ss.particle_depths.end());
            rt.mesh_states.reserve(ss.mesh_states.size());
            for (const auto& ms : ss.mesh_states) {
                rt.mesh_states.push_back(particles::VfxMeshParticleState{
                    ms.rotation, Vec3(ms.angular_vel), ms.scale
                });
            }
            rt.pending_bursts.reserve(ss.pending_bursts.size());
            for (const auto& pb : ss.pending_bursts) {
                rt.pending_bursts.push_back(particles::VfxPendingBurst{
                    pb.count, pb.depth, pb.has_override_pos, Vec3(pb.override_pos),
                    pb.has_inherited_vel, Vec3(pb.inherited_vel), pb.speed_scale
                });
            }
            if (!ss.ribbon_points.empty()) {
                std::vector<particles::RibbonPoint> rpts;
                rpts.reserve(ss.ribbon_points.size());
                for (const auto& rp : ss.ribbon_points) {
                    if (!std::isfinite(rp.age) || rp.age < 0.0f ||
                        !std::isfinite(rp.max_age) || rp.max_age <= 0.0f) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError, "Saved vfx_graph ribbon point has invalid age/max_age"));
                    }
                    rpts.push_back(particles::RibbonPoint{Vec3(rp.position), rp.age, rp.max_age});
                }
                rt.ribbon.set_points(rpts);
            }
            gs->stages.push_back(std::move(rt));
        }
        sg.graph_snapshot = std::move(gs);
        out.vfx_graphs.push_back(std::move(sg));
    }
    return out;
}

scene::SaveCrowdState to_save_crowd(const nav::CrowdManager::SystemSnapshot& snap) {
    scene::SaveCrowdState out{};
    out.max_agents = snap.max_agents;
    out.agents.reserve(snap.agents.size());
    for (const auto& a : snap.agents) {
        scene::SaveCrowdAgent dst{};
        dst.handle = a.handle;
        dst.entity_id = scene::EntityId{a.pid_hi, a.pid_lo};
        dst.entity_name = a.entity_name;
        dst.radius = a.params.radius;
        dst.height = a.params.height;
        dst.max_speed = a.params.max_speed;
        dst.max_acceleration = a.params.max_acceleration;
        dst.avoidance_horizon = a.params.avoidance_horizon;
        dst.separation_weight = a.params.separation_weight;
        dst.arrival_tolerance = a.params.arrival_tolerance;
        dst.auto_replan = a.params.auto_replan;
        dst.include_flags = a.params.filter.include_flags;
        dst.exclude_flags = a.params.filter.exclude_flags;
        dst.search_extents = a.params.filter.search_extents.to_float3();
        dst.allow_off_mesh_links = a.params.filter.allow_off_mesh_links;
        dst.allow_partial_path = a.params.filter.allow_partial_path;
        dst.max_nodes_expanded = a.params.filter.max_nodes_expanded;
        dst.state = static_cast<uint8_t>(a.state);
        dst.position = a.position;
        dst.velocity = a.velocity;
        dst.desired_velocity = a.desired_velocity;
        dst.target = a.target;
        dst.has_target = a.has_target;
        dst.current_poly = a.current_poly;
        dst.waypoints.reserve(a.waypoints.size());
        for (const auto& wp : a.waypoints) {
            dst.waypoints.push_back(scene::SaveCrowdWaypoint{wp.position, wp.poly_ref, wp.off_mesh_flags});
        }
        dst.poly_corridor = a.poly_corridor;
        dst.path_total_length = a.path_total_length;
        dst.path_partial = a.path_partial;
        dst.path_valid = a.path_valid;
        dst.waypoint_index = static_cast<uint32_t>(a.waypoint_index);
        dst.last_nav_version = a.last_nav_version;
        dst.replan_count = a.replan_count;
        out.agents.push_back(std::move(dst));
    }
    return out;
}

nav::CrowdManager::SystemSnapshot from_save_crowd(const scene::SaveCrowdState& src,
                                                  const ecs::World& world,
                                                  const scene::EntityMap& emap) {
    nav::CrowdManager::SystemSnapshot out{};
    out.max_agents = src.max_agents;
    out.agents.reserve(src.agents.size());
    for (const auto& a : src.agents) {
        nav::CrowdManager::AgentSnapshot dst{};
        dst.handle = a.handle;
        dst.pid_hi = a.entity_id.hi;
        dst.pid_lo = a.entity_id.lo;
        dst.entity_name = a.entity_name;
        dst.entity = pid_to_entity(world, emap, a.entity_id);
        if (!dst.entity.is_valid() && !a.entity_name.empty()) {
            if (auto it = emap.entities.find(a.entity_name);
                it != emap.entities.end() && world.is_alive(it->second)) {
                dst.entity = it->second;
            }
        }
        dst.params.radius = a.radius;
        dst.params.height = a.height;
        dst.params.max_speed = a.max_speed;
        dst.params.max_acceleration = a.max_acceleration;
        dst.params.avoidance_horizon = a.avoidance_horizon;
        dst.params.separation_weight = a.separation_weight;
        dst.params.arrival_tolerance = a.arrival_tolerance;
        dst.params.auto_replan = a.auto_replan;
        dst.params.filter.include_flags = a.include_flags;
        dst.params.filter.exclude_flags = a.exclude_flags;
        dst.params.filter.search_extents = Vec3(a.search_extents);
        dst.params.filter.allow_off_mesh_links = a.allow_off_mesh_links;
        dst.params.filter.allow_partial_path = a.allow_partial_path;
        dst.params.filter.max_nodes_expanded = a.max_nodes_expanded;
        dst.state = static_cast<nav::CrowdAgentState>(a.state);
        dst.position = a.position;
        dst.velocity = a.velocity;
        dst.desired_velocity = a.desired_velocity;
        dst.target = a.target;
        dst.has_target = a.has_target;
        dst.current_poly = a.current_poly;
        dst.waypoints.reserve(a.waypoints.size());
        for (const auto& wp : a.waypoints) {
            dst.waypoints.push_back(nav::CrowdManager::WaypointSnapshot{
                wp.position, wp.poly_ref, wp.off_mesh_flags
            });
        }
        dst.poly_corridor = a.poly_corridor;
        dst.path_total_length = a.path_total_length;
        dst.path_partial = a.path_partial;
        dst.path_valid = a.path_valid;
        dst.waypoint_index = static_cast<size_t>(a.waypoint_index);
        dst.last_nav_version = a.last_nav_version;
        dst.replan_count = a.replan_count;
        out.agents.push_back(std::move(dst));
    }
    return out;
}

scene::SaveInputBufferState to_save_input_buffer(const FixedStepInputBuffer::StateSnapshot& s) {
    scene::SaveInputBufferState out{};
    out.buffer_window_sec = s.buffer_window_sec;
    auto pack_actions = [](const std::array<bool, FixedStepInputBuffer::kActionCount>& arr) noexcept {
        uint32_t bits = 0u;
        for (size_t i = 0u; i < arr.size(); ++i) {
            if (arr[i]) bits |= (1u << static_cast<uint32_t>(i));
        }
        return bits;
    };
    auto pack_mouse = [](const std::array<bool, FixedStepInputBuffer::kMouseButtonCount>& arr) noexcept {
        uint8_t bits = 0u;
        for (size_t i = 0u; i < arr.size(); ++i) {
            if (arr[i]) bits = static_cast<uint8_t>(bits | (1u << i));
        }
        return bits;
    };
    out.held_actions = pack_actions(s.held_actions);
    out.pending_pressed = pack_actions(s.pending_pressed);
    out.pending_released = pack_actions(s.pending_released);
    out.step_just_pressed = pack_actions(s.step_just_pressed);
    out.step_just_released = pack_actions(s.step_just_released);
    out.buffered_press_active = pack_actions(s.buffered_press_active);
    out.buffered_press_ttl.assign(s.buffered_press_ttl.begin(), s.buffered_press_ttl.end());
    out.axes.assign(s.axes.begin(), s.axes.end());
    out.mouse_pos = s.mouse_pos;
    out.held_mouse = pack_mouse(s.held_mouse);
    out.pending_mouse_pressed = pack_mouse(s.pending_mouse_pressed);
    out.pending_mouse_released = pack_mouse(s.pending_mouse_released);
    out.step_mouse_pressed = pack_mouse(s.step_mouse_pressed);
    out.step_mouse_released = pack_mouse(s.step_mouse_released);
    out.held_keys = s.held_keys;
    out.pending_key_pressed = s.pending_key_pressed;
    out.pending_key_released = s.pending_key_released;
    out.step_key_pressed = s.step_key_pressed;
    out.step_key_released = s.step_key_released;
    out.key_mods = s.key_mods;
    out.pending_text_input = s.pending_text_input;
    out.step_text_input = s.step_text_input;
    return out;
}

FixedStepInputBuffer::StateSnapshot from_save_input_buffer(const scene::SaveInputBufferState& s) {
    FixedStepInputBuffer::StateSnapshot out{};
    out.buffer_window_sec = s.buffer_window_sec;
    auto unpack_actions = [](uint32_t bits, std::array<bool, FixedStepInputBuffer::kActionCount>& arr) noexcept {
        for (size_t i = 0u; i < arr.size(); ++i) {
            arr[i] = ((bits & (1u << static_cast<uint32_t>(i))) != 0u);
        }
    };
    auto unpack_mouse = [](uint8_t bits, std::array<bool, FixedStepInputBuffer::kMouseButtonCount>& arr) noexcept {
        for (size_t i = 0u; i < arr.size(); ++i) {
            arr[i] = ((bits & static_cast<uint8_t>(1u << i)) != 0u);
        }
    };
    unpack_actions(s.held_actions, out.held_actions);
    unpack_actions(s.pending_pressed, out.pending_pressed);
    unpack_actions(s.pending_released, out.pending_released);
    unpack_actions(s.step_just_pressed, out.step_just_pressed);
    unpack_actions(s.step_just_released, out.step_just_released);
    unpack_actions(s.buffered_press_active, out.buffered_press_active);
    for (size_t i = 0u; i < std::min(s.buffered_press_ttl.size(), out.buffered_press_ttl.size()); ++i) {
        out.buffered_press_ttl[i] = s.buffered_press_ttl[i];
    }
    for (size_t i = 0u; i < std::min(s.axes.size(), out.axes.size()); ++i) {
        out.axes[i] = s.axes[i];
    }
    out.mouse_pos = s.mouse_pos;
    unpack_mouse(s.held_mouse, out.held_mouse);
    unpack_mouse(s.pending_mouse_pressed, out.pending_mouse_pressed);
    unpack_mouse(s.pending_mouse_released, out.pending_mouse_released);
    unpack_mouse(s.step_mouse_pressed, out.step_mouse_pressed);
    unpack_mouse(s.step_mouse_released, out.step_mouse_released);
    out.held_keys = s.held_keys;
    out.pending_key_pressed = s.pending_key_pressed;
    out.pending_key_released = s.pending_key_released;
    out.step_key_pressed = s.step_key_pressed;
    out.step_key_released = s.step_key_released;
    out.key_mods = s.key_mods;
    out.pending_text_input = s.pending_text_input;
    out.step_text_input = s.step_text_input;
    return out;
}

} // namespace

Result<scene::SaveGameData> SimulationSession::capture_save_data(
    const scene::SaveCustomBag& custom_bag) const {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }

    scene::SaveCaptureContext ctx{};
    ctx.scene_uri = !scene_path_.empty() ? scene_path_.generic_string() : scene_doc_.name;
    ctx.scene_schema_version = scene_doc_.schema_version;
    ctx.scene_hash = has_scene_ ? fnv1a_64(scene::format_stscene(scene_doc_)) : 0ULL;
    ctx.sim_time = clock_.sim_time();
    ctx.fixed_tick = clock_.fixed_tick();
    ctx.fixed_dt = clock_.fixed_dt();
    ctx.time_scale = clock_.time_scale();
    ctx.clock_accumulator = clock_.exact_accumulator();
    ctx.render_frame = clock_.render_frame();
    ctx.paused = clock_.is_paused();
    ctx.rng_seed = rng_seed_;
    ctx.gravity = physics_.gravity().to_float3();
    ctx.prefab_spawn_seq = prefab_spawn_seq_;
    ctx.physics_rng_state = physics_.rng_state();
    ctx.ai_rng_state = ai_ ? ai_->rng_state() : 0ULL;
    ctx.script_rng_state = scripts_ ? scripts_->rng_state() : 0ULL;
    if (!world_origin_.is_default_origin()) {
        ctx.world_origin = scene::SaveWorldOriginState::from_origin_state(world_origin_);
    }
    if (streamer_ && streamer_->is_initialized()) {
        ctx.loaded_stream_cells = streamer_->loaded_cell_coords();
        if (!streamer_->sources().empty()) {
            ctx.has_streaming_source = true;
            ctx.streaming_source_pos = streamer_->sources().front().position.to_float3();
        }
    }
    ctx.active_sequence = sequence_player_.capture_save_state();
    ctx.base_scene_entity_ids = base_scene_entity_ids_.empty() ? nullptr : &base_scene_entity_ids_;
    ctx.custom_bag = custom_bag;

    scene::SaveCaptureHooks hooks{};
    hooks.query_physics_body = [&](ecs::Entity e,
                                   Float3& out_pos,
                                   Quat& out_rot,
                                   Float3& out_lin_vel,
                                   Float3& out_ang_vel,
                                   bool& out_sleeping,
                                   float& out_sleep_timer) -> bool {
        const auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
        if (!rb || !physics_.is_valid_body(rb->body_handle)) {
            return false;
        }
        out_pos = physics_.body_position(rb->body_handle).to_float3();
        out_rot = physics_.body_rotation(rb->body_handle);
        out_lin_vel = physics_.body_linear_velocity(rb->body_handle).to_float3();
        out_ang_vel = physics_.body_angular_velocity(rb->body_handle).to_float3();
        out_sleeping = physics_.is_sleeping(rb->body_handle);
        out_sleep_timer = physics_.body_sleep_timer(rb->body_handle);
        return true;
    };

    hooks.capture_script_state = [&](ecs::Entity e,
                                     const ecs::ScriptComponent& sc,
                                     scene::SaveScriptState& out_state) -> Status {
        out_state.script_id = sc.script_id;
        out_state.enabled = sc.enabled;
        if (!scripts_) {
            return {};
        }
        scripting::ScriptSystem::ScriptInstanceSnapshot snap{};
        auto res = scripts_->capture_entity_script_state(world_, e, snap);
        if (!res) {
            return std::unexpected(res.error());
        }
        if (*res) {
            out_state.script_id = snap.script_id;
            out_state.script_uri = std::move(snap.script_uri);
            out_state.is_native_module = snap.is_native_module;
            out_state.enabled = snap.enabled;
            out_state.vm_initialized = snap.vm_initialized;
            out_state.vm_vars.clear();
            out_state.vm_vars.reserve(snap.vm_vars.size());
            for (const auto& sv : snap.vm_vars) {
                out_state.vm_vars.push_back(scene::SaveScriptVmVar{
                    sv.name_hash, sv.reg_idx, sv.value
                });
            }
            out_state.vm_registers = std::move(snap.vm_registers);
            out_state.native_state = std::move(snap.native_state);
            out_state.has_extended_vm_state = snap.has_extended_vm_state;
            if (snap.has_extended_vm_state) {
                out_state.vm_entity_regs.resize(snap.entity_regs.size());
                for (size_t ri = 0u; ri < snap.entity_regs.size(); ++ri) {
                    const uint64_t packed = snap.entity_regs[ri];
                    if (packed != STRATUM_SCRIPT_NULL_ENTITY) {
                        out_state.vm_entity_regs[ri] = entity_to_pid(world_, unpack_entity(packed));
                    }
                }
                out_state.vm_string_regs.assign(snap.string_regs.begin(), snap.string_regs.end());
                out_state.vm_dynamic_strings = std::move(snap.dynamic_strings);
                if (snap.last_event_entity != STRATUM_SCRIPT_NULL_ENTITY) {
                    out_state.last_event_entity =
                        entity_to_pid(world_, unpack_entity(snap.last_event_entity));
                }
                out_state.last_event_float = snap.last_event_float;
                out_state.last_event_str_idx = snap.last_event_str_idx;
                out_state.paused_pc = snap.paused_pc;
                out_state.paused_node_id = snap.paused_node_id;
                out_state.is_paused = snap.is_paused;
            }
        }
        return {};
    };

    hooks.capture_animation_state = [&](ecs::Entity e, scene::SaveSkinnedState& io_state) {
        if (!anim_) {
            return;
        }
        io_state.layers.clear();
        io_state.anim_graph.reset();
        io_state.state_machine.reset();
        io_state.use_state_machine = anim_->is_using_state_machine(e);

        // Morph weights & overrides (common to AnimGraph and standard layered animation)
        {
            const auto mw = anim_->entity_morph_weights(e);
            io_state.morph_weights.assign(mw.begin(), mw.end());
            io_state.morph_overrides.clear();
            if (const auto* ov = anim_->entity_morph_overrides(e); ov && !ov->empty()) {
                io_state.morph_overrides.reserve(ov->size());
                for (const auto& [idx, w] : *ov) {
                    io_state.morph_overrides.push_back(scene::SaveMorphOverride{idx, w});
                }
                std::sort(io_state.morph_overrides.begin(), io_state.morph_overrides.end(),
                          [](const scene::SaveMorphOverride& a, const scene::SaveMorphOverride& b) noexcept {
                              return a.target_index < b.target_index;
                          });
            }
        }

        // Exact root motion state (last + pending deltas)
        {
            const auto lrm = anim_->last_root_motion(e);
            const auto prm = anim_->pending_root_motion(e);
            io_state.has_root_motion_state = true;
            io_state.last_root_motion_pos = lrm.delta_pos.to_float3();
            io_state.last_root_motion_rot = lrm.delta_rot;
            io_state.pending_root_motion_pos = prm.delta_pos.to_float3();
            io_state.pending_root_motion_rot = prm.delta_rot;
        }

        // Entity-level TwoBone & FABRIK IK constraints
        {
            const auto tb_iks = anim_->entity_two_bone_iks(e);
            io_state.two_bone_iks.clear();
            io_state.two_bone_iks.reserve(tb_iks.size());
            for (const auto& ik : tb_iks) {
                io_state.two_bone_iks.push_back(scene::SaveEntityTwoBoneIkState{
                    ik.root_joint, ik.mid_joint, ik.end_joint,
                    ik.target_pos.to_float3(), ik.pole_target.to_float3(),
                    ik.use_pole_target, ik.weight, ik.max_extension_ratio
                });
            }
            const auto fb_iks = anim_->entity_fabrik_iks(e);
            io_state.fabrik_iks.clear();
            io_state.fabrik_iks.reserve(fb_iks.size());
            for (const auto& ik : fb_iks) {
                io_state.fabrik_iks.push_back(scene::SaveEntityFabrikIkState{
                    ik.chain_joints, ik.target_pos.to_float3(), ik.tolerance,
                    ik.max_iterations, ik.weight, ik.max_cone_angles_deg,
                    ik.default_max_cone_angle_deg
                });
            }
        }

        // Rank 8 Advanced Animation State (Motion Matching, Inertializer, FootPlacement, AimIK, HandIK)
        scene::SaveAdvancedAnimState adv{};
        bool has_adv = false;
        if (const auto* mm = anim_->get_motion_matcher(e)) {
            adv.motion_matcher = to_save_mm(mm->capture_snapshot());
            has_adv = true;
        }
        if (const auto* in = anim_->get_inertializer(e); in && in->enabled) {
            adv.inertializer = to_save_in(*in);
            has_adv = true;
        }
        if (const auto fpc = anim_->foot_placement_config(e); fpc.enabled) {
            adv.foot_placement = to_save_fp(fpc, anim_->foot_placement_state(e));
            has_adv = true;
        }
        {
            const auto acfgs = anim_->entity_aim_iks(e);
            const auto asts = anim_->entity_aim_ik_states(e);
            for (size_t ai = 0u; ai < acfgs.size(); ++ai) {
                const animation::AimIkState st = (ai < asts.size()) ? asts[ai] : animation::AimIkState{};
                adv.aim_iks.push_back(to_save_aim(acfgs[ai], st));
                has_adv = true;
            }
            const auto hcfgs = anim_->entity_hand_iks(e);
            const auto hsts = anim_->entity_hand_ik_states(e);
            for (size_t hi = 0u; hi < hcfgs.size(); ++hi) {
                const animation::HandIkState st = (hi < hsts.size()) ? hsts[hi] : animation::HandIkState{};
                adv.hand_iks.push_back(to_save_hand(hcfgs[hi], st, world_));
                has_adv = true;
            }
            if (const auto* cr = anim_->get_control_rig(e)) {
                adv.control_rig = to_save_cr(cr->capture_state());
                has_adv = true;
            }
            if (const auto* mw = anim_->get_motion_warper(e)) {
                adv.motion_warper = to_save_mw(mw->capture_state(), world_);
                has_adv = true;
            }
        }

        if (const animation::AnimGraphInstance* ag = anim_->get_anim_graph(e)) {
            const animation::AnimGraphRuntimeSnapshot snap = ag->capture_snapshot();
            scene::SaveAnimGraphState ags{};
            ags.current_state = snap.current_state;
            ags.next_state = snap.next_state;
            ags.in_transition = snap.in_transition;
            ags.current_time_sec = snap.current_time_sec;
            ags.current_phase = snap.current_phase;
            ags.next_time_sec = snap.next_time_sec;
            ags.next_phase = snap.next_phase;
            ags.transition_elapsed = snap.transition_elapsed;
            ags.transition_duration = snap.transition_duration;
            ags.layers.reserve(snap.layers.size());
            for (const auto& lyr : snap.layers) {
                ags.layers.push_back(scene::SaveAnimGraphLayerState{
                    lyr.time_sec, lyr.phase, std::clamp(lyr.weight, 0.0f, 1.0f)
                });
            }
            ags.params.reserve(snap.params.size());
            for (const auto& p : snap.params) {
                ags.params.push_back(scene::SaveAnimGraphParamState{
                    p.float_val, p.int_val, p.bool_val, p.trigger_pending
                });
            }
            ags.two_bone_iks.reserve(snap.two_bone_iks.size());
            for (const auto& ik : snap.two_bone_iks) {
                ags.two_bone_iks.push_back(scene::SaveAnimGraphTwoBoneIkState{
                    ik.target_pos, ik.pole_target, ik.has_pole_target, ik.weight
                });
            }
            ags.fabrik_iks.reserve(snap.fabrik_iks.size());
            for (const auto& ik : snap.fabrik_iks) {
                ags.fabrik_iks.push_back(scene::SaveAnimGraphFabrikIkState{
                    ik.target_pos, ik.weight
                });
            }
            io_state.anim_graph = std::move(ags);

            if (snap.motion_matcher) {
                adv.graph_motion_matcher = to_save_mm(*snap.motion_matcher);
                has_adv = true;
            }
            if (snap.inertializer) {
                adv.graph_inertializer = to_save_in(*snap.inertializer);
                has_adv = true;
            }
            if (snap.foot_placement_state) {
                animation::FootPlacementConfig dummy_cfg{};
                if (ag->compiled().foot_placement_ik) dummy_cfg = ag->compiled().foot_placement_ik->config;
                adv.graph_foot_placement = to_save_fp(dummy_cfg, *snap.foot_placement_state);
                has_adv = true;
            }
            for (size_t ai = 0u; ai < snap.aim_ik_states.size(); ++ai) {
                animation::AimIkConfig live_cfg{};
                if (ai < ag->compiled().aim_iks.size()) live_cfg = ag->compiled().aim_iks[ai].config;
                if (ai < snap.aim_ik_targets.size()) {
                    live_cfg.target_world_pos = snap.aim_ik_targets[ai].target_world_pos;
                    live_cfg.weight = snap.aim_ik_targets[ai].weight;
                }
                adv.graph_aim_iks.push_back(to_save_aim(live_cfg, snap.aim_ik_states[ai]));
                has_adv = true;
            }
            for (size_t hi = 0u; hi < snap.hand_ik_states.size(); ++hi) {
                animation::HandIkConfig live_cfg{};
                if (hi < ag->compiled().hand_iks.size()) live_cfg = ag->compiled().hand_iks[hi].config;
                if (hi < snap.hand_ik_targets.size()) {
                    live_cfg.target_world_pos = snap.hand_ik_targets[hi].target_world_pos;
                    live_cfg.target_world_rot = snap.hand_ik_targets[hi].target_world_rot;
                    live_cfg.engage = snap.hand_ik_targets[hi].engage;
                    live_cfg.weight = snap.hand_ik_targets[hi].weight;
                }
                adv.graph_hand_iks.push_back(to_save_hand(live_cfg, snap.hand_ik_states[hi], world_));
                has_adv = true;
            }
            if (has_adv) {
                io_state.advanced_anim = std::move(adv);
            }
            return;
        }
        if (has_adv) {
            io_state.advanced_anim = std::move(adv);
        }

        if (const animation::AnimationStateMachine* sm = anim_->get_state_machine(e);
            sm && (sm->state_count() > 0u || sm->param_count() > 0u)) {
            io_state.state_machine = to_save_sm(sm->capture_snapshot());
        }

        const size_t n_layers = anim_->layer_count(e);
        io_state.layers.reserve(n_layers);
        for (size_t li = 0; li < n_layers; ++li) {
            const animation::AnimLayer* lyr = anim_->get_layer(e, li);
            if (!lyr) continue;
            scene::SaveAnimLayerState ls{};
            ls.layer_index = static_cast<uint32_t>(li);
            ls.clip_index = lyr->clip_index;
            ls.time_sec = lyr->time_sec;
            ls.speed = lyr->speed;
            ls.weight = std::clamp(lyr->weight, 0.0f, 1.0f);
            ls.playing = lyr->playing;
            ls.looping = lyr->looping;
            ls.param_1d = lyr->param_1d;
            ls.param_2d = lyr->param_2d;
            if (lyr->source == animation::AnimLayerSource::BlendSpace1D) {
                ls.blend_phase = lyr->blend_space_1d.normalized_phase();
            } else if (lyr->source == animation::AnimLayerSource::BlendSpace2D) {
                ls.blend_phase = lyr->blend_space_2d.normalized_phase();
            } else {
                ls.blend_phase = 0.0f;
            }
            if (lyr->source == animation::AnimLayerSource::StateMachine &&
                (lyr->state_machine.state_count() > 0u || lyr->state_machine.param_count() > 0u)) {
                ls.state_machine = to_save_sm(lyr->state_machine.capture_snapshot());
            }
            io_state.layers.push_back(std::move(ls));
        }
    };

    hooks.capture_character_controller_state = [&](ecs::Entity e, scene::SaveCharacterControllerState& io_state) {
        const std::string ename = entity_name_for(e);
        auto it = controllers_.find(ename);
        if (it == controllers_.end()) {
            return;
        }
        const physics::CharacterController::StateSnapshot snap = it->second.capture_snapshot();
        io_state.has_extended_cc_state = true;
        if (auto vy_it = controller_vy_.find(ename); vy_it != controller_vy_.end()) {
            io_state.controller_vy = vy_it->second;
        } else {
            io_state.controller_vy = snap.velocity.y;
        }
        io_state.yaw = snap.yaw;
        ecs::Entity ground_ent = snap.ground_entity;
        if (!ground_ent.is_valid() && snap.ground_body != physics::kInvalidBody &&
            physics_.is_valid_body(snap.ground_body)) {
            ground_ent = physics_.body_entity(snap.ground_body);
        }
        io_state.ground_entity_id = entity_to_pid(world_, ground_ent);
        io_state.last_ground_pos = snap.last_ground_pos.to_float3();
        io_state.last_ground_rot = snap.last_ground_rot;
        io_state.has_last_ground_pose = snap.has_last_ground_pose;
        io_state.prev_triggers.clear();
        io_state.prev_triggers.reserve(snap.prev_triggers.size());
        for (const auto& tr : snap.prev_triggers) {
            ecs::Entity tent = tr.entity;
            if (!tent.is_valid() && tr.body != physics::kInvalidBody && physics_.is_valid_body(tr.body)) {
                tent = physics_.body_entity(tr.body);
            }
            const scene::EntityId tpid = entity_to_pid(world_, tent);
            if (!tpid.is_valid()) continue;
            io_state.prev_triggers.push_back(scene::SaveCcTriggerOverlap{
                tpid, tr.normal.to_float3(), tr.point.to_float3()
            });
        }
        std::sort(io_state.prev_triggers.begin(), io_state.prev_triggers.end(),
                  [](const scene::SaveCcTriggerOverlap& a, const scene::SaveCcTriggerOverlap& b) noexcept {
                      return a.entity_id < b.entity_id;
                  });
    };

    hooks.capture_audio_state = [&](ecs::Entity e, scene::SaveAudioState& io_state) {
        if (!audio_ || !audio_->is_initialized()) {
            return;
        }
        double ph = 0.0;
        bool active = false;
        audio_->capture_entity_audio_state(e, ph, active);
        io_state.has_extended_audio_state = true;
        io_state.playhead_frame = ph;
        io_state.logical_active = active;
    };

    hooks.capture_physics_manifolds = [&](std::vector<scene::SavePhysicsManifold>& out_manifolds) {
        out_manifolds.clear();
        std::vector<physics::PhysicsWorld::WarmStartManifoldSnapshot> raw;
        physics_.export_warm_start_cache(raw);
        if (raw.empty()) {
            return;
        }
        out_manifolds.reserve(raw.size());
        for (const auto& rm : raw) {
            const ecs::Entity ea = physics_.body_entity(rm.body_a);
            const ecs::Entity eb = physics_.body_entity(rm.body_b);
            if (!world_.is_alive(ea) || !world_.is_alive(eb)) continue;
            const auto* pid_a = world_.get<ecs::PersistentIdComponent>(ea);
            const auto* pid_b = world_.get<ecs::PersistentIdComponent>(eb);
            if (!pid_a || !pid_a->is_valid() || !pid_b || !pid_b->is_valid()) continue;

            scene::SavePhysicsManifold sm{};
            sm.entity_a = scene::EntityId{pid_a->hi, pid_a->lo};
            sm.entity_b = scene::EntityId{pid_b->hi, pid_b->lo};
            sm.normal = rm.normal.to_float3();
            sm.t1 = rm.t1.to_float3();
            sm.t2 = rm.t2.to_float3();
            sm.point_count = std::min<uint32_t>(rm.point_count, 4u);
            for (uint32_t pi = 0; pi < sm.point_count; ++pi) {
                sm.points[pi].position = rm.points[pi].position.to_float3();
                sm.points[pi].feature_id = rm.points[pi].feature_id;
                sm.points[pi].normal_impulse = rm.points[pi].normal_impulse;
                sm.points[pi].tangent_impulse_0 = rm.points[pi].tangent_impulse[0];
                sm.points[pi].tangent_impulse_1 = rm.points[pi].tangent_impulse[1];
            }
            out_manifolds.push_back(sm);
        }
    };

    hooks.capture_ai_state = [&](ecs::Entity e, scene::SaveAiAgentState& io_state) {
        if (!ai_) return;
        auto to_pid = [&](ecs::Entity ent) -> scene::EntityId {
            if (!ent.is_valid() || !world_.is_alive(ent)) return scene::EntityId{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(ent)) {
                return scene::EntityId{pid->hi, pid->lo};
            }
            return scene::EntityId{};
        };
        ai_->capture_agent_save_state(e, io_state, to_pid);
    };

    hooks.capture_cloth_state = [&](ecs::Entity e, scene::SaveClothState& io_state) {
        if (const auto* cl = world_.get<ecs::ClothComponent>(e)) {
            if (const physics::ClothSim* csim = physics::get_cloth_sim(*cl); csim && csim->is_initialized()) {
                const physics::ClothSimSnapshot snap = csim->capture_snapshot();
                io_state.sim_time = snap.sim_time;
                io_state.step_count = snap.step_count;
                io_state.torn_edge_count = snap.torn_edge_count;
                io_state.torn_triangle_count = snap.torn_triangle_count;
                io_state.positions = snap.positions;
                io_state.prev_positions = snap.prev_positions;
                io_state.velocities = snap.velocities;
                io_state.inv_masses = snap.inv_masses;
                io_state.stretch_active = snap.stretch_active;
                io_state.bend_active = snap.bend_active;
                io_state.tri_torn = snap.tri_torn;
                io_state.bone_pins.clear();
                io_state.bone_pins.reserve(snap.bone_pins.size());
                for (const physics::ClothBonePin& bp : snap.bone_pins) {
                    io_state.bone_pins.push_back(scene::SaveClothBonePin{
                        bp.vertex_index, bp.bone_index, bp.local_offset
                    });
                }
            }
        }
    };

    hooks.capture_hair_state = [&](ecs::Entity e, scene::SaveHairState& io_state) {
        if (const auto* hr = world_.get<ecs::HairComponent>(e)) {
            if (const physics::HairSim* hsim = physics::get_hair_sim(*hr); hsim && hsim->is_initialized()) {
                const physics::HairSimSnapshot snap = hsim->capture_snapshot();
                io_state.sim_time = snap.sim_time;
                io_state.step_count = snap.step_count;
                io_state.positions = snap.positions;
                io_state.prev_positions = snap.prev_positions;
                io_state.prev_frame_positions = snap.prev_frame_positions;
                io_state.velocities = snap.velocities;
            }
        }
    };

    hooks.capture_extended_state = [&](scene::SaveGameData& io_save) -> Status {
        // 1. Physics active contact & trigger overlap pairs (prevents spurious Enter events on resume)
        {
            std::vector<physics::PhysicsWorld::ActivePairSnapshot> raw_pairs;
            physics_.export_active_pairs(raw_pairs);
            io_save.physics_active_pairs.clear();
            io_save.physics_active_pairs.reserve(raw_pairs.size());
            for (const auto& rp : raw_pairs) {
                const scene::EntityId pid_a = entity_to_pid(world_, physics_.body_entity(rp.body_a));
                const scene::EntityId pid_b = entity_to_pid(world_, physics_.body_entity(rp.body_b));
                if (!pid_a.is_valid() || !pid_b.is_valid()) continue;
                io_save.physics_active_pairs.push_back(scene::SavePhysicsActivePair{
                    pid_a, pid_b, rp.normal.to_float3(), rp.point.to_float3(), rp.impulse, rp.is_trigger
                });
            }
            std::sort(io_save.physics_active_pairs.begin(), io_save.physics_active_pairs.end(),
                      [](const scene::SavePhysicsActivePair& a, const scene::SavePhysicsActivePair& b) noexcept {
                          if (a.entity_a != b.entity_a) return a.entity_a < b.entity_a;
                          if (a.entity_b != b.entity_b) return a.entity_b < b.entity_b;
                          return a.is_trigger < b.is_trigger;
                      });
        }

        // 2. Physics joints (with XPBD lagrange multipliers & break state)
        {
            std::vector<physics::PhysicsWorld::JointStateSnapshot> raw_joints;
            physics_.export_joints(raw_joints);
            io_save.physics_joints.clear();
            io_save.physics_joints.reserve(raw_joints.size());
            for (const auto& rj : raw_joints) {
                const scene::EntityId pid_a = entity_to_pid(world_, physics_.body_entity(rj.desc.body_a));
                if (!pid_a.is_valid()) continue;
                scene::EntityId pid_b{};
                if (rj.desc.body_b != physics::kInvalidBody) {
                    pid_b = entity_to_pid(world_, physics_.body_entity(rj.desc.body_b));
                    if (!pid_b.is_valid()) continue;
                }
                scene::SavePhysicsJoint sj{};
                sj.type = static_cast<uint8_t>(rj.desc.type);
                sj.entity_a = pid_a;
                sj.entity_b = pid_b;
                sj.local_anchor_a = rj.desc.local_anchor_a.to_float3();
                sj.local_anchor_b = rj.desc.local_anchor_b.to_float3();
                sj.local_axis_a = rj.desc.local_axis_a.to_float3();
                sj.local_axis_b = rj.desc.local_axis_b.to_float3();
                sj.reference_rotation = rj.desc.reference_rotation;
                sj.use_current_relative_rotation = rj.desc.use_current_relative_rotation;
                sj.desc_rest_length = rj.desc.rest_length;
                sj.min_distance = rj.desc.min_distance;
                sj.max_distance = rj.desc.max_distance;
                sj.enable_limits = rj.desc.enable_limits;
                sj.lower_limit = rj.desc.lower_limit;
                sj.upper_limit = rj.desc.upper_limit;
                sj.enable_motor = rj.desc.enable_motor;
                sj.motor_target_velocity = rj.desc.motor_target_velocity;
                sj.max_motor_force = rj.desc.max_motor_force;
                sj.compliance = rj.desc.compliance;
                sj.damping = rj.desc.damping;
                sj.break_force = rj.desc.break_force;
                sj.collide_connected = rj.desc.collide_connected;
                sj.q_ref = rj.q_ref;
                sj.rest_length = rj.rest_length;
                sj.broken = rj.broken;
                sj.lambda_lin = {rj.lambda_lin[0], rj.lambda_lin[1], rj.lambda_lin[2]};
                sj.lambda_ang = {rj.lambda_ang[0], rj.lambda_ang[1], rj.lambda_ang[2]};
                sj.lambda_limit = rj.lambda_limit;
                sj.lambda_motor = rj.lambda_motor;
                io_save.physics_joints.push_back(sj);
            }
        }

        // 3. Particle system snapshot (emitters, live particles, accumulators, pending bursts, ribbons)
        if (config_.enable_particles) {
            io_save.particles = to_save_particles(particles_.capture_snapshot(world_));
        }

        // 4. CrowdManager snapshot
        if (crowd_ != nullptr) {
            io_save.crowd = to_save_crowd(crowd_->capture_snapshot(&world_));
        }

        // 5. FixedStepInputBuffer snapshot (coyote buffer TTLs, held actions/keys, axes)
        io_save.input_buffer = to_save_input_buffer(input_buffer_.capture_snapshot());

        // 6. AI pending sound stimuli
        if (ai_ != nullptr) {
            std::vector<ai::PerceptionSystem::PendingSoundSnapshot> psounds;
            ai_->perception().capture_pending_sounds(
                psounds, [&](ecs::Entity ent) { return entity_to_pid(world_, ent); });
            io_save.ai_pending_sounds.clear();
            io_save.ai_pending_sounds.reserve(psounds.size());
            for (const auto& ps : psounds) {
                io_save.ai_pending_sounds.push_back(scene::SaveAiPendingSound{
                    ps.position, ps.loudness, ps.source_id, ps.tag, ps.team_id
                });
            }
        }

        // 7. Script pending custom events
        if (scripts_ != nullptr) {
            const auto pevs = scripts_->capture_pending_custom_events();
            io_save.script_pending_events.clear();
            io_save.script_pending_events.reserve(pevs.size());
            for (const auto& pe : pevs) {
                scene::EntityId src_pid{};
                if (pe.source_entity != STRATUM_SCRIPT_NULL_ENTITY) {
                    src_pid = entity_to_pid(world_, unpack_entity(pe.source_entity));
                }
                io_save.script_pending_events.push_back(scene::SaveScriptPendingEvent{
                    pe.event_name, src_pid, pe.value, pe.payload
                });
            }
        }

        // 8. Plugin state blobs (sorted canonically by plugin name)
        {
            auto pstates = plugin_manager().capture_plugin_states();
            if (!pstates) {
                return std::unexpected(pstates.error());
            }
            io_save.plugin_states.clear();
            io_save.plugin_states.reserve(pstates->size());
            for (auto& pb : *pstates) {
                io_save.plugin_states.push_back(scene::SavePluginState{
                    std::move(pb.plugin_name), std::move(pb.data)
                });
            }
        }

        // 9. P2 Rank 17 Destruction & Environmental Interaction deterministic snapshots
        if (!destruction_.empty() || !env_interaction_.empty()) {
            const world::DestructionSystemSnapshot dsnap = destruction_.capture_snapshot(world_);
            const world::EnvironmentInteractionSnapshot esnap = env_interaction_.capture_snapshot();
            scene::SaveDestructionEnvState sde{};
            sde.max_active_debris = dsnap.max_active_debris;
            sde.debris_lifetime_sec = dsnap.debris_lifetime_sec;
            sde.next_event_id = dsnap.next_event_id;
            sde.next_debris_id = dsnap.next_debris_id;
            sde.destructibles.reserve(dsnap.destructibles.size());
            for (const auto& d : dsnap.destructibles) {
                scene::SaveDestructibleState sd{};
                sd.source_entity_id = d.source_entity_id;
                sd.anchor_pos = d.anchor_pos;
                sd.anchor_rot = d.anchor_rot;
                sd.health = d.health;
                sd.max_health = d.max_health;
                sd.fracture_threshold = d.fracture_threshold;
                sd.blast_impulse_scale = d.blast_impulse_scale;
                sd.total_mass = d.total_mass;
                sd.breach_fraction = d.breach_fraction;
                sd.material_tag = d.material_tag;
                sd.net_id = d.net_id;
                sd.debris_mesh_asset_id = d.debris_mesh_asset_id;
                sd.debris_color = d.debris_color;
                sd.debris_metallic = d.debris_metallic;
                sd.debris_roughness = d.debris_roughness;
                sd.debris_collision_layer = d.debris_collision_layer;
                sd.debris_collision_mask = d.debris_collision_mask;
                sd.nav_obstacle_handle = d.nav_obstacle_handle;
                sd.nav_bounds_min = d.nav_bounds_min;
                sd.nav_bounds_max = d.nav_bounds_max;
                sd.nav_breached = d.nav_breached;
                sd.intact_mesh_hidden = d.intact_mesh_hidden;
                sd.pattern_half_extents = d.pattern_half_extents;
                sd.pattern_seed = d.pattern_seed;
                sd.pattern_anchor_bottom = d.pattern_anchor_bottom;
                sd.chunk_count = d.chunk_count;
                sd.chunk_health = d.chunk_health;
                sd.chunk_broken = d.chunk_broken;
                sd.intact_chunk_entity_ids = d.intact_chunk_entity_ids;
                sde.destructibles.push_back(std::move(sd));
            }
            sde.debris_pool.reserve(dsnap.debris_pool.size());
            for (const auto& dp : dsnap.debris_pool) {
                sde.debris_pool.push_back(scene::SaveDebrisPieceState{
                    dp.debris_id, dp.debris_entity_id, dp.source_entity_id,
                    dp.chunk_index, dp.age_sec, dp.lifetime_sec, dp.half_extents, dp.material_tag
                });
            }
            sde.max_foliage_bends = esnap.max_foliage_bends;
            sde.max_surface_ripples = esnap.max_surface_ripples;
            sde.next_bend_id = esnap.next_bend_id;
            sde.next_ripple_id = esnap.next_ripple_id;
            sde.water_surface_y = esnap.water_surface_y;
            sde.foliage_bends.reserve(esnap.foliage_bends.size());
            for (const auto& fb : esnap.foliage_bends) {
                sde.foliage_bends.push_back(scene::SaveFoliageBendState{
                    fb.pos, fb.dir, fb.radius, fb.strength, fb.decay_rate, fb.age_sec, fb.stamp_id
                });
            }
            sde.surface_ripples.reserve(esnap.surface_ripples.size());
            for (const auto& sr : esnap.surface_ripples) {
                sde.surface_ripples.push_back(scene::SaveSurfaceRippleState{
                    sr.origin, sr.radius, sr.max_radius, sr.speed,
                    sr.wavelength, sr.amplitude, sr.decay, sr.age_sec, sr.ripple_id
                });
            }
            io_save.destruction_env = std::move(sde);
        }
        return {};
    };

    return scene::capture_save_state(world_, ctx, hooks);
}

Result<scene::SaveWriteResult> SimulationSession::save_to_slot(
    const std::filesystem::path& path,
    const scene::SaveCustomBag& custom_bag,
    scene::SaveFormat format,
    bool rotate_backup) const {
    auto save_res = capture_save_data(custom_bag);
    if (!save_res) {
        return std::unexpected(save_res.error());
    }
    return scene::write_save_file(path, *save_res, format, rotate_backup);
}

Result<scene::SaveRestoreResult> SimulationSession::apply_save_data(
    const scene::SaveGameData& save,
    scene::SaveCustomBag* out_custom_bag,
    const SaveRestoreHostHooks* host_hooks) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }

    // =========================================================================
    // STAGE 1: Pre-Restore Validation & Staging Pass (ZERO Live Mutation!)
    // =========================================================================
    if (auto vst = scene::validate_save_data(save); !vst) {
        return std::unexpected(vst.error());
    }

    auto is_same_scene = [&]() -> bool {
        if (!has_scene_) {
            return save.meta.scene_uri.empty();
        }
        if (save.meta.scene_uri.empty() || save.meta.scene_uri == scene_doc_.name) {
            return true;
        }
        if (!scene_path_.empty()) {
            if (save.meta.scene_uri == scene_path_.generic_string() ||
                save.meta.scene_uri == scene_path_.string()) {
                return true;
            }
            std::error_code ec1;
            std::error_code ec2;
            const auto p1 = std::filesystem::weakly_canonical(std::filesystem::path(save.meta.scene_uri), ec1);
            const auto p2 = std::filesystem::weakly_canonical(scene_path_, ec2);
            if (!ec1 && !ec2 && p1 == p2) {
                return true;
            }
        }
        return false;
    };

    const bool same_scene = is_same_scene();
    bool missing_base_entity = false;
    if (same_scene && !base_scene_entity_ids_.empty()) {
        std::unordered_set<scene::EntityId> base_set(
            base_scene_entity_ids_.begin(), base_scene_entity_ids_.end());
        for (const scene::SaveEntitySnapshot& se : save.entities) {
            if (!se.spawned_dynamically && base_set.contains(se.id)) {
                auto it = entity_map_.by_id.find(se.id);
                if (it == entity_map_.by_id.end() || !world_.is_alive(it->second)) {
                    missing_base_entity = true;
                    break;
                }
            }
        }
    }

    // 1a. Pre-stage target .stscene (if scene_path differs) OR missing base-scene entities
    //     using RAII rollback so AssetRegistry and AssetDatabase remain untouched on any error.
    std::filesystem::path target_scene;
    std::filesystem::path effective_base_dir = scene_base_dir_;
    std::optional<scene::SceneDocument> target_scene_doc;
    std::unordered_map<uint64_t, bool> target_script_kinds; // sid -> is_module
    struct TargetAnimGraphBounds {
        size_t layer_count = 0u;
        size_t param_count = 0u;
    };
    std::unordered_map<scene::EntityId, TargetAnimGraphBounds> target_anim_graph_by_id;
    std::unordered_map<std::string, TargetAnimGraphBounds> target_anim_graph_by_name;
    std::optional<scene::StagedScene> staged_base_scene;

    struct PreValidateDbGuard {
        assets::AssetRegistry* reg = nullptr;
        const assets::AssetDatabase* prev = nullptr;
        bool armed = false;
        ~PreValidateDbGuard() noexcept {
            if (armed && reg) {
                reg->set_asset_database(prev);
            }
        }
    } pre_db_guard{&assets_, assets_.asset_database(), false};
    std::unique_ptr<assets::AssetDatabase> pre_candidate_db;

    if (!same_scene) {
        std::error_code ec;
        if (!save.meta.scene_uri.empty()) {
            const std::filesystem::path direct(save.meta.scene_uri);
            if (std::filesystem::exists(direct, ec) && std::filesystem::is_regular_file(direct, ec)) {
                target_scene = direct;
            } else if (!scene_base_dir_.empty()) {
                const std::filesystem::path rel = scene_base_dir_ / direct;
                if (std::filesystem::exists(rel, ec) && std::filesystem::is_regular_file(rel, ec)) {
                    target_scene = rel;
                }
            }
        }
        if (target_scene.empty()) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                "Save target scene not found on disk: " + save.meta.scene_uri));
        }
        effective_base_dir = target_scene.parent_path();

        auto doc_res = scene::load_stscene(target_scene);
        if (!doc_res) {
            return std::unexpected(doc_res.error());
        }
        target_scene_doc = std::move(*doc_res);

        const bool manage_owned_db = (assets_.asset_database() == nullptr || using_owned_asset_db_);
        if (manage_owned_db) {
            const std::filesystem::path next_root = resolve_save_asset_root(target_scene);
            std::error_code root_ec;
            if (!next_root.empty() && std::filesystem::exists(next_root, root_ec) &&
                std::filesystem::is_directory(next_root, root_ec)) {
                pre_candidate_db = std::make_unique<assets::AssetDatabase>();
                pre_candidate_db->set_scene_dependency_extractor([](const std::filesystem::path& sp) {
                    return scene::extract_scene_dependencies(sp);
                });
                pre_candidate_db->set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
                    return scene::extract_prefab_dependencies(pp);
                });
                pre_candidate_db->set_material_dependency_extractor([](const std::filesystem::path& mp) {
                    return scene::extract_material_dependencies(mp);
                });
                if (pre_candidate_db->scan(next_root, false)) {
                    assets_.set_asset_database(pre_candidate_db.get());
                    pre_db_guard.armed = true;
                } else {
                    pre_candidate_db.reset();
                }
            }
        }

        // Dry-stage scene assets and external subsystem payloads; RAII automatically rolls back
        // newly loaded assets so zero state leaks if any subsequent pre-validation step fails!
        auto dry_scene = scene::StagedScene::stage_document(
            *target_scene_doc, assets_, effective_base_dir, true);
        if (!dry_scene) {
            return std::unexpected(dry_scene.error());
        }
        auto dry_subs = (host_hooks && host_hooks->stage_target_scene_subsystems)
            ? host_hooks->stage_target_scene_subsystems(dry_scene->expanded_document(), effective_base_dir)
            : stage_cpu_subsystems(dry_scene->expanded_document(), effective_base_dir, false, true);
        if (!dry_subs) {
            dry_scene->rollback();
            return std::unexpected(dry_subs.error());
        }
        for (const auto& sc : dry_subs->scripts) {
            target_script_kinds.emplace(
                scripting::ScriptSystem::compute_script_id(sc.uri), sc.is_module);
        }
        for (const scene::SceneEntity& dse : dry_scene->expanded_document().entities) {
            if (dse.skeleton && !dse.skeleton->anim_graph_uri.empty()) {
                for (const auto& sag : dry_subs->anim_graphs) {
                    if (sag.skeleton_uri == dse.skeleton->uri &&
                        sag.anim_graph_uri == dse.skeleton->anim_graph_uri) {
                        const TargetAnimGraphBounds agb{
                            sag.compiled.overlay_layers.size(),
                            sag.compiled.param_defs.size()
                        };
                        if (dse.id.is_valid()) {
                            target_anim_graph_by_id.emplace(dse.id, agb);
                        }
                        if (!dse.name.empty()) {
                            target_anim_graph_by_name.emplace(dse.name, agb);
                        }
                        break;
                    }
                }
            }
        }
        dry_scene->rollback();
    } else if (missing_base_entity) {
        auto base_res = scene::StagedScene::stage_document(
            scene_doc_, assets_, scene_base_dir_, true);
        if (!base_res) {
            return std::unexpected(base_res.error());
        }
        staged_base_scene = std::move(*base_res);
    }

    // 1b. Pre-stage and validate ALL streamed partition cells referenced in `save.meta.loaded_stream_cells`.
    WorldStreamer::StagedCellRestore staged_cells{};
    if (same_scene && streamer_ && streamer_->is_initialized() &&
        (save.meta.has_streaming_source || !save.meta.loaded_stream_cells.empty())) {
        std::vector<scene::EntityId> missing_saved_ids;
        for (const scene::SaveEntitySnapshot& se : save.entities) {
            auto it = entity_map_.by_id.find(se.id);
            if (it == entity_map_.by_id.end() || !world_.is_alive(it->second)) {
                missing_saved_ids.push_back(se.id);
            }
        }
        const Vec3 src_pos = save.meta.has_streaming_source
            ? Vec3(save.meta.streaming_source_pos)
            : (!streamer_->sources().empty() ? streamer_->sources().front().position : Vec3::zero());
        auto cells_res = streamer_->stage_restore_cell_states(
            src_pos, save.meta.loaded_stream_cells, missing_saved_ids);
        if (!cells_res) {
            return std::unexpected(cells_res.error());
        }
        staged_cells = std::move(*cells_res);
    }

    // 1c. Pre-validate script URIs, kinds, VM register bounds, and native modules.
    for (const scene::SaveEntitySnapshot& se : save.entities) {
        if (!se.script) continue;
        const scene::SaveScriptState& sc = *se.script;
        uint64_t sid = sc.script_id;
        if (sid == 0u && !sc.script_uri.empty()) {
            sid = scripting::ScriptSystem::compute_script_id(sc.script_uri);
        }
        if (!sc.is_native_module) {
            if (sc.vm_registers.size() > scripting::ScriptVmInstance::kMaxRegisters) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Saved script VM register count exceeds kMaxRegisters"));
            }
            for (const auto& sv : sc.vm_vars) {
                if (sv.reg_idx >= scripting::ScriptVmInstance::kMaxRegisters) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Saved script VM variable register index out of bounds"));
                }
            }
        }

        bool known_registered = false;
        bool known_is_module = false;
        if (!same_scene) {
            if (auto it = target_script_kinds.find(sid); it != target_script_kinds.end()) {
                known_registered = true;
                known_is_module = it->second;
            }
        } else if (scripts_) {
            if (scripts_->get_module_host(sid) != nullptr) {
                known_registered = true;
                known_is_module = true;
            } else if (scripts_->get_vm_program(sid) != nullptr) {
                known_registered = true;
                known_is_module = false;
            }
        }

        if (known_registered && known_is_module != sc.is_native_module) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Saved script kind (VM vs native module) conflicts with loaded script: " + sc.script_uri));
        }

        if (!known_registered && config_.enable_scripts && !sc.script_uri.empty()) {
            const std::filesystem::path sp = resolve_uri_path(sc.script_uri, effective_base_dir);
            const std::string ext = sp.extension().string();
            if (!sc.is_native_module && (ext == ".stscript" || ext == ".stbp")) {
                auto prog_res = scripting::ScriptVm::compile_file(sp);
                if (!prog_res) {
                    return std::unexpected(prog_res.error());
                }
            } else if (sc.is_native_module && core::os_is_shared_library_extension(ext)) {
                StratumScriptHostApi probe_api{};
                probe_api.abi_version = STRATUM_SCRIPT_ABI_VERSION;
                scripting::ScriptModuleHost probe;
                if (auto st = probe.load(sp, &probe_api, nullptr); !st) {
                    return std::unexpected(st.error());
                }
                probe.unload();
            }
        }
    }

    // 1c-anim. Pre-validate AnimGraph layer/parameter indices & standard animation layer indices
    //          against the live or dry-staged target AnimGraph BEFORE any live mutation!
    for (const scene::SaveEntitySnapshot& se : save.entities) {
        if (!se.skinned_mesh) continue;
        const scene::SaveSkinnedState& sk = *se.skinned_mesh;
        bool has_target_ag = false;
        TargetAnimGraphBounds ag_bounds{};
        size_t live_layer_count = 0u;

        if (!same_scene) {
            if (auto ag_it = target_anim_graph_by_id.find(se.id); ag_it != target_anim_graph_by_id.end()) {
                has_target_ag = true;
                ag_bounds = ag_it->second;
            } else if (!se.name.empty()) {
                if (auto ag_nit = target_anim_graph_by_name.find(se.name); ag_nit != target_anim_graph_by_name.end()) {
                    has_target_ag = true;
                    ag_bounds = ag_nit->second;
                }
            }
        } else if (anim_) {
            if (auto ent_it = entity_map_.by_id.find(se.id);
                ent_it != entity_map_.by_id.end() && world_.is_alive(ent_it->second)) {
                if (const animation::AnimGraphInstance* ag = anim_->get_anim_graph(ent_it->second)) {
                    has_target_ag = true;
                    ag_bounds.layer_count = ag->compiled().overlay_layers.size();
                    ag_bounds.param_count = ag->compiled().param_defs.size();
                } else {
                    live_layer_count = anim_->layer_count(ent_it->second);
                }
            }
        }

        if (has_target_ag) {
            if (sk.anim_graph.has_value()) {
                if (sk.anim_graph->layers.size() > ag_bounds.layer_count) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Saved AnimGraph layer count exceeds target AnimGraph on entity '" + se.name + "'"));
                }
                if (sk.anim_graph->params.size() > ag_bounds.param_count) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Saved AnimGraph parameter count exceeds target AnimGraph on entity '" + se.name + "'"));
                }
            }
            for (const scene::SaveAnimLayerState& ls : sk.layers) {
                if (ls.layer_index >= 0x41471000u && ls.layer_index < 0x41472000u) {
                    const size_t li = static_cast<size_t>(ls.layer_index - 0x41471000u);
                    if (li >= ag_bounds.layer_count) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            "Saved AnimGraph layer index out of range on entity '" + se.name + "'"));
                    }
                } else if (ls.layer_index >= 0x41472000u && ls.layer_index < 0x41473000u) {
                    const size_t pi = static_cast<size_t>(ls.layer_index - 0x41472000u);
                    if (pi >= ag_bounds.param_count) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            "Saved AnimGraph parameter index out of range on entity '" + se.name + "'"));
                    }
                }
            }
        } else if (live_layer_count > 0u) {
            for (const scene::SaveAnimLayerState& ls : sk.layers) {
                if (ls.layer_index >= 0x41470000u) {
                    continue;
                }
                if (ls.layer_index >= live_layer_count) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Saved animation layer index out of range on entity '" + se.name + "'"));
                }
            }
        }
    }

    // 1d. Pre-validate Cloth & Hair snapshot particle/constraint counts match component dimensions.
    for (const scene::SaveEntitySnapshot& se : save.entities) {
        if (se.cloth && !se.cloth->positions.empty()) {
            const scene::SaveClothState& cls = *se.cloth;
            size_t exp_verts = 0u;
            size_t exp_stretch = 0u;
            size_t exp_bend = 0u;
            size_t exp_tris = 0u;
            bool matched_live_sim = false;

            if (same_scene) {
                if (auto it = entity_map_.by_id.find(se.id);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    if (const auto* cl = world_.get<ecs::ClothComponent>(it->second)) {
                        if (const physics::ClothSim* csim = physics::get_cloth_sim(*cl);
                            csim && csim->is_initialized() &&
                            cl->cols == cls.cols && cl->rows == cls.rows && cl->pin_mode == cls.pin_mode) {
                            exp_verts = csim->vertex_count();
                            exp_stretch = csim->stretch_constraints().size();
                            exp_bend = csim->bend_constraints().size();
                            exp_tris = csim->triangle_count();
                            matched_live_sim = true;
                        }
                    }
                }
            }
            if (!matched_live_sim) {
                ecs::ClothComponent tmp_cc{};
                tmp_cc.cols = cls.cols;
                tmp_cc.rows = cls.rows;
                tmp_cc.width = cls.width;
                tmp_cc.height = cls.height;
                tmp_cc.bottom_width = cls.bottom_width;
                tmp_cc.pin_mode = cls.pin_mode;
                physics::ClothSim tmp_sim;
                tmp_sim.init_grid(
                    physics::cloth_desc_from_component(tmp_cc, Vec3(save.meta.gravity)),
                    Mat4::identity());
                exp_verts = tmp_sim.vertex_count();
                exp_stretch = tmp_sim.stretch_constraints().size();
                exp_bend = tmp_sim.bend_constraints().size();
                exp_tris = tmp_sim.triangle_count();
            }

            if (cls.positions.size() != exp_verts ||
                cls.prev_positions.size() != exp_verts ||
                cls.velocities.size() != exp_verts ||
                cls.inv_masses.size() != exp_verts ||
                (!cls.stretch_active.empty() && cls.stretch_active.size() != exp_stretch) ||
                (!cls.bend_active.empty() && cls.bend_active.size() != exp_bend) ||
                (!cls.tri_torn.empty() && cls.tri_torn.size() != exp_tris)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Cloth snapshot particle/constraint counts mismatch component dimensions on entity '" +
                        se.name + "'"));
            }
            for (const scene::SaveClothBonePin& bp : cls.bone_pins) {
                if (bp.vertex_index >= exp_verts) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Cloth snapshot bone_pin vertex_index out of range on entity '" + se.name + "'"));
                }
            }
        }

        if (se.hair && !se.hair->positions.empty()) {
            const scene::SaveHairState& hrs = *se.hair;
            size_t exp_pts = 0u;
            bool matched_live_sim = false;

            if (same_scene) {
                if (auto it = entity_map_.by_id.find(se.id);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    if (const auto* hr = world_.get<ecs::HairComponent>(it->second)) {
                        if (const physics::HairSim* hsim = physics::get_hair_sim(*hr);
                            hsim && hsim->is_initialized() &&
                            hr->guide_strand_count == hrs.guide_strand_count &&
                            hr->points_per_strand == hrs.points_per_strand) {
                            exp_pts = hsim->total_guide_points();
                            matched_live_sim = true;
                        }
                    }
                }
            }
            if (!matched_live_sim) {
                const uint32_t guides = std::clamp(hrs.guide_strand_count, 1u, 1024u);
                const uint32_t pps = std::clamp(hrs.points_per_strand, 3u, physics::HairSim::kMaxPointsPerStrand);
                exp_pts = static_cast<size_t>(guides) * static_cast<size_t>(pps);
            }

            if (hrs.positions.size() != exp_pts ||
                hrs.prev_positions.size() != exp_pts ||
                hrs.velocities.size() != exp_pts ||
                (!hrs.prev_frame_positions.empty() && hrs.prev_frame_positions.size() != exp_pts)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Hair snapshot point counts mismatch component dimensions on entity '" + se.name + "'"));
            }
        }
    }

    // 1e. Pre-load & pre-validate active cinematic sequence (.stseq) into a temporary SequenceDocument
    //     BEFORE any live world/physics/clock/sequence mutation!
    std::optional<scene::SequenceDocument> staged_seq_doc;
    std::filesystem::path next_seq_base_dir = sequence_base_dir_;
    if (save.meta.active_sequence) {
        const scene::SaveSequenceState& sq = *save.meta.active_sequence;
        if (!sq.sequence_uri.empty()) {
            const std::filesystem::path sp = resolve_uri_path(sq.sequence_uri, effective_base_dir);
            auto loaded_seq = scene::load_stseq(sp);
            if (!loaded_seq) {
                return std::unexpected(loaded_seq.error());
            }
            staged_seq_doc = std::move(*loaded_seq);
            next_seq_base_dir = sp.has_parent_path() ? sp.parent_path() : effective_base_dir;
        } else {
            if (!sequence_player_.is_loaded() ||
                (!sq.sequence_name.empty() && sequence_player_.document().name != sq.sequence_name)) {
                return std::unexpected(make_error(
                    ErrorCode::NotFound,
                    "Saved active_sequence has empty sequence_uri and no matching loaded sequence"));
            }
            staged_seq_doc = sequence_player_.document();
        }
        if (auto vst = scene::validate_sequence(*staged_seq_doc); !vst) {
            return std::unexpected(vst.error());
        }
        if (!std::isfinite(sq.time_sec) || sq.time_sec < 0.0f ||
            sq.time_sec > staged_seq_doc->duration_sec + 1e-3f) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Saved sequence time_sec is out of range for sequence duration"));
        }
        if (!std::isfinite(sq.playback_rate) || sq.playback_rate < 0.0f || sq.playback_rate > 16.0f) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Saved sequence playback_rate is invalid"));
        }
        if (!sq.sequence_name.empty() && !staged_seq_doc->name.empty() &&
            sq.sequence_name != staged_seq_doc->name) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Saved sequence_name '" + sq.sequence_name +
                    "' does not match sequence document '" + staged_seq_doc->name + "'"));
        }
        for (const scene::SaveSequenceCameraBackup& cb : sq.camera_backups) {
            const float qlen2 = cb.rotation.x * cb.rotation.x + cb.rotation.y * cb.rotation.y +
                                cb.rotation.z * cb.rotation.z + cb.rotation.w * cb.rotation.w;
            if (!std::isfinite(cb.position.x) || !std::isfinite(cb.position.y) || !std::isfinite(cb.position.z) ||
                !std::isfinite(qlen2) || qlen2 <= 1e-12f ||
                !std::isfinite(cb.scale.x) || !std::isfinite(cb.scale.y) || !std::isfinite(cb.scale.z) ||
                !std::isfinite(cb.fov_y_deg) || cb.fov_y_deg < 1.0f || cb.fov_y_deg > 179.0f ||
                !std::isfinite(cb.near_z) || cb.near_z <= 0.0f ||
                !std::isfinite(cb.far_z) || cb.far_z <= cb.near_z) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Saved sequence camera backup contains invalid values"));
            }
        }
    }

    // Release temporary pre-validation DB guard before capturing checkpoint / running Phase 1.
    if (pre_db_guard.armed) {
        assets_.set_asset_database(pre_db_guard.prev);
        pre_db_guard.armed = false;
    }
    pre_candidate_db.reset();

    // =========================================================================
    // STAGE 2: Capture Complete Pre-Restore Rollback Checkpoint
    // =========================================================================
    struct AuxEntitySnapshot {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId pid{};
        std::string name;
        bool non_saveable_aux = false;
        std::optional<ecs::TransformComponent> transform;
        std::optional<ecs::CameraComponent> camera;
        std::optional<ecs::DirectionalLightComponent> dir_light;
        std::optional<ecs::PointLightComponent> point_light;
        std::optional<ecs::SpotLightComponent> spot_light;
        std::optional<ecs::AreaLightComponent> area_light;
        std::optional<ecs::EnvironmentComponent> environment;
        std::optional<ecs::MaterialComponent> material;
        std::optional<ecs::AtmosphereComponent> atmosphere;
        std::optional<ecs::VolumetricCloudComponent> clouds;
    };

    struct ClothSimBackup {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId pid{};
        physics::ClothSim sim{};
        uint64_t gpu_state_revision = 0u;
    };
    struct HairSimBackup {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId pid{};
        physics::HairSim sim{};
        uint64_t gpu_state_revision = 0u;
    };
    struct AnimEntityBackup {
        scene::EntityId pid{};
        std::string name;
        animation::AnimationSystemCpu::EntityAnimSnapshot snap{};
    };
    struct ActiveAudioVoiceBackup {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId pid{};
        audio::VoiceHandle voice_handle = audio::kInvalidVoice;
        bool playing = false;
    };
    struct BodyForceBackup {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId pid{};
        physics::PhysicsWorld::PendingBodyForceSnapshot forces{};
    };

    struct RollbackCheckpoint {
        scene::SaveGameData save_data{};
        particles::ParticleSystemSnapshot particles_snap{};
        std::vector<ClothSimBackup> cloth_sims;
        std::vector<HairSimBackup> hair_sims;
        std::vector<AnimEntityBackup> anim_snapshots;
        std::vector<animation::AnimationSystemCpu::SkinnedAssetSnapshot> anim_assets;
        std::vector<ActiveAudioVoiceBackup> active_audio_voices;
        std::vector<BodyForceBackup> body_forces;
        std::vector<AuxEntitySnapshot> aux_entities;

        bool has_scene = false;
        scene::SceneDocument scene_doc{};
        std::filesystem::path scene_path;
        std::filesystem::path scene_base_dir;
        std::vector<scene::EntityId> base_scene_entity_ids;
        Float3 scene_gravity{0.0f, -9.81f, 0.0f};
        Vec3 physics_gravity{0.0f, -9.81f, 0.0f};

        double sim_time = 0.0;
        uint64_t fixed_tick = 0u;
        double fixed_dt = 1.0 / 60.0;
        float time_scale = 1.0f;
        uint64_t render_frame = 0u;
        double clock_accumulator = 0.0;
        bool paused = false;
        uint64_t rng_seed = 0u;
        uint64_t prefab_spawn_seq = 0ULL;
        WorldOriginState world_origin{};
        uint64_t physics_rng_seed = 0ULL;
        uint64_t physics_rng_state = 0ULL;
        uint64_t ai_rng_seed = 0ULL;
        uint64_t ai_rng_state = 0ULL;
        uint64_t script_rng_seed = 0ULL;
        uint64_t script_rng_state = 0ULL;
        std::vector<physics::PhysicsWorld::ActivePairSnapshot> physics_active_pairs;
        std::vector<physics::PhysicsWorld::JointStateSnapshot> physics_joints;
        std::unordered_map<std::string, physics::CharacterController::StateSnapshot> cc_snapshots;
        std::unordered_map<std::string, float> controller_vy;
        std::optional<nav::CrowdManager::SystemSnapshot> crowd_snap;
        world::DestructionSystemSnapshot destruction_snap{};
        world::EnvironmentInteractionSnapshot env_interaction_snap{};
        std::vector<ai::PerceptionSystem::PendingSoundSnapshot> ai_pending_sounds;
        std::vector<scripting::ScriptSystem::PendingCustomEventSnapshot> script_pending_events;
        std::vector<plugin::PluginStateBlob> plugin_states;
        FixedStepInputBuffer input_buffer{};

        bool seq_loaded = false;
        scene::SequenceDocument seq_doc{};
        std::optional<scene::SaveSequenceState> seq_state;
        std::filesystem::path sequence_base_dir;

        bool has_streamer = false;
        std::vector<scene::StreamingSource> streamer_sources;
        std::vector<scene::StreamingVolume> streamer_dynamic_volumes;
        std::vector<scene::GridCoord> streamer_loaded_cells;
        scene::WorldPartitionManifest streamer_manifest{};
        std::filesystem::path streamer_base_dir;
        WorldStreamerConfig streamer_config{};
    };

    auto checkpoint_save_res = capture_save_data({});
    if (!checkpoint_save_res) {
        return std::unexpected(checkpoint_save_res.error());
    }

    RollbackCheckpoint ckpt{};
    ckpt.save_data = std::move(*checkpoint_save_res);
    if (config_.enable_particles) {
        ckpt.particles_snap = particles_.capture_snapshot(world_);
    }

    // Capture live AnimationSystem bindings, AnimGraphs, AnimLayers, IK, poses, and morphs.
    if (anim_) {
        auto raw_anim_snaps = anim_->capture_all_entity_snapshots();
        ckpt.anim_snapshots.reserve(raw_anim_snaps.size());
        for (auto& asn : raw_anim_snaps) {
            AnimEntityBackup ab{};
            if (world_.is_alive(asn.entity)) {
                if (const auto* pid = world_.get<ecs::PersistentIdComponent>(asn.entity); pid && pid->is_valid()) {
                    ab.pid = scene::EntityId{pid->hi, pid->lo};
                }
                if (const auto* nc = world_.get<ecs::NameComponent>(asn.entity)) {
                    ab.name = std::string(nc->view());
                }
            }
            ab.snap = std::move(asn);
            ckpt.anim_snapshots.push_back(std::move(ab));
        }
        if (!same_scene) {
            ckpt.anim_assets = anim_->capture_all_skinned_assets();
        }
    }

    // Capture live playing AudioSourceComponent voice handles (stops deferred until Atomic Commit).
    if (audio_) {
        world_.each<ecs::AudioSourceComponent>([&](ecs::Entity e, const ecs::AudioSourceComponent& au) {
            if (au.voice_handle != audio::kInvalidVoice) {
                scene::EntityId eid{};
                if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                    eid = scene::EntityId{pid->hi, pid->lo};
                }
                ckpt.active_audio_voices.push_back(ActiveAudioVoiceBackup{e, eid, au.voice_handle, au.playing});
            }
        });
    }

    // Capture any pending per-frame / per-step physics forces on active bodies.
    world_.each<ecs::RigidBodyDescComponent>([&](ecs::Entity e, const ecs::RigidBodyDescComponent& rb) {
        if (!physics_.is_valid_body(rb.body_handle)) {
            return;
        }
        const auto pf = physics_.capture_body_forces(rb.body_handle);
        if (pf.has_frame_force ||
            pf.step_force != Vec3::zero() || pf.step_torque != Vec3::zero() ||
            pf.frame_force != Vec3::zero() || pf.frame_torque != Vec3::zero()) {
            scene::EntityId eid{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                eid = scene::EntityId{pid->hi, pid->lo};
            }
            ckpt.body_forces.push_back(BodyForceBackup{e, eid, pf});
        }
    });

    // Deep-copy live ClothSim & HairSim instances (preserving custom mesh cloth, rest geometry, bone_pins).
    world_.each<ecs::ClothComponent>([&](ecs::Entity e, const ecs::ClothComponent& cl) {
        if (const physics::ClothSim* csim = physics::get_cloth_sim(cl); csim && csim->is_initialized()) {
            scene::EntityId eid{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                eid = scene::EntityId{pid->hi, pid->lo};
            }
            ckpt.cloth_sims.push_back(ClothSimBackup{e, eid, *csim, cl.gpu_state_revision});
        }
    });
    world_.each<ecs::HairComponent>([&](ecs::Entity e, const ecs::HairComponent& hr) {
        if (const physics::HairSim* hsim = physics::get_hair_sim(hr); hsim && hsim->is_initialized()) {
            scene::EntityId eid{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                eid = scene::EntityId{pid->hi, pid->lo};
            }
            ckpt.hair_sims.push_back(HairSimBackup{e, eid, *hsim, hr.gpu_state_revision});
        }
    });

    // Capture auxiliary & material entities keyed by handle + EntityId + NameComponent so
    // cameras, lights, materials, atmosphere, and clouds survive same-scene, streamer-swap,
    // and cross-scene (world_replaced) rollbacks identically.
    {
        std::unordered_set<uint64_t> seen_aux;
        auto capture_aux = [&](ecs::Entity e) {
            if (!world_.is_alive(e) || !seen_aux.insert(e.packed()).second) return;
            AuxEntitySnapshot s{};
            s.entity = e;
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                s.pid = scene::EntityId{pid->hi, pid->lo};
            }
            if (const auto* nc = world_.get<ecs::NameComponent>(e)) {
                s.name = std::string(nc->view());
            }
            if (const auto* c = world_.get<ecs::TransformComponent>(e)) s.transform = *c;
            if (const auto* c = world_.get<ecs::CameraComponent>(e)) s.camera = *c;
            if (const auto* c = world_.get<ecs::DirectionalLightComponent>(e)) s.dir_light = *c;
            if (const auto* c = world_.get<ecs::PointLightComponent>(e)) s.point_light = *c;
            if (const auto* c = world_.get<ecs::SpotLightComponent>(e)) s.spot_light = *c;
            if (const auto* c = world_.get<ecs::AreaLightComponent>(e)) s.area_light = *c;
            if (const auto* c = world_.get<ecs::EnvironmentComponent>(e)) s.environment = *c;
            if (const auto* c = world_.get<ecs::MaterialComponent>(e)) s.material = *c;
            if (const auto* c = world_.get<ecs::AtmosphereComponent>(e)) s.atmosphere = *c;
            if (const auto* c = world_.get<ecs::VolumetricCloudComponent>(e)) s.clouds = *c;
            s.non_saveable_aux = !s.pid.is_valid() &&
                (s.camera || s.dir_light || s.point_light || s.spot_light || s.area_light ||
                 s.environment || s.atmosphere || s.clouds);
            ckpt.aux_entities.push_back(std::move(s));
        };
        world_.each<ecs::CameraComponent>([&](ecs::Entity e, const ecs::CameraComponent&) { capture_aux(e); });
        world_.each<ecs::DirectionalLightComponent>([&](ecs::Entity e, const ecs::DirectionalLightComponent&) { capture_aux(e); });
        world_.each<ecs::PointLightComponent>([&](ecs::Entity e, const ecs::PointLightComponent&) { capture_aux(e); });
        world_.each<ecs::SpotLightComponent>([&](ecs::Entity e, const ecs::SpotLightComponent&) { capture_aux(e); });
        world_.each<ecs::AreaLightComponent>([&](ecs::Entity e, const ecs::AreaLightComponent&) { capture_aux(e); });
        world_.each<ecs::EnvironmentComponent>([&](ecs::Entity e, const ecs::EnvironmentComponent&) { capture_aux(e); });
        world_.each<ecs::AtmosphereComponent>([&](ecs::Entity e, const ecs::AtmosphereComponent&) { capture_aux(e); });
        world_.each<ecs::VolumetricCloudComponent>([&](ecs::Entity e, const ecs::VolumetricCloudComponent&) { capture_aux(e); });
        world_.each<ecs::MaterialComponent>([&](ecs::Entity e, const ecs::MaterialComponent&) { capture_aux(e); });
    }

    ckpt.has_scene = has_scene_;
    ckpt.scene_doc = scene_doc_;
    ckpt.scene_path = scene_path_;
    ckpt.scene_base_dir = scene_base_dir_;
    ckpt.base_scene_entity_ids = base_scene_entity_ids_;
    ckpt.scene_gravity = scene_doc_.settings.gravity;
    ckpt.physics_gravity = physics_.gravity();

    ckpt.sim_time = clock_.sim_time();
    ckpt.fixed_tick = clock_.fixed_tick();
    ckpt.fixed_dt = clock_.fixed_dt();
    ckpt.time_scale = clock_.time_scale();
    ckpt.render_frame = clock_.render_frame();
    ckpt.clock_accumulator = clock_.exact_accumulator();
    ckpt.paused = clock_.is_paused();
    ckpt.rng_seed = rng_seed_;
    ckpt.prefab_spawn_seq = prefab_spawn_seq_;
    ckpt.world_origin = world_origin_;
    ckpt.physics_rng_seed = physics_.rng_seed();
    ckpt.physics_rng_state = physics_.rng_state();
    physics_.export_active_pairs(ckpt.physics_active_pairs);
    physics_.export_joints(ckpt.physics_joints);
    for (const auto& [cname, cc] : controllers_) {
        ckpt.cc_snapshots.emplace(cname, cc.capture_snapshot());
    }
    ckpt.controller_vy = controller_vy_;
    if (crowd_ != nullptr) {
        ckpt.crowd_snap = crowd_->capture_snapshot(&world_);
    }
    ckpt.destruction_snap = destruction_.capture_snapshot(world_);
    ckpt.env_interaction_snap = env_interaction_.capture_snapshot();
    if (ai_ != nullptr) {
        ckpt.ai_rng_seed = ai_->rng_seed();
        ckpt.ai_rng_state = ai_->rng_state();
        ai_->perception().capture_pending_sounds(
            ckpt.ai_pending_sounds, [&](ecs::Entity ent) { return entity_to_pid(world_, ent); });
    }
    if (scripts_ != nullptr) {
        ckpt.script_rng_seed = scripts_->rng_seed();
        ckpt.script_rng_state = scripts_->rng_state();
        ckpt.script_pending_events = scripts_->capture_pending_custom_events();
    }
    if (auto pstates = plugin_manager().capture_plugin_states(); pstates) {
        ckpt.plugin_states = std::move(*pstates);
    }
    ckpt.input_buffer = input_buffer_;

    ckpt.seq_loaded = sequence_player_.is_loaded();
    if (ckpt.seq_loaded) {
        ckpt.seq_doc = sequence_player_.document();
        ckpt.seq_state = sequence_player_.capture_save_state();
    }
    ckpt.sequence_base_dir = sequence_base_dir_;

    if (streamer_ && streamer_->is_initialized()) {
        ckpt.has_streamer = true;
        ckpt.streamer_sources = streamer_->sources();
        ckpt.streamer_dynamic_volumes = streamer_->dynamic_volumes();
        ckpt.streamer_loaded_cells = streamer_->loaded_cell_coords();
        ckpt.streamer_manifest = streamer_->manifest();
        ckpt.streamer_base_dir = streamer_->base_dir();
        ckpt.streamer_config = streamer_->config();
    }

    bool restored_any_extended_cc = false;
    auto make_restore_hooks = [&]() -> scene::SaveRestoreHooks {
        scene::SaveRestoreHooks hooks{};
        hooks.on_entity_despawning = [&](ecs::Entity e) {
            if (anim_) {
                anim_->unbind_entity(e);
            }
            if (ai_) {
                ai_->unbind_agent(e);
            }
            if (scripts_) {
                scripts_->unbind_entity(world_, e);
            }
            if (auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                rb && physics_.is_valid_body(rb->body_handle)) {
                physics_.destroy_body(rb->body_handle);
                rb->body_handle = physics::kInvalidBody;
            }
            if (streamer_ && streamer_->is_initialized()) {
                streamer_->notify_entity_destroyed(e);
            }
        };

        hooks.on_cleaning_stale_components = [&](ecs::Entity e, const scene::SaveEntitySnapshot& se) {
            if (!se.rigid_body || !se.collider) {
                if (auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                    rb && physics_.is_valid_body(rb->body_handle)) {
                    physics_.destroy_body(rb->body_handle);
                    rb->body_handle = physics::kInvalidBody;
                }
            }
        };

        hooks.apply_physics_body = [&](ecs::Entity e,
                                       const scene::SaveTransformState* tf_snap,
                                       const scene::SaveRigidBodyState& rbs) {
            auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
            if (!rb) return;
            const Vec3 pos = tf_snap
                ? Vec3(tf_snap->position)
                : (world_.get<ecs::TransformComponent>(e)
                       ? Vec3(world_.get<ecs::TransformComponent>(e)->position)
                       : Vec3::zero());
            const Quat raw_rot = tf_snap
                ? tf_snap->rotation
                : (world_.get<ecs::TransformComponent>(e)
                       ? world_.get<ecs::TransformComponent>(e)->rotation
                       : Quat::identity());
            const float rn2 = raw_rot.x * raw_rot.x + raw_rot.y * raw_rot.y +
                              raw_rot.z * raw_rot.z + raw_rot.w * raw_rot.w;
            const Quat rot = (!std::isfinite(rn2) || rn2 < 1e-12f)
                ? Quat::identity()
                : ((std::abs(rn2 - 1.0f) > 1e-3f) ? raw_rot.normalized() : raw_rot);

            if (!physics_.is_valid_body(rb->body_handle)) {
                if (const auto* col = world_.get<ecs::ColliderDescComponent>(e)) {
                    physics::BodyDesc desc{};
                    desc.type = rb->type;
                    desc.collider = physics::ColliderShape::from_desc(*col);
                    desc.position = pos;
                    desc.rotation = rot;
                    desc.mass = rb->mass;
                    desc.restitution = rb->restitution;
                    desc.friction = rb->friction;
                    desc.linear_damping = rb->linear_damping;
                    desc.angular_damping = rb->angular_damping;
                    desc.linear_velocity = Vec3(rbs.linear_velocity);
                    desc.angular_velocity = Vec3(rbs.angular_velocity);
                    desc.collision_layer = col->collision_layer;
                    desc.collision_mask = col->collision_mask;
                    desc.is_trigger = col->is_trigger;
                    desc.enable_ccd = col->enable_ccd;
                    desc.entity = e;
                    rb->body_handle = physics_.create_body(desc);
                }
            }

            if (physics_.is_valid_body(rb->body_handle)) {
                const auto* pid_c = world_.get<ecs::PersistentIdComponent>(e);
                const auto* name_c = world_.get<ecs::NameComponent>(e);
                uint64_t b_pid_hi = (pid_c && pid_c->is_valid()) ? pid_c->hi : 0ULL;
                uint64_t b_pid_lo = (pid_c && pid_c->is_valid()) ? pid_c->lo : 0ULL;
                uint64_t b_nh = 0ULL;
                if (name_c && !name_c->view().empty()) {
                    if (b_pid_hi == 0ULL && b_pid_lo == 0ULL) {
                        derive_dynamic_persistent_id(name_c->view(), b_pid_hi, b_pid_lo);
                    }
                    const uint64_t nh = fnv1a_64(name_c->view());
                    b_nh = (nh == 0ULL) ? 1ULL : nh;
                }
                physics_.set_body_persistent_id(rb->body_handle, b_pid_hi, b_pid_lo, b_nh);
                physics_.restore_body_state(
                    rb->body_handle,
                    pos,
                    rot,
                    Vec3(rbs.linear_velocity),
                    Vec3(rbs.angular_velocity),
                    rbs.sleeping,
                    rbs.sleep_timer);
                rb->linear_velocity = physics_.body_linear_velocity(rb->body_handle).to_float3();
                rb->angular_velocity = physics_.body_angular_velocity(rb->body_handle).to_float3();
                if (auto* tf = world_.get<ecs::TransformComponent>(e)) {
                    tf->position = physics_.body_position(rb->body_handle).to_float3();
                    tf->rotation = physics_.body_rotation(rb->body_handle);
                    tf->dirty = true;
                }
            }
        };

        hooks.restore_animation_state = [&](ecs::Entity e, const scene::SaveSkinnedState& sk) -> Status {
            if (!anim_) return {};

            auto restore_common_anim_extras = [&]() {
                anim_->set_entity_morph_weights(e, sk.morph_weights);
                anim_->clear_morph_weight_overrides(e);
                for (const scene::SaveMorphOverride& ov : sk.morph_overrides) {
                    anim_->set_morph_weight_override(e, ov.target_index, ov.weight);
                }
                if (sk.has_root_motion_state) {
                    animation::RootMotionDelta lrm{};
                    lrm.delta_pos = Vec3(sk.last_root_motion_pos);
                    lrm.delta_rot = sk.last_root_motion_rot;
                    animation::RootMotionDelta prm{};
                    prm.delta_pos = Vec3(sk.pending_root_motion_pos);
                    prm.delta_rot = sk.pending_root_motion_rot;
                    anim_->set_root_motion_state(e, lrm, prm);
                } else {
                    anim_->reset_pending_root_motion(e);
                }
                {
                    std::vector<animation::TwoBoneIkParams> tb;
                    tb.reserve(sk.two_bone_iks.size());
                    for (const auto& ik : sk.two_bone_iks) {
                        animation::TwoBoneIkParams p{};
                        p.root_joint = ik.root_joint;
                        p.mid_joint = ik.mid_joint;
                        p.end_joint = ik.end_joint;
                        p.target_pos = Vec3(ik.target_pos);
                        p.pole_target = Vec3(ik.pole_target);
                        p.use_pole_target = ik.use_pole_target;
                        p.weight = ik.weight;
                        p.max_extension_ratio = ik.max_extension_ratio;
                        tb.push_back(p);
                    }
                    anim_->set_entity_two_bone_iks(e, tb);

                    std::vector<animation::FabrikIkParams> fb;
                    fb.reserve(sk.fabrik_iks.size());
                    for (const auto& ik : sk.fabrik_iks) {
                        animation::FabrikIkParams p{};
                        p.chain_joints = ik.chain_joints;
                        p.target_pos = Vec3(ik.target_pos);
                        p.tolerance = ik.tolerance;
                        p.max_iterations = ik.max_iterations;
                        p.weight = ik.weight;
                        p.max_cone_angles_deg = ik.max_cone_angles_deg;
                        p.default_max_cone_angle_deg = ik.default_max_cone_angle_deg;
                        fb.push_back(std::move(p));
                    }
                    anim_->set_entity_fabrik_iks(e, fb);
                }

                // Rank 8 Advanced Animation State restore
                if (sk.advanced_anim.has_value()) {
                    const auto& adv = *sk.advanced_anim;
                    if (adv.motion_matcher.has_value()) {
                        if (auto* mm = anim_->get_motion_matcher(e)) {
                            mm->restore_snapshot(from_save_mm(*adv.motion_matcher));
                        }
                    } else {
                        anim_->clear_motion_matcher(e);
                    }
                    if (adv.inertializer.has_value()) {
                        anim_->set_inertializer_state(e, from_save_in(*adv.inertializer));
                    } else {
                        anim_->disable_inertializer(e);
                    }
                    if (adv.foot_placement.has_value()) {
                        animation::FootPlacementConfig fpc{};
                        animation::FootPlacementState fps{};
                        from_save_fp(*adv.foot_placement, fpc, fps);
                        anim_->restore_foot_placement(e, fpc, fps);
                    } else {
                        anim_->clear_foot_placement(e);
                    }
                    {
                        std::vector<animation::AimIkConfig> acfgs(adv.aim_iks.size());
                        std::vector<animation::AimIkState> asts(adv.aim_iks.size());
                        for (size_t ai = 0u; ai < adv.aim_iks.size(); ++ai) {
                            from_save_aim(adv.aim_iks[ai], acfgs[ai], asts[ai]);
                        }
                        anim_->set_entity_aim_iks(e, acfgs, asts);
                    }
                    {
                        std::vector<animation::HandIkConfig> hcfgs(adv.hand_iks.size());
                        std::vector<animation::HandIkState> hsts(adv.hand_iks.size());
                        for (size_t hi = 0u; hi < adv.hand_iks.size(); ++hi) {
                            from_save_hand(adv.hand_iks[hi], hcfgs[hi], hsts[hi], world_, entity_map_);
                        }
                        anim_->set_entity_hand_iks(e, hcfgs, hsts);
                    }
                    if (adv.control_rig.has_value()) {
                        if (auto* cr = anim_->get_control_rig(e)) {
                            cr->restore_state(from_save_cr(*adv.control_rig));
                        }
                    } else if (auto* cr = anim_->get_control_rig(e)) {
                        cr->reset_state();
                    }
                    if (adv.motion_warper.has_value()) {
                        if (auto* mw = anim_->get_motion_warper(e)) {
                            mw->restore_state(from_save_mw(*adv.motion_warper, world_, entity_map_));
                        }
                    } else if (auto* mw = anim_->get_motion_warper(e)) {
                        mw->reset_state();
                    }
                } else {
                    anim_->clear_motion_matcher(e);
                    anim_->disable_inertializer(e);
                    anim_->clear_procedural_ik(e);
                    if (auto* cr = anim_->get_control_rig(e)) {
                        cr->reset_state();
                    }
                    if (auto* mw = anim_->get_motion_warper(e)) {
                        mw->reset_state();
                    }
                }
            };

            if (animation::AnimGraphInstance* ag = anim_->get_anim_graph(e)) {
                animation::AnimGraphRuntimeSnapshot snap = ag->capture_snapshot();
                if (sk.anim_graph.has_value()) {
                    const scene::SaveAnimGraphState& ags = *sk.anim_graph;
                    if (ags.layers.size() > snap.layers.size()) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            "Saved AnimGraph layer count exceeds bound AnimGraph"));
                    }
                    if (ags.params.size() > snap.params.size()) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            "Saved AnimGraph parameter count exceeds bound AnimGraph"));
                    }
                    snap.current_state = ags.current_state;
                    snap.next_state = ags.next_state;
                    snap.in_transition = ags.in_transition;
                    snap.current_time_sec = ags.current_time_sec;
                    snap.current_phase = ags.current_phase;
                    snap.next_time_sec = ags.next_time_sec;
                    snap.next_phase = ags.next_phase;
                    snap.transition_elapsed = ags.transition_elapsed;
                    snap.transition_duration = ags.transition_duration;
                    for (size_t li = 0u; li < ags.layers.size(); ++li) {
                        snap.layers[li].time_sec = ags.layers[li].time_sec;
                        snap.layers[li].phase = ags.layers[li].phase;
                        snap.layers[li].weight = ags.layers[li].weight;
                    }
                    for (size_t pi = 0u; pi < ags.params.size(); ++pi) {
                        snap.params[pi].float_val = ags.params[pi].float_val;
                        snap.params[pi].int_val = ags.params[pi].int_val;
                        snap.params[pi].bool_val = ags.params[pi].bool_val;
                        snap.params[pi].trigger_pending = ags.params[pi].trigger_pending;
                    }
                    for (size_t ki = 0u; ki < std::min(ags.two_bone_iks.size(), snap.two_bone_iks.size()); ++ki) {
                        snap.two_bone_iks[ki].target_pos = ags.two_bone_iks[ki].target_pos;
                        snap.two_bone_iks[ki].pole_target = ags.two_bone_iks[ki].pole_target;
                        snap.two_bone_iks[ki].has_pole_target = ags.two_bone_iks[ki].has_pole_target;
                        snap.two_bone_iks[ki].weight = ags.two_bone_iks[ki].weight;
                    }
                    for (size_t ki = 0u; ki < std::min(ags.fabrik_iks.size(), snap.fabrik_iks.size()); ++ki) {
                        snap.fabrik_iks[ki].target_pos = ags.fabrik_iks[ki].target_pos;
                        snap.fabrik_iks[ki].weight = ags.fabrik_iks[ki].weight;
                    }
                    // Always clear live Rank 8 snapshot fields first so stale state never survives older saves
                    snap.motion_matcher.reset();
                    snap.inertializer.reset();
                    snap.foot_placement_state.reset();
                    snap.aim_ik_targets.clear();
                    snap.aim_ik_states.clear();
                    snap.hand_ik_targets.clear();
                    snap.hand_ik_states.clear();
                    if (sk.advanced_anim.has_value()) {
                        const auto& adv = *sk.advanced_anim;
                        if (adv.graph_motion_matcher.has_value()) {
                            snap.motion_matcher = from_save_mm(*adv.graph_motion_matcher);
                        }
                        if (adv.graph_inertializer.has_value()) {
                            snap.inertializer = from_save_in(*adv.graph_inertializer);
                        }
                        if (adv.graph_foot_placement.has_value()) {
                            animation::FootPlacementConfig dummy_cfg{};
                            animation::FootPlacementState fps{};
                            from_save_fp(*adv.graph_foot_placement, dummy_cfg, fps);
                            snap.foot_placement_state = fps;
                        }
                        snap.aim_ik_targets.resize(adv.graph_aim_iks.size());
                        snap.aim_ik_states.resize(adv.graph_aim_iks.size());
                        for (size_t ai = 0u; ai < adv.graph_aim_iks.size(); ++ai) {
                            animation::AimIkConfig live_cfg{};
                            from_save_aim(adv.graph_aim_iks[ai], live_cfg, snap.aim_ik_states[ai]);
                            snap.aim_ik_targets[ai] = animation::AnimGraphRuntimeSnapshot::AimIkTargetSnap{
                                live_cfg.target_world_pos,
                                live_cfg.weight
                            };
                        }
                        snap.hand_ik_targets.resize(adv.graph_hand_iks.size());
                        snap.hand_ik_states.resize(adv.graph_hand_iks.size());
                        for (size_t hi = 0u; hi < adv.graph_hand_iks.size(); ++hi) {
                            animation::HandIkConfig live_cfg{};
                            from_save_hand(adv.graph_hand_iks[hi], live_cfg, snap.hand_ik_states[hi], world_, entity_map_);
                            snap.hand_ik_targets[hi] = animation::AnimGraphRuntimeSnapshot::HandIkTargetSnap{
                                live_cfg.target_world_pos,
                                live_cfg.target_world_rot,
                                live_cfg.engage,
                                live_cfg.weight
                            };
                        }
                    }
                    ag->restore_snapshot(snap);
                } else {
                    // Legacy AnimGraph save without Rank 8 advanced_anim: clear Rank 8 snapshot fields cleanly
                    snap.motion_matcher.reset();
                    snap.inertializer.reset();
                    snap.foot_placement_state.reset();
                    snap.aim_ik_targets.clear();
                    snap.aim_ik_states.clear();
                    snap.hand_ik_targets.clear();
                    snap.hand_ik_states.clear();
                    bool has_hdr = false;
                    for (const scene::SaveAnimLayerState& ls : sk.layers) {
                        if (ls.layer_index == 0x41470000u) {
                            has_hdr = true;
                            snap.current_state = ls.clip_index & 0xFFFFu;
                            snap.next_state = (ls.clip_index >> 16u) & 0xFFFFu;
                            snap.current_time_sec = ls.time_sec;
                            snap.current_phase = ls.blend_phase;
                            snap.next_time_sec = ls.param_1d;
                            snap.next_phase = ls.speed;
                            snap.transition_elapsed = ls.param_2d.x;
                            snap.transition_duration = ls.param_2d.y;
                            snap.in_transition = ls.playing;
                        } else if (ls.layer_index >= 0x41471000u && ls.layer_index < 0x41472000u) {
                            const size_t li = static_cast<size_t>(ls.layer_index - 0x41471000u);
                            if (li >= snap.layers.size()) {
                                return std::unexpected(make_error(
                                    ErrorCode::ValidationError,
                                    "Saved AnimGraph layer index out of range"));
                            }
                            snap.layers[li].time_sec = ls.time_sec;
                            snap.layers[li].phase = ls.blend_phase;
                            snap.layers[li].weight = ls.weight;
                        } else if (ls.layer_index >= 0x41472000u && ls.layer_index < 0x41473000u) {
                            const size_t pi = static_cast<size_t>(ls.layer_index - 0x41472000u);
                            if (pi >= snap.params.size()) {
                                return std::unexpected(make_error(
                                    ErrorCode::ValidationError,
                                    "Saved AnimGraph parameter index out of range"));
                            }
                            snap.params[pi].int_val = static_cast<int32_t>(ls.clip_index);
                            snap.params[pi].float_val = ls.param_1d;
                            snap.params[pi].bool_val = ls.playing;
                            snap.params[pi].trigger_pending = ls.looping;
                        }
                    }
                    if (has_hdr || !sk.advanced_anim.has_value()) {
                        ag->restore_snapshot(snap);
                    }
                }
                restore_common_anim_extras();
                if (!anim_->evaluate_anim_graph_pose(e, world_)) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Failed to evaluate AnimGraph pose during save restore"));
                }
                return {};
            }

            anim_->set_use_state_machine(e, sk.use_state_machine);
            if (auto* sm = anim_->get_state_machine(e)) {
                if (sk.state_machine.has_value()) {
                    sm->restore_snapshot(from_save_sm(*sk.state_machine));
                } else {
                    sm->restore_snapshot(animation::AnimationStateMachine::StateSnapshot{});
                }
            }

            const size_t n_layers = anim_->layer_count(e);
            for (const scene::SaveAnimLayerState& ls : sk.layers) {
                if (ls.layer_index >= 0x41470000u) {
                    continue;
                }
                if (auto* lyr = anim_->get_layer(e, ls.layer_index)) {
                    lyr->clip_index = ls.clip_index;
                    lyr->time_sec = ls.time_sec;
                    lyr->speed = ls.speed;
                    lyr->weight = ls.weight;
                    lyr->playing = ls.playing;
                    lyr->looping = ls.looping;
                    lyr->param_1d = ls.param_1d;
                    lyr->param_2d = ls.param_2d;
                    if (lyr->source == animation::AnimLayerSource::BlendSpace1D) {
                        lyr->blend_space_1d.set_normalized_phase(ls.blend_phase);
                    } else if (lyr->source == animation::AnimLayerSource::BlendSpace2D) {
                        lyr->blend_space_2d.set_normalized_phase(ls.blend_phase);
                    }
                    if (ls.state_machine.has_value()) {
                        lyr->state_machine.restore_snapshot(from_save_sm(*ls.state_machine));
                    } else {
                        lyr->state_machine.restore_snapshot(animation::AnimationStateMachine::StateSnapshot{});
                    }
                } else if (n_layers > 0u) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Saved animation layer index out of range during save restore"));
                }
            }
            restore_common_anim_extras();
            (void)anim_->evaluate_entity_pose(e, world_);
            return {};
        };

        hooks.restore_audio_state = [](ecs::Entity, const scene::SaveAudioState&) -> Status {
            return {};
        };

        hooks.restore_character_controller_state =
            [&](ecs::Entity e, const scene::SaveCharacterControllerState& ccs) -> Status {
                if (!ccs.has_extended_cc_state) {
                    return {};
                }
                restored_any_extended_cc = true;
                const std::string ename = entity_name_for(e);
                auto it = controllers_.find(ename);
                if (it == controllers_.end()) {
                    const auto* ccc = world_.get<ecs::CharacterControllerComponent>(e);
                    physics::CharacterControllerDesc desc{};
                    if (ccc != nullptr) {
                        desc = physics::CharacterControllerDesc::from_component(*ccc, e);
                    } else {
                        desc.radius = ccs.radius;
                        desc.half_height = ccs.half_height;
                        desc.max_slope_deg = ccs.max_slope_deg;
                        desc.step_height = ccs.step_height;
                        desc.skin_width = ccs.skin_width;
                        desc.collision_layer = ccs.collision_layer;
                        desc.collision_mask = ccs.collision_mask;
                        desc.entity = e;
                    }
                    it = controllers_.emplace(ename, physics::CharacterController(desc)).first;
                }
                if (const auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                    rb && physics_.is_valid_body(rb->body_handle)) {
                    it->second.set_proxy_body(rb->body_handle);
                } else {
                    it->second.set_proxy_body(physics::kInvalidBody);
                }

                physics::CharacterController::StateSnapshot cc_snap{};
                if (const auto* tf = world_.get<ecs::TransformComponent>(e)) {
                    cc_snap.position = Vec3(tf->position);
                }
                cc_snap.yaw = ccs.yaw;
                cc_snap.velocity = Vec3(ccs.velocity);
                cc_snap.grounded = ccs.grounded;
                cc_snap.hit_ceiling = ccs.hit_ceiling;
                cc_snap.hit_wall = ccs.hit_wall;
                cc_snap.stepped_up = ccs.stepped_up;
                cc_snap.ground_normal = Vec3(ccs.ground_normal);
                cc_snap.ground_entity = pid_to_entity(world_, entity_map_, ccs.ground_entity_id);
                cc_snap.ground_body = resolve_entity_body(world_, physics_, cc_snap.ground_entity);
                cc_snap.last_ground_pos = Vec3(ccs.last_ground_pos);
                cc_snap.last_ground_rot = ccs.last_ground_rot;
                cc_snap.has_last_ground_pose = ccs.has_last_ground_pose;
                cc_snap.prev_triggers.reserve(ccs.prev_triggers.size());
                for (const scene::SaveCcTriggerOverlap& tr : ccs.prev_triggers) {
                    const ecs::Entity tent = pid_to_entity(world_, entity_map_, tr.entity_id);
                    const physics::BodyHandle tbody = resolve_entity_body(world_, physics_, tent);
                    if (tbody == physics::kInvalidBody) continue;
                    cc_snap.prev_triggers.push_back(physics::CharacterController::ActiveTriggerSnapshot{
                        tbody, tent, Vec3(tr.normal), Vec3(tr.point)
                    });
                }
                it->second.restore_snapshot(cc_snap);
                controller_vy_[ename] = ccs.controller_vy;
                return {};
            };

        hooks.restore_script_state = [&](ecs::Entity e, const scene::SaveScriptState& sc) -> Status {
            if (!scripts_) {
                ecs::ScriptComponent comp{};
                comp.script_id = sc.script_id;
                comp.instance_handle = UINT32_MAX;
                comp.enabled = sc.enabled;
                world_.add_component(e, comp);
                return {};
            }
            scripting::ScriptSystem::ScriptInstanceSnapshot snap{};
            snap.script_id = sc.script_id;
            snap.script_uri = sc.script_uri;
            snap.is_native_module = sc.is_native_module;
            snap.enabled = sc.enabled;
            snap.vm_initialized = sc.vm_initialized;
            snap.vm_vars.reserve(sc.vm_vars.size());
            for (const auto& sv : sc.vm_vars) {
                snap.vm_vars.push_back(scripting::ScriptSystem::VmVarSnapshot{
                    sv.name_hash, sv.reg_idx, sv.value
                });
            }
            snap.vm_registers = sc.vm_registers;
            snap.native_state = sc.native_state;
            snap.has_extended_vm_state = sc.has_extended_vm_state;
            if (sc.has_extended_vm_state) {
                snap.entity_regs.fill(STRATUM_SCRIPT_NULL_ENTITY);
                for (size_t ri = 0u; ri < std::min(sc.vm_entity_regs.size(), snap.entity_regs.size()); ++ri) {
                    const ecs::Entity target = pid_to_entity(world_, entity_map_, sc.vm_entity_regs[ri]);
                    if (target.is_valid()) {
                        snap.entity_regs[ri] = target.packed();
                    }
                }
                snap.string_regs.fill(UINT32_MAX);
                for (size_t ri = 0u; ri < std::min(sc.vm_string_regs.size(), snap.string_regs.size()); ++ri) {
                    snap.string_regs[ri] = sc.vm_string_regs[ri];
                }
                snap.dynamic_strings = sc.vm_dynamic_strings;
                const ecs::Entity lev_ent = pid_to_entity(world_, entity_map_, sc.last_event_entity);
                snap.last_event_entity = lev_ent.is_valid() ? lev_ent.packed() : STRATUM_SCRIPT_NULL_ENTITY;
                snap.last_event_float = sc.last_event_float;
                snap.last_event_str_idx = sc.last_event_str_idx;
                snap.paused_pc = sc.paused_pc;
                snap.paused_node_id = sc.paused_node_id;
                snap.is_paused = sc.is_paused;
            }
            return scripts_->restore_entity_script_state(world_, e, snap);
        };

        hooks.restore_physics_manifolds = [&](std::span<const scene::SavePhysicsManifold> manifolds) -> Status {
            if (manifolds.empty()) {
                return {};
            }
            auto resolve_body_handle = [&](scene::EntityId eid) -> physics::BodyHandle {
                auto it = entity_map_.by_id.find(eid);
                if (it == entity_map_.by_id.end() || !world_.is_alive(it->second)) {
                    return physics::kInvalidBody;
                }
                if (const auto* rb = world_.get<ecs::RigidBodyDescComponent>(it->second);
                    rb && physics_.is_valid_body(rb->body_handle)) {
                    return rb->body_handle;
                }
                if (const auto* tc = world_.get<ecs::TerrainComponent>(it->second);
                    tc && physics_.is_valid_body(tc->physics_body_handle)) {
                    return tc->physics_body_handle;
                }
                return physics::kInvalidBody;
            };

            std::vector<physics::PhysicsWorld::WarmStartManifoldSnapshot> raw;
            raw.reserve(manifolds.size());
            for (const scene::SavePhysicsManifold& sm : manifolds) {
                const physics::BodyHandle ha = resolve_body_handle(sm.entity_a);
                const physics::BodyHandle hb = resolve_body_handle(sm.entity_b);
                if (ha == physics::kInvalidBody || hb == physics::kInvalidBody) {
                    continue;
                }
                physics::PhysicsWorld::WarmStartManifoldSnapshot rm{};
                rm.body_a = ha;
                rm.body_b = hb;
                rm.normal = Vec3(sm.normal);
                rm.t1 = Vec3(sm.t1);
                rm.t2 = Vec3(sm.t2);
                rm.point_count = std::min<uint32_t>(sm.point_count, 4u);
                for (uint32_t pi = 0; pi < rm.point_count; ++pi) {
                    rm.points[pi].position = Vec3(sm.points[pi].position);
                    rm.points[pi].feature_id = sm.points[pi].feature_id;
                    rm.points[pi].normal_impulse = sm.points[pi].normal_impulse;
                    rm.points[pi].tangent_impulse[0] = sm.points[pi].tangent_impulse_0;
                    rm.points[pi].tangent_impulse[1] = sm.points[pi].tangent_impulse_1;
                }
                raw.push_back(rm);
            }
            physics_.import_warm_start_cache(raw);
            return {};
        };

        hooks.restore_ai_state = [&](ecs::Entity e, const scene::SaveAiAgentState& ais) -> Status {
            if (!config_.enable_ai) return {};
            if (!ai_) {
                ai_ = std::make_unique<ai::AiSystem>();
            }
            plugin_manager().attach_bt_registry(&ai_->leaf_registry());
            auto from_pid = [&](scene::EntityId pid) -> ecs::Entity {
                if (!pid.is_valid()) return ecs::Entity::null();
                auto it = entity_map_.by_id.find(pid);
                return (it != entity_map_.by_id.end() && world_.is_alive(it->second)) ? it->second : ecs::Entity::null();
            };
            return ai_->restore_agent_save_state(e, ais, from_pid);
        };

        hooks.restore_cloth_state = [&](ecs::Entity e, const scene::SaveClothState& cls) -> Status {
            auto* cl = world_.get<ecs::ClothComponent>(e);
            if (!cl || cls.positions.empty()) return {};
            const auto* tf = world_.get<ecs::TransformComponent>(e);
            const Mat4 wm = tf
                ? (tf->dirty ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale)) : tf->world_matrix)
                : Mat4::identity();
            physics::ClothSim& csim = physics::ensure_cloth_sim(*cl, wm);
            physics::ClothSimSnapshot snap{};
            snap.positions = cls.positions;
            snap.prev_positions = cls.prev_positions;
            snap.velocities = cls.velocities;
            snap.inv_masses = cls.inv_masses;
            snap.stretch_active = cls.stretch_active;
            snap.bend_active = cls.bend_active;
            snap.tri_torn = cls.tri_torn;
            snap.bone_pins.clear();
            snap.bone_pins.reserve(cls.bone_pins.size());
            for (const scene::SaveClothBonePin& bp : cls.bone_pins) {
                snap.bone_pins.push_back(physics::ClothBonePin{
                    bp.vertex_index, bp.bone_index, bp.local_offset
                });
            }
            snap.sim_time = cls.sim_time;
            snap.step_count = cls.step_count;
            snap.torn_edge_count = cls.torn_edge_count;
            snap.torn_triangle_count = cls.torn_triangle_count;
            if (!csim.restore_snapshot(snap)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "ClothSim::restore_snapshot failed due to mismatched particle or constraint counts"));
            }
            ++cl->gpu_state_revision;
            return {};
        };

        hooks.restore_hair_state = [&](ecs::Entity e, const scene::SaveHairState& hrs) -> Status {
            auto* hr = world_.get<ecs::HairComponent>(e);
            if (!hr || hrs.positions.empty()) return {};
            physics::BoneMatrixLookupFn bone_lookup;
            physics::BoneIndexLookupFn bone_index_lookup;
            if (anim_) {
                bone_lookup = [&](ecs::Entity sk, std::vector<Mat4>& out_m) {
                    return anim_->compute_entity_joint_world_matrices(sk, world_, out_m);
                };
                bone_index_lookup = [&](ecs::Entity sk, std::string_view jn) {
                    return anim_->find_entity_joint_index(sk, jn);
                };
            }
            const Mat4 scalp_wm = physics::resolve_hair_scalp_matrix(world_, e, *hr, bone_lookup, bone_index_lookup);
            physics::HairSim& hsim = physics::ensure_hair_sim(*hr, scalp_wm);
            physics::HairSimSnapshot snap{};
            snap.positions = hrs.positions;
            snap.prev_positions = hrs.prev_positions;
            snap.prev_frame_positions = hrs.prev_frame_positions;
            snap.velocities = hrs.velocities;
            snap.sim_time = hrs.sim_time;
            snap.step_count = hrs.step_count;
            if (!hsim.restore_snapshot(snap)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "HairSim::restore_snapshot failed due to mismatched strand point counts"));
            }
            ++hr->gpu_state_revision;
            return {};
        };

        return hooks;
    };

    bool world_replaced = false;
    bool streamer_mutated = false;
    std::vector<ecs::Entity> recreated_base_entities;
    std::unique_ptr<scripting::ScriptSystem> stashed_scripts;

    auto rollback_to_checkpoint = [&]() {
        if (world_replaced) {
            if (ckpt.has_scene) {
                if (host_hooks && host_hooks->load_target_scene) {
                    (void)host_hooks->load_target_scene(ckpt.scene_doc, ckpt.scene_base_dir, ckpt.scene_path);
                } else {
                    (void)load_scene_document_transactional(
                        ckpt.scene_doc, ckpt.scene_base_dir, SceneTransitionMode::ReplaceWorld, {}, true, ckpt.scene_path);
                }
            } else if (host_hooks && host_hooks->unload_scene) {
                host_hooks->unload_scene();
            } else {
                unload_active_scene();
            }
            if (stashed_scripts) {
                if (scripts_) {
                    scripts_->clear();
                    scripts_.reset();
                }
                scripts_ = std::move(stashed_scripts);
                scripts_->destroy_all_instances();
                world_.each<ecs::ScriptComponent>([](ecs::Entity, ecs::ScriptComponent& sc) {
                    sc.instance_handle = UINT32_MAX;
                });
            }
            if (ckpt.has_streamer) {
                const Status ast = (host_hooks && host_hooks->attach_partition)
                    ? host_hooks->attach_partition(ckpt.streamer_manifest, ckpt.streamer_base_dir, ckpt.streamer_config)
                    : attach_world_partition(ckpt.streamer_manifest, ckpt.streamer_base_dir, ckpt.streamer_config);
                if (ast && streamer_ && streamer_->is_initialized()) {
                    streamer_->set_world_origin(ckpt.world_origin.origin_world_m);
                    const Vec3 src_pos = !ckpt.streamer_sources.empty()
                        ? ckpt.streamer_sources.front().position
                        : Vec3::zero();
                    (void)streamer_->restore_cell_states(src_pos, ckpt.streamer_loaded_cells, {});
                    streamer_->set_sources(ckpt.streamer_sources);
                    streamer_->set_dynamic_volumes(ckpt.streamer_dynamic_volumes);
                }
            }
        } else {
            auto erase_entity_bindings = [&](ecs::Entity dead) {
                auto is_dead = [dead](const scene::SceneResourceBinding& b) noexcept {
                    return b.entity == dead;
                };
                std::erase_if(entity_map_.skeleton_bindings, is_dead);
                std::erase_if(entity_map_.anim_graph_bindings, is_dead);
                std::erase_if(entity_map_.audio_bindings, is_dead);
                std::erase_if(entity_map_.script_bindings, is_dead);
                std::erase_if(entity_map_.material_graph_bindings, is_dead);
                std::erase_if(entity_map_.ai_agent_bindings, is_dead);
            };

            for (ecs::Entity e : recreated_base_entities) {
                if (!world_.is_alive(e)) continue;
                if (anim_) anim_->unbind_entity(e);
                if (ai_) ai_->unbind_agent(e);
                if (scripts_) scripts_->unbind_entity(world_, e);
                if (auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                    rb && physics_.is_valid_body(rb->body_handle)) {
                    physics_.destroy_body(rb->body_handle);
                    rb->body_handle = physics::kInvalidBody;
                }
                if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                    const scene::EntityId eid{pid->hi, pid->lo};
                    auto it = entity_map_.by_id.find(eid);
                    if (it != entity_map_.by_id.end() && it->second == e) {
                        entity_map_.by_id.erase(it);
                    }
                }
                if (const auto* nc = world_.get<ecs::NameComponent>(e)) {
                    auto nit = entity_map_.entities.find(std::string(nc->view()));
                    if (nit != entity_map_.entities.end() && nit->second == e) {
                        entity_map_.entities.erase(nit);
                    }
                }
                erase_entity_bindings(e);
                ecs::unlink_hierarchy(world_, e);
                world_.destroy_entity(e);
            }
            recreated_base_entities.clear();

            if (streamer_mutated && streamer_ && streamer_->is_initialized()) {
                streamer_->set_world_origin(ckpt.world_origin.origin_world_m);
                const Vec3 src_pos = !ckpt.streamer_sources.empty()
                    ? ckpt.streamer_sources.front().position
                    : Vec3::zero();
                (void)streamer_->restore_cell_states(src_pos, ckpt.streamer_loaded_cells, {});
                streamer_->set_sources(ckpt.streamer_sources);
                streamer_->set_dynamic_volumes(ckpt.streamer_dynamic_volumes);
            }
        }

        world_origin_ = ckpt.world_origin;
        if (streamer_ && streamer_->is_initialized()) {
            streamer_->set_world_origin(world_origin_.origin_world_m);
        }
        if (navmesh_) {
            navmesh_->set_query_origin_world(world_origin_.origin_world_m);
        }

        scene_doc_.settings.gravity = ckpt.scene_gravity;
        physics_.set_gravity(ckpt.physics_gravity);
        physics_.clear_contact_cache();
        (void)scene::restore_save_state(ckpt.save_data, world_, &entity_map_, make_restore_hooks());

        for (const BodyForceBackup& bf : ckpt.body_forces) {
            ecs::Entity target = ecs::Entity::null();
            if (!world_replaced && !streamer_mutated && bf.entity.is_valid() && world_.is_alive(bf.entity)) {
                target = bf.entity;
            } else if (bf.pid.is_valid()) {
                if (auto it = entity_map_.by_id.find(bf.pid);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    target = it->second;
                }
            }
            if (target.is_valid()) {
                if (const auto* rb = world_.get<ecs::RigidBodyDescComponent>(target);
                    rb && physics_.is_valid_body(rb->body_handle)) {
                    physics_.restore_body_forces(rb->body_handle, bf.forces);
                }
            }
        }

        for (const ClothSimBackup& cb : ckpt.cloth_sims) {
            ecs::Entity target = ecs::Entity::null();
            if (!world_replaced && !streamer_mutated && cb.entity.is_valid() && world_.is_alive(cb.entity)) {
                target = cb.entity;
            } else if (cb.pid.is_valid()) {
                if (auto it = entity_map_.by_id.find(cb.pid);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    target = it->second;
                }
            }
            if (target.is_valid()) {
                if (auto* cl = world_.get<ecs::ClothComponent>(target)) {
                    cl->cloth_sim = std::make_shared<physics::ClothSim>(cb.sim);
                    cl->gpu_state_revision = cb.gpu_state_revision;
                }
            }
        }
        for (const HairSimBackup& hb : ckpt.hair_sims) {
            ecs::Entity target = ecs::Entity::null();
            if (!world_replaced && !streamer_mutated && hb.entity.is_valid() && world_.is_alive(hb.entity)) {
                target = hb.entity;
            } else if (hb.pid.is_valid()) {
                if (auto it = entity_map_.by_id.find(hb.pid);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    target = it->second;
                }
            }
            if (target.is_valid()) {
                if (auto* hr = world_.get<ecs::HairComponent>(target)) {
                    hr->hair_sim = std::make_shared<physics::HairSim>(hb.sim);
                    hr->gpu_state_revision = hb.gpu_state_revision;
                }
            }
        }

        if (!ckpt.anim_snapshots.empty()) {
            if (!anim_) {
                anim_ = create_animation_system();
                if (host_hooks && host_hooks->init_gpu_animation) {
                    (void)host_hooks->init_gpu_animation();
                }
            }
            for (const auto& aa : ckpt.anim_assets) {
                if (!anim_->get_skinned_asset(aa.asset_id)) {
                    (void)anim_->register_skinned_asset(aa.uri, aa.asset, &assets_);
                }
            }
            for (const AnimEntityBackup& ab : ckpt.anim_snapshots) {
                ecs::Entity target = ecs::Entity::null();
                if (!world_replaced && !streamer_mutated && ab.snap.entity.is_valid() &&
                    world_.is_alive(ab.snap.entity)) {
                    target = ab.snap.entity;
                } else if (ab.pid.is_valid()) {
                    if (auto it = entity_map_.by_id.find(ab.pid);
                        it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                        target = it->second;
                    }
                } else if (!ab.name.empty()) {
                    if (auto nit = entity_map_.entities.find(ab.name);
                        nit != entity_map_.entities.end() && world_.is_alive(nit->second)) {
                        target = nit->second;
                    }
                }
                if (target.is_valid() && world_.is_alive(target)) {
                    anim_->restore_entity_snapshot(target, ab.snap);
                }
            }
            if (world_replaced && host_hooks && host_hooks->register_gpu_animation) {
                host_hooks->register_gpu_animation();
            }
        }

        if (!world_replaced && audio_) {
            for (const ActiveAudioVoiceBackup& av : ckpt.active_audio_voices) {
                if (!audio_->is_voice_active(av.voice_handle)) {
                    continue;
                }
                ecs::Entity target = ecs::Entity::null();
                if (!streamer_mutated && av.entity.is_valid() && world_.is_alive(av.entity)) {
                    target = av.entity;
                } else if (av.pid.is_valid()) {
                    if (auto it = entity_map_.by_id.find(av.pid);
                        it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                        target = it->second;
                    }
                }
                if (target.is_valid()) {
                    if (auto* au = world_.get<ecs::AudioSourceComponent>(target)) {
                        au->voice_handle = av.voice_handle;
                        au->playing = av.playing;
                    }
                }
            }
        }

        if (config_.enable_particles) {
            particles_.restore_snapshot(ckpt.particles_snap, world_);
        }

        auto resolve_or_create_aux = [&](const AuxEntitySnapshot& s) -> ecs::Entity {
            if (!world_replaced && !streamer_mutated && s.entity.is_valid() && world_.is_alive(s.entity)) {
                return s.entity;
            }
            if (!world_replaced && s.entity.is_valid() && world_.is_alive(s.entity)) {
                bool same_identity = true;
                if (s.pid.is_valid()) {
                    const auto* pid = world_.get<ecs::PersistentIdComponent>(s.entity);
                    same_identity = (pid && pid->hi == s.pid.hi && pid->lo == s.pid.lo);
                } else if (!s.name.empty()) {
                    const auto* nc = world_.get<ecs::NameComponent>(s.entity);
                    same_identity = (nc && nc->view() == s.name);
                }
                if (same_identity) {
                    return s.entity;
                }
            }
            if (s.pid.is_valid()) {
                if (auto it = entity_map_.by_id.find(s.pid);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    return it->second;
                }
            }
            if (!s.name.empty()) {
                if (s.camera) {
                    if (auto it = entity_map_.cameras.find(s.name);
                        it != entity_map_.cameras.end() && world_.is_alive(it->second)) {
                        return it->second;
                    }
                }
                if (s.dir_light || s.point_light || s.spot_light || s.area_light) {
                    if (auto it = entity_map_.lights.find(s.name);
                        it != entity_map_.lights.end() && world_.is_alive(it->second)) {
                        return it->second;
                    }
                }
                if (auto it = entity_map_.entities.find(s.name);
                    it != entity_map_.entities.end() && world_.is_alive(it->second)) {
                    return it->second;
                }
                ecs::Entity found = ecs::Entity::null();
                world_.each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
                    if (!found.is_valid() && nc.view() == s.name) {
                        found = e;
                    }
                });
                if (found.is_valid()) {
                    return found;
                }
            }
            if (s.environment && entity_map_.environment.is_valid() && world_.is_alive(entity_map_.environment)) {
                return entity_map_.environment;
            }
            if (s.non_saveable_aux) {
                const ecs::Entity created = world_.create_entity();
                if (!s.name.empty()) {
                    ecs::NameComponent nc{};
                    nc.set_name(s.name);
                    world_.add_component(created, nc);
                    if (s.camera) {
                        entity_map_.cameras[s.name] = created;
                    }
                    if (s.dir_light || s.point_light || s.spot_light || s.area_light) {
                        entity_map_.lights[s.name] = created;
                    }
                }
                if (s.environment) {
                    entity_map_.environment = created;
                }
                return created;
            }
            return ecs::Entity::null();
        };

        std::vector<ecs::Entity> resolved_aux_targets;
        resolved_aux_targets.reserve(ckpt.aux_entities.size());
        for (const AuxEntitySnapshot& s : ckpt.aux_entities) {
            resolved_aux_targets.push_back(resolve_or_create_aux(s));
        }

        if (ckpt.seq_loaded && ckpt.seq_state) {
            wire_sequence_callbacks();
            (void)sequence_player_.restore_save_state(
                *ckpt.seq_state, ckpt.seq_doc, world_, entity_map_, false);
        } else if (sequence_player_.is_loaded()) {
            sequence_player_.unload(&world_);
        }
        sequence_base_dir_ = ckpt.sequence_base_dir;
        sync_sequence_subtitles_to_ui();

        for (size_t ai_idx = 0u; ai_idx < ckpt.aux_entities.size(); ++ai_idx) {
            const ecs::Entity target = resolved_aux_targets[ai_idx];
            if (!target.is_valid() || !world_.is_alive(target)) continue;
            const AuxEntitySnapshot& s = ckpt.aux_entities[ai_idx];
            if (s.transform && (s.non_saveable_aux || !world_.has<ecs::RigidBodyDescComponent>(target))) {
                world_.add_component(target, *s.transform);
            }
            if (s.camera) world_.add_component(target, *s.camera);
            if (s.dir_light) world_.add_component(target, *s.dir_light);
            if (s.point_light) world_.add_component(target, *s.point_light);
            if (s.spot_light) world_.add_component(target, *s.spot_light);
            if (s.area_light) world_.add_component(target, *s.area_light);
            if (s.environment) world_.add_component(target, *s.environment);
            if (s.material) world_.add_component(target, *s.material);
            if (s.atmosphere) world_.add_component(target, *s.atmosphere);
            if (s.clouds) world_.add_component(target, *s.clouds);
        }

        clock_.restore_state(
            ckpt.sim_time,
            ckpt.fixed_tick,
            ckpt.fixed_dt,
            ckpt.time_scale,
            ckpt.render_frame,
            ckpt.clock_accumulator,
            ckpt.paused);
        rng_seed_ = ckpt.rng_seed;
        prefab_spawn_seq_ = ckpt.prefab_spawn_seq;
        input_buffer_ = ckpt.input_buffer;

        physics_.restore_rng_state(ckpt.physics_rng_seed, ckpt.physics_rng_state);
        if (!world_replaced && !streamer_mutated) {
            physics_.import_active_pairs(ckpt.physics_active_pairs);
            physics_.clear_joints();
            physics_.import_joints(ckpt.physics_joints);
        }

        ecs::propagate_transforms(world_);
        if (scripts_) {
            scripts_->restore_rng_state(ckpt.script_rng_seed, ckpt.script_rng_state);
            scripts_->restore_pending_custom_events(ckpt.script_pending_events);
            scripts_->cleanup_orphaned_instances(world_);
        }
        if (anim_) {
            anim_->reclaim_orphaned_entities(world_);
            if (ckpt.anim_snapshots.empty()) {
                anim_->refresh_ik_and_skin_matrices(world_);
            }
        }
        if (ai_) {
            ai_->restore_rng_state(ckpt.ai_rng_seed, ckpt.ai_rng_state);
            ai_->perception().restore_pending_sounds(
                ckpt.ai_pending_sounds,
                [&](scene::EntityId pid) { return pid_to_entity(world_, entity_map_, pid); });
            ai_->reclaim_orphaned_entities(world_);
        }
        if (crowd_ != nullptr && ckpt.crowd_snap.has_value()) {
            crowd_->restore_snapshot(*ckpt.crowd_snap, &world_);
        }
        (void)destruction_.restore_snapshot(ckpt.destruction_snap, world_, physics_, navmesh_, nav_obstacles_);
        (void)env_interaction_.restore_snapshot(ckpt.env_interaction_snap);
        (void)plugin_manager().restore_plugin_states(ckpt.plugin_states);
        if (streamer_ && streamer_->is_initialized()) {
            streamer_->prune_dead_entities();
        }
        reset_character_controllers_state();
        for (const auto& [cname, ccsnap] : ckpt.cc_snapshots) {
            if (auto cit = controllers_.find(cname); cit != controllers_.end()) {
                cit->second.restore_snapshot(ccsnap);
            }
        }
        controller_vy_ = ckpt.controller_vy;
        wire_ai_and_audio_callbacks();
    };

    // =========================================================================
    // STAGE 3: Transactional Execution (Phases 1–5) + Atomic Commit / Rollback
    // =========================================================================

    // Phase 1: Scene transition or missing base-scene entity recreation.
    if (!same_scene) {
        if (scripts_) {
            stashed_scripts = std::move(scripts_);
        }
        world_replaced = true;
        const Status lst = (host_hooks && host_hooks->load_target_scene)
            ? host_hooks->load_target_scene(*target_scene_doc, target_scene.parent_path(), target_scene)
            : load_scene_document_transactional(
                  *target_scene_doc, target_scene.parent_path(),
                  SceneTransitionMode::ReplaceWorld, {}, true, target_scene);
        if (!lst) {
            rollback_to_checkpoint();
            return std::unexpected(lst.error());
        }
    } else if (missing_base_entity && staged_base_scene) {
        std::unordered_set<scene::EntityId> want_saved_ids;
        want_saved_ids.reserve(save.entities.size());
        for (const scene::SaveEntitySnapshot& se : save.entities) {
            want_saved_ids.insert(se.id);
        }

        const auto& edoc = staged_base_scene->expanded_document();
        const auto& resolved = staged_base_scene->resolved_entities();
        bool rebound_any_skeleton = false;

        for (size_t i = 0; i < edoc.entities.size(); ++i) {
            const scene::SceneEntity& se = edoc.entities[i];
            if (!se.id.is_valid() || !want_saved_ids.contains(se.id)) {
                continue;
            }
            auto it = entity_map_.by_id.find(se.id);
            if (it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                continue;
            }
            const ecs::Entity recreated = world_.create_entity();
            recreated_base_entities.push_back(recreated);
            scene::StagedScene::apply_entity_components(se, resolved[i], world_, recreated, &entity_map_);
            entity_map_.by_id[se.id] = recreated;
            if (!se.name.empty()) {
                entity_map_.entities[se.name] = recreated;
            }
            if (config_.enable_animation && se.skeleton) {
                if (!anim_) {
                    anim_ = create_animation_system();
                    if (host_hooks && host_hooks->init_gpu_animation) {
                        if (auto ast = host_hooks->init_gpu_animation(); !ast) {
                            rollback_to_checkpoint();
                            return std::unexpected(ast.error());
                        }
                    }
                }
                const uint64_t sk_id = assets::AssetRegistry::compute_asset_id(se.skeleton->uri);
                if (!anim_->get_skinned_asset(sk_id)) {
                    const std::filesystem::path sk_path = resolve_uri_path(se.skeleton->uri, scene_base_dir_);
                    auto sk_res = animation::load_gltf_skinned(sk_path);
                    if (!sk_res) {
                        rollback_to_checkpoint();
                        return std::unexpected(sk_res.error());
                    }
                    const uint64_t reg_id = anim_->register_skinned_asset(
                        se.skeleton->uri, std::move(*sk_res), &assets_);
                    if (reg_id == 0u || !anim_->get_skinned_asset(sk_id)) {
                        rollback_to_checkpoint();
                        return std::unexpected(make_error(
                            ErrorCode::Internal,
                            "Failed to register skinned asset for recreated entity: " + se.skeleton->uri));
                    }
                }
                if (auto* mr = world_.get<ecs::MeshRendererComponent>(recreated)) {
                    mr->mesh_asset_id = sk_id;
                    if (const auto* md = assets_.get_mesh(sk_id)) {
                        mr->bounds_min = md->aabb_min;
                        mr->bounds_max = md->aabb_max;
                    }
                }
                anim_->bind_entity(recreated, sk_id);
                if (!anim_->get_state_machine(recreated)) {
                    rollback_to_checkpoint();
                    return std::unexpected(make_error(
                        ErrorCode::Internal,
                        "Failed to bind recreated entity to AnimationSystem: " + se.name));
                }
                if (!se.skeleton->anim_graph_uri.empty()) {
                    const std::filesystem::path ag_path = resolve_uri_path(
                        se.skeleton->anim_graph_uri, scene_base_dir_);
                    auto ag_res = animation::load_stanim(ag_path);
                    if (!ag_res) {
                        rollback_to_checkpoint();
                        return std::unexpected(ag_res.error());
                    }
                    if (auto bgst = anim_->bind_anim_graph(recreated, *ag_res); !bgst) {
                        rollback_to_checkpoint();
                        return std::unexpected(bgst.error());
                    }
                }
                rebound_any_skeleton = true;
            }
            if (config_.enable_ai && se.ai_agent) {
                if (!ai_) {
                    ai_ = std::make_unique<ai::AiSystem>();
                }
                plugin_manager().attach_bt_registry(&ai_->leaf_registry());
                if (!se.ai_agent->behavior_tree_uri.empty()) {
                    const uint64_t btid = assets::AssetRegistry::compute_asset_id(se.ai_agent->behavior_tree_uri);
                    if (!ai_->has_behavior_tree(btid)) {
                        const std::filesystem::path btp = resolve_uri_path(
                            se.ai_agent->behavior_tree_uri, scene_base_dir_);
                        auto bt_res = ai_->load_behavior_tree(se.ai_agent->behavior_tree_uri, btp);
                        if (!bt_res) {
                            rollback_to_checkpoint();
                            return std::unexpected(bt_res.error());
                        }
                    }
                    if (auto bst = ai_->bind_agent(recreated, btid); !bst) {
                        rollback_to_checkpoint();
                        return std::unexpected(bst.error());
                    }
                }
            }
        }
        staged_base_scene->mark_committed();
        if (rebound_any_skeleton && anim_ && host_hooks && host_hooks->register_gpu_animation) {
            host_hooks->register_gpu_animation();
        }
        physics_.sync_from_ecs(world_);
    }

    // Phase 2: Commit pre-staged WorldStreamer cell states (applying target world_origin first
    // so restored cells spawn at the exact saved floating-origin local offset!).
    if (save.meta.world_origin.has_value()) {
        world_origin_ = save.meta.world_origin->to_origin_state();
    } else {
        world_origin_ = make_world_origin_state(world_origin_config_);
    }
    if (streamer_ && streamer_->is_initialized()) {
        streamer_->set_world_origin(world_origin_.origin_world_m);
    }
    if (navmesh_) {
        navmesh_->set_query_origin_world(world_origin_.origin_world_m);
    }

    if (staged_cells.valid() && streamer_ && streamer_->is_initialized()) {
        streamer_mutated = true;
        if (auto sst = streamer_->commit_staged_cell_states(std::move(staged_cells)); !sst) {
            rollback_to_checkpoint();
            return std::unexpected(sst.error());
        }
    }

    // Phase 3: Prepare physics gravity & clear warm-start cache before applying entity snapshots.
    scene_doc_.settings.gravity = save.meta.gravity;
    physics_.set_gravity(Vec3(save.meta.gravity));
    physics_.clear_contact_cache();

    // Phase 4: Restore ECS entities & subsystem states keyed by persistent EntityId.
    restored_any_extended_cc = false;
    auto restore_res = scene::restore_save_state(save, world_, &entity_map_, make_restore_hooks());
    if (!restore_res) {
        rollback_to_checkpoint();
        return std::unexpected(restore_res.error());
    }

    // Phase 5: Restore pre-validated Rank 24 cinematic sequence state (or clear active override).
    if (save.meta.active_sequence && staged_seq_doc) {
        wire_sequence_callbacks();
        if (auto rst = sequence_player_.restore_save_state(
                *save.meta.active_sequence, std::move(*staged_seq_doc), world_, entity_map_); !rst) {
            rollback_to_checkpoint();
            return std::unexpected(rst.error());
        }
        world_.each<ecs::RigidBodyDescComponent>(
            [&](ecs::Entity e, const ecs::RigidBodyDescComponent& rb) {
                if (rb.type == ecs::BodyType::Dynamic && physics_.is_valid_body(rb.body_handle)) {
                    if (auto* tf = world_.get<ecs::TransformComponent>(e)) {
                        tf->position = physics_.body_position(rb.body_handle).to_float3();
                        tf->rotation = physics_.body_rotation(rb.body_handle);
                        tf->dirty = true;
                    }
                }
            });
        sequence_base_dir_ = std::move(next_seq_base_dir);
        ecs::propagate_transforms(world_);
    } else if (sequence_player_.is_loaded()) {
        sequence_player_.stop(world_);
        ecs::propagate_transforms(world_);
    }
    sync_sequence_subtitles_to_ui();

    // Phase 5b: Restore/reset plugin state blobs BEFORE Atomic Commit so invalid plugin blobs roll back cleanly!
    {
        std::vector<plugin::PluginStateBlob> pblobs;
        pblobs.reserve(save.plugin_states.size());
        for (const scene::SavePluginState& ps : save.plugin_states) {
            pblobs.push_back(plugin::PluginStateBlob{ps.plugin_name, ps.data});
        }
        if (auto pst = plugin_manager().restore_plugin_states(pblobs); !pst) {
            rollback_to_checkpoint();
            return std::unexpected(pst.error());
        }
    }

    // Phase 5c: Restore Rank 17 Destruction & Environmental Interaction BEFORE Atomic Commit so
    // any invalid destruction/env snapshot triggers a full transactional rollback!
    if (save.destruction_env.has_value()) {
        const scene::SaveDestructionEnvState& sde = *save.destruction_env;
        world::EnvironmentInteractionSnapshot esnap{};
        esnap.max_foliage_bends = sde.max_foliage_bends;
        esnap.max_surface_ripples = sde.max_surface_ripples;
        esnap.next_bend_id = sde.next_bend_id;
        esnap.next_ripple_id = sde.next_ripple_id;
        esnap.water_surface_y = sde.water_surface_y;
        esnap.foliage_bends.reserve(sde.foliage_bends.size());
        for (const auto& sfb : sde.foliage_bends) {
            esnap.foliage_bends.push_back(world::FoliageBendInteract{
                sfb.pos, sfb.dir, sfb.radius, sfb.strength, sfb.decay_rate, sfb.age_sec, sfb.stamp_id
            });
        }
        esnap.surface_ripples.reserve(sde.surface_ripples.size());
        for (const auto& ssr : sde.surface_ripples) {
            esnap.surface_ripples.push_back(world::SurfaceRipple{
                ssr.origin, ssr.radius, ssr.max_radius, ssr.speed,
                ssr.wavelength, ssr.amplitude, ssr.decay, ssr.age_sec, ssr.ripple_id
            });
        }
        if (auto est = env_interaction_.restore_snapshot(esnap); !est) {
            rollback_to_checkpoint();
            return std::unexpected(est.error());
        }

        world::DestructionSystemSnapshot dsnap{};
        dsnap.max_active_debris = sde.max_active_debris;
        dsnap.debris_lifetime_sec = sde.debris_lifetime_sec;
        dsnap.next_event_id = sde.next_event_id;
        dsnap.next_debris_id = sde.next_debris_id;
        dsnap.destructibles.reserve(sde.destructibles.size());
        for (const auto& sd : sde.destructibles) {
            world::DestructionSystemSnapshot::DestructibleEntry de{};
            de.source_entity_id = sd.source_entity_id;
            de.anchor_pos = sd.anchor_pos;
            de.anchor_rot = sd.anchor_rot;
            de.health = sd.health;
            de.max_health = sd.max_health;
            de.fracture_threshold = sd.fracture_threshold;
            de.blast_impulse_scale = sd.blast_impulse_scale;
            de.total_mass = sd.total_mass;
            de.breach_fraction = sd.breach_fraction;
            de.material_tag = sd.material_tag;
            de.net_id = sd.net_id;
            de.debris_mesh_asset_id = sd.debris_mesh_asset_id;
            de.debris_color = sd.debris_color;
            de.debris_metallic = sd.debris_metallic;
            de.debris_roughness = sd.debris_roughness;
            de.debris_collision_layer = sd.debris_collision_layer;
            de.debris_collision_mask = sd.debris_collision_mask;
            de.nav_obstacle_handle = sd.nav_obstacle_handle;
            de.nav_bounds_min = sd.nav_bounds_min;
            de.nav_bounds_max = sd.nav_bounds_max;
            de.nav_breached = sd.nav_breached;
            de.intact_mesh_hidden = sd.intact_mesh_hidden;
            de.pattern_half_extents = sd.pattern_half_extents;
            de.pattern_seed = sd.pattern_seed;
            de.pattern_anchor_bottom = sd.pattern_anchor_bottom;
            de.chunk_count = sd.chunk_count;
            de.chunk_health = sd.chunk_health;
            de.chunk_broken = sd.chunk_broken;
            de.intact_chunk_entity_ids = sd.intact_chunk_entity_ids;
            dsnap.destructibles.push_back(std::move(de));
        }
        dsnap.debris_pool.reserve(sde.debris_pool.size());
        for (const auto& sdp : sde.debris_pool) {
            dsnap.debris_pool.push_back(world::DestructionSystemSnapshot::DebrisEntry{
                sdp.debris_id, sdp.debris_entity_id, sdp.source_entity_id,
                sdp.chunk_index, sdp.age_sec, sdp.lifetime_sec, sdp.half_extents, sdp.material_tag
            });
        }
        if (auto dst = destruction_.restore_snapshot(dsnap, world_, physics_, navmesh_, nav_obstacles_); !dst) {
            rollback_to_checkpoint();
            return std::unexpected(dst.error());
        }
    } else {
        destruction_.clear();
        env_interaction_.clear();
    }

    // Phase 5d: Pre-validate & stage Rank 18 particle / .stvfx graph snapshots BEFORE Atomic Commit
    // so any corrupt .stvfx JSON or stage/capacity mismatch triggers a clean transactional rollback!
    std::optional<particles::ParticleSystemSnapshot> staged_particles;
    if (config_.enable_particles && save.particles.has_value()) {
        auto pres = from_save_particles(*save.particles, world_, entity_map_);
        if (!pres) {
            rollback_to_checkpoint();
            return std::unexpected(pres.error());
        }
        staged_particles = std::move(*pres);
    }

    // =========================================================================
    // ATOMIC COMMIT (Infallible post-restore finalization — Phases 1–5 ALL OK!)
    // =========================================================================
    if (stashed_scripts) {
        stashed_scripts->clear();
        stashed_scripts.reset();
    }
    physics_.clear_pending_frame_forces();

    // Restore Physics active pairs (prevents spurious Enter events), joints, and RNG state
    if (!save.physics_active_pairs.empty()) {
        std::vector<physics::PhysicsWorld::ActivePairSnapshot> raw_pairs;
        raw_pairs.reserve(save.physics_active_pairs.size());
        for (const scene::SavePhysicsActivePair& sp : save.physics_active_pairs) {
            const physics::BodyHandle ha = resolve_entity_body(
                world_, physics_, pid_to_entity(world_, entity_map_, sp.entity_a));
            const physics::BodyHandle hb = resolve_entity_body(
                world_, physics_, pid_to_entity(world_, entity_map_, sp.entity_b));
            if (ha == physics::kInvalidBody || hb == physics::kInvalidBody) continue;
            raw_pairs.push_back(physics::PhysicsWorld::ActivePairSnapshot{
                ha, hb, Vec3(sp.normal), Vec3(sp.point), sp.impulse, sp.is_trigger
            });
        }
        physics_.import_active_pairs(raw_pairs);
    }
    physics_.clear_joints();
    if (!save.physics_joints.empty()) {
        std::vector<physics::PhysicsWorld::JointStateSnapshot> raw_joints;
        raw_joints.reserve(save.physics_joints.size());
        for (const scene::SavePhysicsJoint& sj : save.physics_joints) {
            const physics::BodyHandle ha = resolve_entity_body(
                world_, physics_, pid_to_entity(world_, entity_map_, sj.entity_a));
            if (ha == physics::kInvalidBody) continue;
            physics::BodyHandle hb = physics::kInvalidBody;
            if (sj.entity_b.is_valid()) {
                hb = resolve_entity_body(
                    world_, physics_, pid_to_entity(world_, entity_map_, sj.entity_b));
                if (hb == physics::kInvalidBody) continue;
            }
            physics::PhysicsWorld::JointStateSnapshot rj{};
            rj.desc.type = static_cast<physics::JointType>(sj.type);
            rj.desc.body_a = ha;
            rj.desc.body_b = hb;
            rj.desc.local_anchor_a = Vec3(sj.local_anchor_a);
            rj.desc.local_anchor_b = Vec3(sj.local_anchor_b);
            rj.desc.local_axis_a = Vec3(sj.local_axis_a);
            rj.desc.local_axis_b = Vec3(sj.local_axis_b);
            rj.desc.reference_rotation = sj.reference_rotation;
            rj.desc.use_current_relative_rotation = sj.use_current_relative_rotation;
            rj.desc.rest_length = sj.desc_rest_length;
            rj.desc.min_distance = sj.min_distance;
            rj.desc.max_distance = sj.max_distance;
            rj.desc.enable_limits = sj.enable_limits;
            rj.desc.lower_limit = sj.lower_limit;
            rj.desc.upper_limit = sj.upper_limit;
            rj.desc.enable_motor = sj.enable_motor;
            rj.desc.motor_target_velocity = sj.motor_target_velocity;
            rj.desc.max_motor_force = sj.max_motor_force;
            rj.desc.compliance = sj.compliance;
            rj.desc.damping = sj.damping;
            rj.desc.break_force = sj.break_force;
            rj.desc.collide_connected = sj.collide_connected;
            rj.q_ref = sj.q_ref;
            rj.rest_length = sj.rest_length;
            rj.broken = sj.broken;
            rj.lambda_lin[0] = sj.lambda_lin[0];
            rj.lambda_lin[1] = sj.lambda_lin[1];
            rj.lambda_lin[2] = sj.lambda_lin[2];
            rj.lambda_ang[0] = sj.lambda_ang[0];
            rj.lambda_ang[1] = sj.lambda_ang[1];
            rj.lambda_ang[2] = sj.lambda_ang[2];
            rj.lambda_limit = sj.lambda_limit;
            rj.lambda_motor = sj.lambda_motor;
            raw_joints.push_back(rj);
        }
        physics_.import_joints(raw_joints);
    }
    if (save.meta.physics_rng_state != 0ULL) {
        physics_.restore_rng_state(save.meta.rng_seed, save.meta.physics_rng_state);
    } else {
        physics_.set_rng_seed(save.meta.rng_seed);
    }

    if (audio_) {
        if (!world_replaced) {
            for (const ActiveAudioVoiceBackup& av : ckpt.active_audio_voices) {
                if (av.voice_handle != audio::kInvalidVoice) {
                    audio_->stop_voice(av.voice_handle);
                }
            }
        }
        audio_->clear_ecs_voices();
        world_.each<ecs::AudioSourceComponent>(
            [](ecs::Entity, ecs::AudioSourceComponent& au) {
                au.voice_handle = audio::kInvalidVoice;
            });
        for (const scene::SaveEntitySnapshot& se : save.entities) {
            if (!se.audio_source || !se.audio_source->has_extended_audio_state) continue;
            const ecs::Entity target = pid_to_entity(world_, entity_map_, se.id);
            if (!target.is_valid()) continue;
            audio_->restore_entity_audio_state(
                world_, target, se.audio_source->playhead_frame, se.audio_source->logical_active);
        }
        sync_deterministic_audio_mode();
    }
    if (scripts_) {
        std::vector<scripting::ScriptSystem::PendingCustomEventSnapshot> pevs;
        pevs.reserve(save.script_pending_events.size());
        for (const scene::SaveScriptPendingEvent& ev : save.script_pending_events) {
            const ecs::Entity src = pid_to_entity(world_, entity_map_, ev.source_id);
            pevs.push_back(scripting::ScriptSystem::PendingCustomEventSnapshot{
                src.is_valid() ? src.packed() : STRATUM_SCRIPT_NULL_ENTITY,
                ev.event_name,
                ev.float_arg,
                ev.string_arg
            });
        }
        scripts_->restore_pending_custom_events(pevs);
        if (save.meta.script_rng_state != 0ULL) {
            scripts_->restore_rng_state(save.meta.rng_seed, save.meta.script_rng_state);
        } else {
            scripts_->set_rng_seed(save.meta.rng_seed);
        }
        scripts_->cleanup_orphaned_instances(world_);
    }
    if (streamer_ && streamer_->is_initialized()) {
        streamer_->prune_dead_entities();
    }
    if (config_.enable_particles) {
        if (staged_particles.has_value()) {
            particles_.restore_snapshot(*staged_particles, world_);
            if (host_hooks && host_hooks->reset_gpu_particles) {
                host_hooks->reset_gpu_particles();
            }
        } else {
            particles_.clear();
            particles_.set_rng_seed(save.meta.rng_seed);
            if (host_hooks && host_hooks->reset_gpu_particles) {
                host_hooks->reset_gpu_particles();
            }
            particles_.sync_from_ecs(world_);
        }
    }
    if (crowd_ != nullptr) {
        world_.each<ecs::NavAgentComponent>([&](ecs::Entity e, ecs::NavAgentComponent& navc) {
            navc.agent_handle = nav::kInvalidCrowdAgent;
            if (ai_) {
                ai_->set_agent_crowd_handle(e, nav::kInvalidCrowdAgent);
            }
        });
        if (ai_) {
            world_.each<ecs::AiAgentComponent>([&](ecs::Entity e, const ecs::AiAgentComponent&) {
                ai_->set_agent_crowd_handle(e, nav::kInvalidCrowdAgent);
            });
        }
        if (save.crowd.has_value()) {
            const nav::CrowdManager::SystemSnapshot csnap = from_save_crowd(*save.crowd, world_, entity_map_);
            crowd_->restore_snapshot(csnap, &world_);
            for (const auto& ag : csnap.agents) {
                if (!ag.entity.is_valid() || !world_.is_alive(ag.entity)) continue;
                if (auto* navc = world_.get<ecs::NavAgentComponent>(ag.entity)) {
                    navc->agent_handle = ag.handle;
                }
                if (ai_) {
                    ai_->set_agent_crowd_handle(ag.entity, ag.handle);
                }
            }
        } else {
            crowd_->clear();
        }
    }
    if (host_hooks && host_hooks->reset_gpu_cloth_and_atmosphere) {
        host_hooks->reset_gpu_cloth_and_atmosphere();
    }
    // Second-pass Rank 8 HandIK target_entity resolution & post-propagation procedural IK / retarget refresh
    // (all entities & propagated world transforms now exist!).
    if (anim_) {
        bool any_adv_anim = false;
        for (const scene::SaveEntitySnapshot& se : save.entities) {
            if (!se.skinned_mesh) continue;
            const ecs::Entity target = pid_to_entity(world_, entity_map_, se.id);
            if (!target.is_valid()) continue;
            if (anim_->has_entity_retargeter(target)) {
                any_adv_anim = true;
            }
            if (!se.skinned_mesh->advanced_anim) continue;
            const auto& adv = *se.skinned_mesh->advanced_anim;
            any_adv_anim = true;
            if (!adv.hand_iks.empty()) {
                std::vector<animation::HandIkConfig> hcfgs(adv.hand_iks.size());
                std::vector<animation::HandIkState> hsts(adv.hand_iks.size());
                for (size_t hi = 0u; hi < adv.hand_iks.size(); ++hi) {
                    from_save_hand(adv.hand_iks[hi], hcfgs[hi], hsts[hi], world_, entity_map_);
                }
                anim_->set_entity_hand_iks(target, hcfgs, hsts);
            }
            if (adv.motion_warper.has_value()) {
                if (auto* mw = anim_->get_motion_warper(target)) {
                    mw->restore_state(from_save_mw(*adv.motion_warper, world_, entity_map_));
                }
            }
        }
        if (any_adv_anim) {
            anim_->refresh_ik_and_skin_matrices(world_, 0.0f);
        }
    }
    if (config_.enable_cloth_hair) {
        sync_world_cloth_meshes();
    }
    if (anim_) {
        anim_->reclaim_orphaned_entities(world_);
        anim_->refresh_ik_and_skin_matrices(world_);
    }
    if (ai_) {
        ai_->perception().clear_pending_sounds();
        if (!save.ai_pending_sounds.empty()) {
            std::vector<ai::PerceptionSystem::PendingSoundSnapshot> psounds;
            psounds.reserve(save.ai_pending_sounds.size());
            for (const scene::SaveAiPendingSound& s : save.ai_pending_sounds) {
                psounds.push_back(ai::PerceptionSystem::PendingSoundSnapshot{
                    s.position, s.loudness, s.source_id, s.team_id, s.tag
                });
            }
            ai_->perception().restore_pending_sounds(
                psounds, [&](scene::EntityId pid) { return pid_to_entity(world_, entity_map_, pid); });
        }
        if (save.meta.ai_rng_state != 0ULL) {
            ai_->restore_rng_state(save.meta.rng_seed, save.meta.ai_rng_state);
        } else {
            ai_->set_rng_seed(save.meta.rng_seed);
        }
        ai_->reclaim_orphaned_entities(world_);
        wire_ai_and_audio_callbacks();
    }
    if (restored_any_extended_cc) {
        if (config_.auto_step_character_controllers) {
            sync_character_controllers_from_ecs();
        }
    } else {
        reset_character_controllers_state();
    }
    if (save.input_buffer.has_value()) {
        input_buffer_.restore_snapshot(from_save_input_buffer(*save.input_buffer));
    } else {
        input_buffer_.clear();
    }
    sync_raw_input_from_buffer();

    prefab_spawn_seq_ = save.meta.prefab_spawn_seq;
    clock_.restore_state(
        save.meta.sim_time,
        save.meta.fixed_tick,
        save.meta.fixed_dt,
        save.meta.time_scale,
        save.meta.render_frame,
        save.meta.clock_accumulator,
        save.meta.paused);
    rng_seed_ = save.meta.rng_seed;

    if (out_custom_bag) {
        *out_custom_bag = save.custom_bag;
    }
    if (gameplay_debugger_.is_enabled() && gameplay_debugger_.config().capture_save_load) [[unlikely]] {
        (void)record_gameplay_event_named(
            GameplayEventCategory::SaveLoad,
            "SimulationSession",
            "save_restored",
            std::format("tick={} scene={}", clock_.fixed_tick(), scene_doc_.name));
    }
    return restore_res;
}

Result<scene::SaveRestoreResult> SimulationSession::load_from_slot(
    const std::filesystem::path& path,
    scene::SaveCustomBag* out_custom_bag,
    const scene::SaveMigrationRegistry* migrators,
    std::optional<scene::SaveFormat> format_hint,
    const SaveRestoreHostHooks* host_hooks) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }
    auto loaded = scene::load_save_file(path, migrators, format_hint);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    return apply_save_data(*loaded, out_custom_bag, host_hooks);
}

Result<scene::SaveFallbackLoadResult> SimulationSession::load_from_slot_with_fallback(
    const std::filesystem::path& path,
    scene::SaveCustomBag* out_custom_bag,
    const scene::SaveMigrationRegistry* migrators,
    std::optional<scene::SaveFormat> format_hint,
    const SaveRestoreHostHooks* host_hooks) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }

    Error primary_err{};
    auto primary = scene::load_save_file(path, migrators, format_hint);
    if (primary) {
        auto applied = apply_save_data(*primary, out_custom_bag, host_hooks);
        if (applied) {
            return scene::SaveFallbackLoadResult{
                .data = std::move(*primary),
                .used_backup = false,
                .primary_error = {}
            };
        }
        primary_err = applied.error();
    } else {
        primary_err = primary.error();
        if (primary_err.code == ErrorCode::Unsupported) {
            return std::unexpected(primary_err);
        }
    }

    const std::filesystem::path bak_path = scene::save_backup_path(path);
    std::error_code ec;
    if (!std::filesystem::exists(bak_path, ec) || !std::filesystem::is_regular_file(bak_path, ec)) {
        return std::unexpected(primary_err);
    }

    auto backup = scene::load_save_file(bak_path, migrators, format_hint);
    if (!backup) {
        return std::unexpected(make_error(
            primary_err.code,
            "Primary save failed (" + primary_err.message +
                ") and backup '" + bak_path.string() + "' failed (" + backup.error().message + ")"));
    }

    auto applied_bak = apply_save_data(*backup, out_custom_bag, host_hooks);
    if (!applied_bak) {
        return std::unexpected(make_error(
            primary_err.code,
            "Primary save failed (" + primary_err.message +
                ") and backup '" + bak_path.string() + "' failed (" + applied_bak.error().message + ")"));
    }

    if (gameplay_debugger_.is_enabled() && gameplay_debugger_.config().capture_save_load) [[unlikely]] {
        (void)record_gameplay_event_named(
            GameplayEventCategory::SaveLoad,
            "SimulationSession",
            "save_backup_fallback",
            std::format("tick={} recovered_from_bak=true", clock_.fixed_tick()));
    }

    return scene::SaveFallbackLoadResult{
        .data = std::move(*backup),
        .used_backup = true,
        .primary_error = primary_err.message
    };
}

} // namespace stratum::runtime
