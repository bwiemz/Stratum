#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_migration.hpp"
#include "stratum/scene/world_partition.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace stratum::scene {

inline constexpr char kSaveMagic[4] = {'S', 'T', 'S', 'V'};
inline constexpr uint32_t kMinSaveVersion = 1u;
inline constexpr uint32_t kCurrentSaveVersion = 1u;
inline constexpr size_t kSaveHeaderBytes = 40u;
inline constexpr uint64_t kMaxSavePayloadBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kMaxSaveEntities = 1u << 20;
inline constexpr uint32_t kMaxSaveCustomEntries = 1u << 16;
inline constexpr uint32_t kMaxSaveStringBytes = 1u << 20;
inline constexpr uint32_t kMaxSaveBlobBytes = 16u << 20;
inline constexpr uint32_t kMaxSaveAnimLayers = 1024u;
inline constexpr uint32_t kMaxSaveAnimParams = 4096u;
inline constexpr uint32_t kMaxSaveAnimIks = 256u;
inline constexpr uint32_t kMaxSaveMorphTargets = 4096u;
inline constexpr uint32_t kMaxSaveVmVars = 1024u;
inline constexpr uint32_t kMaxSaveVmRegs = 64u;
inline constexpr uint32_t kMaxSaveVmStrings = 4096u;
inline constexpr uint32_t kMaxSavePhysicsManifolds = 1u << 18;
inline constexpr uint32_t kMaxSavePhysicsPairs = 1u << 18;
inline constexpr uint32_t kMaxSavePhysicsJoints = 65536u;
inline constexpr uint32_t kMaxSaveParticleEmitters = 4096u;
inline constexpr uint32_t kMaxSaveParticlesPerEmitter = 131072u;
inline constexpr uint32_t kMaxSaveRibbonPoints = 4096u;
inline constexpr uint32_t kMaxSaveCrowdAgents = 4096u;
inline constexpr uint32_t kMaxSaveCrowdWaypoints = 4096u;
inline constexpr uint32_t kMaxSavePendingEvents = 4096u;
inline constexpr uint32_t kMaxSavePluginStates = 256u;
inline constexpr uint32_t kMaxSaveStreamCells = 65536u;
inline constexpr uint32_t kMaxSaveBlackboardEntries = 1024u;
inline constexpr uint32_t kMaxSaveBtMemory = 1024u;
inline constexpr uint32_t kMaxSaveAiMemories = 256u;
inline constexpr uint32_t kMaxSaveSequenceCameras = 64u;
inline constexpr uint32_t kMaxSaveSequenceSubtitles = 64u;
inline constexpr uint32_t kMaxSaveSequenceParams = 1024u;
inline constexpr uint32_t kMaxSaveSequenceAnimBlends = 1024u;
inline constexpr uint32_t kMaxSaveClothVerts = 65536u;
inline constexpr uint32_t kMaxSaveClothConstraints = 262144u;
inline constexpr uint32_t kMaxSaveHairPoints = 65536u;
inline constexpr uint32_t kMaxSaveDestructibles = 4096u;
inline constexpr uint32_t kMaxSaveFractureChunks = 256u;
inline constexpr uint32_t kMaxSaveDebris = 4096u;
inline constexpr uint32_t kMaxSaveFoliageBends = 256u;
inline constexpr uint32_t kMaxSaveSurfaceRipples = 128u;
inline constexpr uint32_t kMaxSaveVfxGraphs = 64u;
inline constexpr uint32_t kMaxSaveVfxStages = 32u;

enum class SaveFormat : uint8_t {
    Binary = 0, // Compact binary `.stsave`
    Json = 1    // Human-inspectable `.stsave.json`
};

struct SaveHeader {
    char magic[4] = {'S', 'T', 'S', 'V'};
    uint32_t version = kCurrentSaveVersion;
    uint64_t scene_hash = 0;
    uint64_t payload_bytes = 0;
    uint64_t checksum_fnv1a64 = 0;
    uint64_t timestamp_unix = 0;

    constexpr bool operator==(const SaveHeader&) const = default;
};

using SaveCustomValue = std::variant<bool, int64_t, double, std::string, Vec3>;

// Extensible typed key-value bag for game-level persistent state (inventory, quests, score, HP, flags).
class SaveCustomBag {
public:
    void set_bool(std::string key, bool value);
    void set_int(std::string key, int64_t value);
    void set_double(std::string key, double value);
    void set_string(std::string key, std::string value);
    void set_vec3(std::string key, Vec3 value);
    void set(std::string key, SaveCustomValue value);

    [[nodiscard]] std::optional<bool> get_bool(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<int64_t> get_int(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<double> get_double(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<std::string_view> get_string(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<Vec3> get_vec3(std::string_view key) const noexcept;
    [[nodiscard]] const SaveCustomValue* find(std::string_view key) const noexcept;

    [[nodiscard]] bool contains(std::string_view key) const noexcept;
    bool erase(std::string_view key);
    void clear() noexcept { entries_.clear(); }
    [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] const std::map<std::string, SaveCustomValue, std::less<>>& entries() const noexcept {
        return entries_;
    }

    bool operator==(const SaveCustomBag&) const = default;

private:
    std::map<std::string, SaveCustomValue, std::less<>> entries_;
};

struct SaveTransformState {
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 scale{1.0f, 1.0f, 1.0f};

    constexpr bool operator==(const SaveTransformState&) const = default;
};

struct SaveRigidBodyState {
    ecs::BodyType type = ecs::BodyType::Dynamic;
    float mass = 1.0f;
    float restitution = 0.2f;
    float friction = 0.6f;
    float linear_damping = 0.05f;
    float angular_damping = 0.05f;
    Float3 linear_velocity{0.0f, 0.0f, 0.0f};
    Float3 angular_velocity{0.0f, 0.0f, 0.0f};
    bool sleeping = false;
    float sleep_timer = 0.0f;

    constexpr bool operator==(const SaveRigidBodyState&) const = default;
};

struct SaveColliderState {
    ecs::ShapeType shape = ecs::ShapeType::Box;
    Float3 half_extents{0.5f, 0.5f, 0.5f};
    float radius = 0.5f;
    float half_height = 0.5f;
    Float3 plane_normal{0.0f, 1.0f, 0.0f};
    float plane_offset = 0.0f;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 0xFFFFFFFFu;
    bool is_trigger = false;
    bool enable_ccd = false;

    constexpr bool operator==(const SaveColliderState&) const = default;
};

struct SaveCcTriggerOverlap {
    EntityId entity_id{};
    Float3 normal{0.0f, 1.0f, 0.0f};
    Float3 point{0.0f, 0.0f, 0.0f};

    constexpr bool operator==(const SaveCcTriggerOverlap&) const = default;
};

struct SaveCharacterControllerState {
    float radius = 0.35f;
    float half_height = 0.55f;
    float max_slope_deg = 45.0f;
    float step_height = 0.35f;
    float skin_width = 0.02f;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 0xFFFFFFFFu;
    Float3 velocity{0.0f, 0.0f, 0.0f};
    Float3 ground_normal{0.0f, 1.0f, 0.0f};
    bool grounded = false;
    bool hit_ceiling = false;
    bool hit_wall = false;
    bool stepped_up = false;

    // Extended lossless runtime state (stored in DET2 binary block + JSON)
    bool has_extended_cc_state = false;
    float controller_vy = 0.0f;
    float yaw = 0.0f;
    EntityId ground_entity_id{};
    Float3 last_ground_pos{0.0f, 0.0f, 0.0f};
    Quat last_ground_rot{Quat::identity()};
    bool has_last_ground_pose = false;
    std::vector<SaveCcTriggerOverlap> prev_triggers{};

    bool operator==(const SaveCharacterControllerState&) const = default;
};

struct SaveAnimSmParam {
    std::string name;
    uint8_t type = 0u; // 0=Bool, 1=Float, 2=Trigger
    bool bool_val = false;
    float float_val = 0.0f;
    bool trigger_pending = false;

    bool operator==(const SaveAnimSmParam&) const = default;
};

struct SaveAnimSmState {
    uint32_t current_state = 0u;
    float current_time = 0.0f;
    bool in_transition = false;
    uint32_t next_state = 0u;
    float next_time = 0.0f;
    float transition_duration = 0.0f;
    float transition_elapsed = 0.0f;
    std::vector<SaveAnimSmParam> params;

    bool operator==(const SaveAnimSmState&) const = default;
};

struct SaveAnimGraphLayerState {
    double time_sec = 0.0;
    double phase = 0.0;
    float weight = 1.0f;

    constexpr bool operator==(const SaveAnimGraphLayerState&) const = default;
};

struct SaveAnimGraphParamState {
    float float_val = 0.0f;
    int32_t int_val = 0;
    bool bool_val = false;
    bool trigger_pending = false;

    constexpr bool operator==(const SaveAnimGraphParamState&) const = default;
};

struct SaveAnimGraphTwoBoneIkState {
    Float3 target_pos{0.0f, 0.0f, 0.0f};
    Float3 pole_target{0.0f, 0.0f, 1.0f};
    bool has_pole_target = false;
    float weight = 1.0f;

    constexpr bool operator==(const SaveAnimGraphTwoBoneIkState&) const = default;
};

struct SaveAnimGraphFabrikIkState {
    Float3 target_pos{0.0f, 0.0f, 0.0f};
    float weight = 1.0f;

    constexpr bool operator==(const SaveAnimGraphFabrikIkState&) const = default;
};

struct SaveAnimGraphState {
    uint32_t current_state = 0u;
    uint32_t next_state = 0u;
    bool in_transition = false;
    double current_time_sec = 0.0;
    double current_phase = 0.0;
    double next_time_sec = 0.0;
    double next_phase = 0.0;
    double transition_elapsed = 0.0;
    double transition_duration = 0.0;
    std::vector<SaveAnimGraphLayerState> layers;
    std::vector<SaveAnimGraphParamState> params;
    std::vector<SaveAnimGraphTwoBoneIkState> two_bone_iks;
    std::vector<SaveAnimGraphFabrikIkState> fabrik_iks;

    bool operator==(const SaveAnimGraphState&) const = default;
};

struct SaveEntityTwoBoneIkState {
    uint32_t root_joint = 0u;
    uint32_t mid_joint = 0u;
    uint32_t end_joint = 0u;
    Float3 target_pos{0.0f, 0.0f, 0.0f};
    Float3 pole_target{0.0f, 0.0f, 1.0f};
    bool use_pole_target = true;
    float weight = 1.0f;
    float max_extension_ratio = 0.999f;

    constexpr bool operator==(const SaveEntityTwoBoneIkState&) const = default;
};

struct SaveEntityFabrikIkState {
    std::vector<uint32_t> chain_joints;
    Float3 target_pos{0.0f, 0.0f, 0.0f};
    float tolerance = 1e-4f;
    uint32_t max_iterations = 24u;
    float weight = 1.0f;
    std::vector<float> max_cone_angles_deg;
    float default_max_cone_angle_deg = 180.0f;

    bool operator==(const SaveEntityFabrikIkState&) const = default;
};

struct SaveMorphOverride {
    uint32_t target_index = 0u;
    float weight = 0.0f;

    constexpr bool operator==(const SaveMorphOverride&) const = default;
};

// Rank 8 Advanced Animation Save Schemas (DET2 bit 5 + JSON, strict bounds)
struct SavePoseTrs {
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 scale{1.0f, 1.0f, 1.0f};

    constexpr bool operator==(const SavePoseTrs&) const = default;
};

struct SaveJointVelocity {
    Float3 linear_vel{0.0f, 0.0f, 0.0f};
    Float3 angular_vel{0.0f, 0.0f, 0.0f};
    Float3 scale_vel{0.0f, 0.0f, 0.0f};

    constexpr bool operator==(const SaveJointVelocity&) const = default;
};

struct SaveInertializerJointOffset {
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 pos_vel{0.0f, 0.0f, 0.0f};
    Float3 rot_vec{0.0f, 0.0f, 0.0f};
    Float3 rot_vel{0.0f, 0.0f, 0.0f};
    Float3 scale{0.0f, 0.0f, 0.0f};
    Float3 scale_vel{0.0f, 0.0f, 0.0f};
    Float3 pos_x0{0.0f, 0.0f, 0.0f};
    Float3 pos_v0{0.0f, 0.0f, 0.0f};
    Float3 rot_x0{0.0f, 0.0f, 0.0f};
    Float3 rot_v0{0.0f, 0.0f, 0.0f};
    Float3 scale_x0{0.0f, 0.0f, 0.0f};
    Float3 scale_v0{0.0f, 0.0f, 0.0f};

    constexpr bool operator==(const SaveInertializerJointOffset&) const = default;
};

struct SaveInertializerState {
    bool enabled = false;
    uint8_t mode = 0u;
    float half_life_sec = 0.12f;
    float duration_sec = 0.25f;
    float elapsed_sec = 0.0f;
    bool active = false;
    bool has_prev_pose = false;
    float prev_dt = 1.0f / 60.0f;
    uint32_t cut_count = 0u;
    std::vector<SaveInertializerJointOffset> offsets;
    std::vector<SavePoseTrs> prev_output_pose;
    std::vector<SaveJointVelocity> prev_output_vel;

    bool operator==(const SaveInertializerState&) const = default;
};

struct SaveFootLockChannel {
    bool locked = false;
    bool prev_planted = false;
    Float3 locked_world_pos{0.0f, 0.0f, 0.0f};
    float lock_weight = 0.0f;
    float last_skate_m = 0.0f;

    constexpr bool operator==(const SaveFootLockChannel&) const = default;
};

struct SaveMotionMatcherState {
    bool enabled = true;
    float blend_weight = 1.0f;
    uint32_t current_clip_index = 0u;
    uint32_t current_db_frame_index = UINT32_MAX;
    float current_time_sec = 0.0f;
    bool current_looping = true;
    bool current_left_planted = false;
    bool current_right_planted = false;
    float time_since_last_search = 0.0f;
    float search_interval_sec = 0.10f;
    float continue_cost_bias = -0.15f;
    uint32_t required_tag_mask = 0u;
    uint32_t allowed_tag_mask = 0xFFFFFFFFu;
    Float3 desired_velocity_world{0.0f, 0.0f, 0.0f};
    Float3 desired_facing_world{0.0f, 0.0f, 1.0f};
    float weight_traj_pos = 1.5f;
    float weight_traj_dir = 1.0f;
    float weight_pose_pos = 0.75f;
    float weight_pose_vel = 0.75f;
    float weight_hip_vel = 1.0f;
    bool use_inertialization = true;
    float inertialize_half_life_sec = 0.12f;
    uint32_t total_searches = 0u;
    uint32_t total_cuts = 0u;
    float last_search_cost = 0.0f;
    float last_pruned_ratio = 0.0f;

    // Predictor state
    Float2 pred_vel_xz{0.0f, 0.0f};
    Float2 pred_acc_xz{0.0f, 0.0f};
    float pred_facing_yaw = 0.0f;
    float pred_yaw_vel = 0.0f;
    float pred_vel_half_life = 0.14f;
    float pred_facing_half_life = 0.10f;

    // FootLock config & state
    bool foot_lock_enabled = true;
    uint32_t fl_left_hip = UINT16_MAX;
    uint32_t fl_left_knee = UINT16_MAX;
    uint32_t fl_left_ankle = UINT16_MAX;
    uint32_t fl_right_hip = UINT16_MAX;
    uint32_t fl_right_knee = UINT16_MAX;
    uint32_t fl_right_ankle = UINT16_MAX;
    Float3 fl_left_pole{0.0f, 0.0f, 1.0f};
    Float3 fl_right_pole{0.0f, 0.0f, 1.0f};
    float fl_unlock_blend_sec = 0.10f;
    float fl_max_stretch_m = 0.45f;
    SaveFootLockChannel fl_left{};
    SaveFootLockChannel fl_right{};
    float fl_max_skate_m = 0.0f;
    uint32_t fl_engagements = 0u;

    constexpr bool operator==(const SaveMotionMatcherState&) const = default;
};

struct SaveFootPlacementState {
    // Config
    bool enabled = false;
    uint32_t pelvis_joint = UINT16_MAX;
    uint32_t left_hip_joint = UINT16_MAX;
    uint32_t left_knee_joint = UINT16_MAX;
    uint32_t left_ankle_joint = UINT16_MAX;
    uint32_t right_hip_joint = UINT16_MAX;
    uint32_t right_knee_joint = UINT16_MAX;
    uint32_t right_ankle_joint = UINT16_MAX;
    Float3 left_knee_pole_local{0.0f, 0.0f, 1.0f};
    Float3 right_knee_pole_local{0.0f, 0.0f, 1.0f};
    float foot_height_offset = 0.05f;
    float ray_start_height = 0.65f;
    float ray_length = 1.45f;
    float max_step_up = 0.45f;
    float max_step_down = 0.45f;
    float pelvis_half_life_sec = 0.07f;
    float foot_offset_half_life_sec = 0.04f;
    float ankle_align_half_life_sec = 0.05f;
    float max_ankle_pitch_deg = 35.0f;
    float max_ankle_roll_deg = 25.0f;
    float weight = 1.0f;

    // Live spring state
    float pelvis_offset_y = 0.0f;
    float pelvis_offset_vel_y = 0.0f;
    float left_foot_offset_y = 0.0f;
    float left_foot_vel_y = 0.0f;
    float right_foot_offset_y = 0.0f;
    float right_foot_vel_y = 0.0f;
    Float3 left_ground_normal{0.0f, 1.0f, 0.0f};
    Float3 right_ground_normal{0.0f, 1.0f, 0.0f};
    float left_ankle_pitch_rad = 0.0f;
    float left_ankle_pitch_vel = 0.0f;
    float left_ankle_roll_rad = 0.0f;
    float left_ankle_roll_vel = 0.0f;
    float right_ankle_pitch_rad = 0.0f;
    float right_ankle_pitch_vel = 0.0f;
    float right_ankle_roll_rad = 0.0f;
    float right_ankle_roll_vel = 0.0f;
    bool left_grounded = false;
    bool right_grounded = false;

    constexpr bool operator==(const SaveFootPlacementState&) const = default;
};

struct SaveAimIkEntry {
    bool enabled = false;
    std::vector<uint32_t> chain_joints;
    std::vector<float> bone_weights;
    Float3 local_aim_axis{0.0f, 0.0f, 1.0f};
    Float3 local_up_axis{0.0f, 1.0f, 0.0f};
    Float3 target_world_pos{0.0f, 0.0f, 0.0f};
    float max_yaw_deg = 75.0f;
    float max_pitch_deg = 45.0f;
    float deadzone_deg = 2.0f;
    float behind_fade_start_deg = 135.0f;
    float behind_fade_end_deg = 175.0f;
    float half_life_sec = 0.08f;
    float weight = 1.0f;

    // Live spring state
    float current_yaw_rad = 0.0f;
    float yaw_vel_rad = 0.0f;
    float current_pitch_rad = 0.0f;
    float pitch_vel_rad = 0.0f;
    float effective_weight = 0.0f;

    bool operator==(const SaveAimIkEntry&) const = default;
};

struct SaveHandIkEntry {
    bool enabled = false;
    uint32_t shoulder_joint = UINT16_MAX;
    uint32_t elbow_joint = UINT16_MAX;
    uint32_t wrist_joint = UINT16_MAX;
    uint32_t clavicle_joint = UINT16_MAX;
    Float3 target_world_pos{0.0f, 0.0f, 0.0f};
    Quat target_world_rot{Quat::identity()};
    bool align_wrist_rotation = true;
    Float3 elbow_pole_local{0.0f, -0.35f, -1.0f};
    EntityId target_entity_id{};
    Float3 target_socket_local_pos{0.0f, 0.0f, 0.0f};
    Quat target_socket_local_rot{Quat::identity()};
    float max_reach_ratio = 0.985f;
    float engage_blend_sec = 0.14f;
    float release_blend_sec = 0.14f;
    bool engage = false;
    float weight = 1.0f;

    // Live state
    float blend_alpha = 0.0f;
    Float3 last_resolved_world_pos{0.0f, 0.0f, 0.0f};
    Quat last_resolved_world_rot{Quat::identity()};
    float last_final_error = 0.0f;
    bool clamped = false;

    constexpr bool operator==(const SaveHandIkEntry&) const = default;
};

struct SaveControlRigSpringState {
    uint32_t node_id = 0u;
    bool initialized = false;
    Float3 tip_pos{0.0f, 0.0f, 0.0f};
    Float3 tip_vel{0.0f, 0.0f, 0.0f};
    Float3 last_anchor_pos{0.0f, 0.0f, 0.0f};
    uint64_t accum_ticks = 0ULL;
    uint64_t step_count = 0ULL;

    constexpr bool operator==(const SaveControlRigSpringState&) const = default;
};

struct SaveControlRigAimState {
    uint32_t node_id = 0u;
    bool initialized = false;
    float current_yaw_rad = 0.0f;
    float current_pitch_rad = 0.0f;

    constexpr bool operator==(const SaveControlRigAimState&) const = default;
};

struct SaveControlRigOverride {
    uint32_t node_id = 0u;
    bool has_target_pos = false;
    Float3 target_pos{0.0f, 0.0f, 0.0f};
    bool has_pole_vector = false;
    Float3 pole_vector{0.0f, 0.0f, 1.0f};
    bool has_weight = false;
    float weight = 1.0f;
    bool has_floor_height = false;
    float floor_height = 0.0f;

    constexpr bool operator==(const SaveControlRigOverride&) const = default;
};

struct SaveControlRigState {
    uint64_t graph_hash = 0ULL;
    bool enabled = true;
    std::vector<SaveControlRigSpringState> springs{};
    std::vector<SaveControlRigAimState> aims{};
    std::vector<SaveControlRigOverride> overrides{};

    bool operator==(const SaveControlRigState&) const = default;
};

struct SaveMotionWarpTarget {
    std::string name;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    EntityId follow_entity_id{};
    Float3 local_offset{0.0f, 0.0f, 0.0f};
    Quat local_rot_offset{Quat::identity()};
    bool offset_in_target_space = false;
    bool use_approach_offset = false;
    float approach_distance = 0.0f;
    bool has_facing_pos = false;
    Float3 facing_pos{0.0f, 0.0f, 0.0f};
    bool has_hand_ik_anchor = false;
    Float3 hand_ik_world_pos{0.0f, 0.0f, 0.0f};
    bool active = true;

    bool operator==(const SaveMotionWarpTarget&) const = default;
};

struct SaveMotionWarpState {
    uint64_t track_hash = 0ULL;
    bool enabled = true;
    bool active = false;
    bool auto_warp_root_motion = false;
    uint32_t active_window_index = UINT32_MAX;
    float current_time_sec = 0.0f;
    float prev_time_sec = 0.0f;
    uint32_t ticks_in_window = 0u;
    uint32_t completed_warps = 0u;
    uint32_t obstructed_warps = 0u;
    uint8_t last_status = 0u;
    uint8_t last_collision_status = 0u;
    Float3 window_start_pos{0.0f, 0.0f, 0.0f};
    Quat window_start_rot{Quat::identity()};
    Float3 last_resolved_target_pos{0.0f, 0.0f, 0.0f};
    Quat last_resolved_target_rot{Quat::identity()};
    Float3 last_warped_delta_pos{0.0f, 0.0f, 0.0f};
    Quat last_warped_delta_rot{Quat::identity()};
    Float3 accumulated_warp_offset{0.0f, 0.0f, 0.0f};
    bool has_last_hand_ik = false;
    Float3 last_hand_ik_world_pos{0.0f, 0.0f, 0.0f};
    std::vector<SaveMotionWarpTarget> targets{};

    bool operator==(const SaveMotionWarpState&) const = default;
};

struct SaveAdvancedAnimState {
    std::optional<SaveMotionMatcherState> motion_matcher{};
    std::optional<SaveInertializerState> inertializer{};
    std::optional<SaveFootPlacementState> foot_placement{};
    std::vector<SaveAimIkEntry> aim_iks{};
    std::vector<SaveHandIkEntry> hand_iks{};

    // Optional AnimGraph-owned Rank 8 states
    std::optional<SaveMotionMatcherState> graph_motion_matcher{};
    std::optional<SaveInertializerState> graph_inertializer{};
    std::optional<SaveFootPlacementState> graph_foot_placement{};
    std::vector<SaveAimIkEntry> graph_aim_iks{};
    std::vector<SaveHandIkEntry> graph_hand_iks{};

    // Optional P2 Rank 13 Control Rig deterministic runtime state (DET2 bit 10 + JSON)
    std::optional<SaveControlRigState> control_rig{};

    // Optional P2 Rank 14 Motion Warping deterministic runtime state (DET2 bit 11 + JSON)
    std::optional<SaveMotionWarpState> motion_warper{};

    bool operator==(const SaveAdvancedAnimState&) const = default;
};

struct SaveAnimLayerState {
    uint32_t layer_index = 0;
    uint32_t clip_index = 0;
    float time_sec = 0.0f;
    float speed = 1.0f;
    float weight = 1.0f;
    bool playing = true;
    bool looping = true;
    float param_1d = 0.0f;
    Float2 param_2d{0.0f, 0.0f};
    float blend_phase = 0.0f;
    std::optional<SaveAnimSmState> state_machine{};

    bool operator==(const SaveAnimLayerState&) const = default;
};

struct SaveSkinnedState {
    uint64_t skeleton_asset_id = 0;
    uint32_t active_clip_index = 0;
    float time_sec = 0.0f;
    float speed = 1.0f;
    bool playing = true;
    bool looping = true;
    std::vector<SaveAnimLayerState> layers{};

    // Extended lossless animation state (stored in DET2 binary block + JSON)
    std::optional<SaveAnimGraphState> anim_graph{};
    std::optional<SaveAnimSmState> state_machine{};
    bool use_state_machine = false;
    std::vector<float> morph_weights{};
    std::vector<SaveMorphOverride> morph_overrides{};
    bool has_root_motion_state = false;
    Float3 last_root_motion_pos{0.0f, 0.0f, 0.0f};
    Quat last_root_motion_rot{Quat::identity()};
    Float3 pending_root_motion_pos{0.0f, 0.0f, 0.0f};
    Quat pending_root_motion_rot{Quat::identity()};
    std::vector<SaveEntityTwoBoneIkState> two_bone_iks{};
    std::vector<SaveEntityFabrikIkState> fabrik_iks{};
    std::optional<SaveAdvancedAnimState> advanced_anim{};

    bool operator==(const SaveSkinnedState&) const = default;
};

struct SaveAudioState {
    uint64_t clip_id = 0;
    float volume = 1.0f;
    float pitch = 1.0f;
    float min_distance = 1.0f;
    float max_distance = 50.0f;
    bool looping = false;
    bool spatial = true;
    bool playing = false;
    bool streamed = false;

    // Extended lossless playback cursor (stored in DET2 binary block + JSON)
    bool has_extended_audio_state = false;
    double playhead_frame = 0.0;
    bool logical_active = false;

    constexpr bool operator==(const SaveAudioState&) const = default;
};

struct SaveParticleEmitterState {
    uint32_t seed = 1337u;
    uint32_t max_particles = 256u;
    float spawn_rate = 24.0f;
    uint32_t burst_count = 0u;
    float burst_interval = 0.0f;
    bool looping = true;
    bool enabled = true;

    constexpr bool operator==(const SaveParticleEmitterState&) const = default;
};

struct SaveNavAgentState {
    float radius = 0.35f;
    float height = 1.8f;
    float max_speed = 3.5f;
    float max_acceleration = 14.0f;
    Float3 target{0.0f, 0.0f, 0.0f};
    bool has_target = false;
    bool enabled = true;

    constexpr bool operator==(const SaveNavAgentState&) const = default;
};

struct SaveScriptVmVar {
    uint64_t name_hash = 0;
    uint16_t reg_idx = 0;
    float value = 0.0f;

    constexpr bool operator==(const SaveScriptVmVar&) const = default;
};

struct SaveScriptState {
    uint64_t script_id = 0;
    std::string script_uri;
    bool is_native_module = false;
    bool enabled = true;
    bool vm_initialized = false;
    std::vector<SaveScriptVmVar> vm_vars;
    std::vector<float> vm_registers;
    std::vector<uint8_t> native_state;

    // Extended lossless VM state (stored in DET2 binary block + JSON)
    bool has_extended_vm_state = false;
    std::vector<EntityId> vm_entity_regs{};
    std::vector<uint32_t> vm_string_regs{};
    std::vector<std::string> vm_dynamic_strings{};
    EntityId last_event_entity{};
    float last_event_float = 0.0f;
    uint32_t last_event_str_idx = UINT32_MAX;
    uint32_t paused_pc = UINT32_MAX;
    uint32_t paused_node_id = 0u;
    bool is_paused = false;

    bool operator==(const SaveScriptState&) const = default;
};

struct SaveBlackboardEntry {
    std::string key;
    uint8_t value_type = 0; // 0=None, 1=Bool, 2=Int, 3=Float, 4=Vec3, 5=EntityId, 6=String
    bool bool_val = false;
    int32_t int_val = 0;
    float float_val = 0.0f;
    Float3 vec3_val{0.0f, 0.0f, 0.0f};
    EntityId entity_val{};
    std::string string_val;
    bool dirty = false;

    bool operator==(const SaveBlackboardEntry&) const = default;
};

struct SaveBtNodeMemory {
    uint32_t node_id = 0;
    uint32_t active_child = 0;
    uint32_t repeat_done = 0;
    float elapsed_sec = 0.0f;
    float cooldown_remaining = 0.0f;
    uint8_t last_status = 0;
    bool started = false;

    constexpr bool operator==(const SaveBtNodeMemory&) const = default;
};

struct SavePerceivedStimulus {
    EntityId target_id{};
    Float3 last_known_pos{0.0f, 0.0f, 0.0f};
    uint8_t kind = 0; // 0=Sight, 1=Hearing
    float strength = 0.0f;
    float threat_multiplier = 1.0f;
    float threat_score = 0.0f;
    float age_sec = 0.0f;
    bool currently_sensed = false;

    constexpr bool operator==(const SavePerceivedStimulus&) const = default;
};

struct SaveAiAgentState {
    uint64_t bt_asset_id = 0;
    float sight_range = 16.0f;
    float fov_deg = 110.0f;
    float eye_height = 1.4f;
    float hearing_range = 18.0f;
    float hearing_threshold = 0.2f;
    float memory_duration_sec = 6.0f;
    uint32_t los_collision_mask = 1u;
    uint32_t team_id = 1u;
    Float3 patrol_a{0.0f, 0.0f, 0.0f};
    Float3 patrol_b{0.0f, 0.0f, 0.0f};
    bool has_patrol = false;
    bool enabled = true;
    std::vector<SaveBlackboardEntry> blackboard;
    std::vector<SaveBtNodeMemory> bt_memory;
    std::vector<SavePerceivedStimulus> memories;
    bool has_facing = false;
    Float3 facing{0.0f, 0.0f, 1.0f};

    bool operator==(const SaveAiAgentState&) const = default;
};

struct SaveClothBonePin {
    uint32_t vertex_index = 0u;
    uint32_t bone_index = 0u;
    Float3 local_offset{0.0f, 0.0f, 0.0f};

    bool operator==(const SaveClothBonePin&) const = default;
};

struct SaveClothState {
    uint32_t cols = 12u;
    uint32_t rows = 16u;
    float width = 1.2f;
    float height = 1.8f;
    float bottom_width = 1.2f;
    uint8_t pin_mode = 0u;
    bool use_gpu_compute = true;
    bool visible = true;
    bool cast_shadows = true;
    bool enabled = true;
    float sim_time = 0.0f;
    uint64_t step_count = 0u;
    uint32_t torn_edge_count = 0u;
    uint32_t torn_triangle_count = 0u;
    std::vector<Float3> positions;
    std::vector<Float3> prev_positions;
    std::vector<Float3> velocities;
    std::vector<float> inv_masses;
    std::vector<uint8_t> stretch_active;
    std::vector<uint8_t> bend_active;
    std::vector<uint8_t> tri_torn;
    std::vector<SaveClothBonePin> bone_pins;

    bool operator==(const SaveClothState&) const = default;
};

struct SaveHairState {
    uint32_t guide_strand_count = 48u;
    uint32_t points_per_strand = 10u;
    uint32_t child_strands_per_guide = 4u;
    uint32_t spline_subdivisions = 2u;
    float strand_length = 0.58f;
    bool use_gpu_compute = true;
    bool visible = true;
    bool cast_shadows = true;
    bool enabled = true;
    float sim_time = 0.0f;
    uint64_t step_count = 0u;
    std::vector<Float3> positions;
    std::vector<Float3> prev_positions;
    std::vector<Float3> prev_frame_positions;
    std::vector<Float3> velocities;

    bool operator==(const SaveHairState&) const = default;
};

struct SavePhysicsContactPoint {
    Float3 position{0.0f, 0.0f, 0.0f};
    uint32_t feature_id = 0;
    float normal_impulse = 0.0f;
    float tangent_impulse_0 = 0.0f;
    float tangent_impulse_1 = 0.0f;

    constexpr bool operator==(const SavePhysicsContactPoint&) const = default;
};

struct SavePhysicsManifold {
    EntityId entity_a{};
    EntityId entity_b{};
    Float3 normal{0.0f, 1.0f, 0.0f};
    Float3 t1{1.0f, 0.0f, 0.0f};
    Float3 t2{0.0f, 0.0f, 1.0f};
    uint32_t point_count = 0;
    std::array<SavePhysicsContactPoint, 4> points{};

    constexpr bool operator==(const SavePhysicsManifold&) const = default;
};

struct SaveEntitySnapshot {
    EntityId id{};
    std::string name;
    EntityId parent_id{};
    bool spawned_dynamically = false;
    bool has_mesh_renderer = false;
    uint64_t mesh_asset_id = 0;
    bool visible = true;
    bool cast_shadows = true;
    std::optional<SaveTransformState> transform;
    std::optional<SaveRigidBodyState> rigid_body;
    std::optional<SaveColliderState> collider;
    std::optional<SaveCharacterControllerState> character_controller;
    std::optional<SaveSkinnedState> skinned_mesh;
    std::optional<SaveAudioState> audio_source;
    std::optional<SaveParticleEmitterState> particle_emitter;
    std::optional<SaveNavAgentState> nav_agent;
    std::optional<SaveScriptState> script;
    std::optional<SaveAiAgentState> ai_agent;
    std::optional<SaveClothState> cloth;
    std::optional<SaveHairState> hair;

    bool operator==(const SaveEntitySnapshot&) const = default;
};

struct SaveSequenceCameraBackup {
    std::string name;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 scale{1.0f, 1.0f, 1.0f};
    float fov_y_deg = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    bool primary = false;

    bool operator==(const SaveSequenceCameraBackup&) const = default;
};

struct SaveSequenceSubtitle {
    float start_sec = 0.0f;
    float end_sec = 0.0f;
    std::string speaker;
    std::string text;
    Float4 color{1.0f, 1.0f, 1.0f, 1.0f};

    bool operator==(const SaveSequenceSubtitle&) const = default;
};

struct SaveSequenceMaterialParam {
    std::string target_entity;
    std::string param_name;
    uint8_t value_kind = 0u;
    Float4 value{0.0f, 0.0f, 0.0f, 1.0f};

    bool operator==(const SaveSequenceMaterialParam&) const = default;
};

struct SaveSequenceAnimBlend {
    std::string target_entity;
    uint32_t clip_index = 0u;
    bool has_clip = false;
    float clip_time_sec = -1.0f;
    uint32_t layer_index = 0u;
    float layer_weight = 1.0f;
    std::string param_name;
    float param_value = 0.0f;
    bool has_param = false;
    uint32_t morph_index = 0u;
    float morph_weight = 0.0f;
    bool has_morph = false;

    bool operator==(const SaveSequenceAnimBlend&) const = default;
};

struct SaveSequenceState {
    std::string sequence_uri;
    std::string sequence_name;
    float time_sec = 0.0f;
    float playback_rate = 1.0f;
    bool playing = false;
    bool paused = false;
    bool loop = false;
    bool start_cues_fired = false;
    bool camera_overridden = false;
    bool camera_restored = false;
    uint32_t cues_fired_total = 0u;
    std::vector<SaveSequenceCameraBackup> camera_backups;

    // Rank 12 v2 cinematic state (persisted in DET2 v2 binary block + JSON, 100% v1 backward compatible)
    uint32_t schema_version = 1u;
    bool has_cinematic_post = false;
    float post_exposure = 1.0f;
    float post_dof_focus_dist = 10.0f;
    float post_dof_aperture = 0.0f;
    float post_dof_focal_length = 50.0f;
    float post_bloom_intensity = -1.0f;
    float post_letterbox_aspect = 0.0f;
    Float4 post_fade_rgba{0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<SaveSequenceSubtitle> active_subtitles;
    std::vector<SaveSequenceMaterialParam> active_material_params;
    std::vector<SaveSequenceAnimBlend> active_anim_blends;

    [[nodiscard]] bool has_v2_state() const noexcept {
        return schema_version >= 2u || has_cinematic_post ||
               !active_subtitles.empty() ||
               !active_material_params.empty() ||
               !active_anim_blends.empty();
    }

    bool operator==(const SaveSequenceState&) const = default;
};

struct SavePhysicsActivePair {
    EntityId entity_a{};
    EntityId entity_b{};
    Float3 normal{0.0f, 1.0f, 0.0f};
    Float3 point{0.0f, 0.0f, 0.0f};
    float impulse = 0.0f;
    bool is_trigger = false;

    constexpr bool operator==(const SavePhysicsActivePair&) const = default;
};

struct SavePhysicsJoint {
    uint8_t type = 0u;
    EntityId entity_a{};
    EntityId entity_b{};
    Float3 local_anchor_a{0.0f, 0.0f, 0.0f};
    Float3 local_anchor_b{0.0f, 0.0f, 0.0f};
    Float3 local_axis_a{0.0f, 1.0f, 0.0f};
    Float3 local_axis_b{0.0f, 1.0f, 0.0f};
    Quat reference_rotation{Quat::identity()};
    bool use_current_relative_rotation = false;
    float desc_rest_length = -1.0f;
    float min_distance = 0.0f;
    float max_distance = 0.0f;
    bool enable_limits = false;
    float lower_limit = 0.0f;
    float upper_limit = 0.0f;
    bool enable_motor = false;
    float motor_target_velocity = 0.0f;
    float max_motor_force = 0.0f;
    float compliance = 0.0f;
    float damping = 0.0f;
    float break_force = 0.0f;
    bool collide_connected = false;
    Quat q_ref{Quat::identity()};
    float rest_length = 0.0f;
    bool broken = false;
    std::array<float, 3> lambda_lin{0.0f, 0.0f, 0.0f};
    std::array<float, 3> lambda_ang{0.0f, 0.0f, 0.0f};
    float lambda_limit = 0.0f;
    float lambda_motor = 0.0f;

    constexpr bool operator==(const SavePhysicsJoint&) const = default;
};

struct SaveParticleRecord {
    Float4 pos_age{0.0f, 0.0f, 0.0f, 0.0f};
    Float4 vel_lifetime{0.0f, 0.0f, 0.0f, 0.0f};
    Float4 color{1.0f, 1.0f, 1.0f, 0.0f};
    Float4 size_rot_ang_flags{0.0f, 0.0f, 0.0f, 0.0f};

    constexpr bool operator==(const SaveParticleRecord&) const = default;
};

struct SaveParticleBurst {
    uint32_t count = 0u;
    bool has_override_pos = false;
    Float3 override_pos{0.0f, 0.0f, 0.0f};

    constexpr bool operator==(const SaveParticleBurst&) const = default;
};

struct SaveParticleRibbonPoint {
    Float3 position{0.0f, 0.0f, 0.0f};
    float age = 0.0f;
    float max_age = 0.65f;

    constexpr bool operator==(const SaveParticleRibbonPoint&) const = default;
};

struct SaveParticleEmitterRuntime {
    EntityId entity_id{};
    std::string entity_name;
    uint32_t parent_cap = 0u;
    uint32_t sub_slots = 0u;
    uint32_t ring_cursor = 0u;
    uint32_t tick_index = 0u;
    float spawn_accum = 0.0f;
    float burst_timer = 0.0f;
    bool initial_burst_done = false;
    uint64_t total_spawned = 0ULL;
    uint64_t sub_emits = 0ULL;
    uint32_t alive_count = 0u;
    std::vector<SaveParticleRecord> particles;
    std::vector<SaveParticleBurst> pending_bursts;
    std::vector<SaveParticleRibbonPoint> ribbon_points;

    bool operator==(const SaveParticleEmitterRuntime&) const = default;
};

struct SaveParticleEntityBurst {
    EntityId entity_id{};
    SaveParticleBurst burst{};

    constexpr bool operator==(const SaveParticleEntityBurst&) const = default;
};

struct SaveParticleNameBurst {
    std::string entity_name;
    SaveParticleBurst burst{};

    bool operator==(const SaveParticleNameBurst&) const = default;
};

struct SaveVfxMeshParticleState {
    Quat rotation{Quat::identity()};
    Float3 angular_vel{0.0f, 0.0f, 0.0f};
    float scale = 0.2f;

    constexpr bool operator==(const SaveVfxMeshParticleState&) const = default;
};

struct SaveVfxPendingBurst {
    uint32_t count = 0u;
    uint32_t depth = 0u;
    bool has_override_pos = false;
    Float3 override_pos{0.0f, 0.0f, 0.0f};
    bool has_inherited_vel = false;
    Float3 inherited_vel{0.0f, 0.0f, 0.0f};
    float speed_scale = 1.0f;

    constexpr bool operator==(const SaveVfxPendingBurst&) const = default;
};

struct SaveVfxStageOverride {
    bool has_spawn_rate_scale = false;
    float spawn_rate_scale = 1.0f;
    bool has_curl_strength = false;
    float curl_strength = 0.0f;
    bool has_soft_fade_dist = false;
    float soft_fade_dist = 0.0f;
    bool has_sub_emitters_enabled = false;
    bool sub_emitters_enabled = true;

    constexpr bool operator==(const SaveVfxStageOverride&) const = default;
};

struct SaveVfxStageRuntime {
    SaveVfxStageOverride live_override{};
    uint32_t ring_cursor = 0u;
    uint32_t tick_index = 0u;
    float elapsed_sec = 0.0f;
    float spawn_accum = 0.0f;
    float uv_scroll_offset = 0.0f;
    uint64_t total_spawned = 0ULL;
    uint64_t collision_count = 0ULL;
    uint64_t sub_emit_count = 0ULL;
    uint32_t alive_count = 0u;
    uint32_t fired_burst_mask = 0u;
    uint32_t texture_bindless_id = 0u;
    uint64_t mesh_asset_id = 0ULL;
    std::vector<SaveParticleRecord> particles;
    std::vector<uint32_t> particle_depths;
    std::vector<SaveVfxMeshParticleState> mesh_states;
    std::vector<SaveVfxPendingBurst> pending_bursts;
    std::vector<SaveParticleRibbonPoint> ribbon_points;

    bool operator==(const SaveVfxStageRuntime&) const = default;
};

struct SaveVfxGraphBinding {
    EntityId entity_id{};
    std::string entity_name;
    std::string source_uri;
    std::string asset_json;
    Float3 origin_pos{0.0f, 0.0f, 0.0f};
    Quat origin_rot{Quat::identity()};
    float elapsed_sec = 0.0f;
    uint32_t reload_generation = 0u;
    uint32_t failed_reload_count = 0u;
    std::string last_reload_error;
    bool initialized = false;
    std::vector<SaveVfxStageRuntime> stages;

    bool operator==(const SaveVfxGraphBinding&) const = default;
};

struct SaveParticleSystemState {
    uint64_t session_rng_seed = 0ULL;
    std::vector<SaveParticleEmitterRuntime> emitters;
    std::vector<SaveParticleEntityBurst> pre_sync_entity_bursts;
    std::vector<SaveParticleNameBurst> pre_sync_name_bursts;
    // P2 Rank 18 data-driven .stvfx multi-stage graph snapshots (DET2 feature bit 3 + JSON)
    std::vector<SaveVfxGraphBinding> vfx_graphs{};

    bool operator==(const SaveParticleSystemState&) const = default;
};

struct SaveCrowdWaypoint {
    Float3 position{0.0f, 0.0f, 0.0f};
    uint64_t poly_ref = UINT64_MAX;
    uint8_t off_mesh_flags = 0u;

    constexpr bool operator==(const SaveCrowdWaypoint&) const = default;
};

struct SaveCrowdAgent {
    uint32_t handle = UINT32_MAX;
    EntityId entity_id{};
    std::string entity_name;
    float radius = 0.35f;
    float height = 1.8f;
    float max_speed = 3.5f;
    float max_acceleration = 14.0f;
    float avoidance_horizon = 2.2f;
    float separation_weight = 2.5f;
    float arrival_tolerance = 0.25f;
    bool auto_replan = true;
    uint32_t include_flags = 0xFFFFFFFFu;
    uint32_t exclude_flags = 0u;
    Float3 search_extents{4.0f, 4.0f, 4.0f};
    bool allow_off_mesh_links = true;
    bool allow_partial_path = false;
    uint32_t max_nodes_expanded = 65536u;
    uint8_t state = 0u;
    Float3 position{0.0f, 0.0f, 0.0f};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    Float3 desired_velocity{0.0f, 0.0f, 0.0f};
    Float3 target{0.0f, 0.0f, 0.0f};
    bool has_target = false;
    uint64_t current_poly = UINT64_MAX;
    std::vector<SaveCrowdWaypoint> waypoints;
    std::vector<uint64_t> poly_corridor;
    float path_total_length = 0.0f;
    bool path_partial = false;
    bool path_valid = false;
    uint32_t waypoint_index = 0u;
    uint64_t last_nav_version = 0ULL;
    uint32_t replan_count = 0u;

    bool operator==(const SaveCrowdAgent&) const = default;
};

struct SaveCrowdState {
    uint32_t max_agents = 128u;
    std::vector<SaveCrowdAgent> agents;

    bool operator==(const SaveCrowdState&) const = default;
};

struct SaveInputBufferState {
    float buffer_window_sec = 0.0f;
    uint32_t held_actions = 0u;
    uint32_t pending_pressed = 0u;
    uint32_t pending_released = 0u;
    uint32_t step_just_pressed = 0u;
    uint32_t step_just_released = 0u;
    uint32_t buffered_press_active = 0u;
    std::vector<float> buffered_press_ttl;
    std::vector<float> axes;
    Float2 mouse_pos{0.0f, 0.0f};
    uint8_t held_mouse = 0u;
    uint8_t pending_mouse_pressed = 0u;
    uint8_t pending_mouse_released = 0u;
    uint8_t step_mouse_pressed = 0u;
    uint8_t step_mouse_released = 0u;
    std::vector<uint16_t> held_keys;
    std::vector<uint16_t> pending_key_pressed;
    std::vector<uint16_t> pending_key_released;
    std::vector<uint16_t> step_key_pressed;
    std::vector<uint16_t> step_key_released;
    uint8_t key_mods = 0u;
    std::string pending_text_input;
    std::string step_text_input;

    bool operator==(const SaveInputBufferState&) const = default;
};

struct SaveAiPendingSound {
    Float3 position{0.0f, 0.0f, 0.0f};
    float loudness = 0.0f;
    EntityId source_id{};
    std::string tag;
    uint32_t team_id = 0u;

    bool operator==(const SaveAiPendingSound&) const = default;
};

struct SaveScriptPendingEvent {
    std::string event_name;
    EntityId source_id{};
    float float_arg = 0.0f;
    std::string string_arg;

    bool operator==(const SaveScriptPendingEvent&) const = default;
};

struct SavePluginState {
    std::string plugin_name;
    std::vector<uint8_t> data;

    bool operator==(const SavePluginState&) const = default;
};

// P2 Rank 17: Destruction & Environmental Interaction deterministic save snapshots (DET2 bit 2 + JSON)
struct SaveDestructibleState {
    EntityId source_entity_id{};
    Float3 anchor_pos{0.0f, 0.0f, 0.0f};
    Quat anchor_rot{Quat::identity()};
    float health = 100.0f;
    float max_health = 100.0f;
    float fracture_threshold = 35.0f;
    float blast_impulse_scale = 1.0f;
    float total_mass = 80.0f;
    float breach_fraction = 0.25f;
    uint32_t material_tag = 0u;
    uint32_t net_id = 0u;
    uint64_t debris_mesh_asset_id = 0ULL;
    Float4 debris_color{0.78f, 0.44f, 0.20f, 1.0f};
    float debris_metallic = 0.30f;
    float debris_roughness = 0.50f;
    uint32_t debris_collision_layer = 16u;
    uint32_t debris_collision_mask = 17u;
    uint32_t nav_obstacle_handle = UINT32_MAX;
    Float3 nav_bounds_min{0.0f, 0.0f, 0.0f};
    Float3 nav_bounds_max{0.0f, 0.0f, 0.0f};
    bool nav_breached = false;
    bool intact_mesh_hidden = false;
    Float3 pattern_half_extents{0.5f, 0.5f, 0.5f};
    uint64_t pattern_seed = 0ULL;
    bool pattern_anchor_bottom = true;
    uint32_t chunk_count = 0u;
    std::vector<float> chunk_health;
    std::vector<uint8_t> chunk_broken;
    std::vector<EntityId> intact_chunk_entity_ids;

    bool operator==(const SaveDestructibleState&) const = default;
};

struct SaveDebrisPieceState {
    uint64_t debris_id = 0ULL;
    EntityId debris_entity_id{};
    EntityId source_entity_id{};
    uint32_t chunk_index = 0u;
    float age_sec = 0.0f;
    float lifetime_sec = 8.0f;
    Float3 half_extents{0.25f, 0.25f, 0.25f};
    uint32_t material_tag = 0u;

    constexpr bool operator==(const SaveDebrisPieceState&) const = default;
};

struct SaveFoliageBendState {
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 dir{0.0f, 0.0f, 0.0f};
    float radius = 1.5f;
    float strength = 0.75f;
    float decay_rate = 2.2f;
    float age_sec = 0.0f;
    uint32_t stamp_id = 0u;

    constexpr bool operator==(const SaveFoliageBendState&) const = default;
};

struct SaveSurfaceRippleState {
    Float3 origin{0.0f, 0.0f, 0.0f};
    float radius = 0.0f;
    float max_radius = 10.0f;
    float speed = 3.2f;
    float wavelength = 1.1f;
    float amplitude = 0.14f;
    float decay = 0.95f;
    float age_sec = 0.0f;
    uint32_t ripple_id = 0u;

    constexpr bool operator==(const SaveSurfaceRippleState&) const = default;
};

struct SaveDestructionEnvState {
    uint32_t max_active_debris = 96u;
    float debris_lifetime_sec = 8.0f;
    uint64_t next_event_id = 1ULL;
    uint64_t next_debris_id = 1ULL;
    std::vector<SaveDestructibleState> destructibles;
    std::vector<SaveDebrisPieceState> debris_pool;

    uint32_t max_foliage_bends = 256u;
    uint32_t max_surface_ripples = 128u;
    uint32_t next_bend_id = 1u;
    uint32_t next_ripple_id = 1u;
    float water_surface_y = 0.0f;
    std::vector<SaveFoliageBendState> foliage_bends;
    std::vector<SaveSurfaceRippleState> surface_ripples;

    [[nodiscard]] bool is_empty() const noexcept {
        return destructibles.empty() && debris_pool.empty() &&
               foliage_bends.empty() && surface_ripples.empty();
    }

    bool operator==(const SaveDestructionEnvState&) const = default;
};

struct SaveWorldOriginState {
    double origin_x = 0.0;
    double origin_y = 0.0;
    double origin_z = 0.0;
    int64_t sector_x = 0;
    int64_t sector_y = 0;
    int64_t sector_z = 0;
    double sector_size_m = kDefaultSectorSizeMeters;
    double rebase_threshold_m = kDefaultRebaseThresholdMeters;
    uint64_t rebase_count = 0ULL;
    double rebase_delta_x = 0.0;
    double rebase_delta_y = 0.0;
    double rebase_delta_z = 0.0;
    bool rebase_y = true;
    bool auto_rebase_enabled = true;

    [[nodiscard]] constexpr bool is_default() const noexcept {
        return origin_x == 0.0 && origin_y == 0.0 && origin_z == 0.0 &&
               sector_x == 0 && sector_y == 0 && sector_z == 0 &&
               rebase_count == 0ULL &&
               rebase_delta_x == 0.0 && rebase_delta_y == 0.0 && rebase_delta_z == 0.0;
    }

    [[nodiscard]] static constexpr SaveWorldOriginState from_origin_state(const WorldOriginState& s) noexcept {
        SaveWorldOriginState out{};
        out.origin_x = s.origin_world_m.x;
        out.origin_y = s.origin_world_m.y;
        out.origin_z = s.origin_world_m.z;
        out.sector_x = s.sector_x;
        out.sector_y = s.sector_y;
        out.sector_z = s.sector_z;
        out.sector_size_m = s.sector_size_m;
        out.rebase_threshold_m = s.rebase_threshold_m;
        out.rebase_count = s.rebase_count;
        out.rebase_delta_x = s.rebase_delta_world_m.x;
        out.rebase_delta_y = s.rebase_delta_world_m.y;
        out.rebase_delta_z = s.rebase_delta_world_m.z;
        out.rebase_y = s.rebase_y;
        out.auto_rebase_enabled = s.auto_rebase_enabled;
        return out;
    }

    [[nodiscard]] constexpr WorldOriginState to_origin_state() const noexcept {
        WorldOriginState out{};
        out.origin_world_m = WorldCoord3{origin_x, origin_y, origin_z};
        out.sector_x = sector_x;
        out.sector_y = sector_y;
        out.sector_z = sector_z;
        out.sector_size_m = sector_size_m;
        out.rebase_threshold_m = rebase_threshold_m;
        out.rebase_count = rebase_count;
        out.rebase_delta_world_m = WorldCoord3{rebase_delta_x, rebase_delta_y, rebase_delta_z};
        out.rebase_y = rebase_y;
        out.auto_rebase_enabled = auto_rebase_enabled;
        return out;
    }

    constexpr bool operator==(const SaveWorldOriginState&) const = default;
};

struct SaveWorldMeta {
    std::string scene_uri;
    uint32_t scene_schema_version = kCurrentSceneSchemaVersion;
    double sim_time = 0.0;
    uint64_t fixed_tick = 0;
    double fixed_dt = 1.0 / 60.0;
    float time_scale = 1.0f;
    double clock_accumulator = 0.0;
    uint64_t render_frame = 0;
    bool paused = false;
    uint64_t rng_seed = 0;
    Float3 gravity{0.0f, -9.81f, 0.0f};
    bool has_streaming_source = false;
    Float3 streaming_source_pos{0.0f, 0.0f, 0.0f};
    std::vector<GridCoord> loaded_stream_cells;
    std::optional<SaveSequenceState> active_sequence;
    uint64_t prefab_spawn_seq = 0ULL;
    uint64_t physics_rng_state = 0ULL;
    uint64_t ai_rng_state = 0ULL;
    uint64_t script_rng_state = 0ULL;
    // P2 Rank 16 Large-World Coordinates floating-origin state (DET2 feature bit + JSON, 100% backward compatible).
    std::optional<SaveWorldOriginState> world_origin;

    bool operator==(const SaveWorldMeta&) const = default;
};

struct SaveGameData {
    SaveHeader header{};
    SaveWorldMeta meta{};
    SaveCustomBag custom_bag{};
    std::vector<SaveEntitySnapshot> entities;
    std::vector<EntityId> despawned_entities;
    std::vector<SavePhysicsManifold> physics_manifolds;

    // Extended deterministic subsystem snapshots (DET2 binary block + JSON)
    std::vector<SavePhysicsActivePair> physics_active_pairs{};
    std::vector<SavePhysicsJoint> physics_joints{};
    std::optional<SaveParticleSystemState> particles{};
    std::optional<SaveCrowdState> crowd{};
    std::optional<SaveInputBufferState> input_buffer{};
    std::vector<SaveAiPendingSound> ai_pending_sounds{};
    std::vector<SaveScriptPendingEvent> script_pending_events{};
    std::vector<SavePluginState> plugin_states{};
    // P2 Rank 17 Destruction & Environmental Interaction state (DET2 feature bit 2 + JSON)
    std::optional<SaveDestructionEnvState> destruction_env{};

    bool operator==(const SaveGameData&) const = default;
};

using SaveMigratorFn = std::function<Status(SaveGameData&)>;

struct SaveMigrationReport {
    uint32_t from_version = kCurrentSaveVersion;
    uint32_t to_version = kCurrentSaveVersion;
    uint32_t steps_applied = 0;
    bool migrated = false;
};

// Sequential save-schema up-migration registry (e.g. v1 -> v2 -> v3).
// Rejects version == 0 with ParseError and version > target_version() with Unsupported.
class SaveMigrationRegistry {
public:
    explicit SaveMigrationRegistry(uint32_t target_version = kCurrentSaveVersion) noexcept
        : target_version_(target_version) {}

    [[nodiscard]] Status register_migrator(uint32_t from_ver, uint32_t to_ver, SaveMigratorFn fn);
    void set_target_version(uint32_t version) noexcept { target_version_ = version; }
    [[nodiscard]] uint32_t target_version() const noexcept { return target_version_; }

    [[nodiscard]] Result<SaveMigrationReport> migrate(SaveGameData& data) const;

    void clear() noexcept {
        migrators_.clear();
        target_version_ = kCurrentSaveVersion;
    }

private:
    struct Entry {
        uint32_t to_version = 0;
        SaveMigratorFn fn;
    };

    uint32_t target_version_ = kCurrentSaveVersion;
    std::map<uint32_t, Entry> migrators_;
};

struct SaveCaptureContext {
    std::string scene_uri;
    uint32_t scene_schema_version = kCurrentSceneSchemaVersion;
    uint64_t scene_hash = 0;
    double sim_time = 0.0;
    uint64_t fixed_tick = 0;
    double fixed_dt = 1.0 / 60.0;
    float time_scale = 1.0f;
    double clock_accumulator = 0.0;
    uint64_t render_frame = 0;
    bool paused = false;
    uint64_t rng_seed = 0;
    Float3 gravity{0.0f, -9.81f, 0.0f};
    uint64_t timestamp_unix = 0; // 0 => auto-populated from system_clock UTC seconds
    bool has_streaming_source = false;
    Float3 streaming_source_pos{0.0f, 0.0f, 0.0f};
    std::vector<GridCoord> loaded_stream_cells;
    std::optional<SaveSequenceState> active_sequence;
    uint64_t prefab_spawn_seq = 0ULL;
    uint64_t physics_rng_state = 0ULL;
    uint64_t ai_rng_state = 0ULL;
    uint64_t script_rng_state = 0ULL;
    std::optional<SaveWorldOriginState> world_origin;
    const std::vector<EntityId>* base_scene_entity_ids = nullptr;
    SaveCustomBag custom_bag{};
};

struct SaveCaptureHooks {
    // Optional: query live physics body pose, velocity, sleeping state, and sleep timer.
    std::function<bool(ecs::Entity,
                       Float3& out_pos,
                       Quat& out_rot,
                       Float3& out_lin_vel,
                       Float3& out_ang_vel,
                       bool& out_sleeping,
                       float& out_sleep_timer)> query_physics_body;

    // Optional: capture ScriptSystem VM variables/registers or native .so state buffer.
    std::function<Status(ecs::Entity,
                         const ecs::ScriptComponent&,
                         SaveScriptState& out_state)> capture_script_state;

    // Optional: capture AnimationSystem layer weights/times/blendspace phases/AnimGraph/IK/morphs.
    std::function<void(ecs::Entity, SaveSkinnedState& io_state)> capture_animation_state;

    // Optional: capture CharacterController runtime state (trigger overlaps, moving platform, vy, yaw).
    std::function<void(ecs::Entity, SaveCharacterControllerState& io_state)> capture_character_controller_state;

    // Optional: capture AudioSystem playhead frame & logical active state.
    std::function<void(ecs::Entity, SaveAudioState& io_state)> capture_audio_state;

    // Optional: capture AiSystem Blackboard, BT memory, facing, and perception memories.
    std::function<void(ecs::Entity, SaveAiAgentState& io_state)> capture_ai_state;

    // Optional: capture deterministic ClothSim / HairSim particle state.
    std::function<void(ecs::Entity, SaveClothState& io_state)> capture_cloth_state;
    std::function<void(ecs::Entity, SaveHairState& io_state)> capture_hair_state;

    // Optional: capture physics solver warm-start contact cache mapped to persistent EntityId pairs.
    std::function<void(std::vector<SavePhysicsManifold>& out_manifolds)> capture_physics_manifolds;

    // Optional: populate extended top-level subsystem snapshots (active pairs, joints, particles,
    // crowd, input buffer, pending sounds/events, plugin states) before canonicalization & checksum.
    std::function<Status(SaveGameData& io_save)> capture_extended_state;
};

struct SaveRestoreHooks {
    // Optional: invoked immediately before an entity is destroyed during restore.
    std::function<void(ecs::Entity)> on_entity_despawning;

    // Optional: invoked immediately before stale post-save components absent from `target_snapshot`
    // are removed from a surviving entity (so subsystems can release bodies/voices/scripts/anim).
    std::function<void(ecs::Entity, const SaveEntitySnapshot& target_snapshot)> on_cleaning_stale_components;

    // Optional: sync restored rigid body pose, velocity, sleeping state, and sleep timer into PhysicsWorld.
    std::function<void(ecs::Entity,
                       const SaveTransformState*,
                       const SaveRigidBodyState&)> apply_physics_body;

    // Optional: restore ScriptSystem VM variables/registers or native .so state buffer.
    std::function<Status(ecs::Entity, const SaveScriptState&)> restore_script_state;

    // Optional: restore AnimationSystem layer weights/times/blendspace phases/AnimGraph/IK/morphs.
    std::function<Status(ecs::Entity, const SaveSkinnedState&)> restore_animation_state;

    // Optional: sync AudioSystem voice state after restoring AudioSourceComponent.
    std::function<Status(ecs::Entity, const SaveAudioState&)> restore_audio_state;

    // Optional: restore CharacterController runtime state (called after all entities & physics bodies exist).
    std::function<Status(ecs::Entity, const SaveCharacterControllerState&)> restore_character_controller_state;

    // Optional: restore AiSystem Blackboard, BT memory, and perception memories (called after all entities exist).
    std::function<Status(ecs::Entity, const SaveAiAgentState&)> restore_ai_state;

    // Optional: restore deterministic ClothSim / HairSim particle state.
    std::function<Status(ecs::Entity, const SaveClothState&)> restore_cloth_state;
    std::function<Status(ecs::Entity, const SaveHairState&)> restore_hair_state;

    // Optional: restore physics solver warm-start contact manifolds after all bodies are synced.
    std::function<Status(std::span<const SavePhysicsManifold>)> restore_physics_manifolds;
};

struct SaveRestoreResult {
    uint32_t entities_restored = 0;
    uint32_t entities_spawned = 0;
    uint32_t entities_despawned = 0;
};

struct SaveWriteResult {
    size_t bytes_written = 0;
    SaveHeader header{};
    bool rotated_backup = false;
};

struct SaveFallbackLoadResult {
    SaveGameData data{};
    bool used_backup = false;
    std::string primary_error;
};

// Strict structural, numeric (NaN/Inf), quaternion, bounds, and EntityId uniqueness validator.
[[nodiscard]] Status validate_save_data(const SaveGameData& data);

// Computes 64-bit FNV-1a integrity checksum over header metadata (excluding checksum field) + payload bytes.
[[nodiscard]] uint64_t compute_save_checksum(const SaveHeader& header,
                                             std::span<const uint8_t> payload) noexcept;

// Deterministic ECS world snapshot & restoration keyed by persistent EntityId.
[[nodiscard]] Result<SaveGameData> capture_save_state(const ecs::World& world,
                                                      const SaveCaptureContext& ctx,
                                                      const SaveCaptureHooks& hooks = {});

[[nodiscard]] Result<SaveRestoreResult> restore_save_state(const SaveGameData& save,
                                                           ecs::World& world,
                                                           EntityMap* entity_map = nullptr,
                                                           const SaveRestoreHooks& hooks = {});

// In-memory compact binary `.stsave` codec.
[[nodiscard]] Result<std::vector<uint8_t>> serialize_save_binary(const SaveGameData& data,
                                                                 SaveHeader* out_final_header = nullptr);
[[nodiscard]] Result<SaveGameData> deserialize_save_binary(std::span<const uint8_t> bytes,
                                                           const SaveMigrationRegistry* migrators = nullptr);

// In-memory human-inspectable JSON `.stsave.json` codec (exact same SaveGameData schema, lossless roundtrip).
[[nodiscard]] Result<std::string> serialize_save_json(const SaveGameData& data,
                                                      int indent = 2,
                                                      SaveHeader* out_final_header = nullptr);
[[nodiscard]] Result<SaveGameData> deserialize_save_json(std::string_view json_text,
                                                         const SaveMigrationRegistry* migrators = nullptr);

// Backup path helper (`slot.stsave` -> `slot.stsave.bak`).
[[nodiscard]] std::filesystem::path save_backup_path(const std::filesystem::path& primary_path);

// Atomic file persistence via `core::os_atomic_replace_file` with automatic `.bak` backup rotation.
[[nodiscard]] Result<SaveWriteResult> write_save_file(const std::filesystem::path& path,
                                                      const SaveGameData& data,
                                                      SaveFormat format = SaveFormat::Binary,
                                                      bool rotate_backup = true);

[[nodiscard]] Result<SaveGameData> load_save_file(const std::filesystem::path& path,
                                                  const SaveMigrationRegistry* migrators = nullptr,
                                                  std::optional<SaveFormat> format_hint = std::nullopt);

// Loads primary save slot; if primary is missing or corrupt, automatically falls back to `.bak`.
[[nodiscard]] Result<SaveFallbackLoadResult> load_save_file_with_fallback(
    const std::filesystem::path& path,
    const SaveMigrationRegistry* migrators = nullptr,
    std::optional<SaveFormat> format_hint = std::nullopt);

} // namespace stratum::scene
