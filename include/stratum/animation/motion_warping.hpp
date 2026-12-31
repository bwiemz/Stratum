#pragma once

#include "stratum/animation/clip.hpp"
#include "stratum/animation/control_rig.hpp"
#include "stratum/animation/root_motion.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/physics/queries.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::animation {

inline constexpr uint32_t kCurrentMotionWarpVersion = 1u;
inline constexpr size_t kMaxMotionWarpWindows = 64u;
inline constexpr size_t kMaxMotionWarpTargets = 32u;
inline constexpr size_t kMaxMotionWarpNameBytes = 128u;
inline constexpr float kMaxMotionWarpDistanceLimit = 1000.0f;
inline constexpr float kMaxMotionWarpScaleLimit = 100.0f;

enum class WarpTranslationMode : uint8_t {
    None = 0,
    UniformScale = 1,
    AdditiveOffset = 2,
    SkewToTarget = 3,
};

enum class WarpRotationMode : uint8_t {
    None = 0,
    ShortestArc = 1,
    FaceTargetYaw = 2,
};

enum class WarpCollisionAdjustment : uint8_t {
    Clear = 0,
    SnappedToSurface = 1,
    SlidAlongWall = 2,
    ClampedBeforeObstacle = 3,
    Obstructed = 4,
};

enum class ContextualInteractionKind : uint8_t {
    LedgeVault = 0,
    MeleeGapCloser = 1,
    PairedSync = 2,
    WorldInteractable = 3,
};

enum class WarpEvaluationStatus : uint8_t {
    Inactive = 0,
    Active = 1,
    Completed = 2,
    Obstructed = 3,
    TargetMissing = 4,
};

struct MotionWarpWindow {
    std::string name;
    std::string target_name;
    float start_time_sec = 0.0f;
    float end_time_sec = 0.5f;
    WarpTranslationMode translation_mode = WarpTranslationMode::UniformScale;
    WarpRotationMode rotation_mode = WarpRotationMode::ShortestArc;
    bool ignore_y_axis = false;
    float min_translation_scale = 0.0f;
    float max_translation_scale = 3.0f;
    float max_warp_distance = 8.0f;
    float max_yaw_rate_rad_per_sec = 0.0f; // 0 => unlimited (exact completion by end_time_sec)
    bool enable_collision_adjust = true;
    bool abort_on_obstruction = true;
    bool snap_to_surface = false;
    bool allow_step_up_sweep = false;
    bool has_hand_ik_anchor = false;
    std::string hand_ik_node_name;
    Float3 hand_ik_local_offset{0.0f, 0.0f, 0.0f};

    [[nodiscard]] bool operator==(const MotionWarpWindow&) const = default;
};

struct MotionWarpTrack {
    uint32_t version = kCurrentMotionWarpVersion;
    std::string name = "UntitledWarpTrack";
    uint32_t clip_index = 0u;
    float clip_duration_sec = 1.0f;
    std::vector<MotionWarpWindow> windows;

    [[nodiscard]] bool operator==(const MotionWarpTrack&) const = default;
};

struct MotionWarpTarget {
    std::string name;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    ecs::Entity follow_entity = ecs::Entity::null();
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

    [[nodiscard]] bool operator==(const MotionWarpTarget&) const = default;
};

struct MotionWarpCollisionConfig {
    float capsule_radius = 0.35f;
    float capsule_half_height = 0.55f;
    float capsule_center_y_offset = 0.90f; // Distance from character root (feet) to capsule center
    float surface_probe_up = 1.25f;
    float surface_probe_down = 2.0f;
    float max_walkable_slope_deg = 48.0f;
    float wall_skin_width = 0.03f;
    float min_clearance_ratio = 0.15f;
    bool require_walkable_surface = false;
    physics::QueryFilter query_filter{};
};

struct MotionWarpCollisionResult {
    WarpCollisionAdjustment status = WarpCollisionAdjustment::Clear;
    Float3 original_target{0.0f, 0.0f, 0.0f};
    Float3 adjusted_target{0.0f, 0.0f, 0.0f};
    Float3 surface_normal{0.0f, 1.0f, 0.0f};
    physics::BodyHandle hit_body = physics::kInvalidBody;
    ecs::Entity hit_entity = ecs::Entity::null();
    bool safe_to_warp = true;
};

struct MotionWarpStepInput {
    float prev_time_sec = 0.0f;
    float curr_time_sec = 0.0f;
    Vec3 character_world_pos = Vec3::zero();
    Quat character_world_rot = Quat::identity();
    RootMotionDelta clip_step_local = RootMotionDelta::identity();
    RootMotionDelta clip_remaining_local = RootMotionDelta::identity();
    const ecs::World* world = nullptr;
    const physics::PhysicsWorld* physics = nullptr;
    const MotionWarpCollisionConfig* collision_cfg = nullptr;
};

struct MotionWarpStepResult {
    WarpEvaluationStatus status = WarpEvaluationStatus::Inactive;
    WarpCollisionAdjustment collision_status = WarpCollisionAdjustment::Clear;
    uint32_t active_window_index = UINT32_MAX;
    bool warped = false;
    bool clamped = false;
    Vec3 world_delta_pos = Vec3::zero();
    Quat world_delta_rot = Quat::identity();
    RootMotionDelta local_root_motion = RootMotionDelta::identity();
    Vec3 resolved_target_pos = Vec3::zero();
    Quat resolved_target_rot = Quat::identity();
    bool has_hand_ik_world_pos = false;
    Vec3 hand_ik_world_pos = Vec3::zero();
    float hand_ik_weight = 0.0f;
};

// Serializable deterministic runtime state (persisted losslessly in DET2 bit 11 + JSON!)
struct MotionWarpRuntimeState {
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
    WarpEvaluationStatus last_status = WarpEvaluationStatus::Inactive;
    WarpCollisionAdjustment last_collision_status = WarpCollisionAdjustment::Clear;
    Float3 window_start_pos{0.0f, 0.0f, 0.0f};
    Quat window_start_rot{Quat::identity()};
    Float3 last_resolved_target_pos{0.0f, 0.0f, 0.0f};
    Quat last_resolved_target_rot{Quat::identity()};
    Float3 last_warped_delta_pos{0.0f, 0.0f, 0.0f};
    Quat last_warped_delta_rot{Quat::identity()};
    Float3 accumulated_warp_offset{0.0f, 0.0f, 0.0f};
    bool has_last_hand_ik = false;
    Float3 last_hand_ik_world_pos{0.0f, 0.0f, 0.0f};
    std::vector<MotionWarpTarget> targets;

    [[nodiscard]] uint64_t compute_state_hash(const ecs::World* world = nullptr) const noexcept;
    [[nodiscard]] bool operator==(const MotionWarpRuntimeState&) const = default;
};

// Collision-aware target adjustment querying PhysicsWorld (surface snap, wall slide/clamp, obstruction check).
[[nodiscard]] MotionWarpCollisionResult adjust_warp_target_with_physics(
    const physics::PhysicsWorld& physics,
    Vec3 start_root_pos,
    Vec3 desired_target_root_pos,
    const MotionWarpCollisionConfig& cfg = {},
    bool snap_to_surface = false,
    bool allow_step_up_sweep = false);

class MotionWarpInstance {
public:
    MotionWarpInstance() = default;
    explicit MotionWarpInstance(MotionWarpTrack track);

    [[nodiscard]] Status set_track(MotionWarpTrack track);
    void reset_state() noexcept;

    [[nodiscard]] bool is_valid() const noexcept { return valid_; }
    [[nodiscard]] bool is_enabled() const noexcept { return state_.enabled; }
    void set_enabled(bool enabled) noexcept { state_.enabled = enabled; }
    [[nodiscard]] bool auto_warp_root_motion() const noexcept { return state_.auto_warp_root_motion; }
    void set_auto_warp_root_motion(bool enable) noexcept { state_.auto_warp_root_motion = enable; }

    [[nodiscard]] uint64_t track_hash() const noexcept { return track_hash_; }
    [[nodiscard]] const MotionWarpTrack& track() const noexcept { return track_; }

    void set_collision_config(const MotionWarpCollisionConfig& cfg) noexcept { collision_cfg_ = cfg; }
    [[nodiscard]] const MotionWarpCollisionConfig& collision_config() const noexcept { return collision_cfg_; }

    // Sync target management (static world anchors OR live moving entities)
    bool set_target(MotionWarpTarget target);
    bool remove_target(std::string_view name) noexcept;
    void clear_targets() noexcept;
    [[nodiscard]] const MotionWarpTarget* find_target(std::string_view name) const noexcept;
    [[nodiscard]] MotionWarpTarget* find_target(std::string_view name) noexcept;
    [[nodiscard]] std::span<const MotionWarpTarget> targets() const noexcept { return state_.targets; }

    // Steps root-motion warping over [input.prev_time_sec -> input.curr_time_sec].
    [[nodiscard]] MotionWarpStepResult step(const MotionWarpStepInput& input);

    // Convenience overload extracting step & remaining root motion directly from an AnimationClip.
    [[nodiscard]] MotionWarpStepResult step_with_clip(
        const AnimationClip& clip,
        const Skeleton& skel,
        const RootMotionConfig& rm_cfg,
        float prev_time_sec,
        float curr_time_sec,
        Vec3 character_world_pos,
        Quat character_world_rot,
        const ecs::World* world = nullptr,
        const physics::PhysicsWorld* physics = nullptr);

    // Forwards the active warp window's resolved hand-contact anchor (if any) to Rank 13 ControlRig.
    bool apply_hand_ik_to_control_rig(ControlRigInstance& rig,
                                      std::string_view fallback_node_name = {},
                                      float weight = 1.0f) const noexcept;

    [[nodiscard]] const MotionWarpRuntimeState& state() const noexcept { return state_; }
    [[nodiscard]] MotionWarpRuntimeState capture_state() const;
    void restore_state(const MotionWarpRuntimeState& state);
    [[nodiscard]] uint64_t compute_state_hash(const ecs::World* world = nullptr) const noexcept;

private:
    [[nodiscard]] uint32_t find_window_for_interval(float prev_t, float curr_t) const noexcept;
    [[nodiscard]] bool resolve_target_world(const MotionWarpTarget& tgt,
                                            Vec3 char_pos,
                                            const ecs::World* world,
                                            Vec3& out_pos,
                                            Quat& out_rot,
                                            Vec3& out_facing_pos,
                                            bool& out_has_hand_ik,
                                            Vec3& out_hand_ik) const noexcept;

    MotionWarpTrack track_{};
    uint64_t track_hash_ = 0ULL;
    bool valid_ = false;
    MotionWarpCollisionConfig collision_cfg_{};
    MotionWarpRuntimeState state_{};
};

// --- Contextual Character Interaction Solvers ---

struct LedgeVaultRequest {
    Vec3 character_pos = Vec3::zero();
    Quat character_rot = Quat::identity();
    Vec3 ledge_anchor_pos = Vec3::zero();    // Approximate top/edge point of the ledge
    Vec3 ledge_outward_normal = Vec3(0.0f, 0.0f, -1.0f); // Points out from ledge face toward character
    float landing_inset_m = 0.55f;           // Distance inward from lip onto ledge top
    float hand_lip_height_offset = 0.02f;    // Hand IK vertical offset relative to snapped ledge top
    float hand_lateral_offset = 0.0f;
    float max_warp_distance = 5.0f;
    std::string target_name = "LedgeVault";
    std::string hand_ik_node_name;
    MotionWarpCollisionConfig collision_cfg{};
};

struct MeleeGapCloserRequest {
    Vec3 attacker_pos = Vec3::zero();
    Quat attacker_rot = Quat::identity();
    ecs::Entity target_entity = ecs::Entity::null();
    Vec3 fallback_target_pos = Vec3::zero();
    Quat fallback_target_rot = Quat::identity();
    float strike_distance = 1.25f;
    float lateral_offset = 0.0f;
    float max_warp_distance = 6.0f;
    std::string target_name = "MeleeStrike";
    MotionWarpCollisionConfig collision_cfg{};
};

struct WorldInteractableRequest {
    Vec3 character_pos = Vec3::zero();
    Quat character_rot = Quat::identity();
    Vec3 interactable_pos = Vec3::zero();
    Quat interactable_rot = Quat::identity();
    Vec3 stand_local_offset = Vec3(0.0f, 0.0f, -0.85f);
    Vec3 hand_socket_local_offset = Vec3(0.0f, 1.05f, 0.0f);
    float max_warp_distance = 5.0f;
    std::string target_name = "WorldInteractable";
    std::string hand_ik_node_name;
    MotionWarpCollisionConfig collision_cfg{};
};

struct ContextualInteractionPlan {
    ContextualInteractionKind kind = ContextualInteractionKind::LedgeVault;
    bool valid = false;
    MotionWarpCollisionResult collision{};
    MotionWarpTarget warp_target{};
    MotionWarpWindow recommended_window{};
    bool has_hand_ik_anchor = false;
    Vec3 hand_ik_world_pos = Vec3::zero();
    std::string hand_ik_node_name;
    float hand_ik_weight = 1.0f;
};

class ContextualInteractionSolver {
public:
    [[nodiscard]] static ContextualInteractionPlan prepare_ledge_vault(
        const LedgeVaultRequest& req,
        const physics::PhysicsWorld* physics = nullptr);

    [[nodiscard]] static ContextualInteractionPlan prepare_melee_gap_closer(
        const MeleeGapCloserRequest& req,
        const ecs::World* world = nullptr,
        const physics::PhysicsWorld* physics = nullptr);

    [[nodiscard]] static ContextualInteractionPlan prepare_world_interactable(
        const WorldInteractableRequest& req,
        const physics::PhysicsWorld* physics = nullptr);

    // Applies a validated contextual plan to a MotionWarpInstance and (optionally) ControlRig hand IK node.
    static bool apply_plan(const ContextualInteractionPlan& plan,
                           MotionWarpInstance* warper,
                           ControlRigInstance* rig = nullptr);
};

// --- Synced Paired Animation Co-Alignment Controller (e.g., Parry-Riposte / Takedown) ---

struct PairedSyncDesc {
    std::string interaction_name = "PairedSync";
    ecs::Entity initiator = ecs::Entity::null();
    ecs::Entity responder = ecs::Entity::null();
    Float3 initiator_local_offset{0.0f, 0.0f, -0.65f};
    Quat initiator_local_rot{Quat::identity()};
    Float3 responder_local_offset{0.0f, 0.0f, 0.65f};
    Quat responder_local_rot{0.0f, 1.0f, 0.0f, 0.0f}; // 180 deg yaw facing initiator (-Z)
    float align_start_sec = 0.0f;
    float align_end_sec = 0.30f;
    float total_duration_sec = 0.80f;
    float initiator_share = 0.5f; // 0 => sync at responder, 1 => sync at initiator, 0.5 => midpoint
    float max_warp_distance = 6.0f;
    bool check_collision = true;
    MotionWarpCollisionConfig collision_cfg{};
};

struct PairedSyncState {
    bool active = false;
    bool aligned = false;
    bool completed = false;
    WarpCollisionAdjustment collision_status = WarpCollisionAdjustment::Clear;
    ecs::Entity initiator = ecs::Entity::null();
    ecs::Entity responder = ecs::Entity::null();
    Float3 sync_origin_pos{0.0f, 0.0f, 0.0f};
    Quat sync_origin_rot{Quat::identity()};
    Float3 initiator_target_pos{0.0f, 0.0f, 0.0f};
    Quat initiator_target_rot{Quat::identity()};
    Float3 responder_target_pos{0.0f, 0.0f, 0.0f};
    Quat responder_target_rot{Quat::identity()};
    float timeline_sec = 0.0f;
    float align_start_sec = 0.0f;
    float align_end_sec = 0.30f;
    float total_duration_sec = 0.80f;
    float max_warp_distance = 6.0f;

    [[nodiscard]] uint64_t compute_state_hash() const noexcept;
    [[nodiscard]] bool operator==(const PairedSyncState&) const = default;
};

struct PairedSyncStepResult {
    bool active = false;
    bool aligned = false;
    bool completed = false;
    MotionWarpStepResult initiator_step{};
    MotionWarpStepResult responder_step{};
    float relative_pos_error_m = 0.0f;
    float relative_yaw_error_deg = 0.0f;
};

class PairedSyncController {
public:
    PairedSyncController() = default;

    [[nodiscard]] bool begin(const PairedSyncDesc& desc,
                             Vec3 initiator_pos,
                             Quat initiator_rot,
                             Vec3 responder_pos,
                             Quat responder_rot,
                             const physics::PhysicsWorld* physics = nullptr,
                             const ecs::World* world = nullptr);

    void reset() noexcept;

    [[nodiscard]] PairedSyncStepResult step(
        float dt,
        Vec3 initiator_pos,
        Quat initiator_rot,
        Vec3 responder_pos,
        Quat responder_rot,
        const RootMotionDelta& init_clip_step = RootMotionDelta::identity(),
        const RootMotionDelta& init_clip_rem = RootMotionDelta::identity(),
        const RootMotionDelta& resp_clip_step = RootMotionDelta::identity(),
        const RootMotionDelta& resp_clip_rem = RootMotionDelta::identity(),
        const ecs::World* world = nullptr);

    [[nodiscard]] bool is_active() const noexcept { return state_.active; }
    [[nodiscard]] bool is_aligned() const noexcept { return state_.aligned; }
    [[nodiscard]] bool is_completed() const noexcept { return state_.completed; }
    [[nodiscard]] const PairedSyncState& state() const noexcept { return state_; }
    void restore_state(const PairedSyncState& state);
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

private:
    PairedSyncState state_{};
    MotionWarpInstance init_warper_{};
    MotionWarpInstance resp_warper_{};
};

// --- Enum String Conversions ---
[[nodiscard]] std::string_view warp_translation_mode_name(WarpTranslationMode mode) noexcept;
[[nodiscard]] bool parse_warp_translation_mode(std::string_view sv, WarpTranslationMode& out) noexcept;
[[nodiscard]] std::string_view warp_rotation_mode_name(WarpRotationMode mode) noexcept;
[[nodiscard]] bool parse_warp_rotation_mode(std::string_view sv, WarpRotationMode& out) noexcept;
[[nodiscard]] std::string_view warp_collision_adjustment_name(WarpCollisionAdjustment adj) noexcept;

// --- Validation, Hashing & Strict .stwarp JSON Codec ---
[[nodiscard]] uint64_t compute_motion_warp_track_hash(const MotionWarpTrack& track) noexcept;
[[nodiscard]] Status validate_motion_warp_track(const MotionWarpTrack& track);
[[nodiscard]] scene::JsonValue motion_warp_track_to_json(const MotionWarpTrack& track);
[[nodiscard]] std::string format_stwarp(const MotionWarpTrack& track);
[[nodiscard]] Result<MotionWarpTrack> parse_stwarp(std::string_view src);
[[nodiscard]] Result<MotionWarpTrack> load_stwarp(const std::filesystem::path& path);
[[nodiscard]] Status save_stwarp(const std::filesystem::path& path, const MotionWarpTrack& track);

} // namespace stratum::animation
