#pragma once

#include "stratum/animation/blend_space.hpp"
#include "stratum/animation/blending.hpp"
#include "stratum/animation/clip.hpp"
#include "stratum/animation/gltf_skin.hpp"
#include "stratum/animation/ik.hpp"
#include "stratum/animation/inertializer.hpp"
#include "stratum/animation/layers.hpp"
#include "stratum/animation/motion_matching.hpp"
#include "stratum/animation/procedural_ik.hpp"
#include "stratum/animation/root_motion.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/animation/state_machine.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::animation {

inline constexpr uint32_t kCurrentAnimGraphVersion = 1u;
inline constexpr size_t kMaxAnimGraphParams = 128u;
inline constexpr size_t kMaxAnimGraphNodes = 256u;
inline constexpr size_t kMaxAnimGraphLinks = 1024u;
inline constexpr size_t kMaxAnimGraphTransitions = 512u;
inline constexpr size_t kMaxAnimGraphSamples = 64u;
inline constexpr size_t kMaxAnimGraphEventsPerNode = 128u;

enum class AnimGraphParamType : uint8_t {
    Float = 0,
    Bool = 1,
    Int = 2,
    Trigger = 3,
};

enum class AnimGraphNodeKind : uint8_t {
    State = 0,
    ClipSample = 1,
    BlendSpace1D = 2,
    BlendSpace2D = 3,
    TwoBoneIK = 4,
    FabrikIK = 5,
    LayeredMask = 6,
    AdditiveBlend = 7,
    EventEmit = 8,
    RootMotion = 9,
    OutputPose = 10,
    MotionMatch = 11,
    Inertialize = 12,
    FootPlacementIK = 13,
    AimIK = 14,
    HandIK = 15,
};

enum class AnimGraphCompareOp : uint8_t {
    Equal = 0,
    NotEqual = 1,
    Less = 2,
    LessEqual = 3,
    Greater = 4,
    GreaterEqual = 5,
    Trigger = 6,
};

struct AnimGraphPinDesc {
    std::string_view name;
    bool is_output = false;
};

struct AnimGraphParam {
    std::string name;
    AnimGraphParamType type = AnimGraphParamType::Float;
    float float_val = 0.0f;
    bool bool_val = false;
    int32_t int_val = 0;

    bool operator==(const AnimGraphParam&) const = default;
};

struct AnimGraphSample1D {
    float position = 0.0f;
    std::string clip_name;
    uint32_t clip_index = UINT32_MAX;
    float speed = 1.0f;

    bool operator==(const AnimGraphSample1D&) const = default;
};

struct AnimGraphSample2D {
    Float2 position{0.0f, 0.0f};
    std::string clip_name;
    uint32_t clip_index = UINT32_MAX;
    float speed = 1.0f;

    bool operator==(const AnimGraphSample2D&) const = default;
};

struct AnimGraphEventDef {
    std::string clip_name;            // empty => attach to all clips if clip_index == UINT32_MAX
    uint32_t clip_index = UINT32_MAX; // fallback if clip_name is empty
    float time = 0.0f;                // normalized [0..1] if normalized == true, else seconds
    bool normalized = true;
    std::string name;
    float param = 0.0f;

    bool operator==(const AnimGraphEventDef&) const = default;
};

struct AnimGraphMotionClipDef {
    std::string clip_name;
    uint32_t clip_index = UINT32_MAX;
    uint32_t tag_mask = MotionTag_Idle;
    bool looping = true;
    Float3 synthetic_root_velocity{0.0f, 0.0f, 0.0f};
    float synthetic_yaw_rate_rad = 0.0f;

    bool operator==(const AnimGraphMotionClipDef&) const = default;
};

struct AnimGraphNode {
    uint32_t id = 0u;
    AnimGraphNodeKind kind = AnimGraphNodeKind::ClipSample;
    std::string name;
    Float2 pos{0.0f, 0.0f};

    // State / ClipSample fields
    bool entry_state = false;
    std::string clip_name;
    uint32_t clip_index = UINT32_MAX;
    float speed = 1.0f;
    bool looping = true;

    // BlendSpace1D / BlendSpace2D fields
    std::string param_x;
    std::string param_y;
    std::vector<AnimGraphSample1D> samples_1d;
    std::vector<AnimGraphSample2D> samples_2d;
    float event_weight_threshold = 0.35f;

    // LayeredMask / AdditiveBlend / IK weight
    float weight = 1.0f;
    std::string weight_param; // optional Float param overriding `weight` at runtime
    std::string mask_root_bone;
    std::string ref_clip_name;
    uint32_t ref_clip_index = UINT32_MAX;

    // TwoBoneIK fields
    std::string root_bone;
    std::string mid_bone;
    std::string end_bone;
    Float3 target_pos{0.0f, 0.0f, 0.0f};
    Float3 pole_target{0.0f, 0.0f, 1.0f};
    bool use_pole_target = true;
    float max_extension_ratio = 0.999f;

    // FabrikIK fields
    std::vector<std::string> chain_bones;
    std::vector<float> max_cone_angles_deg;
    float default_max_cone_angle_deg = 180.0f;
    float tolerance = 1e-4f;
    uint32_t max_iterations = 24u;

    // EventEmit fields
    std::vector<AnimGraphEventDef> events;

    // RootMotion fields (reuses `root_bone` for root joint name, default "Root")
    bool extract_xz = true;
    bool extract_y = false;
    bool extract_yaw = true;
    bool zero_extracted_in_pose = true;

    // MotionMatch fields
    std::vector<AnimGraphMotionClipDef> motion_clips;
    float sample_rate_hz = 30.0f;
    float search_interval_sec = 0.10f;
    float continue_cost_bias = -0.15f;
    MotionFeatureWeights motion_weights{};
    bool foot_lock_enabled = true;
    float foot_unlock_blend_sec = 0.10f;
    std::string hips_bone;
    std::string left_foot_bone;
    std::string right_foot_bone;

    // Inertialize & AimIK smoothing fields
    float half_life_sec = 0.12f;
    bool inertialize_quintic = false;

    // FootPlacementIK fields (reuses `left_foot_bone`/`right_foot_bone`/`weight`/`weight_param`)
    std::string pelvis_bone;
    std::string left_hip_bone;
    std::string left_knee_bone;
    std::string right_hip_bone;
    std::string right_knee_bone;
    float foot_height_offset = 0.05f;
    float max_step_up = 0.45f;
    float max_step_down = 0.45f;
    float max_ankle_pitch_deg = 35.0f;
    float max_ankle_roll_deg = 25.0f;

    // AimIK fields (reuses `chain_bones`, `target_pos`, `weight`, `weight_param`, `half_life_sec`)
    std::vector<float> bone_weights;
    Float3 aim_axis{0.0f, 0.0f, 1.0f};
    Float3 up_axis{0.0f, 1.0f, 0.0f};
    float max_yaw_deg = 75.0f;
    float max_pitch_deg = 45.0f;
    float deadzone_deg = 2.0f;

    // HandIK fields (reuses `root_bone`, `mid_bone`, `end_bone`, `target_pos`, `pole_target`, `weight`, `weight_param`)
    std::string clavicle_bone;
    Quat target_rot{Quat::identity()};
    bool align_wrist_rotation = true;
    float engage_blend_sec = 0.14f;
    float release_blend_sec = 0.14f;

    bool operator==(const AnimGraphNode&) const = default;
};

struct AnimGraphLink {
    uint32_t from_node = 0u;
    std::string from_pin;
    uint32_t to_node = 0u;
    std::string to_pin;

    bool operator==(const AnimGraphLink&) const = default;
};

struct AnimGraphCondition {
    std::string param_name;
    AnimGraphCompareOp op = AnimGraphCompareOp::Equal;
    float float_val = 0.0f;
    int32_t int_val = 0;
    bool bool_val = false;

    bool operator==(const AnimGraphCondition&) const = default;
};

struct AnimGraphTransition {
    uint32_t from_state_node = 0u;
    uint32_t to_state_node = 0u;
    float crossfade_sec = 0.2f;
    bool has_exit_time = false;
    float exit_time_norm = 1.0f;
    std::vector<AnimGraphCondition> conditions;

    bool operator==(const AnimGraphTransition&) const = default;
};

struct AnimGraph {
    uint32_t version = kCurrentAnimGraphVersion;
    std::string name = "UntitledAnimGraph";
    std::vector<AnimGraphParam> params;
    std::vector<AnimGraphNode> nodes;
    std::vector<AnimGraphLink> links;
    std::vector<AnimGraphTransition> transitions;

    bool operator==(const AnimGraph&) const = default;
};

// --- Compiled Runtime Structures (built directly on Rank 12 primitives) ---

enum class CompiledStateSourceKind : uint8_t {
    Clip = 0,
    BlendSpace1D = 1,
    BlendSpace2D = 2,
    MotionMatch = 3,
};

struct CompiledAnimState {
    uint32_t node_id = 0u;
    std::string name;
    CompiledStateSourceKind source_kind = CompiledStateSourceKind::Clip;
    uint32_t clip_index = 0u;
    float speed = 1.0f;
    bool looping = true;
    int32_t param_x_index = -1;
    int32_t param_y_index = -1;
    float event_weight_threshold = 0.35f;
    BlendSpace1D blend_space_1d;
    BlendSpace2D blend_space_2d;
    std::shared_ptr<const MotionDatabase> motion_db;
    float search_interval_sec = 0.10f;
    float continue_cost_bias = -0.15f;
    MotionFeatureWeights motion_weights{};
    FootLockConfig foot_lock_cfg{};
};

struct CompiledAnimCondition {
    uint32_t param_index = 0u;
    AnimGraphParamType param_type = AnimGraphParamType::Float;
    AnimGraphCompareOp op = AnimGraphCompareOp::Equal;
    float float_val = 0.0f;
    int32_t int_val = 0;
    bool bool_val = true;
};

struct CompiledAnimTransition {
    uint32_t from_state = 0u;
    uint32_t to_state = 0u;
    float crossfade_sec = 0.2f;
    bool has_exit_time = false;
    float exit_time_norm = 1.0f;
    std::vector<CompiledAnimCondition> conditions;
};

struct CompiledAnimLayerOp {
    uint32_t node_id = 0u;
    std::string name;
    bool additive = false;
    float default_weight = 1.0f;
    int32_t weight_param_index = -1;
    BoneMask mask = BoneMask::all(1.0f);
    uint32_t additive_ref_clip_index = UINT32_MAX;
    CompiledStateSourceKind source_kind = CompiledStateSourceKind::Clip;
    uint32_t clip_index = 0u;
    float speed = 1.0f;
    bool looping = true;
    int32_t param_x_index = -1;
    int32_t param_y_index = -1;
    float event_weight_threshold = 0.35f;
    BlendSpace1D blend_space_1d;
    BlendSpace2D blend_space_2d;
};

struct CompiledTwoBoneIkOp {
    uint32_t node_id = 0u;
    std::string name;
    TwoBoneIkParams params{};
    int32_t weight_param_index = -1;
};

struct CompiledFabrikIkOp {
    uint32_t node_id = 0u;
    std::string name;
    FabrikIkParams params{};
    int32_t weight_param_index = -1;
};

struct CompiledFootPlacementIkOp {
    uint32_t node_id = 0u;
    std::string name;
    FootPlacementConfig config{};
    int32_t weight_param_index = -1;
};

struct CompiledAimIkOp {
    uint32_t node_id = 0u;
    std::string name;
    AimIkConfig config{};
    int32_t weight_param_index = -1;
};

struct CompiledHandIkOp {
    uint32_t node_id = 0u;
    std::string name;
    HandIkConfig config{};
    int32_t weight_param_index = -1;
};

struct CompiledClipEventEntry {
    uint32_t clip_index = 0u;
    AnimEvent event{};
};

struct CompiledAnimGraph {
    uint64_t graph_hash = 0u;
    std::string name;

    std::vector<AnimGraphParam> param_defs;
    std::unordered_map<std::string, uint32_t> param_lookup;

    // Compiled Rank 12 StateMachine mirror + rich state/blendspace descriptors
    AnimationStateMachine state_machine_template;
    std::vector<CompiledAnimState> states;
    std::vector<CompiledAnimTransition> transitions;
    uint32_t entry_state = 0u;

    // Compiled Rank 12 layered/additive overrides (evaluated in topological order)
    std::vector<CompiledAnimLayerOp> overlay_layers;
    std::vector<AnimLayer> compiled_layer_templates;

    // Compiled Rank 12 IK chains
    std::vector<CompiledTwoBoneIkOp> two_bone_iks;
    std::vector<CompiledFabrikIkOp> fabrik_iks;

    // Compiled Rank 8 Inertialization & Procedural IK ops
    bool inertialize_enabled = false;
    InertializeMode inertialize_mode = InertializeMode::CriticallyDampedSpring;
    float inertialize_half_life_sec = 0.12f;
    std::optional<CompiledFootPlacementIkOp> foot_placement_ik;
    std::vector<CompiledAimIkOp> aim_iks;
    std::vector<CompiledHandIkOp> hand_iks;

    // Compiled Rank 12 RootMotion & EventEmit tables
    RootMotionConfig root_motion_cfg{};
    std::vector<CompiledClipEventEntry> clip_events;

    uint32_t node_count = 0u;
    uint32_t link_count = 0u;
    uint32_t transition_count = 0u;
};

// Snapshot of AnimGraphInstance runtime state for deterministic save/restore (Rank 19 / Rank 2)
struct AnimGraphRuntimeSnapshot {
    uint32_t current_state = 0u;
    uint32_t next_state = 0u;
    bool in_transition = false;
    double current_time_sec = 0.0;
    double current_phase = 0.0;
    double next_time_sec = 0.0;
    double next_phase = 0.0;
    double transition_elapsed = 0.0;
    double transition_duration = 0.0;

    struct LayerSnap {
        double time_sec = 0.0;
        double phase = 0.0;
        float weight = 1.0f;
    };
    struct ParamSnap {
        float float_val = 0.0f;
        int32_t int_val = 0;
        bool bool_val = false;
        bool trigger_pending = false;
    };
    struct TwoBoneIkSnap {
        Float3 target_pos{0.0f, 0.0f, 0.0f};
        Float3 pole_target{0.0f, 0.0f, 1.0f};
        bool has_pole_target = false;
        float weight = 1.0f;
    };
    struct FabrikIkSnap {
        Float3 target_pos{0.0f, 0.0f, 0.0f};
        float weight = 1.0f;
    };
    struct AimIkTargetSnap {
        Float3 target_world_pos{0.0f, 0.0f, 0.0f};
        float weight = 1.0f;
    };
    struct HandIkTargetSnap {
        Float3 target_world_pos{0.0f, 0.0f, 0.0f};
        Quat target_world_rot = Quat::identity();
        bool engage = false;
        float weight = 1.0f;
    };
    std::vector<LayerSnap> layers;
    std::vector<ParamSnap> params;
    std::vector<TwoBoneIkSnap> two_bone_iks;
    std::vector<FabrikIkSnap> fabrik_iks;
    std::optional<MotionMatcherSnapshot> motion_matcher;
    std::optional<InertializerState> inertializer;
    std::optional<FootPlacementState> foot_placement_state;
    std::vector<AimIkTargetSnap> aim_ik_targets;
    std::vector<AimIkState> aim_ik_states;
    std::vector<HandIkTargetSnap> hand_ik_targets;
    std::vector<HandIkState> hand_ik_states;
};

class AnimGraphInstance {
public:
    AnimGraphInstance() = default;
    explicit AnimGraphInstance(CompiledAnimGraph compiled);

    void reset(CompiledAnimGraph compiled);
    [[nodiscard]] bool is_valid() const noexcept { return valid_; }
    [[nodiscard]] uint64_t graph_hash() const noexcept { return compiled_.graph_hash; }
    [[nodiscard]] const CompiledAnimGraph& compiled() const noexcept { return compiled_; }

    // Typed parameter API
    [[nodiscard]] bool has_param(std::string_view name) const noexcept;
    bool set_float(std::string_view name, float value) noexcept;
    bool set_bool(std::string_view name, bool value) noexcept;
    bool set_int(std::string_view name, int32_t value) noexcept;
    bool set_trigger(std::string_view name) noexcept;
    bool reset_trigger(std::string_view name) noexcept;

    [[nodiscard]] float get_float(std::string_view name, float fallback = 0.0f) const noexcept;
    [[nodiscard]] bool get_bool(std::string_view name, bool fallback = false) const noexcept;
    [[nodiscard]] int32_t get_int(std::string_view name, int32_t fallback = 0) const noexcept;
    [[nodiscard]] bool is_trigger_pending(std::string_view name) const noexcept;

    // Live state inspection (used by Editor active-state highlight & demo telemetry)
    [[nodiscard]] uint32_t active_state_index() const noexcept { return current_state_; }
    [[nodiscard]] uint32_t active_state_node_id() const noexcept;
    [[nodiscard]] std::string_view active_state_name() const noexcept;
    [[nodiscard]] bool is_in_transition() const noexcept { return in_transition_; }
    [[nodiscard]] uint32_t next_state_index() const noexcept { return next_state_; }
    [[nodiscard]] uint32_t next_state_node_id() const noexcept;
    [[nodiscard]] std::string_view next_state_name() const noexcept;
    [[nodiscard]] float transition_alpha() const noexcept;
    [[nodiscard]] float state_time_sec() const noexcept { return static_cast<float>(current_time_); }
    [[nodiscard]] float state_normalized_time(std::span<const AnimationClip> clips) const noexcept;
    [[nodiscard]] float state_duration_sec(std::span<const AnimationClip> clips) const noexcept;
    bool set_active_state(std::string_view state_name) noexcept;

    // Live IK target updates & results
    [[nodiscard]] size_t two_bone_ik_count() const noexcept { return two_bone_iks_.size(); }
    [[nodiscard]] size_t fabrik_ik_count() const noexcept { return fabrik_iks_.size(); }
    bool set_two_bone_ik_target(size_t idx,
                                Vec3 target_pos,
                                std::optional<Vec3> pole_target = std::nullopt,
                                std::optional<float> weight = std::nullopt) noexcept;
    bool set_fabrik_ik_target(size_t idx,
                              Vec3 target_pos,
                              std::optional<float> weight = std::nullopt) noexcept;
    [[nodiscard]] TwoBoneIkResult last_two_bone_ik_result(size_t idx) const noexcept;
    [[nodiscard]] FabrikIkResult last_fabrik_ik_result(size_t idx) const noexcept;
    [[nodiscard]] const RootMotionConfig& root_motion_config() const noexcept { return compiled_.root_motion_cfg; }

    // Rank 8 Motion Matching / Inertialization / Procedural IK runtime controls on compiled AnimGraph
    [[nodiscard]] MotionMatcherInstance* motion_matcher() noexcept {
        return motion_matcher_.has_value() ? &(*motion_matcher_) : nullptr;
    }
    [[nodiscard]] const MotionMatcherInstance* motion_matcher() const noexcept {
        return motion_matcher_.has_value() ? &(*motion_matcher_) : nullptr;
    }
    [[nodiscard]] InertializerState* inertializer() noexcept {
        return compiled_.inertialize_enabled ? &inertializer_ : nullptr;
    }
    [[nodiscard]] const InertializerState* inertializer() const noexcept {
        return compiled_.inertialize_enabled ? &inertializer_ : nullptr;
    }
    [[nodiscard]] bool has_foot_placement_ik() const noexcept { return foot_placement_cfg_.has_value(); }
    [[nodiscard]] FootPlacementResult last_foot_placement_result() const noexcept { return foot_placement_result_; }
    [[nodiscard]] size_t aim_ik_count() const noexcept { return aim_iks_.size(); }
    bool set_aim_ik_target(size_t idx, Vec3 world_target, std::optional<float> weight = std::nullopt) noexcept;
    [[nodiscard]] AimIkResult last_aim_ik_result(size_t idx) const noexcept;
    [[nodiscard]] size_t hand_ik_count() const noexcept { return hand_iks_.size(); }
    bool set_hand_ik_target(size_t idx,
                            Vec3 world_target,
                            std::optional<Quat> world_rot = std::nullopt,
                            std::optional<bool> engage = std::nullopt,
                            std::optional<float> weight = std::nullopt) noexcept;
    [[nodiscard]] HandIkResult last_hand_ik_result(size_t idx) const noexcept;

    // Steps the full compiled animation graph (state machine -> blendspaces/motion match -> inertializer -> layers -> root motion -> events -> IK).
    // Writes pre-IK pose into `out_base_pose` (if non-empty) and final post-IK pose into `out_pose`.
    void step(float dt,
              const Skeleton& skel,
              std::span<const AnimationClip> clips,
              const MorphTargetData* morph_targets,
              std::span<PoseTrs> out_pose,
              std::vector<float>& out_morph_weights,
              RootMotionDelta& out_root_motion,
              std::vector<FiredAnimEvent>* out_events = nullptr,
              ecs::Entity entity = ecs::Entity::null(),
              std::span<PoseTrs> out_base_pose = {},
              const Mat4& entity_world_matrix = Mat4::identity(),
              const IkRaycastFn* raycast = nullptr,
              const ecs::World* world = nullptr,
              bool solve_procedural_ik = true);

    // Deterministic timeline scrub (for Editor scrubbing without firing events or consuming root motion)
    void scrub_to(float time_sec,
                  const Skeleton& skel,
                  std::span<const AnimationClip> clips,
                  const MorphTargetData* morph_targets,
                  std::span<PoseTrs> out_pose,
                  std::vector<float>& out_morph_weights,
                  std::span<PoseTrs> out_base_pose = {});

    // Evaluates the current state/crossfade/overlay pose, morph weights, and IK chains
    // at the current timestamps without advancing time, triggering transitions, or firing events
    // (used immediately after snapshot restore on save/reload).
    void evaluate_current_pose(const Skeleton& skel,
                               std::span<const AnimationClip> clips,
                               const MorphTargetData* morph_targets,
                               std::span<PoseTrs> out_pose,
                               std::vector<float>& out_morph_weights,
                               std::span<PoseTrs> out_base_pose = {},
                               const Mat4& entity_world_matrix = Mat4::identity(),
                               const IkRaycastFn* raycast = nullptr,
                               const ecs::World* world = nullptr);

    // Re-evaluates IK chains over a pre-IK base pose without advancing time (or advances procedural IK springs by `proc_ik_dt`)
    void solve_ik_only(const Skeleton& skel,
                       std::span<const PoseTrs> base_pose,
                       std::span<PoseTrs> out_pose,
                       const Mat4& entity_world_matrix = Mat4::identity(),
                       const IkRaycastFn* raycast = nullptr,
                       float proc_ik_dt = 0.0f,
                       const ecs::World* world = nullptr);

    [[nodiscard]] AnimGraphRuntimeSnapshot capture_snapshot() const;
    void restore_snapshot(const AnimGraphRuntimeSnapshot& snap) noexcept;

    // Deterministic FNV-1a state hash for replay and save/reload verification
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

private:
    struct LiveParam {
        AnimGraphParamType type = AnimGraphParamType::Float;
        float float_val = 0.0f;
        int32_t int_val = 0;
        bool bool_val = false;
        bool trigger_pending = false;
    };

    struct LiveLayerState {
        double time_sec = 0.0;
        double phase = 0.0;
        float weight = 1.0f;
    };

    [[nodiscard]] bool evaluate_condition(const CompiledAnimCondition& c) const noexcept;
    [[nodiscard]] bool can_transition(const CompiledAnimTransition& tr,
                                      std::span<const AnimationClip> clips) const noexcept;
    void consume_transition_triggers(const CompiledAnimTransition& tr) noexcept;

    [[nodiscard]] float eval_state_duration(uint32_t state_idx,
                                            std::span<const AnimationClip> clips) const noexcept;

    void evaluate_state(uint32_t state_idx,
                        float dt,
                        double& io_time,
                        double& io_phase,
                        const Skeleton& skel,
                        std::span<const AnimationClip> clips,
                        std::span<PoseTrs> out_pose,
                        std::span<float> out_morphs,
                        RootMotionDelta* out_rm,
                        std::vector<FiredAnimEvent>* out_events,
                        ecs::Entity entity,
                        uint32_t layer_index) const;

    void sample_state_at(uint32_t state_idx,
                         double time_sec,
                         double phase,
                         const Skeleton& skel,
                         std::span<const AnimationClip> clips,
                         std::span<PoseTrs> out_pose,
                         std::span<float> out_morphs) const;

    void collect_compiled_events(uint32_t clip_index,
                                 float prev_time,
                                 float curr_time,
                                 bool looping,
                                 uint32_t layer_index,
                                 ecs::Entity entity,
                                 std::span<const AnimationClip> clips,
                                 std::vector<FiredAnimEvent>& out_events) const;

    void apply_overlay_layers(float dt,
                              bool emit_events,
                              const Skeleton& skel,
                              std::span<const AnimationClip> clips,
                              std::span<PoseTrs> io_pose,
                              std::span<float> io_morphs,
                              std::vector<FiredAnimEvent>* out_events,
                              ecs::Entity entity);

    CompiledAnimGraph compiled_{};
    bool valid_ = false;

    std::vector<LiveParam> params_;
    uint32_t current_state_ = 0u;
    double current_time_ = 0.0;
    double current_phase_ = 0.0;

    bool in_transition_ = false;
    uint32_t next_state_ = 0u;
    double next_time_ = 0.0;
    double next_phase_ = 0.0;
    double transition_elapsed_ = 0.0;
    double transition_duration_ = 0.0;

    std::vector<LiveLayerState> layer_states_;
    std::vector<TwoBoneIkParams> two_bone_iks_;
    std::vector<TwoBoneIkResult> two_bone_results_;
    std::vector<FabrikIkParams> fabrik_iks_;
    std::vector<FabrikIkResult> fabrik_results_;

    // Rank 8 runtime instances inside AnimGraph
    std::optional<MotionMatcherInstance> motion_matcher_;
    InertializerState inertializer_{};
    std::optional<FootPlacementConfig> foot_placement_cfg_;
    FootPlacementState foot_placement_state_{};
    FootPlacementResult foot_placement_result_{};
    std::vector<AimIkConfig> aim_iks_;
    std::vector<AimIkState> aim_ik_states_;
    std::vector<AimIkResult> aim_ik_results_;
    std::vector<HandIkConfig> hand_iks_;
    std::vector<HandIkState> hand_ik_states_;
    std::vector<HandIkResult> hand_ik_results_;
    std::vector<JointVelocity> scratch_vel_new_;

    // Reusable scratch buffers (zero per-frame heap churn)
    mutable std::vector<PoseTrs> scratch_a_;
    mutable std::vector<PoseTrs> scratch_b_;
    mutable std::vector<PoseTrs> scratch_ref_;
    mutable std::vector<float> scratch_morph_a_;
    mutable std::vector<float> scratch_morph_b_;
    mutable std::vector<float> scratch_morph_ref_;
};

// Enum string conversions
[[nodiscard]] std::string_view anim_param_type_name(AnimGraphParamType type) noexcept;
[[nodiscard]] bool parse_anim_param_type(std::string_view sv, AnimGraphParamType& out) noexcept;
[[nodiscard]] std::string_view anim_node_kind_name(AnimGraphNodeKind kind) noexcept;
[[nodiscard]] bool parse_anim_node_kind(std::string_view sv, AnimGraphNodeKind& out) noexcept;
[[nodiscard]] std::string_view anim_compare_op_name(AnimGraphCompareOp op) noexcept;
[[nodiscard]] bool parse_anim_compare_op(std::string_view sv, AnimGraphCompareOp& out) noexcept;

// Node pin inspection
[[nodiscard]] std::vector<AnimGraphPinDesc> describe_anim_node_pins(AnimGraphNodeKind kind);

// Default starter graph: ClipSample -> State("Idle") -> OutputPose
[[nodiscard]] AnimGraph make_default_anim_graph(std::string_view name = "DefaultAnimGraph",
                                                std::string_view default_clip = "Idle");

// .stanim text DSL + lossless JSON roundtrip
[[nodiscard]] Result<AnimGraph> parse_stanim(std::string_view src);
[[nodiscard]] Result<AnimGraph> load_stanim(const std::filesystem::path& path);
[[nodiscard]] std::string format_stanim(const AnimGraph& graph);
[[nodiscard]] Status save_stanim(const std::filesystem::path& path, const AnimGraph& graph);

[[nodiscard]] scene::JsonValue anim_graph_to_json(const AnimGraph& graph);
[[nodiscard]] Result<AnimGraph> anim_graph_from_json(const scene::JsonValue& json);

// Validation, pose-DAG cycle check, topological sort, canonical hash
[[nodiscard]] Status validate_anim_graph(const AnimGraph& graph);
[[nodiscard]] bool would_create_anim_cycle(const AnimGraph& graph,
                                           uint32_t from_node,
                                           uint32_t to_node) noexcept;
[[nodiscard]] Result<std::vector<uint32_t>> topological_sort_anim_graph(const AnimGraph& graph);
[[nodiscard]] uint64_t compute_anim_graph_hash(const AnimGraph& graph) noexcept;

// Pure-CPU compilation directly into Rank 12 AnimationStateMachine, BlendSpaces, IK, Layers, RootMotion, and Events
[[nodiscard]] Result<CompiledAnimGraph> compile_anim_graph(const AnimGraph& graph,
                                                           const Skeleton& skeleton,
                                                           std::span<const AnimationClip> clips);

} // namespace stratum::animation
