#pragma once

#include "stratum/animation/anim_graph.hpp"
#include "stratum/animation/control_rig.hpp"
#include "stratum/animation/gltf_skin.hpp"
#include "stratum/animation/ik.hpp"
#include "stratum/animation/inertializer.hpp"
#include "stratum/animation/layers.hpp"
#include "stratum/animation/motion_matching.hpp"
#include "stratum/animation/motion_warping.hpp"
#include "stratum/animation/procedural_ik.hpp"
#include "stratum/animation/retargeter.hpp"
#include "stratum/animation/root_motion.hpp"
#include "stratum/animation/state_machine.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::animation {

// Pure-CPU skeletal animation runtime (clips, state machines, layers, AnimGraph,
// 2-bone/FABRIK IK, root motion, animation events, morph targets, and CPU skin matrices).
// Zero Vulkan / SDL3 / Renderer dependencies so `SimulationSession`, MCP, and CPU-only builds
// execute the exact same animation pipeline as GPU `AnimationSystem`.
class AnimationSystemCpu {
public:
    AnimationSystemCpu() = default;
    virtual ~AnimationSystemCpu();

    AnimationSystemCpu(const AnimationSystemCpu&) = delete;
    AnimationSystemCpu& operator=(const AnimationSystemCpu&) = delete;

    virtual void shutdown() noexcept;

    [[nodiscard]] Result<uint64_t> load_skinned_asset(std::string_view uri,
                                                      const std::filesystem::path& base_dir = {},
                                                      assets::AssetRegistry* registry = nullptr);

    virtual uint64_t register_skinned_asset(std::string_view uri,
                                            SkinnedMeshAsset asset,
                                            assets::AssetRegistry* registry = nullptr);

    [[nodiscard]] const SkinnedMeshAsset* get_skinned_asset(uint64_t asset_id) const noexcept;
    [[nodiscard]] SkinnedMeshAsset* get_skinned_asset_mutable(uint64_t asset_id) noexcept;
    bool add_clip_event(uint64_t asset_id, uint32_t clip_index, AnimEvent event);
    virtual bool unload_skinned_asset(uint64_t asset_id) noexcept;

    // Binds an entity to a registered skinned asset and creates/resets its state machine.
    AnimationStateMachine& bind_entity(ecs::Entity entity, uint64_t asset_id);
    [[nodiscard]] AnimationStateMachine* get_state_machine(ecs::Entity entity) noexcept;
    [[nodiscard]] const AnimationStateMachine* get_state_machine(ecs::Entity entity) const noexcept;
    void unbind_entity(ecs::Entity entity) noexcept;
    void reclaim_orphaned_entities(const ecs::World& world) noexcept;

    // --- Rank 12 Layered Animation Stack ---
    size_t add_layer(ecs::Entity entity, AnimLayer layer);
    [[nodiscard]] AnimLayer* get_layer(ecs::Entity entity, size_t layer_index) noexcept;
    [[nodiscard]] const AnimLayer* get_layer(ecs::Entity entity, size_t layer_index) const noexcept;
    [[nodiscard]] size_t layer_count(ecs::Entity entity) const noexcept;
    void clear_layers(ecs::Entity entity) noexcept;

    // --- Rank 21 Visual Animation Graph (.stanim) ---
    [[nodiscard]] Status bind_anim_graph(ecs::Entity entity, const AnimGraph& graph);
    void bind_compiled_anim_graph(ecs::Entity entity, CompiledAnimGraph compiled);
    void clear_anim_graph(ecs::Entity entity) noexcept;
    [[nodiscard]] AnimGraphInstance* get_anim_graph(ecs::Entity entity) noexcept;
    [[nodiscard]] const AnimGraphInstance* get_anim_graph(ecs::Entity entity) const noexcept;
    [[nodiscard]] bool has_anim_graph(ecs::Entity entity) const noexcept;
    [[nodiscard]] size_t anim_graph_count() const noexcept;
    bool scrub_anim_graph(ecs::Entity entity, float time_sec, ecs::World& world);
    // Re-evaluates the bound AnimGraph at its current snapshot timestamps/params without advancing
    // time, firing events, or triggering transitions, updating base_pose, local_pose, morphs, and skin matrices.
    bool evaluate_anim_graph_pose(ecs::Entity entity, ecs::World& world);
    // Re-evaluates a non-AnimGraph entity's clip / state-machine / layered pose, morphs, IK, and
    // skin matrices at its current timestamps without advancing time or firing events.
    bool evaluate_entity_pose(ecs::Entity entity, ecs::World& world);

    // --- Rank 12 Inverse Kinematics (2-Bone & FABRIK) ---
    size_t add_two_bone_ik(ecs::Entity entity, TwoBoneIkParams params);
    bool set_two_bone_ik(ecs::Entity entity, size_t idx, const TwoBoneIkParams& params) noexcept;
    [[nodiscard]] TwoBoneIkResult last_two_bone_ik_result(ecs::Entity entity, size_t idx) const noexcept;
    [[nodiscard]] std::span<const TwoBoneIkParams> entity_two_bone_iks(ecs::Entity entity) const noexcept;
    void set_entity_two_bone_iks(ecs::Entity entity, std::span<const TwoBoneIkParams> iks);

    size_t add_fabrik_ik(ecs::Entity entity, FabrikIkParams params);
    bool set_fabrik_ik(ecs::Entity entity, size_t idx, const FabrikIkParams& params) noexcept;
    [[nodiscard]] FabrikIkResult last_fabrik_ik_result(ecs::Entity entity, size_t idx) const noexcept;
    [[nodiscard]] std::span<const FabrikIkParams> entity_fabrik_iks(ecs::Entity entity) const noexcept;
    void set_entity_fabrik_iks(ecs::Entity entity, std::span<const FabrikIkParams> iks);

    void clear_ik(ecs::Entity entity) noexcept;

    // --- Rank 8 Motion Matching, Inertialization & Procedural IK ---
    void set_ik_raycast_callback(IkRaycastFn fn) noexcept { ik_raycast_fn_ = std::move(fn); }
    [[nodiscard]] const IkRaycastFn& ik_raycast_callback() const noexcept { return ik_raycast_fn_; }
    void set_defer_procedural_ik_to_post_physics(bool defer) noexcept {
        defer_procedural_ik_to_post_physics_ = defer;
    }
    [[nodiscard]] bool defer_procedural_ik_to_post_physics() const noexcept {
        return defer_procedural_ik_to_post_physics_;
    }

    void set_motion_matcher(ecs::Entity entity, MotionMatcherInstance matcher);
    [[nodiscard]] MotionMatcherInstance* get_motion_matcher(ecs::Entity entity) noexcept;
    [[nodiscard]] const MotionMatcherInstance* get_motion_matcher(ecs::Entity entity) const noexcept;
    void clear_motion_matcher(ecs::Entity entity) noexcept;

    void enable_inertializer(ecs::Entity entity,
                             float half_life_sec = 0.12f,
                             InertializeMode mode = InertializeMode::CriticallyDampedSpring);
    void disable_inertializer(ecs::Entity entity) noexcept;
    [[nodiscard]] InertializerState* get_inertializer(ecs::Entity entity) noexcept;
    [[nodiscard]] const InertializerState* get_inertializer(ecs::Entity entity) const noexcept;
    void set_inertializer_state(ecs::Entity entity, InertializerState state);

    void set_foot_placement(ecs::Entity entity, FootPlacementConfig config);
    [[nodiscard]] FootPlacementConfig foot_placement_config(ecs::Entity entity) const noexcept;
    [[nodiscard]] FootPlacementState foot_placement_state(ecs::Entity entity) const noexcept;
    [[nodiscard]] FootPlacementResult last_foot_placement_result(ecs::Entity entity) const noexcept;
    void restore_foot_placement(ecs::Entity entity, FootPlacementConfig config, FootPlacementState state);
    void clear_foot_placement(ecs::Entity entity) noexcept;

    size_t add_aim_ik(ecs::Entity entity, AimIkConfig config);
    bool set_aim_ik(ecs::Entity entity, size_t idx, const AimIkConfig& config) noexcept;
    [[nodiscard]] AimIkResult last_aim_ik_result(ecs::Entity entity, size_t idx) const noexcept;
    [[nodiscard]] std::span<const AimIkConfig> entity_aim_iks(ecs::Entity entity) const noexcept;
    [[nodiscard]] std::span<const AimIkState> entity_aim_ik_states(ecs::Entity entity) const noexcept;
    void set_entity_aim_iks(ecs::Entity entity,
                            std::span<const AimIkConfig> cfgs,
                            std::span<const AimIkState> states = {});

    size_t add_hand_ik(ecs::Entity entity, HandIkConfig config);
    bool set_hand_ik(ecs::Entity entity, size_t idx, const HandIkConfig& config) noexcept;
    [[nodiscard]] HandIkResult last_hand_ik_result(ecs::Entity entity, size_t idx) const noexcept;
    [[nodiscard]] std::span<const HandIkConfig> entity_hand_iks(ecs::Entity entity) const noexcept;
    [[nodiscard]] std::span<const HandIkState> entity_hand_ik_states(ecs::Entity entity) const noexcept;
    void set_entity_hand_iks(ecs::Entity entity,
                             std::span<const HandIkConfig> cfgs,
                             std::span<const HandIkState> states = {});

    void clear_procedural_ik(ecs::Entity entity) noexcept;

    // --- P2 Rank 13 Cross-Skeleton Retargeter & Procedural Control Rig ---
    struct EntityRetargetBinding {
        ecs::Entity source_entity = ecs::Entity::null(); // live pose source entity (optional)
        uint64_t source_asset_id = 0u;                   // source skinned asset (required if source_entity is null)
        uint32_t source_clip_index = 0u;                 // clip index when sampling from source_asset_id directly
        float time_sec = 0.0f;
        bool looping = true;
        bool enabled = true;
        CompiledRetargetMapping mapping{};
    };

    [[nodiscard]] Status set_entity_retarget_from_entity(ecs::Entity dst_entity,
                                                         ecs::Entity src_entity,
                                                         const RetargetProfile& profile);
    [[nodiscard]] Status set_entity_retarget_from_asset(ecs::Entity dst_entity,
                                                        uint64_t src_asset_id,
                                                        uint32_t src_clip_index,
                                                        const RetargetProfile& profile,
                                                        bool looping = true);
    void clear_entity_retargeter(ecs::Entity entity) noexcept;
    [[nodiscard]] bool has_entity_retargeter(ecs::Entity entity) const noexcept;
    [[nodiscard]] const EntityRetargetBinding* get_entity_retargeter(ecs::Entity entity) const noexcept;
    [[nodiscard]] RetargetPoseStats last_retarget_stats(ecs::Entity entity) const noexcept;

    [[nodiscard]] Status bind_control_rig(ecs::Entity entity, const ControlRigGraph& graph);
    void bind_compiled_control_rig(ecs::Entity entity, CompiledControlRig compiled);
    void clear_control_rig(ecs::Entity entity) noexcept;
    [[nodiscard]] ControlRigInstance* get_control_rig(ecs::Entity entity) noexcept;
    [[nodiscard]] const ControlRigInstance* get_control_rig(ecs::Entity entity) const noexcept;
    [[nodiscard]] bool has_control_rig(ecs::Entity entity) const noexcept;

    // --- P2 Rank 14 Motion Warping & Contextual Character Interaction ---
    void set_motion_warp_physics_world(const physics::PhysicsWorld* physics) noexcept {
        motion_warp_physics_ = physics;
    }
    [[nodiscard]] const physics::PhysicsWorld* motion_warp_physics_world() const noexcept {
        return motion_warp_physics_;
    }
    [[nodiscard]] Status bind_motion_warp_track(ecs::Entity entity, const MotionWarpTrack& track);
    void bind_motion_warper(ecs::Entity entity, MotionWarpInstance warper);
    void clear_motion_warper(ecs::Entity entity) noexcept;
    [[nodiscard]] MotionWarpInstance* get_motion_warper(ecs::Entity entity) noexcept;
    [[nodiscard]] const MotionWarpInstance* get_motion_warper(ecs::Entity entity) const noexcept;
    [[nodiscard]] bool has_motion_warper(ecs::Entity entity) const noexcept;

    // --- Rank 12 Root Motion ---
    void set_root_motion_config(ecs::Entity entity, RootMotionConfig config);
    [[nodiscard]] RootMotionConfig root_motion_config(ecs::Entity entity) const noexcept;
    [[nodiscard]] bool has_root_motion_entities() const noexcept;
    // Returns accumulated root motion since last consume and resets accumulator to identity.
    [[nodiscard]] RootMotionDelta consume_root_motion(ecs::Entity entity) noexcept;
    [[nodiscard]] RootMotionDelta last_root_motion(ecs::Entity entity) const noexcept;
    [[nodiscard]] RootMotionDelta pending_root_motion(ecs::Entity entity) const noexcept;
    void set_root_motion_state(ecs::Entity entity,
                               RootMotionDelta last_rm,
                               RootMotionDelta pending_rm) noexcept;
    void reset_pending_root_motion(ecs::Entity entity) noexcept;

    // --- Rank 12 Animation Events / Notifies ---
    void add_event_callback(AnimEventCallback callback);
    void clear_event_callbacks() noexcept;
    [[nodiscard]] std::span<const FiredAnimEvent> last_frame_events() const noexcept { return last_events_; }

    // --- Rank 12 Morph Targets / Blendshapes ---
    [[nodiscard]] std::span<const float> entity_morph_weights(ecs::Entity entity) const noexcept;
    void set_entity_morph_weights(ecs::Entity entity, std::span<const float> weights);
    [[nodiscard]] const std::unordered_map<uint32_t, float>* entity_morph_overrides(ecs::Entity entity) const noexcept;
    void set_morph_weight_override(ecs::Entity entity, uint32_t target_index, float weight);
    void clear_morph_weight_overrides(ecs::Entity entity) noexcept;

    [[nodiscard]] bool is_using_state_machine(ecs::Entity entity) const noexcept;
    void set_use_state_machine(ecs::Entity entity, bool enabled) noexcept;

    // Advances animation clips / state machines / layers, extracts root motion, fires events,
    // solves IK constraints, and evaluates CPU skinning matrices.
    void update(ecs::World& world, float dt);

    // Re-evaluates IK constraints and skinning matrices from the current post-layer base pose
    // without advancing animation time or re-firing events (for post-physics IK refresh).
    // When `proc_ik_dt > 0.0f`, advances procedural FootPlacement / Aim / Hand IK smoothing springs
    // using live post-physics world transforms and `ik_raycast_fn_`.
    void refresh_ik_and_skin_matrices(ecs::World& world, float proc_ik_dt = 0.0f);

    [[nodiscard]] std::span<const Mat4> entity_skin_matrices(ecs::Entity entity) const noexcept;
    [[nodiscard]] std::span<const PoseTrs> entity_local_pose(ecs::Entity entity) const noexcept;
    [[nodiscard]] int32_t find_entity_joint_index(ecs::Entity entity, std::string_view joint_name) const noexcept;
    bool compute_entity_joint_world_matrices(ecs::Entity entity,
                                             const ecs::World& world,
                                             std::vector<Mat4>& out_world_matrices) const;

    [[nodiscard]] uint64_t tracked_bytes() const noexcept { return tracked_bytes_; }
    [[nodiscard]] size_t bound_entity_count() const noexcept { return entities_.size(); }
    [[nodiscard]] size_t skinned_asset_count() const noexcept { return assets_.size(); }

    // Complete entity animation snapshot/restore for transactional rollback (Rank 3).
    struct EntityAnimSnapshot {
        ecs::Entity entity = ecs::Entity::null();
        uint64_t asset_id = 0u;
        bool use_state_machine = false;
        AnimationStateMachine state_machine;
        std::optional<AnimGraphInstance> anim_graph;
        std::vector<AnimLayer> layers;
        std::vector<TwoBoneIkParams> two_bone_iks;
        std::vector<TwoBoneIkResult> two_bone_ik_results;
        std::vector<FabrikIkParams> fabrik_iks;
        std::vector<FabrikIkResult> fabrik_ik_results;
        RootMotionConfig root_motion_cfg{};
        RootMotionDelta last_root_motion{};
        RootMotionDelta pending_root_motion{};
        std::vector<PoseTrs> base_pose;
        std::vector<PoseTrs> local_pose;
        std::vector<Mat4> skin_matrices;
        std::vector<float> morph_weights;
        std::unordered_map<uint32_t, float> morph_overrides;
        std::optional<MotionMatcherInstance> motion_matcher;
        InertializerState inertializer{};
        FootPlacementConfig foot_placement_cfg{};
        FootPlacementState foot_placement_state{};
        FootPlacementResult last_foot_placement_result{};
        std::vector<AimIkConfig> aim_iks;
        std::vector<AimIkState> aim_ik_states;
        std::vector<AimIkResult> aim_ik_results;
        std::vector<HandIkConfig> hand_iks;
        std::vector<HandIkState> hand_ik_states;
        std::vector<HandIkResult> hand_ik_results;
        std::optional<EntityRetargetBinding> retarget;
        RetargetPoseStats last_retarget_stats{};
        std::optional<ControlRigInstance> control_rig;
        std::optional<MotionWarpInstance> motion_warper;
    };

    struct SkinnedAssetSnapshot {
        uint64_t asset_id = 0u;
        std::string uri;
        SkinnedMeshAsset asset;
    };

    [[nodiscard]] std::vector<EntityAnimSnapshot> capture_all_entity_snapshots() const;
    [[nodiscard]] std::vector<SkinnedAssetSnapshot> capture_all_skinned_assets() const;
    void restore_entity_snapshot(ecs::Entity target, const EntityAnimSnapshot& snap);

    // Deterministic FNV-1a state hash across all bound animated entities, graphs, layers, poses, and morphs.
    [[nodiscard]] uint64_t compute_state_hash(const ecs::World* world = nullptr) const noexcept;

protected:
    struct AssetEntry {
        std::string uri;
        SkinnedMeshAsset asset;
        uint64_t tracked_bytes = 0;
    };

    struct EntityAnimState {
        uint64_t asset_id = 0;
        bool use_state_machine = false;
        AnimationStateMachine state_machine;
        std::optional<AnimGraphInstance> anim_graph;
        std::vector<AnimLayer> layers;
        std::vector<TwoBoneIkParams> two_bone_iks;
        std::vector<TwoBoneIkResult> two_bone_ik_results;
        std::vector<FabrikIkParams> fabrik_iks;
        std::vector<FabrikIkResult> fabrik_ik_results;
        RootMotionConfig root_motion_cfg{};
        RootMotionDelta last_root_motion{};
        RootMotionDelta pending_root_motion{};
        std::vector<PoseTrs> base_pose;
        std::vector<PoseTrs> local_pose;
        std::vector<Mat4> skin_matrices;
        std::vector<float> morph_weights;
        std::unordered_map<uint32_t, float> morph_overrides;
        std::optional<MotionMatcherInstance> motion_matcher;
        InertializerState inertializer{};
        FootPlacementConfig foot_placement_cfg{};
        FootPlacementState foot_placement_state{};
        FootPlacementResult last_foot_placement_result{};
        std::vector<AimIkConfig> aim_iks;
        std::vector<AimIkState> aim_ik_states;
        std::vector<AimIkResult> aim_ik_results;
        std::vector<HandIkConfig> hand_iks;
        std::vector<HandIkState> hand_ik_states;
        std::vector<HandIkResult> hand_ik_results;
        std::optional<EntityRetargetBinding> retarget;
        RetargetPoseStats last_retarget_stats{};
        std::optional<ControlRigInstance> control_rig;
        std::optional<MotionWarpInstance> motion_warper;
        uint64_t tracked_bytes = 0;

        [[nodiscard]] bool has_advanced_anim_state() const noexcept {
            return motion_matcher.has_value() || inertializer.enabled ||
                   foot_placement_cfg.enabled || !aim_iks.empty() || !hand_iks.empty();
        }
    };

    void shutdown_cpu() noexcept;
    [[nodiscard]] static uint64_t compute_asset_bytes(const SkinnedMeshAsset& asset) noexcept;
    void update_entity_tracked_bytes(EntityAnimState& inst);
    void solve_entity_ik_and_skin(const Skeleton& skel,
                                  EntityAnimState& inst,
                                  const Mat4& entity_world_matrix,
                                  const ecs::World& world,
                                  float proc_ik_dt,
                                  bool apply_procedural_ik);

    std::unordered_map<uint64_t, AssetEntry> assets_;
    std::unordered_map<std::string, uint64_t> uri_to_id_;
    std::unordered_map<uint64_t, EntityAnimState> entities_;
    std::vector<AnimEventCallback> event_callbacks_;
    std::vector<FiredAnimEvent> last_events_;
    IkRaycastFn ik_raycast_fn_{};
    const physics::PhysicsWorld* motion_warp_physics_ = nullptr;
    bool defer_procedural_ik_to_post_physics_ = false;

    const ecs::World* last_world_ = nullptr;
    uint64_t tracked_bytes_ = 0;
};

} // namespace stratum::animation
