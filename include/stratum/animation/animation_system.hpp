#pragma once

#include "stratum/animation/anim_graph.hpp"
#include "stratum/animation/gltf_skin.hpp"
#include "stratum/animation/ik.hpp"
#include "stratum/animation/layers.hpp"
#include "stratum/animation/root_motion.hpp"
#include "stratum/animation/skinning_gpu.hpp"
#include "stratum/animation/state_machine.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/render/renderer.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::animation {

class AnimationSystem {
public:
    AnimationSystem() = default;
    ~AnimationSystem();

    AnimationSystem(const AnimationSystem&) = delete;
    AnimationSystem& operator=(const AnimationSystem&) = delete;

    // Initializes GPU skinning against a live VkContext or initialized Renderer
    // (optional if running CPU-only animation).
    [[nodiscard]] Status init(rhi::VkContext& ctx);
    [[nodiscard]] Status init(render::Renderer& renderer);
    void shutdown() noexcept;

    [[nodiscard]] Result<uint64_t> load_skinned_asset(std::string_view uri,
                                                      const std::filesystem::path& base_dir = {},
                                                      assets::AssetRegistry* registry = nullptr);

    uint64_t register_skinned_asset(std::string_view uri,
                                    SkinnedMeshAsset asset,
                                    assets::AssetRegistry* registry = nullptr);

    [[nodiscard]] const SkinnedMeshAsset* get_skinned_asset(uint64_t asset_id) const noexcept;
    [[nodiscard]] SkinnedMeshAsset* get_skinned_asset_mutable(uint64_t asset_id) noexcept;
    bool add_clip_event(uint64_t asset_id, uint32_t clip_index, AnimEvent event);
    bool unload_skinned_asset(uint64_t asset_id) noexcept;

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

    // --- Rank 12 Inverse Kinematics (2-Bone & FABRIK) ---
    size_t add_two_bone_ik(ecs::Entity entity, TwoBoneIkParams params);
    bool set_two_bone_ik(ecs::Entity entity, size_t idx, const TwoBoneIkParams& params) noexcept;
    [[nodiscard]] TwoBoneIkResult last_two_bone_ik_result(ecs::Entity entity, size_t idx) const noexcept;

    size_t add_fabrik_ik(ecs::Entity entity, FabrikIkParams params);
    bool set_fabrik_ik(ecs::Entity entity, size_t idx, const FabrikIkParams& params) noexcept;
    [[nodiscard]] FabrikIkResult last_fabrik_ik_result(ecs::Entity entity, size_t idx) const noexcept;

    void clear_ik(ecs::Entity entity) noexcept;

    // --- Rank 12 Root Motion ---
    void set_root_motion_config(ecs::Entity entity, RootMotionConfig config);
    [[nodiscard]] RootMotionConfig root_motion_config(ecs::Entity entity) const noexcept;
    [[nodiscard]] bool has_root_motion_entities() const noexcept;
    // Returns accumulated root motion since last consume and resets accumulator to identity.
    [[nodiscard]] RootMotionDelta consume_root_motion(ecs::Entity entity) noexcept;
    [[nodiscard]] RootMotionDelta last_root_motion(ecs::Entity entity) const noexcept;
    void reset_pending_root_motion(ecs::Entity entity) noexcept;

    // --- Rank 12 Animation Events / Notifies ---
    void add_event_callback(AnimEventCallback callback);
    void clear_event_callbacks() noexcept;
    [[nodiscard]] std::span<const FiredAnimEvent> last_frame_events() const noexcept { return last_events_; }

    // --- Rank 12 Morph Targets / Blendshapes ---
    [[nodiscard]] std::span<const float> entity_morph_weights(ecs::Entity entity) const noexcept;
    void set_morph_weight_override(ecs::Entity entity, uint32_t target_index, float weight);
    void clear_morph_weight_overrides(ecs::Entity entity) noexcept;

    // Advances animation clips / state machines / layers, extracts root motion, fires events,
    // solves IK constraints, and evaluates CPU skinning matrices.
    void update(ecs::World& world, float dt);

    // Re-evaluates IK constraints and skinning matrices from the current post-layer base pose
    // without advancing animation time or re-firing events (for post-physics IK refresh).
    void refresh_ik_and_skin_matrices(ecs::World& world);

    [[nodiscard]] std::span<const Mat4> entity_skin_matrices(ecs::Entity entity) const noexcept;
    [[nodiscard]] std::span<const PoseTrs> entity_local_pose(ecs::Entity entity) const noexcept;
    [[nodiscard]] int32_t find_entity_joint_index(ecs::Entity entity, std::string_view joint_name) const noexcept;
    bool compute_entity_joint_world_matrices(ecs::Entity entity,
                                             const ecs::World& world,
                                             std::vector<Mat4>& out_world_matrices) const;

    // Registers AnimationSystem with Renderer::set_skinning_callback so skinned entities
    // automatically skin into per-frame vertex_buf_ slices across Shadow and PBR passes.
    void register_with_renderer(render::Renderer& renderer, const ecs::World* world = nullptr);
    void detach_renderer() noexcept;

    void dispatch_skinning(const render::SkinningDispatchContext& ctx,
                           render::Renderer& renderer,
                           const ecs::World& world);

    [[nodiscard]] GpuSkinningSystem& gpu_skinning() noexcept { return gpu_; }
    [[nodiscard]] const GpuSkinningSystem& gpu_skinning() const noexcept { return gpu_; }
    [[nodiscard]] uint64_t tracked_bytes() const noexcept { return tracked_bytes_; }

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
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

private:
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
        uint64_t tracked_bytes = 0;
    };

    static void renderer_skinning_callback(const render::SkinningDispatchContext& ctx,
                                           void* user_data);

    [[nodiscard]] static uint64_t compute_asset_bytes(const SkinnedMeshAsset& asset) noexcept;
    void update_entity_tracked_bytes(EntityAnimState& inst);
    void solve_entity_ik_and_skin(const Skeleton& skel, EntityAnimState& inst);

    GpuSkinningSystem gpu_;
    std::unordered_map<uint64_t, AssetEntry> assets_;
    std::unordered_map<std::string, uint64_t> uri_to_id_;
    std::unordered_map<uint64_t, EntityAnimState> entities_;
    std::vector<AnimEventCallback> event_callbacks_;
    std::vector<FiredAnimEvent> last_events_;

    render::Renderer* bound_renderer_ = nullptr;
    const ecs::World* bound_world_ = nullptr;
    const ecs::World* last_world_ = nullptr;
    uint64_t tracked_bytes_ = 0;
};

} // namespace stratum::animation
