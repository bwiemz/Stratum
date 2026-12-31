#include "stratum/animation/animation_cpu.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/profiler.hpp"

#include <algorithm>
#include <bit>

namespace stratum::animation {

namespace {

Mat4 entity_world_matrix_for(ecs::Entity e, const ecs::World& world) noexcept {
    if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
        return tf->dirty
            ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
            : tf->world_matrix;
    }
    return Mat4::identity();
}

std::filesystem::path resolve_uri_path(std::string_view uri,
                                       const std::filesystem::path& base_dir) {
    std::string_view raw = uri;
    if (raw.starts_with("file://")) {
        raw.remove_prefix(7);
    }
    std::filesystem::path p(raw);
    if (p.is_relative() && !base_dir.empty()) {
        return base_dir / p;
    }
    return p;
}

} // namespace

AnimationSystemCpu::~AnimationSystemCpu() {
    shutdown_cpu();
}

uint64_t AnimationSystemCpu::compute_asset_bytes(const SkinnedMeshAsset& asset) noexcept {
    uint64_t bytes =
        static_cast<uint64_t>(asset.skeleton.joints.size()) * sizeof(Joint) +
        static_cast<uint64_t>(asset.rest_mesh.vertices.size()) * sizeof(assets::PackedVertex) +
        static_cast<uint64_t>(asset.rest_mesh.indices.size()) * sizeof(uint32_t) +
        static_cast<uint64_t>(asset.skinned_vertices.size()) * sizeof(SkinnedVertex) +
        static_cast<uint64_t>(asset.morph_targets.deltas.size()) * sizeof(MorphVertexDelta) +
        static_cast<uint64_t>(asset.morph_targets.default_weights.size()) * sizeof(float);
    for (const AnimationClip& c : asset.clips) {
        for (const JointTrack& tr : c.tracks) {
            bytes += static_cast<uint64_t>(tr.positions.size()) * sizeof(KeyframeVec3);
            bytes += static_cast<uint64_t>(tr.rotations.size()) * sizeof(KeyframeQuat);
            bytes += static_cast<uint64_t>(tr.scales.size()) * sizeof(KeyframeVec3);
        }
        for (const MorphWeightTrack& mt : c.morph_tracks) {
            for (const KeyframeMorphWeights& kf : mt.keys) {
                bytes += static_cast<uint64_t>(kf.values.size() + kf.in_tangent.size() + kf.out_tangent.size()) * sizeof(float);
            }
        }
    }
    return bytes;
}

void AnimationSystemCpu::update_entity_tracked_bytes(EntityAnimState& inst) {
    const uint64_t new_bytes =
        static_cast<uint64_t>(inst.base_pose.size()) * sizeof(PoseTrs) +
        static_cast<uint64_t>(inst.local_pose.size()) * sizeof(PoseTrs) +
        static_cast<uint64_t>(inst.skin_matrices.size()) * sizeof(Mat4) +
        static_cast<uint64_t>(inst.morph_weights.size()) * sizeof(float) +
        static_cast<uint64_t>(inst.inertializer.offsets.size()) * sizeof(InertializerJointOffset) +
        static_cast<uint64_t>(inst.inertializer.prev_output_pose.size()) * sizeof(PoseTrs) +
        static_cast<uint64_t>(inst.inertializer.prev_output_vel.size()) * sizeof(JointVelocity) +
        (inst.control_rig.has_value()
            ? static_cast<uint64_t>(inst.control_rig->node_count()) *
                  (sizeof(ControlRigSpringBoneState) + sizeof(ControlRigAimState) + sizeof(ControlRigTargetOverride))
            : 0ULL) +
        (inst.motion_warper.has_value()
            ? (sizeof(MotionWarpRuntimeState) +
               static_cast<uint64_t>(inst.motion_warper->track().windows.size()) * sizeof(MotionWarpWindow))
            : 0ULL);
    if (new_bytes > inst.tracked_bytes) {
        const uint64_t diff = new_bytes - inst.tracked_bytes;
        MemoryTracker::record_alloc(MemoryTag::Animation, diff);
        tracked_bytes_ += diff;
    } else if (inst.tracked_bytes > new_bytes) {
        const uint64_t diff = inst.tracked_bytes - new_bytes;
        MemoryTracker::record_free(MemoryTag::Animation, diff);
        tracked_bytes_ -= diff;
    }
    inst.tracked_bytes = new_bytes;
}

void AnimationSystemCpu::solve_entity_ik_and_skin(const Skeleton& skel,
                                                  EntityAnimState& inst,
                                                  const Mat4& entity_world_matrix,
                                                  const ecs::World& world,
                                                  float proc_ik_dt,
                                                  bool apply_procedural_ik) {
    inst.local_pose = inst.base_pose;
    inst.two_bone_ik_results.resize(inst.two_bone_iks.size());
    for (size_t i = 0; i < inst.two_bone_iks.size(); ++i) {
        inst.two_bone_ik_results[i] = solve_two_bone_ik(skel, inst.local_pose, inst.two_bone_iks[i]);
    }
    inst.fabrik_ik_results.resize(inst.fabrik_iks.size());
    for (size_t i = 0; i < inst.fabrik_iks.size(); ++i) {
        inst.fabrik_ik_results[i] = solve_fabrik_ik(skel, inst.local_pose, inst.fabrik_iks[i]);
    }
    if (apply_procedural_ik) {
        if (inst.foot_placement_cfg.enabled) {
            const FootLockSolver* fl = (inst.motion_matcher.has_value() && inst.motion_matcher->is_enabled())
                ? &inst.motion_matcher->foot_lock()
                : nullptr;
            inst.last_foot_placement_result = FootPlacementSolver::solve(
                skel, inst.local_pose, entity_world_matrix,
                inst.foot_placement_cfg, inst.foot_placement_state,
                ik_raycast_fn_, proc_ik_dt, fl);
        }
        inst.aim_ik_states.resize(inst.aim_iks.size());
        inst.aim_ik_results.resize(inst.aim_iks.size());
        for (size_t i = 0; i < inst.aim_iks.size(); ++i) {
            inst.aim_ik_results[i] = AimLookAtSolver::solve(
                skel, inst.local_pose, entity_world_matrix,
                inst.aim_iks[i], inst.aim_ik_states[i], proc_ik_dt);
        }
        inst.hand_ik_states.resize(inst.hand_iks.size());
        inst.hand_ik_results.resize(inst.hand_iks.size());
        for (size_t i = 0; i < inst.hand_iks.size(); ++i) {
            inst.hand_ik_results[i] = HandContactSolver::solve(
                skel, inst.local_pose, entity_world_matrix,
                inst.hand_iks[i], inst.hand_ik_states[i], proc_ik_dt, &world);
        }
        if (inst.control_rig.has_value() && inst.control_rig->is_valid() && inst.control_rig->is_enabled()) {
            inst.control_rig->evaluate(skel, inst.local_pose, proc_ik_dt, entity_world_matrix);
        }
    }
    compute_skin_matrices(skel, inst.local_pose, inst.skin_matrices);
}

void AnimationSystemCpu::shutdown_cpu() noexcept {
    for (const auto& [id, entry] : assets_) {
        (void)id;
        MemoryTracker::record_free(MemoryTag::Animation, entry.tracked_bytes);
    }
    for (const auto& [eid, inst] : entities_) {
        (void)eid;
        MemoryTracker::record_free(MemoryTag::Animation, inst.tracked_bytes);
    }
    tracked_bytes_ = 0;
    assets_.clear();
    uri_to_id_.clear();
    entities_.clear();
    event_callbacks_.clear();
    last_events_.clear();
    ik_raycast_fn_ = nullptr;
    motion_warp_physics_ = nullptr;
    last_world_ = nullptr;
}

void AnimationSystemCpu::shutdown() noexcept {
    shutdown_cpu();
}

Result<uint64_t> AnimationSystemCpu::load_skinned_asset(std::string_view uri,
                                                        const std::filesystem::path& base_dir,
                                                        assets::AssetRegistry* registry) {
    if (uri.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty skinned asset URI"));
    }

    const std::string key(uri);
    if (auto it = uri_to_id_.find(key); it != uri_to_id_.end()) {
        if (registry && !registry->find_id(uri)) {
            if (const auto* entry = get_skinned_asset(it->second)) {
                registry->register_mesh(uri, entry->rest_mesh);
            }
        }
        return it->second;
    }

    const std::filesystem::path path = resolve_uri_path(uri, base_dir);
    auto loaded = load_gltf_skinned(path);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }

    return register_skinned_asset(uri, std::move(*loaded), registry);
}

uint64_t AnimationSystemCpu::register_skinned_asset(std::string_view uri,
                                                    SkinnedMeshAsset asset,
                                                    assets::AssetRegistry* registry) {
    const uint64_t id = assets::AssetRegistry::compute_asset_id(uri);
    unload_skinned_asset(id);

    if (registry != nullptr) {
        registry->register_mesh(uri, asset.rest_mesh);
    }

    const uint64_t bytes = compute_asset_bytes(asset);
    MemoryTracker::record_alloc(MemoryTag::Animation, bytes);
    tracked_bytes_ += bytes;

    std::string uri_str(uri);
    uri_to_id_[uri_str] = id;
    assets_.emplace(id, AssetEntry{std::move(uri_str), std::move(asset), bytes});
    return id;
}

const SkinnedMeshAsset* AnimationSystemCpu::get_skinned_asset(uint64_t asset_id) const noexcept {
    auto it = assets_.find(asset_id);
    return (it != assets_.end()) ? &it->second.asset : nullptr;
}

SkinnedMeshAsset* AnimationSystemCpu::get_skinned_asset_mutable(uint64_t asset_id) noexcept {
    auto it = assets_.find(asset_id);
    return (it != assets_.end()) ? &it->second.asset : nullptr;
}

bool AnimationSystemCpu::add_clip_event(uint64_t asset_id, uint32_t clip_index, AnimEvent event) {
    SkinnedMeshAsset* asset = get_skinned_asset_mutable(asset_id);
    if (!asset || clip_index >= asset->clips.size()) {
        return false;
    }
    asset->clips[clip_index].events.push_back(std::move(event));
    asset->clips[clip_index].sort_and_finalize();
    return true;
}

bool AnimationSystemCpu::unload_skinned_asset(uint64_t asset_id) noexcept {
    auto it = assets_.find(asset_id);
    if (it == assets_.end()) {
        return false;
    }
    MemoryTracker::record_free(MemoryTag::Animation, it->second.tracked_bytes);
    tracked_bytes_ -= it->second.tracked_bytes;
    uri_to_id_.erase(it->second.uri);
    assets_.erase(it);
    return true;
}

AnimationStateMachine& AnimationSystemCpu::bind_entity(ecs::Entity entity, uint64_t asset_id) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.asset_id = asset_id;
    inst.use_state_machine = true;
    inst.state_machine = AnimationStateMachine{};
    inst.anim_graph.reset();
    inst.layers.clear();
    inst.two_bone_iks.clear();
    inst.two_bone_ik_results.clear();
    inst.fabrik_iks.clear();
    inst.fabrik_ik_results.clear();
    inst.morph_overrides.clear();
    inst.root_motion_cfg = RootMotionConfig{};
    inst.last_root_motion = RootMotionDelta::identity();
    inst.pending_root_motion = RootMotionDelta::identity();
    inst.motion_matcher.reset();
    inst.inertializer = InertializerState{};
    inst.foot_placement_cfg = FootPlacementConfig{};
    inst.foot_placement_state.reset();
    inst.last_foot_placement_result = FootPlacementResult{};
    inst.aim_iks.clear();
    inst.aim_ik_states.clear();
    inst.aim_ik_results.clear();
    inst.hand_iks.clear();
    inst.hand_ik_states.clear();
    inst.hand_ik_results.clear();
    inst.retarget.reset();
    inst.last_retarget_stats = RetargetPoseStats{};
    inst.control_rig.reset();
    inst.motion_warper.reset();

    if (const SkinnedMeshAsset* asset = get_skinned_asset(asset_id)) {
        const uint32_t jcount = asset->skeleton.joint_count();
        inst.base_pose.resize(jcount);
        inst.local_pose.resize(jcount);
        inst.skin_matrices.assign(jcount, Mat4::identity());
        asset->skeleton.fill_rest_pose(inst.base_pose);
        inst.local_pose = inst.base_pose;
        inst.morph_weights = asset->morph_targets.default_weights;
        inst.state_machine.bind(&asset->skeleton, asset->clips);
    }
    update_entity_tracked_bytes(inst);
    return inst.state_machine;
}

AnimationStateMachine* AnimationSystemCpu::get_state_machine(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? &it->second.state_machine : nullptr;
}

const AnimationStateMachine* AnimationSystemCpu::get_state_machine(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? &it->second.state_machine : nullptr;
}

void AnimationSystemCpu::unbind_entity(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return;
    }
    MemoryTracker::record_free(MemoryTag::Animation, it->second.tracked_bytes);
    tracked_bytes_ -= it->second.tracked_bytes;
    entities_.erase(it);
}

std::vector<AnimationSystemCpu::EntityAnimSnapshot> AnimationSystemCpu::capture_all_entity_snapshots() const {
    std::vector<EntityAnimSnapshot> out;
    out.reserve(entities_.size());
    for (const auto& [packed, inst] : entities_) {
        EntityAnimSnapshot s{};
        s.entity = ecs::Entity{
            static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
            static_cast<uint32_t>(packed >> 32u)
        };
        s.asset_id = inst.asset_id;
        s.use_state_machine = inst.use_state_machine;
        s.state_machine = inst.state_machine;
        s.anim_graph = inst.anim_graph;
        s.layers = inst.layers;
        s.two_bone_iks = inst.two_bone_iks;
        s.two_bone_ik_results = inst.two_bone_ik_results;
        s.fabrik_iks = inst.fabrik_iks;
        s.fabrik_ik_results = inst.fabrik_ik_results;
        s.root_motion_cfg = inst.root_motion_cfg;
        s.last_root_motion = inst.last_root_motion;
        s.pending_root_motion = inst.pending_root_motion;
        s.base_pose = inst.base_pose;
        s.local_pose = inst.local_pose;
        s.skin_matrices = inst.skin_matrices;
        s.morph_weights = inst.morph_weights;
        s.morph_overrides = inst.morph_overrides;
        s.motion_matcher = inst.motion_matcher;
        s.inertializer = inst.inertializer;
        s.foot_placement_cfg = inst.foot_placement_cfg;
        s.foot_placement_state = inst.foot_placement_state;
        s.last_foot_placement_result = inst.last_foot_placement_result;
        s.aim_iks = inst.aim_iks;
        s.aim_ik_states = inst.aim_ik_states;
        s.aim_ik_results = inst.aim_ik_results;
        s.hand_iks = inst.hand_iks;
        s.hand_ik_states = inst.hand_ik_states;
        s.hand_ik_results = inst.hand_ik_results;
        s.retarget = inst.retarget;
        s.last_retarget_stats = inst.last_retarget_stats;
        s.control_rig = inst.control_rig;
        s.motion_warper = inst.motion_warper;
        out.push_back(std::move(s));
    }
    return out;
}

std::vector<AnimationSystemCpu::SkinnedAssetSnapshot> AnimationSystemCpu::capture_all_skinned_assets() const {
    std::vector<SkinnedAssetSnapshot> out;
    out.reserve(assets_.size());
    for (const auto& [id, entry] : assets_) {
        out.push_back(SkinnedAssetSnapshot{id, entry.uri, entry.asset});
    }
    return out;
}

void AnimationSystemCpu::restore_entity_snapshot(ecs::Entity target, const EntityAnimSnapshot& snap) {
    if (!target.is_valid()) {
        return;
    }
    unbind_entity(target);
    EntityAnimState& inst = entities_[target.packed()];
    inst.asset_id = snap.asset_id;
    inst.use_state_machine = snap.use_state_machine;
    inst.state_machine = snap.state_machine;
    inst.anim_graph = snap.anim_graph;
    inst.layers = snap.layers;
    inst.two_bone_iks = snap.two_bone_iks;
    inst.two_bone_ik_results = snap.two_bone_ik_results;
    inst.fabrik_iks = snap.fabrik_iks;
    inst.fabrik_ik_results = snap.fabrik_ik_results;
    inst.root_motion_cfg = snap.root_motion_cfg;
    inst.last_root_motion = snap.last_root_motion;
    inst.pending_root_motion = snap.pending_root_motion;
    inst.base_pose = snap.base_pose;
    inst.local_pose = snap.local_pose;
    inst.skin_matrices = snap.skin_matrices;
    inst.morph_weights = snap.morph_weights;
    inst.morph_overrides = snap.morph_overrides;
    inst.motion_matcher = snap.motion_matcher;
    inst.inertializer = snap.inertializer;
    inst.foot_placement_cfg = snap.foot_placement_cfg;
    inst.foot_placement_state = snap.foot_placement_state;
    inst.last_foot_placement_result = snap.last_foot_placement_result;
    inst.aim_iks = snap.aim_iks;
    inst.aim_ik_states = snap.aim_ik_states;
    inst.aim_ik_results = snap.aim_ik_results;
    inst.hand_iks = snap.hand_iks;
    inst.hand_ik_states = snap.hand_ik_states;
    inst.hand_ik_results = snap.hand_ik_results;
    inst.retarget = snap.retarget;
    inst.last_retarget_stats = snap.last_retarget_stats;
    inst.control_rig = snap.control_rig;
    inst.motion_warper = snap.motion_warper;
    inst.tracked_bytes = 0u;
    if (const SkinnedMeshAsset* asset = get_skinned_asset(inst.asset_id)) {
        inst.state_machine.bind(&asset->skeleton, asset->clips);
    }
    update_entity_tracked_bytes(inst);
}

void AnimationSystemCpu::reclaim_orphaned_entities(const ecs::World& world) noexcept {
    for (auto it = entities_.begin(); it != entities_.end();) {
        const uint64_t packed = it->first;
        const ecs::Entity e{
            static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
            static_cast<uint32_t>(packed >> 32)
        };
        if (!world.is_alive(e) || !world.has<ecs::SkinnedMeshComponent>(e)) {
            MemoryTracker::record_free(MemoryTag::Animation, it->second.tracked_bytes);
            tracked_bytes_ -= it->second.tracked_bytes;
            it = entities_.erase(it);
        } else {
            ++it;
        }
    }
}

size_t AnimationSystemCpu::add_layer(ecs::Entity entity, AnimLayer layer) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.anim_graph.reset();
    const size_t idx = inst.layers.size();
    inst.layers.push_back(std::move(layer));
    return idx;
}

AnimLayer* AnimationSystemCpu::get_layer(ecs::Entity entity, size_t layer_index) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || layer_index >= it->second.layers.size()) {
        return nullptr;
    }
    return &it->second.layers[layer_index];
}

const AnimLayer* AnimationSystemCpu::get_layer(ecs::Entity entity, size_t layer_index) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || layer_index >= it->second.layers.size()) {
        return nullptr;
    }
    return &it->second.layers[layer_index];
}

size_t AnimationSystemCpu::layer_count(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.layers.size() : 0u;
}

void AnimationSystemCpu::clear_layers(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.layers.clear();
        it->second.anim_graph.reset();
    }
}

Status AnimationSystemCpu::bind_anim_graph(ecs::Entity entity, const AnimGraph& graph) {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Entity is not bound to a skeleton asset"));
    }
    const SkinnedMeshAsset* asset = get_skinned_asset(it->second.asset_id);
    if (!asset || asset->skeleton.joints.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Bound skeleton asset not found"));
    }
    auto compiled = compile_anim_graph(graph, asset->skeleton, asset->clips);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }
    bind_compiled_anim_graph(entity, std::move(*compiled));
    return {};
}

void AnimationSystemCpu::bind_compiled_anim_graph(ecs::Entity entity, CompiledAnimGraph compiled) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.root_motion_cfg = compiled.root_motion_cfg;
    inst.last_root_motion = RootMotionDelta::identity();
    inst.pending_root_motion = RootMotionDelta::identity();
    inst.anim_graph.emplace(std::move(compiled));
}

void AnimationSystemCpu::clear_anim_graph(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end() && it->second.anim_graph.has_value()) {
        it->second.anim_graph.reset();
        it->second.root_motion_cfg = RootMotionConfig{};
        it->second.last_root_motion = RootMotionDelta::identity();
        it->second.pending_root_motion = RootMotionDelta::identity();
    }
}

AnimGraphInstance* AnimationSystemCpu::get_anim_graph(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.anim_graph || !it->second.anim_graph->is_valid()) {
        return nullptr;
    }
    return &(*it->second.anim_graph);
}

const AnimGraphInstance* AnimationSystemCpu::get_anim_graph(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.anim_graph || !it->second.anim_graph->is_valid()) {
        return nullptr;
    }
    return &(*it->second.anim_graph);
}

bool AnimationSystemCpu::has_anim_graph(ecs::Entity entity) const noexcept {
    return get_anim_graph(entity) != nullptr;
}

size_t AnimationSystemCpu::anim_graph_count() const noexcept {
    size_t count = 0u;
    for (const auto& [eid, inst] : entities_) {
        (void)eid;
        if (inst.anim_graph && inst.anim_graph->is_valid()) {
            ++count;
        }
    }
    return count;
}

bool AnimationSystemCpu::scrub_anim_graph(ecs::Entity entity, float time_sec, ecs::World& world) {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.anim_graph || !it->second.anim_graph->is_valid()) {
        return false;
    }
    auto* sm = world.get<ecs::SkinnedMeshComponent>(entity);
    const uint64_t aid = sm ? sm->skeleton_asset_id : it->second.asset_id;
    const SkinnedMeshAsset* asset = get_skinned_asset(aid);
    if (!asset || asset->skeleton.joints.empty()) {
        return false;
    }
    const uint32_t jcount = asset->skeleton.joint_count();
    const uint32_t mcount = asset->morph_targets.target_count;
    EntityAnimState& inst = it->second;
    if (inst.base_pose.size() != jcount || inst.morph_weights.size() != mcount) {
        inst.asset_id = aid;
        inst.base_pose.resize(jcount);
        inst.local_pose.resize(jcount);
        inst.skin_matrices.assign(jcount, Mat4::identity());
        inst.morph_weights.assign(mcount, 0.0f);
        update_entity_tracked_bytes(inst);
    }
    inst.anim_graph->scrub_to(
        time_sec,
        asset->skeleton,
        asset->clips,
        asset->morph_targets.empty() ? nullptr : &asset->morph_targets,
        inst.local_pose,
        inst.morph_weights,
        inst.base_pose);
    for (const auto& [tidx, wval] : inst.morph_overrides) {
        if (tidx < inst.morph_weights.size()) {
            inst.morph_weights[tidx] = wval;
        }
    }
    for (size_t i = 0; i < inst.two_bone_iks.size(); ++i) {
        inst.two_bone_ik_results[i] = solve_two_bone_ik(asset->skeleton, inst.local_pose, inst.two_bone_iks[i]);
    }
    for (size_t i = 0; i < inst.fabrik_iks.size(); ++i) {
        inst.fabrik_ik_results[i] = solve_fabrik_ik(asset->skeleton, inst.local_pose, inst.fabrik_iks[i]);
    }
    compute_skin_matrices(asset->skeleton, inst.local_pose, inst.skin_matrices);
    if (sm) {
        sm->time_sec = inst.anim_graph->state_time_sec();
        sm->bone_count = jcount;
    }
    return true;
}

bool AnimationSystemCpu::evaluate_anim_graph_pose(ecs::Entity entity, ecs::World& world) {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.anim_graph || !it->second.anim_graph->is_valid()) {
        return false;
    }
    auto* sm = world.get<ecs::SkinnedMeshComponent>(entity);
    const uint64_t aid = sm ? sm->skeleton_asset_id : it->second.asset_id;
    const SkinnedMeshAsset* asset = get_skinned_asset(aid);
    if (!asset || asset->skeleton.joints.empty()) {
        return false;
    }
    const uint32_t jcount = asset->skeleton.joint_count();
    const uint32_t mcount = asset->morph_targets.target_count;
    EntityAnimState& inst = it->second;
    if (inst.base_pose.size() != jcount || inst.morph_weights.size() != mcount) {
        inst.asset_id = aid;
        inst.base_pose.resize(jcount);
        inst.local_pose.resize(jcount);
        inst.skin_matrices.assign(jcount, Mat4::identity());
        inst.morph_weights.assign(mcount, 0.0f);
        update_entity_tracked_bytes(inst);
    }
    const Mat4 entity_wm = entity_world_matrix_for(entity, world);
    inst.anim_graph->evaluate_current_pose(
        asset->skeleton,
        asset->clips,
        asset->morph_targets.empty() ? nullptr : &asset->morph_targets,
        inst.local_pose,
        inst.morph_weights,
        inst.base_pose,
        entity_wm,
        ik_raycast_fn_ ? &ik_raycast_fn_ : nullptr,
        &world);
    if (inst.motion_matcher.has_value() && inst.motion_matcher->is_valid() &&
        inst.motion_matcher->is_enabled()) {
        const float bw = inst.motion_matcher->blend_weight();
        if (bw > 1e-5f) {
            std::vector<PoseTrs> mm_pose(jcount);
            inst.motion_matcher->evaluate_current_pose(
                asset->skeleton, asset->clips, mm_pose, entity_wm, false);
            if (inst.inertializer.enabled && inst.inertializer.active) {
                inst.inertializer.apply_offsets(mm_pose);
            }
            if (!inst.foot_placement_cfg.enabled && inst.motion_matcher->foot_lock().config.enabled) {
                FootLockSolver fl_copy = inst.motion_matcher->foot_lock();
                fl_copy.update_and_solve(
                    0.0f, inst.motion_matcher->left_foot_planted(), inst.motion_matcher->right_foot_planted(),
                    entity_wm, asset->skeleton, mm_pose, true);
            }
            if (bw >= 0.9999f) {
                inst.base_pose = mm_pose;
            } else {
                blend_poses(inst.base_pose, mm_pose, bw, inst.base_pose);
            }
            inst.anim_graph->solve_ik_only(asset->skeleton, inst.base_pose, inst.local_pose,
                                           entity_wm, ik_raycast_fn_ ? &ik_raycast_fn_ : nullptr, 0.0f, &world);
        }
    } else if (inst.inertializer.enabled && inst.inertializer.active) {
        inst.inertializer.apply_offsets(inst.base_pose);
        inst.anim_graph->solve_ik_only(asset->skeleton, inst.base_pose, inst.local_pose,
                                       entity_wm, ik_raycast_fn_ ? &ik_raycast_fn_ : nullptr, 0.0f, &world);
    }
    for (const auto& [tidx, wval] : inst.morph_overrides) {
        if (tidx < inst.morph_weights.size()) {
            inst.morph_weights[tidx] = wval;
        }
    }
    for (size_t i = 0; i < inst.two_bone_iks.size(); ++i) {
        inst.two_bone_ik_results[i] = solve_two_bone_ik(asset->skeleton, inst.local_pose, inst.two_bone_iks[i]);
    }
    for (size_t i = 0; i < inst.fabrik_iks.size(); ++i) {
        inst.fabrik_ik_results[i] = solve_fabrik_ik(asset->skeleton, inst.local_pose, inst.fabrik_iks[i]);
    }
    if (inst.foot_placement_cfg.enabled) {
        const FootLockSolver* fl = (inst.motion_matcher.has_value() && inst.motion_matcher->is_enabled())
            ? &inst.motion_matcher->foot_lock()
            : nullptr;
        inst.last_foot_placement_result = FootPlacementSolver::solve(
            asset->skeleton, inst.local_pose, entity_wm,
            inst.foot_placement_cfg, inst.foot_placement_state,
            ik_raycast_fn_, 0.0f, fl);
    }
    inst.aim_ik_states.resize(inst.aim_iks.size());
    inst.aim_ik_results.resize(inst.aim_iks.size());
    for (size_t i = 0; i < inst.aim_iks.size(); ++i) {
        inst.aim_ik_results[i] = AimLookAtSolver::solve(
            asset->skeleton, inst.local_pose, entity_wm,
            inst.aim_iks[i], inst.aim_ik_states[i], 0.0f);
    }
    inst.hand_ik_states.resize(inst.hand_iks.size());
    inst.hand_ik_results.resize(inst.hand_iks.size());
    for (size_t i = 0; i < inst.hand_iks.size(); ++i) {
        inst.hand_ik_results[i] = HandContactSolver::solve(
            asset->skeleton, inst.local_pose, entity_wm,
            inst.hand_iks[i], inst.hand_ik_states[i], 0.0f, &world);
    }
    if (inst.control_rig.has_value() && inst.control_rig->is_valid() && inst.control_rig->is_enabled()) {
        inst.control_rig->evaluate(asset->skeleton, inst.local_pose, 0.0f, entity_wm);
    }
    compute_skin_matrices(asset->skeleton, inst.local_pose, inst.skin_matrices);
    if (sm) {
        sm->time_sec = inst.anim_graph->state_time_sec();
        sm->bone_count = jcount;
    }
    return true;
}

bool AnimationSystemCpu::evaluate_entity_pose(ecs::Entity entity, ecs::World& world) {
    last_world_ = &world;
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return false;
    }
    EntityAnimState& inst = it->second;
    if (inst.anim_graph && inst.anim_graph->is_valid()) {
        return evaluate_anim_graph_pose(entity, world);
    }
    auto* sm = world.get<ecs::SkinnedMeshComponent>(entity);
    const uint64_t asset_id = (sm && sm->skeleton_asset_id != 0u) ? sm->skeleton_asset_id : inst.asset_id;
    const SkinnedMeshAsset* asset = get_skinned_asset(asset_id);
    if (!asset || asset->skeleton.joints.empty()) {
        return false;
    }
    const uint32_t jcount = asset->skeleton.joint_count();
    const uint32_t mcount = asset->morph_targets.target_count;
    if (inst.asset_id != asset_id ||
        inst.base_pose.size() != jcount ||
        inst.morph_weights.size() != mcount) {
        inst.asset_id = asset_id;
        inst.base_pose.resize(jcount);
        inst.local_pose.resize(jcount);
        inst.skin_matrices.assign(jcount, Mat4::identity());
        inst.morph_weights.assign(mcount, 0.0f);
        if (inst.use_state_machine) {
            inst.state_machine.bind(&asset->skeleton, asset->clips);
        }
        update_entity_tracked_bytes(inst);
    }

    const Mat4 entity_wm = entity_world_matrix_for(entity, world);
    // Live Cross-Skeleton Retargeting evaluation (mirrors update() without advancing clip time)
    if (inst.retarget.has_value() && inst.retarget->enabled && inst.retarget->mapping.is_valid()) {
        EntityRetargetBinding& rb = *inst.retarget;
        bool retargeted_ok = false;
        if (rb.source_entity.is_valid()) {
            auto src_it = entities_.find(rb.source_entity.packed());
            if (src_it != entities_.end()) {
                if (const SkinnedMeshAsset* src_asset = get_skinned_asset(src_it->second.asset_id)) {
                    const auto& src_pose = !src_it->second.local_pose.empty()
                        ? src_it->second.local_pose
                        : src_it->second.base_pose;
                    if (src_pose.size() >= src_asset->skeleton.joint_count()) {
                        inst.last_retarget_stats = retarget_pose(
                            rb.mapping, src_asset->skeleton, src_pose, asset->skeleton, inst.base_pose);
                        retargeted_ok = inst.last_retarget_stats.valid;
                    }
                }
            }
        } else if (const SkinnedMeshAsset* src_asset = get_skinned_asset(rb.source_asset_id)) {
            if (rb.source_clip_index < src_asset->clips.size()) {
                if (sm) {
                    rb.time_sec = sm->time_sec;
                }
                std::vector<PoseTrs> src_pose(src_asset->skeleton.joint_count());
                src_asset->skeleton.fill_rest_pose(src_pose);
                src_asset->clips[rb.source_clip_index].sample_pose(rb.time_sec, rb.looping, src_pose);
                inst.last_retarget_stats = retarget_pose(
                    rb.mapping, src_asset->skeleton, src_pose, asset->skeleton, inst.base_pose);
                retargeted_ok = inst.last_retarget_stats.valid;
            }
        }
        if (retargeted_ok) {
            for (const auto& [tidx, wval] : inst.morph_overrides) {
                if (tidx < inst.morph_weights.size()) {
                    inst.morph_weights[tidx] = wval;
                }
            }
            solve_entity_ik_and_skin(asset->skeleton, inst, entity_wm, world, 0.0f, true);
            return true;
        }
    }

    RootMotionDelta dummy_rm = RootMotionDelta::identity();
    if (!inst.layers.empty()) {
        evaluate_anim_layers(
            inst.layers,
            0.0f,
            asset->skeleton,
            asset->clips,
            asset->morph_targets.empty() ? nullptr : &asset->morph_targets,
            inst.base_pose,
            inst.morph_weights,
            inst.root_motion_cfg,
            dummy_rm,
            nullptr,
            entity);
        if (sm) {
            sm->time_sec = inst.layers[0].time_sec;
            sm->bone_count = jcount;
        }
    } else {
        asset->skeleton.fill_rest_pose(inst.base_pose);
        inst.morph_weights.assign(mcount, 0.0f);
        for (uint32_t mi = 0; mi < std::min<uint32_t>(mcount, static_cast<uint32_t>(asset->morph_targets.default_weights.size())); ++mi) {
            inst.morph_weights[mi] = asset->morph_targets.default_weights[mi];
        }
        if (inst.use_state_machine && inst.state_machine.state_count() > 0) {
            inst.state_machine.bind(&asset->skeleton, asset->clips);
            inst.state_machine.evaluate_current_pose(
                asset->skeleton, asset->clips, inst.base_pose, inst.morph_weights);
            if (sm) {
                sm->time_sec = inst.state_machine.current_state_time();
                sm->bone_count = jcount;
            }
        } else if (sm && sm->active_clip_index < asset->clips.size()) {
            const AnimationClip& clip = asset->clips[sm->active_clip_index];
            clip.sample_pose(sm->time_sec, sm->looping, inst.base_pose);
            if (mcount > 0u) {
                clip.sample_morph_weights(sm->time_sec, sm->looping, inst.morph_weights);
            }
            sm->bone_count = jcount;
        }
        if (inst.root_motion_cfg.enabled && inst.root_motion_cfg.zero_extracted_in_pose) {
            strip_root_motion_from_pose(inst.base_pose, asset->skeleton, inst.root_motion_cfg);
        }
    }
    for (const auto& [tidx, wval] : inst.morph_overrides) {
        if (tidx < inst.morph_weights.size()) {
            inst.morph_weights[tidx] = wval;
        }
    }
    const Mat4 entity_wm_post = entity_world_matrix_for(entity, world);
    if (inst.motion_matcher.has_value() && inst.motion_matcher->is_valid() &&
        inst.motion_matcher->is_enabled()) {
        const float bw = inst.motion_matcher->blend_weight();
        if (bw > 1e-5f) {
            std::vector<PoseTrs> mm_pose(jcount);
            inst.motion_matcher->evaluate_current_pose(
                asset->skeleton, asset->clips, mm_pose, entity_wm_post, false);
            if (inst.inertializer.enabled && inst.inertializer.active) {
                inst.inertializer.apply_offsets(mm_pose);
            }
            if (!inst.foot_placement_cfg.enabled && inst.motion_matcher->foot_lock().config.enabled) {
                FootLockSolver fl_copy = inst.motion_matcher->foot_lock();
                fl_copy.update_and_solve(
                    0.0f, inst.motion_matcher->left_foot_planted(), inst.motion_matcher->right_foot_planted(),
                    entity_wm_post, asset->skeleton, mm_pose, true);
            }
            if (bw >= 0.9999f) {
                inst.base_pose = mm_pose;
            } else {
                blend_poses(inst.base_pose, mm_pose, bw, inst.base_pose);
            }
        }
    } else if (inst.inertializer.enabled && inst.inertializer.active) {
        inst.inertializer.apply_offsets(inst.base_pose);
    }
    solve_entity_ik_and_skin(asset->skeleton, inst, entity_wm_post, world, 0.0f, true);
    return true;
}

size_t AnimationSystemCpu::add_two_bone_ik(ecs::Entity entity, TwoBoneIkParams params) {
    EntityAnimState& inst = entities_[entity.packed()];
    const size_t idx = inst.two_bone_iks.size();
    inst.two_bone_iks.push_back(params);
    inst.two_bone_ik_results.emplace_back();
    return idx;
}

bool AnimationSystemCpu::set_two_bone_ik(ecs::Entity entity, size_t idx, const TwoBoneIkParams& params) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || idx >= it->second.two_bone_iks.size()) {
        return false;
    }
    it->second.two_bone_iks[idx] = params;
    return true;
}

TwoBoneIkResult AnimationSystemCpu::last_two_bone_ik_result(ecs::Entity entity, size_t idx) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return {};
    }
    if (idx < it->second.two_bone_ik_results.size()) {
        return it->second.two_bone_ik_results[idx];
    }
    if (it->second.anim_graph && it->second.anim_graph->is_valid()) {
        return it->second.anim_graph->last_two_bone_ik_result(idx);
    }
    return {};
}

std::span<const TwoBoneIkParams> AnimationSystemCpu::entity_two_bone_iks(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return {};
    }
    return it->second.two_bone_iks;
}

void AnimationSystemCpu::set_entity_two_bone_iks(ecs::Entity entity, std::span<const TwoBoneIkParams> iks) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.two_bone_iks.assign(iks.begin(), iks.end());
    inst.two_bone_ik_results.resize(iks.size());
}

size_t AnimationSystemCpu::add_fabrik_ik(ecs::Entity entity, FabrikIkParams params) {
    EntityAnimState& inst = entities_[entity.packed()];
    const size_t idx = inst.fabrik_iks.size();
    inst.fabrik_iks.push_back(std::move(params));
    inst.fabrik_ik_results.emplace_back();
    return idx;
}

bool AnimationSystemCpu::set_fabrik_ik(ecs::Entity entity, size_t idx, const FabrikIkParams& params) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || idx >= it->second.fabrik_iks.size()) {
        return false;
    }
    it->second.fabrik_iks[idx] = params;
    return true;
}

FabrikIkResult AnimationSystemCpu::last_fabrik_ik_result(ecs::Entity entity, size_t idx) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return {};
    }
    if (idx < it->second.fabrik_ik_results.size()) {
        return it->second.fabrik_ik_results[idx];
    }
    if (it->second.anim_graph && it->second.anim_graph->is_valid()) {
        return it->second.anim_graph->last_fabrik_ik_result(idx);
    }
    return {};
}

std::span<const FabrikIkParams> AnimationSystemCpu::entity_fabrik_iks(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return {};
    }
    return it->second.fabrik_iks;
}

void AnimationSystemCpu::set_entity_fabrik_iks(ecs::Entity entity, std::span<const FabrikIkParams> iks) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.fabrik_iks.assign(iks.begin(), iks.end());
    inst.fabrik_ik_results.resize(iks.size());
}

void AnimationSystemCpu::clear_ik(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.two_bone_iks.clear();
        it->second.two_bone_ik_results.clear();
        it->second.fabrik_iks.clear();
        it->second.fabrik_ik_results.clear();
    }
}

void AnimationSystemCpu::set_motion_matcher(ecs::Entity entity, MotionMatcherInstance matcher) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.motion_matcher.emplace(std::move(matcher));
}

MotionMatcherInstance* AnimationSystemCpu::get_motion_matcher(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.motion_matcher.has_value()) {
        return nullptr;
    }
    return &(*it->second.motion_matcher);
}

const MotionMatcherInstance* AnimationSystemCpu::get_motion_matcher(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.motion_matcher.has_value()) {
        return nullptr;
    }
    return &(*it->second.motion_matcher);
}

void AnimationSystemCpu::clear_motion_matcher(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.motion_matcher.reset();
    }
}

void AnimationSystemCpu::enable_inertializer(ecs::Entity entity,
                                             float half_life_sec,
                                             InertializeMode mode) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.inertializer.enabled = true;
    inst.inertializer.mode = mode;
    inst.inertializer.half_life_sec = std::max(half_life_sec, 1e-4f);
    inst.inertializer.duration_sec = std::max(inst.inertializer.half_life_sec * 2.5f, 0.05f);
    update_entity_tracked_bytes(inst);
}

void AnimationSystemCpu::disable_inertializer(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.inertializer.enabled = false;
        it->second.inertializer.reset(0u);
        update_entity_tracked_bytes(it->second);
    }
}

InertializerState* AnimationSystemCpu::get_inertializer(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? &it->second.inertializer : nullptr;
}

const InertializerState* AnimationSystemCpu::get_inertializer(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? &it->second.inertializer : nullptr;
}

void AnimationSystemCpu::set_inertializer_state(ecs::Entity entity, InertializerState state) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.inertializer = std::move(state);
    update_entity_tracked_bytes(inst);
}

void AnimationSystemCpu::set_foot_placement(ecs::Entity entity, FootPlacementConfig config) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.foot_placement_cfg = config;
}

FootPlacementConfig AnimationSystemCpu::foot_placement_config(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.foot_placement_cfg : FootPlacementConfig{};
}

FootPlacementState AnimationSystemCpu::foot_placement_state(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.foot_placement_state : FootPlacementState{};
}

FootPlacementResult AnimationSystemCpu::last_foot_placement_result(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) return {};
    if (it->second.foot_placement_cfg.enabled) return it->second.last_foot_placement_result;
    if (it->second.anim_graph && it->second.anim_graph->is_valid() && it->second.anim_graph->has_foot_placement_ik()) {
        return it->second.anim_graph->last_foot_placement_result();
    }
    return {};
}

void AnimationSystemCpu::restore_foot_placement(ecs::Entity entity,
                                                FootPlacementConfig config,
                                                FootPlacementState state) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.foot_placement_cfg = config;
    inst.foot_placement_state = state;
}

void AnimationSystemCpu::clear_foot_placement(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.foot_placement_cfg = FootPlacementConfig{};
        it->second.foot_placement_state.reset();
        it->second.last_foot_placement_result = FootPlacementResult{};
    }
}

size_t AnimationSystemCpu::add_aim_ik(ecs::Entity entity, AimIkConfig config) {
    EntityAnimState& inst = entities_[entity.packed()];
    const size_t idx = inst.aim_iks.size();
    inst.aim_iks.push_back(std::move(config));
    inst.aim_ik_states.emplace_back();
    inst.aim_ik_results.emplace_back();
    return idx;
}

bool AnimationSystemCpu::set_aim_ik(ecs::Entity entity, size_t idx, const AimIkConfig& config) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || idx >= it->second.aim_iks.size()) return false;
    it->second.aim_iks[idx] = config;
    return true;
}

AimIkResult AnimationSystemCpu::last_aim_ik_result(ecs::Entity entity, size_t idx) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) return {};
    if (idx < it->second.aim_ik_results.size()) return it->second.aim_ik_results[idx];
    if (it->second.anim_graph && it->second.anim_graph->is_valid()) {
        return it->second.anim_graph->last_aim_ik_result(idx);
    }
    return {};
}

std::span<const AimIkConfig> AnimationSystemCpu::entity_aim_iks(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) return {};
    return it->second.aim_iks;
}

std::span<const AimIkState> AnimationSystemCpu::entity_aim_ik_states(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) return {};
    return it->second.aim_ik_states;
}

void AnimationSystemCpu::set_entity_aim_iks(ecs::Entity entity,
                                            std::span<const AimIkConfig> cfgs,
                                            std::span<const AimIkState> states) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.aim_iks.assign(cfgs.begin(), cfgs.end());
    inst.aim_ik_states.assign(cfgs.size(), AimIkState{});
    const size_t n = std::min(inst.aim_ik_states.size(), states.size());
    for (size_t i = 0; i < n; ++i) {
        inst.aim_ik_states[i] = states[i];
    }
    inst.aim_ik_results.resize(cfgs.size());
}

size_t AnimationSystemCpu::add_hand_ik(ecs::Entity entity, HandIkConfig config) {
    EntityAnimState& inst = entities_[entity.packed()];
    const size_t idx = inst.hand_iks.size();
    inst.hand_iks.push_back(config);
    inst.hand_ik_states.emplace_back();
    inst.hand_ik_results.emplace_back();
    return idx;
}

bool AnimationSystemCpu::set_hand_ik(ecs::Entity entity, size_t idx, const HandIkConfig& config) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || idx >= it->second.hand_iks.size()) return false;
    it->second.hand_iks[idx] = config;
    return true;
}

HandIkResult AnimationSystemCpu::last_hand_ik_result(ecs::Entity entity, size_t idx) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) return {};
    if (idx < it->second.hand_ik_results.size()) return it->second.hand_ik_results[idx];
    if (it->second.anim_graph && it->second.anim_graph->is_valid()) {
        return it->second.anim_graph->last_hand_ik_result(idx);
    }
    return {};
}

std::span<const HandIkConfig> AnimationSystemCpu::entity_hand_iks(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) return {};
    return it->second.hand_iks;
}

std::span<const HandIkState> AnimationSystemCpu::entity_hand_ik_states(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) return {};
    return it->second.hand_ik_states;
}

void AnimationSystemCpu::set_entity_hand_iks(ecs::Entity entity,
                                             std::span<const HandIkConfig> cfgs,
                                             std::span<const HandIkState> states) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.hand_iks.assign(cfgs.begin(), cfgs.end());
    inst.hand_ik_states.assign(cfgs.size(), HandIkState{});
    const size_t n = std::min(inst.hand_ik_states.size(), states.size());
    for (size_t i = 0; i < n; ++i) {
        inst.hand_ik_states[i] = states[i];
    }
    inst.hand_ik_results.resize(cfgs.size());
}

void AnimationSystemCpu::clear_procedural_ik(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.foot_placement_cfg = FootPlacementConfig{};
        it->second.foot_placement_state.reset();
        it->second.last_foot_placement_result = FootPlacementResult{};
        it->second.aim_iks.clear();
        it->second.aim_ik_states.clear();
        it->second.aim_ik_results.clear();
        it->second.hand_iks.clear();
        it->second.hand_ik_states.clear();
        it->second.hand_ik_results.clear();
    }
}

Status AnimationSystemCpu::set_entity_retarget_from_entity(ecs::Entity dst_entity,
                                                           ecs::Entity src_entity,
                                                           const RetargetProfile& profile) {
    if (!dst_entity.is_valid() || !src_entity.is_valid() || dst_entity == src_entity) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid retarget source/target entities"));
    }
    auto dst_it = entities_.find(dst_entity.packed());
    auto src_it = entities_.find(src_entity.packed());
    if (dst_it == entities_.end() || src_it == entities_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Source or target entity not bound to skinned asset"));
    }
    const SkinnedMeshAsset* src_asset = get_skinned_asset(src_it->second.asset_id);
    const SkinnedMeshAsset* dst_asset = get_skinned_asset(dst_it->second.asset_id);
    if (!src_asset || !dst_asset) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Skinned asset missing for retarget entities"));
    }
    auto compiled = compile_retarget_profile(profile, src_asset->skeleton, dst_asset->skeleton);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }
    EntityRetargetBinding binding{};
    binding.source_entity = src_entity;
    binding.source_asset_id = src_it->second.asset_id;
    binding.enabled = true;
    binding.mapping = std::move(*compiled);
    dst_it->second.retarget = std::move(binding);
    dst_it->second.last_retarget_stats = RetargetPoseStats{};
    return {};
}

Status AnimationSystemCpu::set_entity_retarget_from_asset(ecs::Entity dst_entity,
                                                          uint64_t src_asset_id,
                                                          uint32_t src_clip_index,
                                                          const RetargetProfile& profile,
                                                          bool looping) {
    auto dst_it = entities_.find(dst_entity.packed());
    if (dst_it == entities_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Target entity not bound to skinned asset"));
    }
    const SkinnedMeshAsset* src_asset = get_skinned_asset(src_asset_id);
    const SkinnedMeshAsset* dst_asset = get_skinned_asset(dst_it->second.asset_id);
    if (!src_asset || !dst_asset) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Source or target skinned asset missing"));
    }
    if (src_clip_index >= src_asset->clips.size()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Source clip index out of range"));
    }
    auto compiled = compile_retarget_profile(profile, src_asset->skeleton, dst_asset->skeleton);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }
    EntityRetargetBinding binding{};
    binding.source_entity = ecs::Entity::null();
    binding.source_asset_id = src_asset_id;
    binding.source_clip_index = src_clip_index;
    binding.time_sec = 0.0f;
    binding.looping = looping;
    binding.enabled = true;
    binding.mapping = std::move(*compiled);
    dst_it->second.retarget = std::move(binding);
    dst_it->second.last_retarget_stats = RetargetPoseStats{};
    return {};
}

void AnimationSystemCpu::clear_entity_retargeter(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.retarget.reset();
        it->second.last_retarget_stats = RetargetPoseStats{};
    }
}

bool AnimationSystemCpu::has_entity_retargeter(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end() && it->second.retarget.has_value() &&
            it->second.retarget->enabled && it->second.retarget->mapping.is_valid());
}

const AnimationSystemCpu::EntityRetargetBinding* AnimationSystemCpu::get_entity_retargeter(
    ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.retarget.has_value()) return nullptr;
    return &(*it->second.retarget);
}

RetargetPoseStats AnimationSystemCpu::last_retarget_stats(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.last_retarget_stats : RetargetPoseStats{};
}

Status AnimationSystemCpu::bind_control_rig(ecs::Entity entity, const ControlRigGraph& graph) {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Entity is not bound to a skeleton asset"));
    }
    const SkinnedMeshAsset* asset = get_skinned_asset(it->second.asset_id);
    if (!asset || asset->skeleton.joints.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Bound skeleton asset not found"));
    }
    auto compiled = compile_control_rig(graph, asset->skeleton);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }
    bind_compiled_control_rig(entity, std::move(*compiled));
    return {};
}

void AnimationSystemCpu::bind_compiled_control_rig(ecs::Entity entity, CompiledControlRig compiled) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.control_rig.emplace(std::move(compiled));
    update_entity_tracked_bytes(inst);
}

void AnimationSystemCpu::clear_control_rig(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end() && it->second.control_rig.has_value()) {
        it->second.control_rig.reset();
        update_entity_tracked_bytes(it->second);
    }
}

ControlRigInstance* AnimationSystemCpu::get_control_rig(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.control_rig.has_value() || !it->second.control_rig->is_valid()) {
        return nullptr;
    }
    return &(*it->second.control_rig);
}

const ControlRigInstance* AnimationSystemCpu::get_control_rig(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.control_rig.has_value() || !it->second.control_rig->is_valid()) {
        return nullptr;
    }
    return &(*it->second.control_rig);
}

bool AnimationSystemCpu::has_control_rig(ecs::Entity entity) const noexcept {
    return get_control_rig(entity) != nullptr;
}

Status AnimationSystemCpu::bind_motion_warp_track(ecs::Entity entity, const MotionWarpTrack& track) {
    if (!entity.is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid entity for MotionWarpTrack"));
    }
    MotionWarpInstance inst{};
    if (auto st = inst.set_track(track); !st) {
        return st;
    }
    bind_motion_warper(entity, std::move(inst));
    return {};
}

void AnimationSystemCpu::bind_motion_warper(ecs::Entity entity, MotionWarpInstance warper) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.motion_warper.emplace(std::move(warper));
    update_entity_tracked_bytes(inst);
}

void AnimationSystemCpu::clear_motion_warper(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end() && it->second.motion_warper.has_value()) {
        it->second.motion_warper.reset();
        update_entity_tracked_bytes(it->second);
    }
}

MotionWarpInstance* AnimationSystemCpu::get_motion_warper(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.motion_warper.has_value() || !it->second.motion_warper->is_valid()) {
        return nullptr;
    }
    return &(*it->second.motion_warper);
}

const MotionWarpInstance* AnimationSystemCpu::get_motion_warper(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.motion_warper.has_value() || !it->second.motion_warper->is_valid()) {
        return nullptr;
    }
    return &(*it->second.motion_warper);
}

bool AnimationSystemCpu::has_motion_warper(ecs::Entity entity) const noexcept {
    return get_motion_warper(entity) != nullptr;
}

void AnimationSystemCpu::set_root_motion_config(ecs::Entity entity, RootMotionConfig config) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.root_motion_cfg = config;
    inst.last_root_motion = RootMotionDelta::identity();
    inst.pending_root_motion = RootMotionDelta::identity();
}

RootMotionConfig AnimationSystemCpu::root_motion_config(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.root_motion_cfg : RootMotionConfig{};
}

bool AnimationSystemCpu::has_root_motion_entities() const noexcept {
    for (const auto& [eid, inst] : entities_) {
        (void)eid;
        if (inst.root_motion_cfg.enabled ||
            (inst.anim_graph && inst.anim_graph->is_valid() && inst.anim_graph->root_motion_config().enabled)) {
            return true;
        }
    }
    return false;
}

RootMotionDelta AnimationSystemCpu::consume_root_motion(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return RootMotionDelta::identity();
    }
    const RootMotionDelta out = it->second.pending_root_motion;
    it->second.pending_root_motion = RootMotionDelta::identity();
    return out;
}

RootMotionDelta AnimationSystemCpu::last_root_motion(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.last_root_motion : RootMotionDelta::identity();
}

RootMotionDelta AnimationSystemCpu::pending_root_motion(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.pending_root_motion : RootMotionDelta::identity();
}

void AnimationSystemCpu::set_root_motion_state(ecs::Entity entity,
                                               RootMotionDelta last_rm,
                                               RootMotionDelta pending_rm) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.last_root_motion = last_rm;
        it->second.pending_root_motion = pending_rm;
    }
}

void AnimationSystemCpu::reset_pending_root_motion(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.pending_root_motion = RootMotionDelta::identity();
        it->second.last_root_motion = RootMotionDelta::identity();
    }
}

void AnimationSystemCpu::add_event_callback(AnimEventCallback callback) {
    if (callback) {
        event_callbacks_.push_back(std::move(callback));
    }
}

void AnimationSystemCpu::clear_event_callbacks() noexcept {
    event_callbacks_.clear();
}

std::span<const float> AnimationSystemCpu::entity_morph_weights(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return {};
    }
    return it->second.morph_weights;
}

void AnimationSystemCpu::set_entity_morph_weights(ecs::Entity entity, std::span<const float> weights) {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return;
    }
    it->second.morph_weights.assign(weights.begin(), weights.end());
    update_entity_tracked_bytes(it->second);
}

const std::unordered_map<uint32_t, float>* AnimationSystemCpu::entity_morph_overrides(
    ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? &it->second.morph_overrides : nullptr;
}

void AnimationSystemCpu::set_morph_weight_override(ecs::Entity entity, uint32_t target_index, float weight) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.morph_overrides[target_index] = weight;
    if (target_index < inst.morph_weights.size()) {
        inst.morph_weights[target_index] = weight;
    }
}

void AnimationSystemCpu::clear_morph_weight_overrides(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.morph_overrides.clear();
    }
}

bool AnimationSystemCpu::is_using_state_machine(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.use_state_machine : false;
}

void AnimationSystemCpu::set_use_state_machine(ecs::Entity entity, bool enabled) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.use_state_machine = enabled;
    }
}

void AnimationSystemCpu::update(ecs::World& world, float dt) {
    STRATUM_PROFILE_CAT("AnimationSystem::update", "animation");
    last_world_ = &world;
    last_events_.clear();
    reclaim_orphaned_entities(world);

    std::vector<ecs::Entity> ordered_entities;
    ordered_entities.reserve(entities_.size() + 8u);
    world.each<ecs::SkinnedMeshComponent>([&](ecs::Entity e, const ecs::SkinnedMeshComponent&) {
        ordered_entities.push_back(e);
    });
    std::sort(ordered_entities.begin(), ordered_entities.end(),
              [&](ecs::Entity a, ecs::Entity b) noexcept {
                  const auto* pa = world.get<ecs::PersistentIdComponent>(a);
                  const auto* pb = world.get<ecs::PersistentIdComponent>(b);
                  const bool a_pid = (pa != nullptr && pa->is_valid());
                  const bool b_pid = (pb != nullptr && pb->is_valid());
                  if (a_pid != b_pid) return a_pid;
                  if (a_pid) {
                      if (pa->hi != pb->hi) return pa->hi < pb->hi;
                      if (pa->lo != pb->lo) return pa->lo < pb->lo;
                  }
                  const auto* na = world.get<ecs::NameComponent>(a);
                  const auto* nb = world.get<ecs::NameComponent>(b);
                  const bool a_nm = (na != nullptr && !na->view().empty());
                  const bool b_nm = (nb != nullptr && !nb->view().empty());
                  if (a_nm != b_nm) return a_nm;
                  if (a_nm && na->view() != nb->view()) return na->view() < nb->view();
                  return (a.index != b.index) ? (a.index < b.index) : (a.generation < b.generation);
              });

    // Partition so entities without live entity-to-entity retarget sources update BEFORE retarget targets
    std::stable_partition(ordered_entities.begin(), ordered_entities.end(),
                          [&](ecs::Entity e) noexcept {
                              auto it = entities_.find(e.packed());
                              return it == entities_.end() || !it->second.retarget.has_value() ||
                                     !it->second.retarget->enabled || !it->second.retarget->source_entity.is_valid();
                          });

    for (ecs::Entity e : ordered_entities) {
        auto* sm_ptr = world.get<ecs::SkinnedMeshComponent>(e);
        if (!sm_ptr) {
            continue;
        }
        ecs::SkinnedMeshComponent& sm = *sm_ptr;
        const SkinnedMeshAsset* asset = get_skinned_asset(sm.skeleton_asset_id);
        if (!asset || asset->skeleton.joints.empty()) {
            continue;
        }
        const uint32_t jcount = asset->skeleton.joint_count();
        const uint32_t mcount = asset->morph_targets.target_count;
        sm.bone_count = jcount;

        EntityAnimState& inst = entities_[e.packed()];
        if (inst.asset_id != sm.skeleton_asset_id ||
            inst.base_pose.size() != jcount ||
            inst.morph_weights.size() != mcount) {
            inst.asset_id = sm.skeleton_asset_id;
            inst.base_pose.resize(jcount);
            inst.local_pose.resize(jcount);
            inst.skin_matrices.assign(jcount, Mat4::identity());
            inst.morph_weights.assign(mcount, 0.0f);
            if (inst.use_state_machine) {
                inst.state_machine.bind(&asset->skeleton, asset->clips);
            }
            update_entity_tracked_bytes(inst);
        }

        const float eff_dt = sm.playing ? (dt * sm.speed) : 0.0f;
        const Mat4 entity_wm = entity_world_matrix_for(e, world);
        const bool solve_proc_now = !defer_procedural_ik_to_post_physics_;
        RootMotionDelta step_rm = RootMotionDelta::identity();

        // Live Cross-Skeleton Retargeting path (entity-to-entity OR source-asset clip -> target skeleton -> ControlRig -> GPU skinning!)
        if (inst.retarget.has_value() && inst.retarget->enabled && inst.retarget->mapping.is_valid()) {
            EntityRetargetBinding& rb = *inst.retarget;
            bool retargeted_ok = false;
            if (rb.source_entity.is_valid()) {
                auto src_it = entities_.find(rb.source_entity.packed());
                if (src_it != entities_.end()) {
                    if (const SkinnedMeshAsset* src_asset = get_skinned_asset(src_it->second.asset_id)) {
                        const auto& src_pose = !src_it->second.local_pose.empty()
                            ? src_it->second.local_pose
                            : src_it->second.base_pose;
                        if (src_pose.size() >= src_asset->skeleton.joint_count()) {
                            inst.last_retarget_stats = retarget_pose(
                                rb.mapping, src_asset->skeleton, src_pose, asset->skeleton, inst.base_pose);
                            retargeted_ok = inst.last_retarget_stats.valid;
                        }
                    }
                }
            } else if (const SkinnedMeshAsset* src_asset = get_skinned_asset(rb.source_asset_id)) {
                if (rb.source_clip_index < src_asset->clips.size()) {
                    if (sm.playing) {
                        rb.time_sec += dt * sm.speed;
                    }
                    sm.time_sec = rb.time_sec;
                    std::vector<PoseTrs> src_pose(src_asset->skeleton.joint_count());
                    src_asset->skeleton.fill_rest_pose(src_pose);
                    src_asset->clips[rb.source_clip_index].sample_pose(rb.time_sec, rb.looping, src_pose);
                    inst.last_retarget_stats = retarget_pose(
                        rb.mapping, src_asset->skeleton, src_pose, asset->skeleton, inst.base_pose);
                    retargeted_ok = inst.last_retarget_stats.valid;
                }
            }
            if (retargeted_ok) {
                for (const auto& [tidx, wval] : inst.morph_overrides) {
                    if (tidx < inst.morph_weights.size()) {
                        inst.morph_weights[tidx] = wval;
                    }
                }
                solve_entity_ik_and_skin(asset->skeleton, inst, entity_wm, world,
                                         solve_proc_now ? eff_dt : 0.0f, solve_proc_now);
                continue;
            }
        }

        if (inst.anim_graph && inst.anim_graph->is_valid()) {
            inst.anim_graph->step(
                eff_dt,
                asset->skeleton,
                asset->clips,
                asset->morph_targets.empty() ? nullptr : &asset->morph_targets,
                inst.local_pose,
                inst.morph_weights,
                step_rm,
                &last_events_,
                e,
                inst.base_pose,
                entity_wm,
                ik_raycast_fn_ ? &ik_raycast_fn_ : nullptr,
                &world,
                solve_proc_now);
            sm.time_sec = inst.anim_graph->state_time_sec();

            if (inst.motion_matcher.has_value() && inst.motion_matcher->is_valid() &&
                inst.motion_matcher->is_enabled()) {
                std::vector<PoseTrs> mm_pose(jcount);
                inst.motion_matcher->step(
                    eff_dt, asset->skeleton, asset->clips, entity_wm, mm_pose,
                    inst.inertializer.enabled ? &inst.inertializer : nullptr,
                    !inst.foot_placement_cfg.enabled);
                update_entity_tracked_bytes(inst);
                const float bw = inst.motion_matcher->blend_weight();
                if (bw >= 0.9999f) {
                    inst.base_pose = mm_pose;
                } else if (bw > 1e-5f) {
                    blend_poses(inst.base_pose, mm_pose, bw, inst.base_pose);
                }
                inst.anim_graph->solve_ik_only(
                    asset->skeleton, inst.base_pose, inst.local_pose,
                    entity_wm, ik_raycast_fn_ ? &ik_raycast_fn_ : nullptr,
                    solve_proc_now ? eff_dt : 0.0f, &world);
            } else if (inst.inertializer.enabled) {
                inst.inertializer.update_and_apply(eff_dt, inst.base_pose);
                update_entity_tracked_bytes(inst);
                inst.anim_graph->solve_ik_only(
                    asset->skeleton, inst.base_pose, inst.local_pose,
                    entity_wm, ik_raycast_fn_ ? &ik_raycast_fn_ : nullptr,
                    solve_proc_now ? eff_dt : 0.0f, &world);
            }

            for (const auto& [tidx, wval] : inst.morph_overrides) {
                if (tidx < inst.morph_weights.size()) {
                    inst.morph_weights[tidx] = wval;
                }
            }
            if (inst.anim_graph->root_motion_config().enabled || inst.root_motion_cfg.enabled) {
                inst.last_root_motion = step_rm;
                inst.pending_root_motion = compose_root_motion(inst.pending_root_motion, step_rm);
            }
            for (size_t i = 0; i < inst.two_bone_iks.size(); ++i) {
                inst.two_bone_ik_results[i] = solve_two_bone_ik(asset->skeleton, inst.local_pose, inst.two_bone_iks[i]);
            }
            for (size_t i = 0; i < inst.fabrik_iks.size(); ++i) {
                inst.fabrik_ik_results[i] = solve_fabrik_ik(asset->skeleton, inst.local_pose, inst.fabrik_iks[i]);
            }
            if (solve_proc_now) {
                if (inst.foot_placement_cfg.enabled) {
                    const FootLockSolver* fl = (inst.motion_matcher.has_value() && inst.motion_matcher->is_enabled())
                        ? &inst.motion_matcher->foot_lock()
                        : nullptr;
                    inst.last_foot_placement_result = FootPlacementSolver::solve(
                        asset->skeleton, inst.local_pose, entity_wm,
                        inst.foot_placement_cfg, inst.foot_placement_state,
                        ik_raycast_fn_, eff_dt, fl);
                }
                inst.aim_ik_states.resize(inst.aim_iks.size());
                inst.aim_ik_results.resize(inst.aim_iks.size());
                for (size_t i = 0; i < inst.aim_iks.size(); ++i) {
                    inst.aim_ik_results[i] = AimLookAtSolver::solve(
                        asset->skeleton, inst.local_pose, entity_wm,
                        inst.aim_iks[i], inst.aim_ik_states[i], eff_dt);
                }
                inst.hand_ik_states.resize(inst.hand_iks.size());
                inst.hand_ik_results.resize(inst.hand_iks.size());
                for (size_t i = 0; i < inst.hand_iks.size(); ++i) {
                    inst.hand_ik_results[i] = HandContactSolver::solve(
                        asset->skeleton, inst.local_pose, entity_wm,
                        inst.hand_iks[i], inst.hand_ik_states[i], eff_dt, &world);
                }
                if (inst.control_rig.has_value() && inst.control_rig->is_valid() && inst.control_rig->is_enabled()) {
                    inst.control_rig->evaluate(asset->skeleton, inst.local_pose, eff_dt, entity_wm);
                }
            }
            compute_skin_matrices(asset->skeleton, inst.local_pose, inst.skin_matrices);
            continue;
        }

        if (!inst.layers.empty()) {
            evaluate_anim_layers(
                inst.layers,
                eff_dt,
                asset->skeleton,
                asset->clips,
                asset->morph_targets.empty() ? nullptr : &asset->morph_targets,
                inst.base_pose,
                inst.morph_weights,
                inst.root_motion_cfg,
                step_rm,
                &last_events_,
                e);
            sm.time_sec = inst.layers[0].time_sec;
        } else {
            asset->skeleton.fill_rest_pose(inst.base_pose);
            inst.morph_weights.assign(mcount, 0.0f);
            for (uint32_t mi = 0; mi < std::min<uint32_t>(mcount, static_cast<uint32_t>(asset->morph_targets.default_weights.size())); ++mi) {
                inst.morph_weights[mi] = asset->morph_targets.default_weights[mi];
            }

            if (inst.use_state_machine && inst.state_machine.state_count() > 0) {
                inst.state_machine.bind(&asset->skeleton, asset->clips);
                inst.state_machine.step_advanced(
                    eff_dt, asset->skeleton, asset->clips, inst.base_pose, inst.morph_weights,
                    inst.root_motion_cfg.enabled ? &inst.root_motion_cfg : nullptr,
                    inst.root_motion_cfg.enabled ? &step_rm : nullptr,
                    &last_events_, e, 0u);
                sm.time_sec = inst.state_machine.current_state_time();
            } else {
                const float prev_t = sm.time_sec;
                if (sm.playing) {
                    sm.time_sec += dt * sm.speed;
                }
                if (sm.active_clip_index < asset->clips.size()) {
                    const AnimationClip& clip = asset->clips[sm.active_clip_index];
                    clip.sample_pose(sm.time_sec, sm.looping, inst.base_pose);
                    if (mcount > 0u) {
                        clip.sample_morph_weights(sm.time_sec, sm.looping, inst.morph_weights);
                    }
                    if (eff_dt > 0.0f && !clip.events.empty()) {
                        std::vector<const AnimEvent*> evs;
                        clip.collect_events(prev_t, sm.time_sec, sm.looping, evs);
                        for (const AnimEvent* ev : evs) {
                            last_events_.push_back(FiredAnimEvent{
                                e, sm.active_clip_index, 0u, ev->time_sec, ev->param, ev->name
                            });
                        }
                    }
                    if (inst.root_motion_cfg.enabled) {
                        step_rm = extract_clip_root_motion(
                            clip, asset->skeleton, prev_t, sm.time_sec, sm.looping, inst.root_motion_cfg);
                    }
                }
            }
            if (inst.root_motion_cfg.enabled && inst.root_motion_cfg.zero_extracted_in_pose) {
                strip_root_motion_from_pose(inst.base_pose, asset->skeleton, inst.root_motion_cfg);
            }
        }

        // Apply explicit morph target weight overrides
        for (const auto& [tidx, wval] : inst.morph_overrides) {
            if (tidx < inst.morph_weights.size()) {
                inst.morph_weights[tidx] = wval;
            }
        }

            if (inst.root_motion_cfg.enabled) {
                if (inst.motion_warper.has_value() && inst.motion_warper->is_valid() &&
                    inst.motion_warper->is_enabled() && inst.motion_warper->auto_warp_root_motion() &&
                    eff_dt > 0.0f && sm.active_clip_index < asset->clips.size()) {
                    const AnimationClip& clip = asset->clips[sm.active_clip_index];
                    const float prev_clip_t = std::max(0.0f, sm.time_sec - eff_dt);
                    Vec3 cpos = Vec3::zero();
                    Quat crot = Quat::identity();
                    if (const auto* ctf = world.get<ecs::TransformComponent>(e)) {
                        cpos = Vec3(ctf->position);
                        crot = ctf->rotation.normalized();
                    }
                    const MotionWarpStepResult wres = inst.motion_warper->step_with_clip(
                        clip, asset->skeleton, inst.root_motion_cfg,
                        prev_clip_t, sm.time_sec, cpos, crot, &world, motion_warp_physics_);
                    if (wres.warped || wres.status == WarpEvaluationStatus::Obstructed) {
                        step_rm = wres.local_root_motion;
                        if (wres.has_hand_ik_world_pos && inst.control_rig.has_value() &&
                            inst.control_rig->is_valid()) {
                            (void)inst.motion_warper->apply_hand_ik_to_control_rig(
                                *inst.control_rig, {}, wres.hand_ik_weight);
                        }
                    }
                    update_entity_tracked_bytes(inst);
                }
                inst.last_root_motion = step_rm;
                inst.pending_root_motion = compose_root_motion(inst.pending_root_motion, step_rm);
            }

        if (inst.motion_matcher.has_value() && inst.motion_matcher->is_valid() &&
            inst.motion_matcher->is_enabled()) {
            std::vector<PoseTrs> mm_pose(jcount);
            inst.motion_matcher->step(
                eff_dt, asset->skeleton, asset->clips, entity_wm, mm_pose,
                inst.inertializer.enabled ? &inst.inertializer : nullptr,
                !inst.foot_placement_cfg.enabled);
            update_entity_tracked_bytes(inst);
            const float bw = inst.motion_matcher->blend_weight();
            if (bw >= 0.9999f) {
                inst.base_pose = mm_pose;
            } else if (bw > 1e-5f) {
                blend_poses(inst.base_pose, mm_pose, bw, inst.base_pose);
            }
        } else if (inst.inertializer.enabled) {
            inst.inertializer.update_and_apply(eff_dt, inst.base_pose);
            update_entity_tracked_bytes(inst);
        }

        solve_entity_ik_and_skin(asset->skeleton, inst, entity_wm, world,
                                 solve_proc_now ? eff_dt : 0.0f, solve_proc_now);
    }

    for (const FiredAnimEvent& ev : last_events_) {
        for (const AnimEventCallback& cb : event_callbacks_) {
            cb(ev);
        }
    }
}

void AnimationSystemCpu::refresh_ik_and_skin_matrices(ecs::World& world, float proc_ik_dt) {
    last_world_ = &world;
    std::vector<ecs::Entity> ordered_entities;
    ordered_entities.reserve(entities_.size() + 8u);
    world.each<ecs::SkinnedMeshComponent>([&](ecs::Entity e, const ecs::SkinnedMeshComponent&) {
        ordered_entities.push_back(e);
    });
    std::sort(ordered_entities.begin(), ordered_entities.end(),
              [&](ecs::Entity a, ecs::Entity b) noexcept {
                  const auto* pa = world.get<ecs::PersistentIdComponent>(a);
                  const auto* pb = world.get<ecs::PersistentIdComponent>(b);
                  const bool a_pid = (pa != nullptr && pa->is_valid());
                  const bool b_pid = (pb != nullptr && pb->is_valid());
                  if (a_pid != b_pid) return a_pid;
                  if (a_pid) {
                      if (pa->hi != pb->hi) return pa->hi < pb->hi;
                      if (pa->lo != pb->lo) return pa->lo < pb->lo;
                  }
                  const auto* na = world.get<ecs::NameComponent>(a);
                  const auto* nb = world.get<ecs::NameComponent>(b);
                  const bool a_nm = (na != nullptr && !na->view().empty());
                  const bool b_nm = (nb != nullptr && !nb->view().empty());
                  if (a_nm != b_nm) return a_nm;
                  if (a_nm && na->view() != nb->view()) return na->view() < nb->view();
                  return (a.index != b.index) ? (a.index < b.index) : (a.generation < b.generation);
              });

    // Partition so entities without live entity-to-entity retarget sources update BEFORE retarget targets
    std::stable_partition(ordered_entities.begin(), ordered_entities.end(),
                          [&](ecs::Entity e) noexcept {
                              auto it = entities_.find(e.packed());
                              return it == entities_.end() || !it->second.retarget.has_value() ||
                                     !it->second.retarget->enabled || !it->second.retarget->source_entity.is_valid();
                          });

    for (ecs::Entity e : ordered_entities) {
        const auto* sm_ptr = world.get<ecs::SkinnedMeshComponent>(e);
        if (!sm_ptr) continue;
        const ecs::SkinnedMeshComponent& sm = *sm_ptr;
        const SkinnedMeshAsset* asset = get_skinned_asset(sm.skeleton_asset_id);
        if (!asset || asset->skeleton.joints.empty()) {
            continue;
        }
        auto it = entities_.find(e.packed());
        if (it == entities_.end() || it->second.base_pose.size() != asset->skeleton.joint_count()) {
            continue;
        }
        EntityAnimState& inst = it->second;
        const Mat4 entity_wm = entity_world_matrix_for(e, world);
        const float eff_ik_dt = sm.playing ? (proc_ik_dt * sm.speed) : 0.0f;
        for (const auto& [tidx, wval] : inst.morph_overrides) {
            if (tidx < inst.morph_weights.size()) {
                inst.morph_weights[tidx] = wval;
            }
        }
        if (inst.retarget.has_value() && inst.retarget->enabled && inst.retarget->mapping.is_valid()) {
            EntityRetargetBinding& rb = *inst.retarget;
            if (rb.source_entity.is_valid()) {
                auto src_it = entities_.find(rb.source_entity.packed());
                if (src_it != entities_.end()) {
                    if (const SkinnedMeshAsset* src_asset = get_skinned_asset(src_it->second.asset_id)) {
                        const auto& src_pose = !src_it->second.local_pose.empty()
                            ? src_it->second.local_pose
                            : src_it->second.base_pose;
                        if (src_pose.size() >= src_asset->skeleton.joint_count()) {
                            inst.last_retarget_stats = retarget_pose(
                                rb.mapping, src_asset->skeleton, src_pose, asset->skeleton, inst.base_pose);
                        }
                    }
                }
            } else if (const SkinnedMeshAsset* src_asset = get_skinned_asset(rb.source_asset_id)) {
                if (rb.source_clip_index < src_asset->clips.size()) {
                    rb.time_sec = sm.time_sec;
                    std::vector<PoseTrs> src_pose(src_asset->skeleton.joint_count());
                    src_asset->skeleton.fill_rest_pose(src_pose);
                    src_asset->clips[rb.source_clip_index].sample_pose(rb.time_sec, rb.looping, src_pose);
                    inst.last_retarget_stats = retarget_pose(
                        rb.mapping, src_asset->skeleton, src_pose, asset->skeleton, inst.base_pose);
                }
            }
            solve_entity_ik_and_skin(asset->skeleton, inst, entity_wm, world, eff_ik_dt, true);
            continue;
        }
        if (inst.anim_graph && inst.anim_graph->is_valid()) {
            inst.anim_graph->solve_ik_only(
                asset->skeleton, inst.base_pose, inst.local_pose,
                entity_wm, ik_raycast_fn_ ? &ik_raycast_fn_ : nullptr, eff_ik_dt, &world);
            for (size_t i = 0; i < inst.two_bone_iks.size(); ++i) {
                inst.two_bone_ik_results[i] = solve_two_bone_ik(asset->skeleton, inst.local_pose, inst.two_bone_iks[i]);
            }
            for (size_t i = 0; i < inst.fabrik_iks.size(); ++i) {
                inst.fabrik_ik_results[i] = solve_fabrik_ik(asset->skeleton, inst.local_pose, inst.fabrik_iks[i]);
            }
            if (inst.foot_placement_cfg.enabled) {
                const FootLockSolver* fl = (inst.motion_matcher.has_value() && inst.motion_matcher->is_enabled())
                    ? &inst.motion_matcher->foot_lock()
                    : nullptr;
                inst.last_foot_placement_result = FootPlacementSolver::solve(
                    asset->skeleton, inst.local_pose, entity_wm,
                    inst.foot_placement_cfg, inst.foot_placement_state,
                    ik_raycast_fn_, eff_ik_dt, fl);
            }
            inst.aim_ik_states.resize(inst.aim_iks.size());
            inst.aim_ik_results.resize(inst.aim_iks.size());
            for (size_t i = 0; i < inst.aim_iks.size(); ++i) {
                inst.aim_ik_results[i] = AimLookAtSolver::solve(
                    asset->skeleton, inst.local_pose, entity_wm,
                    inst.aim_iks[i], inst.aim_ik_states[i], eff_ik_dt);
            }
            inst.hand_ik_states.resize(inst.hand_iks.size());
            inst.hand_ik_results.resize(inst.hand_iks.size());
            for (size_t i = 0; i < inst.hand_iks.size(); ++i) {
                inst.hand_ik_results[i] = HandContactSolver::solve(
                    asset->skeleton, inst.local_pose, entity_wm,
                    inst.hand_iks[i], inst.hand_ik_states[i], eff_ik_dt, &world);
            }
            if (inst.control_rig.has_value() && inst.control_rig->is_valid() && inst.control_rig->is_enabled()) {
                inst.control_rig->evaluate(asset->skeleton, inst.local_pose, eff_ik_dt, entity_wm);
            }
            compute_skin_matrices(asset->skeleton, inst.local_pose, inst.skin_matrices);
            continue;
        }
        solve_entity_ik_and_skin(asset->skeleton, inst, entity_wm, world, eff_ik_dt, true);
    }
}

std::span<const Mat4> AnimationSystemCpu::entity_skin_matrices(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return {};
    }
    return it->second.skin_matrices;
}

std::span<const PoseTrs> AnimationSystemCpu::entity_local_pose(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return {};
    }
    return it->second.local_pose;
}

int32_t AnimationSystemCpu::find_entity_joint_index(ecs::Entity entity, std::string_view joint_name) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return -1;
    }
    const SkinnedMeshAsset* asset = get_skinned_asset(it->second.asset_id);
    if (!asset) {
        return -1;
    }
    return asset->skeleton.find_joint(joint_name);
}

bool AnimationSystemCpu::compute_entity_joint_world_matrices(ecs::Entity entity,
                                                             const ecs::World& world,
                                                             std::vector<Mat4>& out_world_matrices) const {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        out_world_matrices.clear();
        return false;
    }
    const SkinnedMeshAsset* asset = get_skinned_asset(it->second.asset_id);
    if (!asset || asset->skeleton.joints.empty()) {
        out_world_matrices.clear();
        return false;
    }
    const uint32_t jcount = asset->skeleton.joint_count();
    out_world_matrices.resize(jcount);
    compute_global_transforms(asset->skeleton, it->second.local_pose, out_world_matrices);

    Mat4 entity_wm = Mat4::identity();
    if (const auto* tf = world.get<ecs::TransformComponent>(entity)) {
        entity_wm = tf->dirty
            ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
            : tf->world_matrix;
    }
    for (Mat4& jm : out_world_matrices) {
        jm = entity_wm * jm;
    }
    return true;
}

uint64_t AnimationSystemCpu::compute_state_hash(const ecs::World* world) const noexcept {
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    auto mix_u8 = [](uint64_t& h, uint8_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= kFnvPrime;
    };
    auto mix_u32 = [&](uint64_t& h, uint32_t v) noexcept {
        for (unsigned s = 0u; s < 32u; s += 8u) {
            mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_u64 = [&](uint64_t& h, uint64_t v) noexcept {
        for (unsigned s = 0u; s < 64u; s += 8u) {
            mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_f32 = [&](uint64_t& h, float v) noexcept {
        if (v == 0.0f) {
            v = 0.0f;
        }
        mix_u32(h, std::bit_cast<uint32_t>(v));
    };
    auto mix_str = [&](uint64_t& h, std::string_view sv) noexcept {
        mix_u64(h, static_cast<uint64_t>(sv.size()));
        for (char c : sv) {
            mix_u8(h, static_cast<uint8_t>(c));
        }
    };
    auto mix_pose = [&](uint64_t& h, const std::vector<PoseTrs>& pose) noexcept {
        mix_u64(h, static_cast<uint64_t>(pose.size()));
        for (const PoseTrs& jt : pose) {
            mix_f32(h, jt.position.x);
            mix_f32(h, jt.position.y);
            mix_f32(h, jt.position.z);
            mix_f32(h, jt.rotation.x);
            mix_f32(h, jt.rotation.y);
            mix_f32(h, jt.rotation.z);
            mix_f32(h, jt.rotation.w);
            mix_f32(h, jt.scale.x);
            mix_f32(h, jt.scale.y);
            mix_f32(h, jt.scale.z);
        }
    };

    const ecs::World* w = (world != nullptr) ? world : last_world_;
    uint64_t h = kFnv1a64OffsetBasis;
    try {
        struct AnimHashEntry {
            uint8_t id_kind = 2u; // 0 = persistent_id, 1 = name, 2 = raw packed
            uint64_t pid_hi = 0ULL;
            uint64_t pid_lo = 0ULL;
            std::string_view name;
            uint64_t packed = 0ULL;
            const EntityAnimState* inst = nullptr;
        };
        std::vector<AnimHashEntry> entries;
        entries.reserve(entities_.size());
        for (const auto& [packed, inst] : entities_) {
            AnimHashEntry e{};
            e.packed = packed;
            e.inst = &inst;
            if (w != nullptr) {
                const ecs::Entity ent{
                    static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
                    static_cast<uint32_t>(packed >> 32u)
                };
                if (w->is_alive(ent)) {
                    if (const auto* pid = w->get<ecs::PersistentIdComponent>(ent); pid && pid->is_valid()) {
                        e.id_kind = 0u;
                        e.pid_hi = pid->hi;
                        e.pid_lo = pid->lo;
                    } else if (const auto* nc = w->get<ecs::NameComponent>(ent); nc && !nc->view().empty()) {
                        e.id_kind = 0u;
                        derive_dynamic_persistent_id(nc->view(), e.pid_hi, e.pid_lo);
                    }
                }
            }
            entries.push_back(e);
        }
        std::sort(entries.begin(), entries.end(),
                  [](const AnimHashEntry& a, const AnimHashEntry& b) noexcept {
                      if (a.id_kind != b.id_kind) return a.id_kind < b.id_kind;
                      if (a.id_kind == 0u) {
                          if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
                          if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
                      } else if (a.id_kind == 1u) {
                          if (a.name != b.name) return a.name < b.name;
                      }
                      return a.packed < b.packed;
                  });

        mix_u64(h, static_cast<uint64_t>(entries.size()));
        for (const AnimHashEntry& e : entries) {
            const EntityAnimState* inst = e.inst;
            mix_u8(h, e.id_kind);
            if (e.id_kind == 0u) {
                mix_u64(h, e.pid_hi);
                mix_u64(h, e.pid_lo);
            } else if (e.id_kind == 1u) {
                mix_str(h, e.name);
            } else {
                mix_u64(h, e.packed);
            }
            mix_u64(h, inst->asset_id);
            mix_u8(h, inst->use_state_machine ? 1u : 0u);

            const bool has_ag = inst->anim_graph.has_value() && inst->anim_graph->is_valid();
            mix_u8(h, has_ag ? 1u : 0u);
            if (has_ag) {
                mix_u64(h, inst->anim_graph->compute_state_hash());
            } else if (!inst->layers.empty()) {
                mix_u64(h, static_cast<uint64_t>(inst->layers.size()));
                for (const AnimLayer& lyr : inst->layers) {
                    mix_u8(h, static_cast<uint8_t>(lyr.source));
                    mix_u32(h, lyr.clip_index);
                    mix_f32(h, lyr.time_sec);
                    mix_f32(h, lyr.weight);
                    mix_f32(h, lyr.speed);
                    mix_u8(h, lyr.playing ? 1u : 0u);
                    mix_u8(h, lyr.looping ? 1u : 0u);
                    mix_u8(h, lyr.additive ? 1u : 0u);
                    mix_f32(h, lyr.param_1d);
                    mix_f32(h, lyr.param_2d.x);
                    mix_f32(h, lyr.param_2d.y);
                    if (lyr.source == AnimLayerSource::StateMachine) {
                        mix_u64(h, lyr.state_machine.compute_state_hash());
                    }
                }
            } else if (inst->use_state_machine) {
                mix_u64(h, inst->state_machine.compute_state_hash());
            }

            mix_f32(h, inst->last_root_motion.delta_pos.x);
            mix_f32(h, inst->last_root_motion.delta_pos.y);
            mix_f32(h, inst->last_root_motion.delta_pos.z);
            mix_f32(h, inst->last_root_motion.delta_rot.x);
            mix_f32(h, inst->last_root_motion.delta_rot.y);
            mix_f32(h, inst->last_root_motion.delta_rot.z);
            mix_f32(h, inst->last_root_motion.delta_rot.w);

            mix_f32(h, inst->pending_root_motion.delta_pos.x);
            mix_f32(h, inst->pending_root_motion.delta_pos.y);
            mix_f32(h, inst->pending_root_motion.delta_pos.z);
            mix_f32(h, inst->pending_root_motion.delta_rot.x);
            mix_f32(h, inst->pending_root_motion.delta_rot.y);
            mix_f32(h, inst->pending_root_motion.delta_rot.z);
            mix_f32(h, inst->pending_root_motion.delta_rot.w);

            mix_u64(h, static_cast<uint64_t>(inst->morph_weights.size()));
            for (float mw : inst->morph_weights) {
                mix_f32(h, mw);
            }
            mix_u64(h, static_cast<uint64_t>(inst->two_bone_iks.size()));
            for (const TwoBoneIkParams& ik : inst->two_bone_iks) {
                mix_f32(h, ik.target_pos.x);
                mix_f32(h, ik.target_pos.y);
                mix_f32(h, ik.target_pos.z);
                mix_f32(h, ik.weight);
            }
            mix_u64(h, static_cast<uint64_t>(inst->fabrik_iks.size()));
            for (const FabrikIkParams& ik : inst->fabrik_iks) {
                mix_f32(h, ik.target_pos.x);
                mix_f32(h, ik.target_pos.y);
                mix_f32(h, ik.target_pos.z);
                mix_f32(h, ik.weight);
            }

            mix_pose(h, inst->base_pose);
            mix_pose(h, inst->local_pose);

            const bool has_adv = inst->has_advanced_anim_state();
            mix_u8(h, has_adv ? 1u : 0u);
            if (has_adv) {
                mix_u8(h, inst->motion_matcher.has_value() ? 1u : 0u);
                if (inst->motion_matcher.has_value()) {
                    mix_u64(h, inst->motion_matcher->compute_state_hash());
                }
                mix_u64(h, inst->inertializer.compute_state_hash());
                mix_u8(h, inst->foot_placement_cfg.enabled ? 1u : 0u);
                if (inst->foot_placement_cfg.enabled) {
                    const FootPlacementConfig& fpc = inst->foot_placement_cfg;
                    mix_u32(h, fpc.pelvis_joint);
                    mix_u32(h, fpc.left_hip_joint);
                    mix_u32(h, fpc.left_knee_joint);
                    mix_u32(h, fpc.left_ankle_joint);
                    mix_u32(h, fpc.right_hip_joint);
                    mix_u32(h, fpc.right_knee_joint);
                    mix_u32(h, fpc.right_ankle_joint);
                    mix_f32(h, fpc.left_knee_pole_local.x);
                    mix_f32(h, fpc.left_knee_pole_local.y);
                    mix_f32(h, fpc.left_knee_pole_local.z);
                    mix_f32(h, fpc.right_knee_pole_local.x);
                    mix_f32(h, fpc.right_knee_pole_local.y);
                    mix_f32(h, fpc.right_knee_pole_local.z);
                    mix_f32(h, fpc.foot_height_offset);
                    mix_f32(h, fpc.ray_start_height);
                    mix_f32(h, fpc.ray_length);
                    mix_f32(h, fpc.max_step_up);
                    mix_f32(h, fpc.max_step_down);
                    mix_f32(h, fpc.pelvis_half_life_sec);
                    mix_f32(h, fpc.foot_offset_half_life_sec);
                    mix_f32(h, fpc.ankle_align_half_life_sec);
                    mix_f32(h, fpc.max_ankle_pitch_deg);
                    mix_f32(h, fpc.max_ankle_roll_deg);
                    mix_f32(h, fpc.weight);
                    mix_u64(h, inst->foot_placement_state.compute_state_hash());
                }
                mix_u64(h, static_cast<uint64_t>(inst->aim_iks.size()));
                for (size_t ai = 0; ai < inst->aim_iks.size(); ++ai) {
                    const AimIkConfig& ac = inst->aim_iks[ai];
                    mix_u8(h, ac.enabled ? 1u : 0u);
                    mix_u64(h, static_cast<uint64_t>(ac.chain_joints.size()));
                    for (uint32_t cj : ac.chain_joints) mix_u32(h, cj);
                    mix_u64(h, static_cast<uint64_t>(ac.bone_weights.size()));
                    for (float bw : ac.bone_weights) mix_f32(h, bw);
                    mix_f32(h, ac.local_aim_axis.x);
                    mix_f32(h, ac.local_aim_axis.y);
                    mix_f32(h, ac.local_aim_axis.z);
                    mix_f32(h, ac.local_up_axis.x);
                    mix_f32(h, ac.local_up_axis.y);
                    mix_f32(h, ac.local_up_axis.z);
                    mix_f32(h, ac.target_world_pos.x);
                    mix_f32(h, ac.target_world_pos.y);
                    mix_f32(h, ac.target_world_pos.z);
                    mix_f32(h, ac.max_yaw_deg);
                    mix_f32(h, ac.max_pitch_deg);
                    mix_f32(h, ac.deadzone_deg);
                    mix_f32(h, ac.behind_fade_start_deg);
                    mix_f32(h, ac.behind_fade_end_deg);
                    mix_f32(h, ac.half_life_sec);
                    mix_f32(h, ac.weight);
                    if (ai < inst->aim_ik_states.size()) {
                        mix_u64(h, inst->aim_ik_states[ai].compute_state_hash());
                    }
                }
                mix_u64(h, static_cast<uint64_t>(inst->hand_iks.size()));
                for (size_t hi = 0; hi < inst->hand_iks.size(); ++hi) {
                    const HandIkConfig& hc = inst->hand_iks[hi];
                    mix_u8(h, hc.enabled ? 1u : 0u);
                    mix_u8(h, hc.engage ? 1u : 0u);
                    mix_u32(h, hc.clavicle_joint);
                    mix_u32(h, hc.shoulder_joint);
                    mix_u32(h, hc.elbow_joint);
                    mix_u32(h, hc.wrist_joint);
                    mix_f32(h, hc.target_world_pos.x);
                    mix_f32(h, hc.target_world_pos.y);
                    mix_f32(h, hc.target_world_pos.z);
                    mix_f32(h, hc.target_world_rot.x);
                    mix_f32(h, hc.target_world_rot.y);
                    mix_f32(h, hc.target_world_rot.z);
                    mix_f32(h, hc.target_world_rot.w);
                    mix_f32(h, hc.elbow_pole_local.x);
                    mix_f32(h, hc.elbow_pole_local.y);
                    mix_f32(h, hc.elbow_pole_local.z);
                    if (hc.target_entity.is_valid()) {
                        if (world != nullptr && world->is_alive(hc.target_entity)) {
                            if (const auto* pid = world->get<ecs::PersistentIdComponent>(hc.target_entity);
                                pid && (pid->hi != 0ULL || pid->lo != 0ULL)) {
                                mix_u8(h, 1u);
                                mix_u64(h, pid->hi);
                                mix_u64(h, pid->lo);
                            } else if (const auto* nc = world->get<ecs::NameComponent>(hc.target_entity);
                                       nc && !nc->view().empty()) {
                                mix_u8(h, 2u);
                                mix_str(h, nc->view());
                            } else {
                                mix_u8(h, 3u);
                                mix_u64(h, hc.target_entity.packed());
                            }
                        } else {
                            mix_u8(h, 4u);
                            mix_u64(h, hc.target_entity.packed());
                        }
                    } else {
                        mix_u8(h, 0u);
                    }
                    mix_f32(h, hc.target_socket_local_pos.x);
                    mix_f32(h, hc.target_socket_local_pos.y);
                    mix_f32(h, hc.target_socket_local_pos.z);
                    mix_f32(h, hc.target_socket_local_rot.x);
                    mix_f32(h, hc.target_socket_local_rot.y);
                    mix_f32(h, hc.target_socket_local_rot.z);
                    mix_f32(h, hc.target_socket_local_rot.w);
                    mix_u8(h, hc.align_wrist_rotation ? 1u : 0u);
                    mix_f32(h, hc.max_reach_ratio);
                    mix_f32(h, hc.engage_blend_sec);
                    mix_f32(h, hc.release_blend_sec);
                    mix_f32(h, hc.weight);
                    if (hi < inst->hand_ik_states.size()) {
                        mix_u64(h, inst->hand_ik_states[hi].compute_state_hash());
                    }
                }
            }
            if (inst->control_rig.has_value() && inst->control_rig->is_valid()) {
                mix_u8(h, 0xCBu);
                mix_u64(h, inst->control_rig->compute_state_hash());
            }
            if (inst->motion_warper.has_value() && inst->motion_warper->is_valid()) {
                mix_u8(h, 0xD4u);
                mix_u64(h, inst->motion_warper->compute_state_hash(w));
            }
        }
    } catch (...) {
    }
    return h;
}

} // namespace stratum::animation
