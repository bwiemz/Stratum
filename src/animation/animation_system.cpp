#include "stratum/animation/animation_system.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <bit>

namespace stratum::animation {

namespace {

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

AnimationSystem::~AnimationSystem() {
    shutdown();
}

uint64_t AnimationSystem::compute_asset_bytes(const SkinnedMeshAsset& asset) noexcept {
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

void AnimationSystem::update_entity_tracked_bytes(EntityAnimState& inst) {
    const uint64_t new_bytes =
        static_cast<uint64_t>(inst.base_pose.size()) * sizeof(PoseTrs) +
        static_cast<uint64_t>(inst.local_pose.size()) * sizeof(PoseTrs) +
        static_cast<uint64_t>(inst.skin_matrices.size()) * sizeof(Mat4) +
        static_cast<uint64_t>(inst.morph_weights.size()) * sizeof(float);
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

void AnimationSystem::solve_entity_ik_and_skin(const Skeleton& skel, EntityAnimState& inst) {
    inst.local_pose = inst.base_pose;
    inst.two_bone_ik_results.resize(inst.two_bone_iks.size());
    for (size_t i = 0; i < inst.two_bone_iks.size(); ++i) {
        inst.two_bone_ik_results[i] = solve_two_bone_ik(skel, inst.local_pose, inst.two_bone_iks[i]);
    }
    inst.fabrik_ik_results.resize(inst.fabrik_iks.size());
    for (size_t i = 0; i < inst.fabrik_iks.size(); ++i) {
        inst.fabrik_ik_results[i] = solve_fabrik_ik(skel, inst.local_pose, inst.fabrik_iks[i]);
    }
    compute_skin_matrices(skel, inst.local_pose, inst.skin_matrices);
}

Status AnimationSystem::init(rhi::VkContext& ctx) {
    if (auto st = gpu_.init(ctx); !st) {
        return st;
    }
    for (const auto& [id, entry] : assets_) {
        if (!entry.asset.skinned_vertices.empty()) {
            const MorphTargetData* mptr = entry.asset.morph_targets.empty() ? nullptr : &entry.asset.morph_targets;
            if (auto st = gpu_.upload_rest_mesh(id, entry.asset.skinned_vertices, mptr); !st) {
                return st;
            }
        }
    }
    return {};
}

Status AnimationSystem::init(render::Renderer& renderer) {
    if (!renderer.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer is not initialized"));
    }
    if (!renderer.context().is_initialized()) {
        // Non-Vulkan RHI backend (OpenGL / Software): keep pure-CPU skeletal animation, IK,
        // blend spaces, root motion, and animation events active without Vulkan GPU compute skinning.
        return {};
    }
    // Renderer owns a non-const VkContext internally; non-const Renderer grants mutable access.
    return init(const_cast<rhi::VkContext&>(renderer.context()));
}

void AnimationSystem::shutdown() noexcept {
    gpu_.shutdown();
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
    bound_renderer_ = nullptr;
    bound_world_ = nullptr;
    last_world_ = nullptr;
}

Result<uint64_t> AnimationSystem::load_skinned_asset(std::string_view uri,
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

uint64_t AnimationSystem::register_skinned_asset(std::string_view uri,
                                                 SkinnedMeshAsset asset,
                                                 assets::AssetRegistry* registry) {
    const uint64_t id = assets::AssetRegistry::compute_asset_id(uri);
    unload_skinned_asset(id);

    if (registry != nullptr) {
        registry->register_mesh(uri, asset.rest_mesh);
    }

    if (gpu_.is_initialized() && !asset.skinned_vertices.empty()) {
        const MorphTargetData* mptr = asset.morph_targets.empty() ? nullptr : &asset.morph_targets;
        if (auto st = gpu_.upload_rest_mesh(id, asset.skinned_vertices, mptr); !st) {
            core::log_warn("Animation", "Failed to upload rest mesh to GPU for '{}': {}",
                           uri, st.error().message);
        }
    }

    const uint64_t bytes = compute_asset_bytes(asset);
    MemoryTracker::record_alloc(MemoryTag::Animation, bytes);
    tracked_bytes_ += bytes;

    std::string uri_str(uri);
    uri_to_id_[uri_str] = id;
    assets_.emplace(id, AssetEntry{std::move(uri_str), std::move(asset), bytes});
    return id;
}

const SkinnedMeshAsset* AnimationSystem::get_skinned_asset(uint64_t asset_id) const noexcept {
    auto it = assets_.find(asset_id);
    return (it != assets_.end()) ? &it->second.asset : nullptr;
}

SkinnedMeshAsset* AnimationSystem::get_skinned_asset_mutable(uint64_t asset_id) noexcept {
    auto it = assets_.find(asset_id);
    return (it != assets_.end()) ? &it->second.asset : nullptr;
}

bool AnimationSystem::add_clip_event(uint64_t asset_id, uint32_t clip_index, AnimEvent event) {
    SkinnedMeshAsset* asset = get_skinned_asset_mutable(asset_id);
    if (!asset || clip_index >= asset->clips.size()) {
        return false;
    }
    asset->clips[clip_index].events.push_back(std::move(event));
    asset->clips[clip_index].sort_and_finalize();
    return true;
}

bool AnimationSystem::unload_skinned_asset(uint64_t asset_id) noexcept {
    auto it = assets_.find(asset_id);
    if (it == assets_.end()) {
        return false;
    }
    gpu_.release_rest_mesh(asset_id);
    MemoryTracker::record_free(MemoryTag::Animation, it->second.tracked_bytes);
    tracked_bytes_ -= it->second.tracked_bytes;
    uri_to_id_.erase(it->second.uri);
    assets_.erase(it);
    return true;
}

AnimationStateMachine& AnimationSystem::bind_entity(ecs::Entity entity, uint64_t asset_id) {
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

AnimationStateMachine* AnimationSystem::get_state_machine(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? &it->second.state_machine : nullptr;
}

const AnimationStateMachine* AnimationSystem::get_state_machine(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? &it->second.state_machine : nullptr;
}

void AnimationSystem::unbind_entity(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return;
    }
    MemoryTracker::record_free(MemoryTag::Animation, it->second.tracked_bytes);
    tracked_bytes_ -= it->second.tracked_bytes;
    entities_.erase(it);
}

std::vector<AnimationSystem::EntityAnimSnapshot> AnimationSystem::capture_all_entity_snapshots() const {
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
        out.push_back(std::move(s));
    }
    return out;
}

std::vector<AnimationSystem::SkinnedAssetSnapshot> AnimationSystem::capture_all_skinned_assets() const {
    std::vector<SkinnedAssetSnapshot> out;
    out.reserve(assets_.size());
    for (const auto& [id, entry] : assets_) {
        out.push_back(SkinnedAssetSnapshot{id, entry.uri, entry.asset});
    }
    return out;
}

void AnimationSystem::restore_entity_snapshot(ecs::Entity target, const EntityAnimSnapshot& snap) {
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
    inst.tracked_bytes = 0u;
    if (const SkinnedMeshAsset* asset = get_skinned_asset(inst.asset_id)) {
        inst.state_machine.bind(&asset->skeleton, asset->clips);
    }
    update_entity_tracked_bytes(inst);
}

void AnimationSystem::reclaim_orphaned_entities(const ecs::World& world) noexcept {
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

size_t AnimationSystem::add_layer(ecs::Entity entity, AnimLayer layer) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.anim_graph.reset();
    const size_t idx = inst.layers.size();
    inst.layers.push_back(std::move(layer));
    return idx;
}

AnimLayer* AnimationSystem::get_layer(ecs::Entity entity, size_t layer_index) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || layer_index >= it->second.layers.size()) {
        return nullptr;
    }
    return &it->second.layers[layer_index];
}

const AnimLayer* AnimationSystem::get_layer(ecs::Entity entity, size_t layer_index) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || layer_index >= it->second.layers.size()) {
        return nullptr;
    }
    return &it->second.layers[layer_index];
}

size_t AnimationSystem::layer_count(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.layers.size() : 0u;
}

void AnimationSystem::clear_layers(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.layers.clear();
        it->second.anim_graph.reset();
    }
}

Status AnimationSystem::bind_anim_graph(ecs::Entity entity, const AnimGraph& graph) {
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

void AnimationSystem::bind_compiled_anim_graph(ecs::Entity entity, CompiledAnimGraph compiled) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.root_motion_cfg = compiled.root_motion_cfg;
    inst.last_root_motion = RootMotionDelta::identity();
    inst.pending_root_motion = RootMotionDelta::identity();
    inst.anim_graph.emplace(std::move(compiled));
}

void AnimationSystem::clear_anim_graph(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end() && it->second.anim_graph.has_value()) {
        it->second.anim_graph.reset();
        it->second.root_motion_cfg = RootMotionConfig{};
        it->second.last_root_motion = RootMotionDelta::identity();
        it->second.pending_root_motion = RootMotionDelta::identity();
    }
}

AnimGraphInstance* AnimationSystem::get_anim_graph(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.anim_graph || !it->second.anim_graph->is_valid()) {
        return nullptr;
    }
    return &(*it->second.anim_graph);
}

const AnimGraphInstance* AnimationSystem::get_anim_graph(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || !it->second.anim_graph || !it->second.anim_graph->is_valid()) {
        return nullptr;
    }
    return &(*it->second.anim_graph);
}

bool AnimationSystem::has_anim_graph(ecs::Entity entity) const noexcept {
    return get_anim_graph(entity) != nullptr;
}

size_t AnimationSystem::anim_graph_count() const noexcept {
    size_t count = 0u;
    for (const auto& [eid, inst] : entities_) {
        (void)eid;
        if (inst.anim_graph && inst.anim_graph->is_valid()) {
            ++count;
        }
    }
    return count;
}

bool AnimationSystem::scrub_anim_graph(ecs::Entity entity, float time_sec, ecs::World& world) {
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

bool AnimationSystem::evaluate_anim_graph_pose(ecs::Entity entity, ecs::World& world) {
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
    inst.anim_graph->evaluate_current_pose(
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

size_t AnimationSystem::add_two_bone_ik(ecs::Entity entity, TwoBoneIkParams params) {
    EntityAnimState& inst = entities_[entity.packed()];
    const size_t idx = inst.two_bone_iks.size();
    inst.two_bone_iks.push_back(params);
    inst.two_bone_ik_results.emplace_back();
    return idx;
}

bool AnimationSystem::set_two_bone_ik(ecs::Entity entity, size_t idx, const TwoBoneIkParams& params) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || idx >= it->second.two_bone_iks.size()) {
        return false;
    }
    it->second.two_bone_iks[idx] = params;
    return true;
}

TwoBoneIkResult AnimationSystem::last_two_bone_ik_result(ecs::Entity entity, size_t idx) const noexcept {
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

size_t AnimationSystem::add_fabrik_ik(ecs::Entity entity, FabrikIkParams params) {
    EntityAnimState& inst = entities_[entity.packed()];
    const size_t idx = inst.fabrik_iks.size();
    inst.fabrik_iks.push_back(std::move(params));
    inst.fabrik_ik_results.emplace_back();
    return idx;
}

bool AnimationSystem::set_fabrik_ik(ecs::Entity entity, size_t idx, const FabrikIkParams& params) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end() || idx >= it->second.fabrik_iks.size()) {
        return false;
    }
    it->second.fabrik_iks[idx] = params;
    return true;
}

FabrikIkResult AnimationSystem::last_fabrik_ik_result(ecs::Entity entity, size_t idx) const noexcept {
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

void AnimationSystem::clear_ik(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.two_bone_iks.clear();
        it->second.two_bone_ik_results.clear();
        it->second.fabrik_iks.clear();
        it->second.fabrik_ik_results.clear();
    }
}

void AnimationSystem::set_root_motion_config(ecs::Entity entity, RootMotionConfig config) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.root_motion_cfg = config;
    inst.last_root_motion = RootMotionDelta::identity();
    inst.pending_root_motion = RootMotionDelta::identity();
}

RootMotionConfig AnimationSystem::root_motion_config(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.root_motion_cfg : RootMotionConfig{};
}

bool AnimationSystem::has_root_motion_entities() const noexcept {
    for (const auto& [eid, inst] : entities_) {
        (void)eid;
        if (inst.root_motion_cfg.enabled ||
            (inst.anim_graph && inst.anim_graph->is_valid() && inst.anim_graph->root_motion_config().enabled)) {
            return true;
        }
    }
    return false;
}

RootMotionDelta AnimationSystem::consume_root_motion(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return RootMotionDelta::identity();
    }
    const RootMotionDelta out = it->second.pending_root_motion;
    it->second.pending_root_motion = RootMotionDelta::identity();
    return out;
}

RootMotionDelta AnimationSystem::last_root_motion(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    return (it != entities_.end()) ? it->second.last_root_motion : RootMotionDelta::identity();
}

void AnimationSystem::reset_pending_root_motion(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.pending_root_motion = RootMotionDelta::identity();
        it->second.last_root_motion = RootMotionDelta::identity();
    }
}

void AnimationSystem::add_event_callback(AnimEventCallback callback) {
    if (callback) {
        event_callbacks_.push_back(std::move(callback));
    }
}

void AnimationSystem::clear_event_callbacks() noexcept {
    event_callbacks_.clear();
}

std::span<const float> AnimationSystem::entity_morph_weights(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return {};
    }
    return it->second.morph_weights;
}

void AnimationSystem::set_morph_weight_override(ecs::Entity entity, uint32_t target_index, float weight) {
    EntityAnimState& inst = entities_[entity.packed()];
    inst.morph_overrides[target_index] = weight;
    if (target_index < inst.morph_weights.size()) {
        inst.morph_weights[target_index] = weight;
    }
}

void AnimationSystem::clear_morph_weight_overrides(ecs::Entity entity) noexcept {
    auto it = entities_.find(entity.packed());
    if (it != entities_.end()) {
        it->second.morph_overrides.clear();
    }
}

void AnimationSystem::update(ecs::World& world, float dt) {
    STRATUM_PROFILE_CAT("AnimationSystem::update", "animation");
    last_world_ = &world;
    last_events_.clear();
    reclaim_orphaned_entities(world);

    world.each<ecs::SkinnedMeshComponent>(
        [&](ecs::Entity e, ecs::SkinnedMeshComponent& sm) {
            const SkinnedMeshAsset* asset = get_skinned_asset(sm.skeleton_asset_id);
            if (!asset || asset->skeleton.joints.empty()) {
                return;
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
            RootMotionDelta step_rm = RootMotionDelta::identity();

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
                    inst.base_pose);
                sm.time_sec = inst.anim_graph->state_time_sec();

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
                compute_skin_matrices(asset->skeleton, inst.local_pose, inst.skin_matrices);
                return;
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
                inst.last_root_motion = step_rm;
                inst.pending_root_motion = compose_root_motion(inst.pending_root_motion, step_rm);
            }

            solve_entity_ik_and_skin(asset->skeleton, inst);
        });

    for (const FiredAnimEvent& ev : last_events_) {
        for (const AnimEventCallback& cb : event_callbacks_) {
            cb(ev);
        }
    }
}

void AnimationSystem::refresh_ik_and_skin_matrices(ecs::World& world) {
    last_world_ = &world;
    world.each<ecs::SkinnedMeshComponent>(
        [&](ecs::Entity e, const ecs::SkinnedMeshComponent& sm) {
            const SkinnedMeshAsset* asset = get_skinned_asset(sm.skeleton_asset_id);
            if (!asset || asset->skeleton.joints.empty()) {
                return;
            }
            auto it = entities_.find(e.packed());
            if (it == entities_.end() || it->second.base_pose.size() != asset->skeleton.joint_count()) {
                return;
            }
            EntityAnimState& inst = it->second;
            for (const auto& [tidx, wval] : inst.morph_overrides) {
                if (tidx < inst.morph_weights.size()) {
                    inst.morph_weights[tidx] = wval;
                }
            }
            if (inst.anim_graph && inst.anim_graph->is_valid()) {
                inst.anim_graph->solve_ik_only(asset->skeleton, inst.base_pose, inst.local_pose);
                for (size_t i = 0; i < inst.two_bone_iks.size(); ++i) {
                    inst.two_bone_ik_results[i] = solve_two_bone_ik(asset->skeleton, inst.local_pose, inst.two_bone_iks[i]);
                }
                for (size_t i = 0; i < inst.fabrik_iks.size(); ++i) {
                    inst.fabrik_ik_results[i] = solve_fabrik_ik(asset->skeleton, inst.local_pose, inst.fabrik_iks[i]);
                }
                compute_skin_matrices(asset->skeleton, inst.local_pose, inst.skin_matrices);
                return;
            }
            solve_entity_ik_and_skin(asset->skeleton, inst);
        });
}

std::span<const Mat4> AnimationSystem::entity_skin_matrices(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return {};
    }
    return it->second.skin_matrices;
}

std::span<const PoseTrs> AnimationSystem::entity_local_pose(ecs::Entity entity) const noexcept {
    auto it = entities_.find(entity.packed());
    if (it == entities_.end()) {
        return {};
    }
    return it->second.local_pose;
}

int32_t AnimationSystem::find_entity_joint_index(ecs::Entity entity, std::string_view joint_name) const noexcept {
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

bool AnimationSystem::compute_entity_joint_world_matrices(ecs::Entity entity,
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

void AnimationSystem::register_with_renderer(render::Renderer& renderer, const ecs::World* world) {
    bound_renderer_ = &renderer;
    bound_world_ = world;
    renderer.set_skinning_callback(&AnimationSystem::renderer_skinning_callback, this);
}

void AnimationSystem::detach_renderer() noexcept {
    if (bound_renderer_) {
        bound_renderer_->set_skinning_callback(nullptr, nullptr);
    }
    bound_renderer_ = nullptr;
    bound_world_ = nullptr;
}

void AnimationSystem::renderer_skinning_callback(const render::SkinningDispatchContext& ctx,
                                                 void* user_data) {
    auto* self = static_cast<AnimationSystem*>(user_data);
    if (!self || !self->bound_renderer_) {
        return;
    }
    const ecs::World* world = self->bound_world_ ? self->bound_world_ : self->last_world_;
    if (!world) {
        return;
    }
    self->dispatch_skinning(ctx, *self->bound_renderer_, *world);
}

void AnimationSystem::dispatch_skinning(const render::SkinningDispatchContext& ctx,
                                        render::Renderer& renderer,
                                        const ecs::World& world) {
    if (!gpu_.is_initialized() || ctx.cmd == VK_NULL_HANDLE) {
        return;
    }

    uint32_t total_matrices = 0;
    uint32_t total_morph_weights = 0;
    world.each<ecs::SkinnedMeshComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::SkinnedMeshComponent& sm, const ecs::MeshRendererComponent& mr) {
            if (!mr.visible) {
                return;
            }
            const SkinnedMeshAsset* asset = get_skinned_asset(sm.skeleton_asset_id);
            if (!asset || asset->skeleton.joints.empty() || asset->skinned_vertices.empty()) {
                return;
            }
            const auto mats = entity_skin_matrices(e);
            total_matrices += mats.empty() ? asset->skeleton.joint_count() : static_cast<uint32_t>(mats.size());
            total_morph_weights += asset->morph_targets.target_count;
        });

    if (total_matrices == 0) {
        return;
    }

    if (auto st = gpu_.begin_frame(ctx.frame_slot, total_matrices, total_morph_weights); !st) {
        core::log_warn("Animation", "GpuSkinningSystem::begin_frame failed: {}", st.error().message);
        return;
    }

    std::vector<Mat4> fallback_mats;
    world.each<ecs::SkinnedMeshComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::SkinnedMeshComponent& sm, const ecs::MeshRendererComponent& mr) {
            if (!mr.visible) {
                return;
            }
            const SkinnedMeshAsset* asset = get_skinned_asset(sm.skeleton_asset_id);
            if (!asset || asset->skeleton.joints.empty() || asset->skinned_vertices.empty()) {
                return;
            }

            const uint32_t vtx_count = static_cast<uint32_t>(asset->skinned_vertices.size());
            auto slice_res = renderer.allocate_skinned_mesh_instance(e.packed(), mr.mesh_asset_id, vtx_count);
            if (!slice_res) {
                core::log_warn("Animation", "Failed to allocate skinned mesh slice: {}", slice_res.error().message);
                return;
            }

            std::span<const Mat4> mats = entity_skin_matrices(e);
            if (mats.empty()) {
                fallback_mats.assign(asset->skeleton.joint_count(), Mat4::identity());
                mats = fallback_mats;
            }

            std::span<const float> mweights = entity_morph_weights(e);
            if (mweights.empty() && !asset->morph_targets.default_weights.empty()) {
                mweights = asset->morph_targets.default_weights;
            }

            if (auto dst = gpu_.dispatch(ctx.cmd, ctx.frame_slot, sm.skeleton_asset_id, mats,
                                         slice_res->vertex_buffer, slice_res->byte_offset, mweights); !dst) {
                core::log_warn("Animation", "GPU skinning dispatch failed: {}", dst.error().message);
            }
        });
}

uint64_t AnimationSystem::compute_state_hash() const noexcept {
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

    uint64_t h = kFnv1a64OffsetBasis;
    try {
        std::vector<std::pair<uint64_t, const EntityAnimState*>> entries;
        entries.reserve(entities_.size());
        for (const auto& [packed, inst] : entities_) {
            entries.emplace_back(packed, &inst);
        }
        std::sort(entries.begin(), entries.end(),
                  [](const auto& a, const auto& b) noexcept { return a.first < b.first; });

        mix_u64(h, static_cast<uint64_t>(entries.size()));
        for (const auto& [packed, inst] : entries) {
            mix_u64(h, packed);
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

            mix_pose(h, inst->base_pose);
            mix_pose(h, inst->local_pose);
        }
    } catch (...) {
    }
    return h;
}

} // namespace stratum::animation
