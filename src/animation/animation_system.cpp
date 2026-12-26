#include "stratum/animation/animation_system.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>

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
        static_cast<uint64_t>(asset.skinned_vertices.size()) * sizeof(SkinnedVertex);
    for (const AnimationClip& c : asset.clips) {
        for (const JointTrack& tr : c.tracks) {
            bytes += static_cast<uint64_t>(tr.positions.size()) * sizeof(KeyframeVec3);
            bytes += static_cast<uint64_t>(tr.rotations.size()) * sizeof(KeyframeQuat);
            bytes += static_cast<uint64_t>(tr.scales.size()) * sizeof(KeyframeVec3);
        }
    }
    return bytes;
}

void AnimationSystem::update_entity_tracked_bytes(EntityAnimState& inst) {
    const uint64_t new_bytes =
        static_cast<uint64_t>(inst.local_pose.size()) * sizeof(PoseTrs) +
        static_cast<uint64_t>(inst.skin_matrices.size()) * sizeof(Mat4);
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

Status AnimationSystem::init(rhi::VkContext& ctx) {
    if (auto st = gpu_.init(ctx); !st) {
        return st;
    }
    for (const auto& [id, entry] : assets_) {
        if (!entry.asset.skinned_vertices.empty()) {
            if (auto st = gpu_.upload_rest_mesh(id, entry.asset.skinned_vertices); !st) {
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
        if (auto st = gpu_.upload_rest_mesh(id, asset.skinned_vertices); !st) {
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

    if (const SkinnedMeshAsset* asset = get_skinned_asset(asset_id)) {
        const uint32_t jcount = asset->skeleton.joint_count();
        inst.local_pose.resize(jcount);
        inst.skin_matrices.assign(jcount, Mat4::identity());
        asset->skeleton.fill_rest_pose(inst.local_pose);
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

void AnimationSystem::update(ecs::World& world, float dt) {
    last_world_ = &world;
    reclaim_orphaned_entities(world);

    world.each<ecs::SkinnedMeshComponent>(
        [&](ecs::Entity e, ecs::SkinnedMeshComponent& sm) {
            const SkinnedMeshAsset* asset = get_skinned_asset(sm.skeleton_asset_id);
            if (!asset || asset->skeleton.joints.empty()) {
                return;
            }
            const uint32_t jcount = asset->skeleton.joint_count();
            sm.bone_count = jcount;

            EntityAnimState& inst = entities_[e.packed()];
            if (inst.asset_id != sm.skeleton_asset_id || inst.local_pose.size() != jcount) {
                inst.asset_id = sm.skeleton_asset_id;
                inst.local_pose.resize(jcount);
                inst.skin_matrices.assign(jcount, Mat4::identity());
                if (inst.use_state_machine) {
                    inst.state_machine.bind(&asset->skeleton, asset->clips);
                }
                update_entity_tracked_bytes(inst);
            }

            asset->skeleton.fill_rest_pose(inst.local_pose);
            if (inst.use_state_machine && inst.state_machine.state_count() > 0) {
                const float eff_dt = sm.playing ? (dt * sm.speed) : 0.0f;
                inst.state_machine.bind(&asset->skeleton, asset->clips);
                inst.state_machine.step(eff_dt, asset->skeleton, asset->clips, inst.local_pose);
                sm.time_sec = inst.state_machine.current_state_time();
            } else {
                if (sm.playing) {
                    sm.time_sec += dt * sm.speed;
                }
                if (sm.active_clip_index < asset->clips.size()) {
                    asset->clips[sm.active_clip_index].sample_pose(
                        sm.time_sec, sm.looping, inst.local_pose);
                }
            }

            compute_skin_matrices(asset->skeleton, inst.local_pose, inst.skin_matrices);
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
        });

    if (total_matrices == 0) {
        return;
    }

    if (auto st = gpu_.begin_frame(ctx.frame_slot, total_matrices); !st) {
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

            if (auto dst = gpu_.dispatch(ctx.cmd, ctx.frame_slot, sm.skeleton_asset_id, mats,
                                         slice_res->vertex_buffer, slice_res->byte_offset); !dst) {
                core::log_warn("Animation", "GPU skinning dispatch failed: {}", dst.error().message);
            }
        });
}

} // namespace stratum::animation
