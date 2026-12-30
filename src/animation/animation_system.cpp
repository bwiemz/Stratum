#include "stratum/animation/animation_system.hpp"
#include "stratum/core/log.hpp"

#include <vector>

namespace stratum::animation {

AnimationSystem::~AnimationSystem() {
    shutdown();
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
    detach_renderer();
    gpu_.shutdown();
    AnimationSystemCpu::shutdown();
}

uint64_t AnimationSystem::register_skinned_asset(std::string_view uri,
                                                 SkinnedMeshAsset asset,
                                                 assets::AssetRegistry* registry) {
    const uint64_t id = AnimationSystemCpu::register_skinned_asset(uri, std::move(asset), registry);
    if (gpu_.is_initialized()) {
        if (const SkinnedMeshAsset* stored = get_skinned_asset(id);
            stored && !stored->skinned_vertices.empty()) {
            const MorphTargetData* mptr = stored->morph_targets.empty() ? nullptr : &stored->morph_targets;
            if (auto st = gpu_.upload_rest_mesh(id, stored->skinned_vertices, mptr); !st) {
                core::log_warn("Animation", "Failed to upload rest mesh to GPU for '{}': {}",
                               uri, st.error().message);
            }
        }
    }
    return id;
}

bool AnimationSystem::unload_skinned_asset(uint64_t asset_id) noexcept {
    if (!assets_.contains(asset_id)) {
        return false;
    }
    gpu_.release_rest_mesh(asset_id);
    return AnimationSystemCpu::unload_skinned_asset(asset_id);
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
                                         slice_res->vertex_buffer, slice_res->byte_offset, mweights,
                                         slice_res->vertex_buffer_generation); !dst) {
                core::log_warn("Animation", "GPU skinning dispatch failed: {}", dst.error().message);
            }
        });
}

} // namespace stratum::animation
