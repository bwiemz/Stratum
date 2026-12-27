#pragma once

#include "stratum/animation/animation_cpu.hpp"
#include "stratum/animation/skinning_gpu.hpp"
#include "stratum/render/renderer.hpp"

namespace stratum::animation {

// GPU-accelerated AnimationSystem extending pure-CPU AnimationSystemCpu with
// Vulkan compute skinning and Renderer overlay dispatch.
class AnimationSystem : public AnimationSystemCpu {
public:
    AnimationSystem() = default;
    ~AnimationSystem() override;

    AnimationSystem(const AnimationSystem&) = delete;
    AnimationSystem& operator=(const AnimationSystem&) = delete;

    // Initializes GPU skinning against a live VkContext or initialized Renderer
    // (optional if running CPU-only animation).
    [[nodiscard]] Status init(rhi::VkContext& ctx);
    [[nodiscard]] Status init(render::Renderer& renderer);
    void shutdown() noexcept override;

    uint64_t register_skinned_asset(std::string_view uri,
                                    SkinnedMeshAsset asset,
                                    assets::AssetRegistry* registry = nullptr) override;
    bool unload_skinned_asset(uint64_t asset_id) noexcept override;

    // Registers AnimationSystem with Renderer::set_skinning_callback so skinned entities
    // automatically skin into per-frame vertex_buf_ slices across Shadow and PBR passes.
    void register_with_renderer(render::Renderer& renderer, const ecs::World* world = nullptr);
    void detach_renderer() noexcept;

    void dispatch_skinning(const render::SkinningDispatchContext& ctx,
                           render::Renderer& renderer,
                           const ecs::World& world);

    [[nodiscard]] GpuSkinningSystem& gpu_skinning() noexcept { return gpu_; }
    [[nodiscard]] const GpuSkinningSystem& gpu_skinning() const noexcept { return gpu_; }

private:
    static void renderer_skinning_callback(const render::SkinningDispatchContext& ctx,
                                           void* user_data);

    GpuSkinningSystem gpu_;
    render::Renderer* bound_renderer_ = nullptr;
    const ecs::World* bound_world_ = nullptr;
};

} // namespace stratum::animation
