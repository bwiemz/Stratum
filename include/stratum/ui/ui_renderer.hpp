#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/ui/font_atlas.hpp"
#include "stratum/ui/ui_types.hpp"

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace stratum::ui {

// Vulkan Runtime UI overlay renderer compositing `UiDrawList` (solid, textured, nine-slice,
// and `fwidth` SDF text quads with per-command scissor rects) over the final framebuffer.
class UiRenderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;
    static constexpr uint32_t kMaxCachedTextures = 64u;

    UiRenderer() = default;
    ~UiRenderer() { shutdown(); }

    UiRenderer(const UiRenderer&) = delete;
    UiRenderer& operator=(const UiRenderer&) = delete;

    [[nodiscard]] Status init(rhi::VkContext* ctx, const FontAtlas& font_atlas);
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] size_t cached_texture_count() const noexcept { return cached_textures_.size(); }

    // Uploads any newly referenced UI textures from `assets` BEFORE frame command recording
    // so `render()` stays pure command-buffer recording with zero mid-frame stalls.
    [[nodiscard]] Status prepare_textures(const UiDrawList& draw_list,
                                          const assets::AssetRegistry* assets);

    // Invalidates a cached GPU UI texture (e.g. after live asset reimport).
    bool invalidate_texture(uint64_t texture_id);

    // Records alpha-blended UI draw commands into `ctx.cmd` over `ctx.target_view`.
    [[nodiscard]] Status render(const render::OverlayRenderContext& ctx,
                                const UiDrawList& draw_list,
                                uint32_t frame_slot = 0u);

private:
    struct FrameBuffers {
        rhi::GpuBuffer vtx_buf{};
        rhi::GpuBuffer idx_buf{};
        size_t vtx_cap = 0;
        size_t idx_cap = 0;
    };

    struct CachedTex {
        rhi::GpuImage image{};
        VkDescriptorSet desc_set = VK_NULL_HANDLE;
    };

    [[nodiscard]] Status ensure_pipeline(VkFormat color_format);
    [[nodiscard]] Status ensure_frame_buffers(FrameBuffers& fb, size_t vtx_count, size_t idx_count);
    [[nodiscard]] Status upload_rgba8_image(const uint8_t* rgba8,
                                            uint32_t width,
                                            uint32_t height,
                                            rhi::GpuImage& out_img);
    [[nodiscard]] Result<VkDescriptorSet> allocate_texture_set(VkImageView view);

    rhi::VkContext* ctx_ = nullptr;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkFormat pipeline_format_ = VK_FORMAT_UNDEFINED;

    rhi::GpuImage font_img_{};
    VkDescriptorSet font_desc_set_ = VK_NULL_HANDLE;
    rhi::GpuImage white_img_{};
    VkDescriptorSet white_desc_set_ = VK_NULL_HANDLE;

    std::unordered_map<uint64_t, CachedTex> cached_textures_;
    std::vector<VkDescriptorSet> free_desc_sets_;
    std::array<FrameBuffers, kMaxFramesInFlight> frame_buffers_{};
    bool initialized_ = false;
};

} // namespace stratum::ui
