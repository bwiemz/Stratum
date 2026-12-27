#pragma once

#include "stratum/assets/virtual_texture.hpp"
#include "stratum/core/error.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace stratum::render {

struct alignas(16) GpuVtSlotInfo {
    float dims_mips_scale[4]{0.0f, 0.0f, 0.0f, 1.0f}; // virtual_w, virtual_h, mip_levels, uv_scale
    float tiles_and_layer[4]{1.0f, 1.0f, 0.0f, 0.0f}; // tiles_x_mip0, tiles_y_mip0, pt_layer, wrap_mode
};
static_assert(sizeof(GpuVtSlotInfo) == 32u);

struct alignas(16) GpuVtUniforms {
    uint32_t enabled_fb_dims[4]{0u, 1u, 1u, 0u};      // enabled, fb_w, fb_h, frame_index
    float atlas_params[4]{136.0f, 136.0f, 128.0f, 4.0f}; // atlas_w, atlas_h, tile_size, gutter
    float terrain_vt_params[4]{0.0f, 1.0f, 0.0f, 0.0f};  // terrain_vt_slot, terrain_uv_scale, blend, mip_bias
    GpuVtSlotInfo slots[assets::kVtMaxSlots]{};
};
static_assert(sizeof(GpuVtUniforms) == 560u);

struct VtGpuStats {
    uint32_t registered_textures = 0u;
    uint32_t max_physical_tiles = 0u;
    uint32_t atlas_tiles_x = 0u;
    uint32_t atlas_tiles_y = 0u;
    uint32_t resident_tiles = 0u;
    uint32_t pinned_tiles = 0u;
    uint32_t streamed_tiles_last_frame = 0u;
    uint32_t evicted_tiles_last_frame = 0u;
    uint64_t total_streamed_tiles = 0u;
    uint64_t total_evicted_tiles = 0u;
    uint64_t total_feedback_tiles = 0u;
    uint64_t physical_atlas_bytes = 0u;
    uint64_t page_table_bytes = 0u;
    uint64_t feedback_bytes = 0u;
    uint64_t total_vt_vram_bytes = 0u;
    uint64_t virtual_footprint_bytes = 0u;
    uint32_t finest_resident_mip = 255u;
    uint32_t dirty_page_tables = 0u;
    uint32_t sparse_granularity_x = 0u;
    uint32_t sparse_granularity_y = 0u;
    bool sparse_hardware_supported = false;
    bool sparse_hardware_verified = false;
    bool active = false;
};

struct VirtualTextureRendererInit {
    rhi::VkContext* ctx = nullptr;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    uint64_t max_physical_vram_bytes = 16ULL * 1024ULL * 1024ULL;
    uint32_t max_uploads_per_frame = 12u;
    float mip_bias = 0.0f;
};

// Rank 28 GPU Virtual Texture Renderer:
// - Strict-budget physical tile atlas (128x128 + 4px gutter = 136x136 physical tiles, RGBA8_SRGB)
// - Mipmapped R16G16_UINT indirection page-table array (128x128x8 layers, coarsest-to-finest fallback)
// - 1/4x1/4 R32_UINT fragment feedback target + compute hash deduplication (`vt_feedback_resolve.comp`)
// - Non-stalling double-buffered feedback readback & budgeted per-frame tile streaming
// - Hardware Vulkan sparse residency probe/verification (`VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT` + `vkQueueBindSparse`)
class VirtualTextureRenderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;
    static constexpr uint32_t kMaxPageTableLayers = 8u;
    static constexpr uint32_t kPageTableBaseDim = 128u; // supports up to 16384x16384 (128x128 tiles)
    static constexpr uint32_t kPageTableMipLevels = 8u; // 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1
    static constexpr uint32_t kFeedbackHashCap = 4096u;
    static constexpr uint32_t kFeedbackMaxEntries = 1024u;

    VirtualTextureRenderer() = default;
    ~VirtualTextureRenderer() { shutdown(); }

    VirtualTextureRenderer(const VirtualTextureRenderer&) = delete;
    VirtualTextureRenderer& operator=(const VirtualTextureRenderer&) = delete;

    [[nodiscard]] Status init(const VirtualTextureRendererInit& info);
    [[nodiscard]] Status reconfigure(const VirtualTextureRendererInit& info);
    void shutdown() noexcept;

    [[nodiscard]] Status resize(uint32_t width, uint32_t height);
    void set_mip_bias(float mip_bias) noexcept { mip_bias_ = mip_bias; }
    void set_options(float mip_bias, uint32_t max_uploads_per_frame) noexcept;

    // Registers an O(1)-memory procedural 8K/16K virtual texture mapped to `asset_id`.
    [[nodiscard]] Result<uint32_t> register_procedural_vt(
        uint64_t asset_id,
        const assets::ProceduralVirtualTextureSource& source,
        float uv_scale = 1.0f);

    // Registers a cooked `.stvt` VirtualTextureAsset mapped to `asset_id`.
    [[nodiscard]] Result<uint32_t> register_stvt_asset(
        uint64_t asset_id,
        assets::VirtualTextureAsset asset,
        float uv_scale = 1.0f);

    // Optional terrain 8K virtual texture detail binding (0 = disabled).
    void set_terrain_virtual_texture(uint64_t asset_id,
                                     float uv_scale = 1.0f,
                                     float blend_weight = 0.85f) noexcept;

    // Clears non-pinned tiles back to coarsest mip tail (keeps registered textures).
    void reset_streaming_cache();

    [[nodiscard]] uint32_t lookup_vt_slot(uint64_t asset_id) const noexcept;

    // Runs CPU feedback decode + LRU page cache + staging copies for `frame_slot`.
    // Must be called AFTER waiting on `frame_slot`'s in-flight fence and BEFORE command execution.
    [[nodiscard]] Status process_feedback_and_prepare(uint32_t frame_slot, uint64_t frame_index);

    // Records feedback clear + staged tile & page-table copies into GPU images (all in TRANSFER_DST_OPTIMAL).
    void record_prepare(VkCommandBuffer cmd, uint32_t frame_slot);

    // Records `vt_feedback_resolve.comp` deduplication + copy into host-visible per-slot readback buffer.
    void record_feedback_resolve(VkCommandBuffer cmd, uint32_t frame_slot);

    // Non-stalling readback helper (called by flush_and_readback_stats after fence wait).
    void readback_slot_feedback_stats(uint32_t frame_slot) noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool has_dirty_page_tables() const noexcept;
    [[nodiscard]] uint64_t max_vram_bytes() const noexcept { return max_vram_bytes_; }
    [[nodiscard]] uint32_t max_uploads_per_frame() const noexcept { return max_uploads_per_frame_; }
    [[nodiscard]] uint32_t max_allocated_uploads() const noexcept { return max_allocated_uploads_; }
    [[nodiscard]] const VtGpuStats& gpu_stats() const noexcept { return stats_; }
    [[nodiscard]] const assets::VirtualTexturePageCache& page_cache() const noexcept { return cache_; }

    [[nodiscard]] VkBuffer vt_ubo_buffer(uint32_t slot) const noexcept {
        return slots_[slot % kMaxFramesInFlight].ubo_buf.buffer;
    }
    [[nodiscard]] const rhi::GpuImage& page_table_image() const noexcept { return page_table_img_; }
    [[nodiscard]] const rhi::GpuImage& physical_atlas_image() const noexcept { return physical_atlas_img_; }
    [[nodiscard]] const rhi::GpuImage& feedback_image() const noexcept { return feedback_img_; }
    [[nodiscard]] VkSampler nearest_sampler() const noexcept { return nearest_sampler_; }
    [[nodiscard]] VkSampler atlas_sampler() const noexcept { return atlas_sampler_; }

private:
    struct RegisteredVtSource {
        uint32_t vt_slot = 0u;
        uint32_t pt_layer = 0u;
        uint64_t asset_id = 0u;
        float uv_scale = 1.0f;
        bool is_procedural = true;
        bool pt_dirty = true;
        assets::ProceduralVirtualTextureSource procedural{};
        assets::VirtualTextureAsset stvt{};
    };

    struct FrameSlot {
        rhi::GpuBuffer ubo_buf{};
        rhi::GpuBuffer tile_staging_buf{};
        rhi::GpuBuffer pt_staging_buf{};
        rhi::GpuBuffer hash_buf{};
        rhi::GpuBuffer readback_buf{};
        VkDescriptorSet resolve_set = VK_NULL_HANDLE;
        std::vector<VkBufferImageCopy> pending_tile_copies;
        std::vector<VkBufferImageCopy> pending_pt_copies;
        bool feedback_submitted = false;
        bool feedback_consumed = false;
        bool feedback_stats_counted = false;
    };

    [[nodiscard]] Status create_feedback_image(uint32_t width, uint32_t height);
    void destroy_feedback_image() noexcept;
    void write_resolve_descriptors() noexcept;
    void probe_hardware_sparse_residency() noexcept;
    void destroy_sparse_probe() noexcept;
    void decode_tile_into(const RegisteredVtSource& src,
                          uint32_t mip,
                          uint32_t tile_x,
                          uint32_t tile_y,
                          std::vector<uint8_t>& out_rgba8) const;
    void refresh_stats_summary() noexcept;

    rhi::VkContext* ctx_ = nullptr;
    uint32_t fb_width_ = 1u;
    uint32_t fb_height_ = 1u;
    uint64_t max_vram_bytes_ = 16ULL * 1024ULL * 1024ULL;
    uint32_t max_uploads_per_frame_ = 12u;
    uint32_t max_allocated_uploads_ = 12u;
    float mip_bias_ = 0.0f;
    uint32_t page_table_layers_ = kMaxPageTableLayers;

    assets::VirtualTexturePageCache cache_{};
    std::unordered_map<uint64_t, uint32_t> asset_to_slot_;
    std::unordered_map<uint32_t, RegisteredVtSource> sources_;
    std::vector<assets::VtTileUpload> pending_initial_uploads_;
    uint32_t pt_stage_cursor_ = 1u;
    uint32_t next_slot_ = 1u;

    uint64_t terrain_vt_asset_id_ = 0u;
    float terrain_vt_uv_scale_ = 1.0f;
    float terrain_vt_blend_ = 0.0f;

    rhi::GpuImage physical_atlas_img_{};
    rhi::GpuImage page_table_img_{};
    rhi::GpuImage feedback_img_{};
    VkSampler nearest_sampler_ = VK_NULL_HANDLE;
    VkSampler atlas_sampler_ = VK_NULL_HANDLE;

    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout resolve_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout resolve_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline resolve_pipeline_ = VK_NULL_HANDLE;

    std::array<FrameSlot, kMaxFramesInFlight> slots_{};
    std::vector<uint8_t> tile_scratch_;
    std::vector<assets::VtFeedbackBucket> feedback_scratch_;

    // Optional hardware Vulkan sparse residency verification image + single bound page (64 KiB)
    VkImage sparse_probe_img_ = VK_NULL_HANDLE;
    rhi::GpuAllocation sparse_probe_alloc_{};

    VtGpuStats stats_{};
    bool initialized_ = false;
};

} // namespace stratum::render
