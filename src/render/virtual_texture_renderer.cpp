#include "stratum/render/virtual_texture_renderer.hpp"
#include "stratum/core/log.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stratum::render {

namespace {

struct VtResolvePush {
    uint32_t fb_w = 1u;
    uint32_t fb_h = 1u;
    uint32_t hash_cap = VirtualTextureRenderer::kFeedbackHashCap;
    uint32_t max_entries = VirtualTextureRenderer::kFeedbackMaxEntries;
};
static_assert(sizeof(VtResolvePush) == 16u);

uint64_t compute_page_table_bytes(uint32_t base_dim, uint32_t mip_levels, uint32_t layers) noexcept {
    uint64_t single_layer = 0ULL;
    uint32_t d = base_dim;
    for (uint32_t m = 0u; m < mip_levels; ++m) {
        single_layer += static_cast<uint64_t>(d) * static_cast<uint64_t>(d) * 4ULL;
        d = std::max(1u, d >> 1u);
    }
    return single_layer * layers;
}

} // namespace

Status VirtualTextureRenderer::init(const VirtualTextureRendererInit& info) {
    shutdown();
    if (!info.ctx || !info.ctx->is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "VirtualTextureRenderer::init requires initialized VkContext"));
    }
    if (!info.ctx->has_fragment_stores_and_atomics()) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "VirtualTextureRenderer requires fragmentStoresAndAtomics"));
    }

    ctx_ = info.ctx;
    max_vram_bytes_ = std::max<uint64_t>(info.max_physical_vram_bytes, 1024ULL * 1024ULL);
    max_uploads_per_frame_ = std::clamp(info.max_uploads_per_frame, 1u, 16u);
    mip_bias_ = info.mip_bias;
    page_table_layers_ = (max_vram_bytes_ <= 4ULL * 1024ULL * 1024ULL) ? 4u : kMaxPageTableLayers;
    if (max_vram_bytes_ <= 4ULL * 1024ULL * 1024ULL) {
        max_uploads_per_frame_ = std::min(max_uploads_per_frame_, 6u);
    }
    max_allocated_uploads_ = max_uploads_per_frame_;

    fb_width_ = std::max(1u, (info.width + 3u) / 4u);
    fb_height_ = std::max(1u, (info.height + 3u) / 4u);

    const uint64_t pt_bytes = compute_page_table_bytes(kPageTableBaseDim, kPageTableMipLevels, page_table_layers_);
    const uint64_t fb_bytes = static_cast<uint64_t>(fb_width_) * fb_height_ * 4ULL;
    const uint64_t tile_staging_total =
        static_cast<uint64_t>(kMaxFramesInFlight) * max_uploads_per_frame_ * assets::kVtPhysicalTileRgba8Bytes;
    const uint64_t pt_staging_per_slot = std::min<uint64_t>(pt_bytes, 256ULL * 1024ULL);
    const uint64_t pt_staging_total = static_cast<uint64_t>(kMaxFramesInFlight) * pt_staging_per_slot;
    const uint64_t hash_buf_bytes = static_cast<uint64_t>(kFeedbackHashCap) * sizeof(assets::VtFeedbackBucket);
    const uint64_t resolve_bufs_total =
        static_cast<uint64_t>(kMaxFramesInFlight) * (hash_buf_bytes * 2ULL + sizeof(GpuVtUniforms));
    const uint64_t sparse_reserve = ctx_->has_sparse_residency_image2d() ? (64ULL * 1024ULL) : 0ULL;
    const uint64_t non_atlas_overhead =
        pt_bytes + fb_bytes + tile_staging_total + pt_staging_total + resolve_bufs_total + sparse_reserve;

    // Reserve non-atlas overhead + 1.25 MiB GPU optimal-tiling alignment headroom so BOTH
    // theoretical bytes AND actual VkMemoryRequirements driver-aligned VRAM stay strictly <= max_vram_bytes_!
    const uint64_t tiling_headroom = (max_vram_bytes_ >= 8ULL * 1024ULL * 1024ULL) ? (1280ULL * 1024ULL) : 0ULL;
    const uint64_t total_reserve = non_atlas_overhead + tiling_headroom;
    const uint64_t atlas_budget = (max_vram_bytes_ > total_reserve + assets::kVtPhysicalTileRgba8Bytes * 4ULL)
        ? (max_vram_bytes_ - total_reserve)
        : std::max<uint64_t>(assets::kVtPhysicalTileRgba8Bytes * 4ULL, max_vram_bytes_ / 2ULL);

    if (auto st = cache_.init_for_budget(atlas_budget, assets::kVtPhysicalTileRgba8Bytes); !st) {
        shutdown();
        return st;
    }

    const uint32_t atlas_w = cache_.atlas_tiles_x() * assets::kVtPhysicalTileSize;
    const uint32_t atlas_h = cache_.atlas_tiles_y() * assets::kVtPhysicalTileSize;

    // 1. Physical tile atlas (RGBA8_SRGB, single mip, linear sampled across 4px gutter)
    {
        auto res = ctx_->create_image_ex(
            atlas_w, atlas_h, 1u, 1u,
            VK_FORMAT_R8G8B8A8_SRGB,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_2D);
        if (!res) {
            shutdown();
            return std::unexpected(res.error());
        }
        physical_atlas_img_ = *res;
    }

    // 2. Indirection page-table mipmapped 2D array (R16G16_UINT)
    {
        auto res = ctx_->create_image_ex(
            kPageTableBaseDim, kPageTableBaseDim, 1u, kPageTableMipLevels,
            VK_FORMAT_R16G16_UINT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            page_table_layers_,
            0u);
        if (!res) {
            shutdown();
            return std::unexpected(res.error());
        }
        page_table_img_ = *res;
    }

    // 3. 1/4 x 1/4 feedback storage image (R32_UINT)
    if (auto st = create_feedback_image(info.width, info.height); !st) {
        shutdown();
        return st;
    }

    // Clear physical atlas & page table immediately so VRAM is deterministically initialized!
    Status init_clear = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_->vk();
        const VkImageSubresourceRange atlas_rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        const VkImageSubresourceRange pt_rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, kPageTableMipLevels, 0u, page_table_layers_};

        VkImageMemoryBarrier2 to_dst[2]{};
        for (int i = 0; i < 2; ++i) {
            to_dst[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_dst[i].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            to_dst[i].srcAccessMask = VK_ACCESS_2_NONE;
            to_dst[i].dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            to_dst[i].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            to_dst[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            to_dst[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_dst[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_dst[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        }
        to_dst[0].image = physical_atlas_img_.image;
        to_dst[0].subresourceRange = atlas_rng;
        to_dst[1].image = page_table_img_.image;
        to_dst[1].subresourceRange = pt_rng;

        VkDependencyInfo dep0{};
        dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep0.imageMemoryBarrierCount = 2u;
        dep0.pImageMemoryBarriers = to_dst;
        vk.cmd_pipeline_barrier2(cmd, &dep0);

        VkClearColorValue clear_f{};
        clear_f.float32[0] = 0.5f;
        clear_f.float32[1] = 0.5f;
        clear_f.float32[2] = 0.5f;
        clear_f.float32[3] = 1.0f;
        VkClearColorValue clear_u{};
        vk.cmd_clear_color_image(cmd, physical_atlas_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear_f, 1u, &atlas_rng);
        vk.cmd_clear_color_image(cmd, page_table_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear_u, 1u, &pt_rng);

        VkImageMemoryBarrier2 to_ro[2]{};
        for (int i = 0; i < 2; ++i) {
            to_ro[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_ro[i].srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            to_ro[i].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            to_ro[i].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            to_ro[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            to_ro[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_ro[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_ro[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_ro[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        }
        to_ro[0].image = physical_atlas_img_.image;
        to_ro[0].subresourceRange = atlas_rng;
        to_ro[1].image = page_table_img_.image;
        to_ro[1].subresourceRange = pt_rng;

        VkDependencyInfo dep1{};
        dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep1.imageMemoryBarrierCount = 2u;
        dep1.pImageMemoryBarriers = to_ro;
        vk.cmd_pipeline_barrier2(cmd, &dep1);
    });
    if (!init_clear) {
        shutdown();
        return init_clear;
    }
    physical_atlas_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    page_table_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    // 4. Samplers (nearest for R16G16_UINT page table, linear clamp-to-edge for physical tile atlas)
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();
    {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.minLod = 0.0f;
        sci.maxLod = static_cast<float>(kPageTableMipLevels);
        if (vk.create_sampler(dev, &sci, nullptr, &nearest_sampler_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create VT nearest sampler"));
        }

        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.maxLod = 0.0f;
        if (vk.create_sampler(dev, &sci, nullptr, &atlas_sampler_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create VT atlas sampler"));
        }
    }

    // 5. Compute pipeline & descriptors for `vt_feedback_resolve.comp`
    {
        const VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxFramesInFlight},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxFramesInFlight},
        };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kMaxFramesInFlight;
        dpci.poolSizeCount = 2u;
        dpci.pPoolSizes = sizes;
        if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create VT descriptor pool"));
        }

        const VkDescriptorSetLayoutBinding bindings[2] = {
            {0u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2u;
        dslci.pBindings = bindings;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &resolve_set_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create VT resolve set layout"));
        }

        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(VtResolvePush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &resolve_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &resolve_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create VT resolve pipeline layout"));
        }

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = shaders::vt_feedback_resolve_comp_spv_size;
        smci.pCode = shaders::vt_feedback_resolve_comp_spv;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vk.create_shader_module(dev, &smci, nullptr, &mod) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create VT resolve shader module"));
        }

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = resolve_pipe_layout_;
        const VkResult pres = vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &resolve_pipeline_);
        vk.destroy_shader_module(dev, mod, nullptr);
        if (pres != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create VT resolve compute pipeline"));
        }
    }

    // 6. Per-slot UBO, tile/page-table staging buffers, and feedback weighted hash/readback buffers
    const VkDeviceSize hash_table_bytes =
        static_cast<VkDeviceSize>(kFeedbackHashCap) * sizeof(assets::VtFeedbackBucket);
    const VkDeviceSize tile_staging_bytes =
        static_cast<VkDeviceSize>(max_uploads_per_frame_) * assets::kVtPhysicalTileRgba8Bytes;

    for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
        FrameSlot& fs = slots_[i];

        auto ubo_res = ctx_->create_buffer(
            sizeof(GpuVtUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ubo_res) { shutdown(); return std::unexpected(ubo_res.error()); }
        fs.ubo_buf = *ubo_res;
        GpuVtUniforms init_u{};
        std::memcpy(fs.ubo_buf.alloc.mapped, &init_u, sizeof(init_u));

        auto ts_res = ctx_->create_buffer(
            tile_staging_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ts_res) { shutdown(); return std::unexpected(ts_res.error()); }
        fs.tile_staging_buf = *ts_res;

        auto pts_res = ctx_->create_buffer(
            pt_staging_per_slot,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!pts_res) { shutdown(); return std::unexpected(pts_res.error()); }
        fs.pt_staging_buf = *pts_res;

        auto hb_res = ctx_->create_buffer(
            hash_table_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!hb_res) { shutdown(); return std::unexpected(hb_res.error()); }
        fs.hash_buf = *hb_res;

        auto rb_res = ctx_->create_buffer(
            hash_table_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!rb_res) { shutdown(); return std::unexpected(rb_res.error()); }
        fs.readback_buf = *rb_res;
        std::memset(fs.readback_buf.alloc.mapped, 0, static_cast<size_t>(hash_table_bytes));

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts = &resolve_set_layout_;
        if (vk.allocate_descriptor_sets(dev, &dsai, &fs.resolve_set) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to allocate VT resolve descriptor set"));
        }
    }

    write_resolve_descriptors();

    // 7. Hardware Vulkan sparse residency probe & binding verification (where supported)
    probe_hardware_sparse_residency();

    initialized_ = true;
    refresh_stats_summary();
    core::log_info("VirtualTexture",
                   "Initialized VT renderer: atlas={}x{} ({}x{} = {} tiles, {:.2f} MiB), total_vram={:.2f} MiB, sparse_hw={} ({}x{})",
                   atlas_w, atlas_h, cache_.atlas_tiles_x(), cache_.atlas_tiles_y(), cache_.max_physical_tiles(),
                   static_cast<double>(stats_.physical_atlas_bytes) / (1024.0 * 1024.0),
                   static_cast<double>(stats_.total_vt_vram_bytes) / (1024.0 * 1024.0),
                   stats_.sparse_hardware_verified ? "verified" : "fallback",
                   stats_.sparse_granularity_x, stats_.sparse_granularity_y);
    return {};
}

Status VirtualTextureRenderer::create_feedback_image(uint32_t width, uint32_t height) {
    destroy_feedback_image();
    fb_width_ = std::max(1u, (width + 3u) / 4u);
    fb_height_ = std::max(1u, (height + 3u) / 4u);

    auto res = ctx_->create_image_ex(
        fb_width_, fb_height_, 1u, 1u,
        VK_FORMAT_R32_UINT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_VIEW_TYPE_2D);
    if (!res) {
        return std::unexpected(res.error());
    }
    feedback_img_ = *res;

    Status clr = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_->vk();
        const VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        VkImageMemoryBarrier2 b0{};
        b0.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b0.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        b0.srcAccessMask = VK_ACCESS_2_NONE;
        b0.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        b0.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b0.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b0.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b0.image = feedback_img_.image;
        b0.subresourceRange = rng;
        VkDependencyInfo d0{};
        d0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        d0.imageMemoryBarrierCount = 1u;
        d0.pImageMemoryBarriers = &b0;
        vk.cmd_pipeline_barrier2(cmd, &d0);

        VkClearColorValue zero{};
        vk.cmd_clear_color_image(cmd, feedback_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1u, &rng);

        VkImageMemoryBarrier2 b1{};
        b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b1.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        b1.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b1.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        b1.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.image = feedback_img_.image;
        b1.subresourceRange = rng;
        VkDependencyInfo d1{};
        d1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        d1.imageMemoryBarrierCount = 1u;
        d1.pImageMemoryBarriers = &b1;
        vk.cmd_pipeline_barrier2(cmd, &d1);
    });
    if (!clr) {
        destroy_feedback_image();
        return clr;
    }
    feedback_img_.layout = VK_IMAGE_LAYOUT_GENERAL;
    return {};
}

void VirtualTextureRenderer::destroy_feedback_image() noexcept {
    if (ctx_ && feedback_img_.is_valid()) {
        ctx_->destroy_image(feedback_img_);
    }
}

void VirtualTextureRenderer::write_resolve_descriptors() noexcept {
    if (!ctx_ || !feedback_img_.is_valid()) {
        return;
    }
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    const VkDescriptorImageInfo fb_info{VK_NULL_HANDLE, feedback_img_.view, VK_IMAGE_LAYOUT_GENERAL};
    for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
        FrameSlot& fs = slots_[i];
        if (fs.resolve_set == VK_NULL_HANDLE) continue;
        const VkDescriptorBufferInfo hash_info{fs.hash_buf.buffer, 0u, VK_WHOLE_SIZE};

        VkWriteDescriptorSet w[2]{};
        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = fs.resolve_set;
        w[0].dstBinding = 0u;
        w[0].descriptorCount = 1u;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[0].pImageInfo = &fb_info;

        w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[1].dstSet = fs.resolve_set;
        w[1].dstBinding = 1u;
        w[1].descriptorCount = 1u;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[1].pBufferInfo = &hash_info;

        vk.update_descriptor_sets(dev, 2u, w, 0u, nullptr);
    }
}

void VirtualTextureRenderer::probe_hardware_sparse_residency() noexcept {
    stats_.sparse_hardware_supported = ctx_ && ctx_->has_sparse_residency_image2d();
    stats_.sparse_hardware_verified = false;
    stats_.sparse_granularity_x = 0u;
    stats_.sparse_granularity_y = 0u;

    if (!stats_.sparse_hardware_supported) {
        return;
    }
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();
    if (!vk.get_image_sparse_memory_requirements || !vk.queue_bind_sparse) {
        return;
    }

    // Create a virtual 8192x8192 sparse 2D image and verify hardware sparse page granularity
    // + a real 1-tile vkQueueBindSparse commitment (64 KiB physical page).
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_SRGB;
    ici.extent = VkExtent3D{8192u, 8192u, 1u};
    ici.mipLevels = 7u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vk.create_image(dev, &ici, nullptr, &sparse_probe_img_) != VK_SUCCESS ||
        sparse_probe_img_ == VK_NULL_HANDLE) {
        sparse_probe_img_ = VK_NULL_HANDLE;
        return;
    }

    VkMemoryRequirements mem_reqs{};
    vk.get_image_memory_requirements(dev, sparse_probe_img_, &mem_reqs);

    uint32_t sparse_req_count = 0u;
    vk.get_image_sparse_memory_requirements(dev, sparse_probe_img_, &sparse_req_count, nullptr);
    if (sparse_req_count == 0u) {
        destroy_sparse_probe();
        return;
    }
    std::vector<VkSparseImageMemoryRequirements> sreqs(sparse_req_count);
    vk.get_image_sparse_memory_requirements(dev, sparse_probe_img_, &sparse_req_count, sreqs.data());

    const VkSparseImageMemoryRequirements* color_req = nullptr;
    for (const auto& sr : sreqs) {
        if ((sr.formatProperties.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0u) {
            color_req = &sr;
            break;
        }
    }
    if (!color_req || color_req->formatProperties.imageGranularity.width == 0u ||
        color_req->formatProperties.imageGranularity.height == 0u) {
        destroy_sparse_probe();
        return;
    }

    stats_.sparse_granularity_x = color_req->formatProperties.imageGranularity.width;
    stats_.sparse_granularity_y = color_req->formatProperties.imageGranularity.height;

    const VkDeviceSize page_bytes = std::max<VkDeviceSize>(mem_reqs.alignment, 65536ULL);
    auto mtype = ctx_->allocator().find_memory_type(
        mem_reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!mtype) {
        destroy_sparse_probe();
        return;
    }
    auto page_alloc = ctx_->allocator().alloc_raw(page_bytes, *mtype, false);
    if (!page_alloc) {
        destroy_sparse_probe();
        return;
    }
    sparse_probe_alloc_ = *page_alloc;

    VkSparseImageMemoryBind tile_bind{};
    tile_bind.subresource = VkImageSubresource{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u};
    tile_bind.offset = VkOffset3D{0, 0, 0};
    tile_bind.extent = VkExtent3D{stats_.sparse_granularity_x, stats_.sparse_granularity_y, 1u};
    tile_bind.memory = sparse_probe_alloc_.memory;
    tile_bind.memoryOffset = 0u;
    tile_bind.flags = 0u;

    VkSparseImageMemoryBindInfo img_bind{};
    img_bind.image = sparse_probe_img_;
    img_bind.bindCount = 1u;
    img_bind.pBinds = &tile_bind;

    VkBindSparseInfo bsi{};
    bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
    bsi.imageBindCount = 1u;
    bsi.pImageBinds = &img_bind;

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vk.create_fence(dev, &fci, nullptr, &fence) == VK_SUCCESS) {
        if (vk.queue_bind_sparse(ctx_->graphics_queue(), 1u, &bsi, fence) == VK_SUCCESS) {
            if (vk.wait_for_fences(dev, 1u, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
                stats_.sparse_hardware_verified = true;
            }
        }
        vk.destroy_fence(dev, fence, nullptr);
    }
    if (!stats_.sparse_hardware_verified) {
        destroy_sparse_probe();
    }
}

void VirtualTextureRenderer::destroy_sparse_probe() noexcept {
    if (!ctx_ || !ctx_->is_initialized()) {
        sparse_probe_img_ = VK_NULL_HANDLE;
        sparse_probe_alloc_ = {};
        return;
    }
    if (sparse_probe_img_ != VK_NULL_HANDLE && ctx_->vk().destroy_image) {
        ctx_->vk().destroy_image(ctx_->device(), sparse_probe_img_, nullptr);
        sparse_probe_img_ = VK_NULL_HANDLE;
    }
    if (sparse_probe_alloc_.is_valid()) {
        ctx_->allocator().free_raw(sparse_probe_alloc_);
        sparse_probe_alloc_ = {};
    }
}

Status VirtualTextureRenderer::reconfigure(const VirtualTextureRendererInit& info) {
    std::vector<RegisteredVtSource> saved;
    saved.reserve(sources_.size());
    for (auto& [slot_id, src] : sources_) {
        (void)slot_id;
        saved.push_back(std::move(src));
    }
    std::sort(saved.begin(), saved.end(), [](const RegisteredVtSource& a, const RegisteredVtSource& b) {
        return a.vt_slot < b.vt_slot;
    });
    const uint64_t saved_terrain_id = terrain_vt_asset_id_;
    const float saved_terrain_scale = terrain_vt_uv_scale_;
    const float saved_terrain_blend = terrain_vt_blend_;

    if (auto st = init(info); !st) {
        return st;
    }

    for (RegisteredVtSource& s : saved) {
        if (next_slot_ > page_table_layers_ || next_slot_ > assets::kVtMaxSlots) {
            core::log_warn("VirtualTexture",
                           "Dropping VT asset {} during budget reconfigure (exceeds {} page-table layers)",
                           s.asset_id, page_table_layers_);
            break;
        }
        if (s.is_procedural) {
            auto r = register_procedural_vt(s.asset_id, s.procedural, s.uv_scale);
            if (!r) {
                core::log_warn("VirtualTexture", "Failed to re-register procedural VT {}: {}",
                               s.asset_id, r.error().message);
            }
        } else {
            auto r = register_stvt_asset(s.asset_id, std::move(s.stvt), s.uv_scale);
            if (!r) {
                core::log_warn("VirtualTexture", "Failed to re-register .stvt VT {}: {}",
                               s.asset_id, r.error().message);
            }
        }
    }
    terrain_vt_asset_id_ = saved_terrain_id;
    terrain_vt_uv_scale_ = saved_terrain_scale;
    terrain_vt_blend_ = saved_terrain_blend;
    refresh_stats_summary();
    return {};
}

void VirtualTextureRenderer::set_options(float mip_bias, uint32_t max_uploads_per_frame) noexcept {
    mip_bias_ = mip_bias;
    const uint32_t cap = std::max(1u, max_allocated_uploads_);
    max_uploads_per_frame_ = std::clamp(max_uploads_per_frame, 1u, cap);
}

bool VirtualTextureRenderer::has_dirty_page_tables() const noexcept {
    for (const auto& [slot_id, src] : sources_) {
        (void)slot_id;
        if (src.pt_dirty) {
            return true;
        }
    }
    return false;
}

Status VirtualTextureRenderer::resize(uint32_t width, uint32_t height) {
    if (!initialized_) {
        return {};
    }
    const uint32_t new_fb_w = std::max(1u, (width + 3u) / 4u);
    const uint32_t new_fb_h = std::max(1u, (height + 3u) / 4u);
    if (new_fb_w == fb_width_ && new_fb_h == fb_height_) {
        return {};
    }
    if (auto st = create_feedback_image(width, height); !st) {
        return st;
    }
    write_resolve_descriptors();
    refresh_stats_summary();
    return {};
}

Result<uint32_t> VirtualTextureRenderer::register_procedural_vt(
    uint64_t asset_id,
    const assets::ProceduralVirtualTextureSource& source,
    float uv_scale) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "VirtualTextureRenderer not initialized"));
    }
    if (asset_id == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "VT asset_id must be non-zero"));
    }
    if (auto it = asset_to_slot_.find(asset_id); it != asset_to_slot_.end()) {
        auto sit = sources_.find(it->second);
        if (sit != sources_.end()) {
            sit->second.uv_scale = uv_scale;
        }
        return it->second;
    }
    if (next_slot_ > page_table_layers_ || next_slot_ > assets::kVtMaxSlots) {
        return std::unexpected(make_error(ErrorCode::OutOfMemory,
                                          "Exceeded maximum simultaneous virtual texture slots"));
    }

    const uint32_t slot_id = next_slot_;
    auto pin = cache_.register_virtual_texture(slot_id, source.virtual_width, source.virtual_height);
    if (!pin) {
        return std::unexpected(pin.error());
    }

    RegisteredVtSource reg{};
    reg.vt_slot = slot_id;
    reg.pt_layer = slot_id - 1u;
    reg.asset_id = asset_id;
    reg.uv_scale = uv_scale;
    reg.is_procedural = true;
    reg.pt_dirty = true;
    reg.procedural = source;

    sources_.emplace(slot_id, std::move(reg));
    asset_to_slot_[asset_id] = slot_id;
    ++next_slot_;

    if (pin->evicted_previous) {
        if (auto eit = sources_.find(pin->evicted_tile.vt_slot); eit != sources_.end()) {
            eit->second.pt_dirty = true;
        }
    }
    pending_initial_uploads_.push_back(*pin);
    refresh_stats_summary();
    return slot_id;
}

Result<uint32_t> VirtualTextureRenderer::register_stvt_asset(
    uint64_t asset_id,
    assets::VirtualTextureAsset asset,
    float uv_scale) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "VirtualTextureRenderer not initialized"));
    }
    if (asset_id == 0u || !asset.is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid .stvt VirtualTextureAsset"));
    }
    if (auto it = asset_to_slot_.find(asset_id); it != asset_to_slot_.end()) {
        return it->second;
    }
    if (next_slot_ > page_table_layers_ || next_slot_ > assets::kVtMaxSlots) {
        return std::unexpected(make_error(ErrorCode::OutOfMemory,
                                          "Exceeded maximum simultaneous virtual texture slots"));
    }

    const uint32_t slot_id = next_slot_;
    auto pin = cache_.register_virtual_texture(slot_id, asset.virtual_width, asset.virtual_height);
    if (!pin) {
        return std::unexpected(pin.error());
    }

    RegisteredVtSource reg{};
    reg.vt_slot = slot_id;
    reg.pt_layer = slot_id - 1u;
    reg.asset_id = asset_id;
    reg.uv_scale = uv_scale;
    reg.is_procedural = false;
    reg.pt_dirty = true;
    reg.stvt = std::move(asset);

    sources_.emplace(slot_id, std::move(reg));
    asset_to_slot_[asset_id] = slot_id;
    ++next_slot_;

    if (pin->evicted_previous) {
        if (auto eit = sources_.find(pin->evicted_tile.vt_slot); eit != sources_.end()) {
            eit->second.pt_dirty = true;
        }
    }
    pending_initial_uploads_.push_back(*pin);
    refresh_stats_summary();
    return slot_id;
}

void VirtualTextureRenderer::set_terrain_virtual_texture(uint64_t asset_id,
                                                         float uv_scale,
                                                         float blend_weight) noexcept {
    terrain_vt_asset_id_ = asset_id;
    terrain_vt_uv_scale_ = std::max(uv_scale, 0.01f);
    terrain_vt_blend_ = std::clamp(blend_weight, 0.0f, 1.0f);
}

void VirtualTextureRenderer::reset_streaming_cache() {
    if (!initialized_) {
        return;
    }
    const uint32_t tx = cache_.atlas_tiles_x();
    const uint32_t ty = cache_.atlas_tiles_y();
    (void)cache_.init(tx, ty, assets::kVtPhysicalTileRgba8Bytes);
    pending_initial_uploads_.clear();

    for (auto& [slot_id, src] : sources_) {
        const uint32_t vw = src.is_procedural ? src.procedural.virtual_width : src.stvt.virtual_width;
        const uint32_t vh = src.is_procedural ? src.procedural.virtual_height : src.stvt.virtual_height;
        auto pin = cache_.register_virtual_texture(slot_id, vw, vh);
        if (pin) {
            pending_initial_uploads_.push_back(*pin);
        }
        src.pt_dirty = true;
    }
    for (FrameSlot& fs : slots_) {
        fs.feedback_submitted = false;
        fs.feedback_consumed = false;
        fs.feedback_stats_counted = false;
        if (fs.readback_buf.alloc.mapped) {
            std::memset(fs.readback_buf.alloc.mapped, 0, static_cast<size_t>(fs.readback_buf.size));
        }
    }
    stats_.total_feedback_tiles = 0u;
    pt_stage_cursor_ = 1u;
    refresh_stats_summary();
}

uint32_t VirtualTextureRenderer::lookup_vt_slot(uint64_t asset_id) const noexcept {
    auto it = asset_to_slot_.find(asset_id);
    return (it != asset_to_slot_.end()) ? it->second : 0u;
}

void VirtualTextureRenderer::decode_tile_into(const RegisteredVtSource& src,
                                              uint32_t mip,
                                              uint32_t tile_x,
                                              uint32_t tile_y,
                                              std::vector<uint8_t>& out_rgba8) const {
    if (src.is_procedural) {
        src.procedural.generate_tile_rgba8(mip, tile_x, tile_y, out_rgba8);
    } else {
        auto dec = assets::decode_vt_tile_rgba8(src.stvt, mip, tile_x, tile_y);
        if (dec) {
            out_rgba8 = std::move(*dec);
        } else {
            out_rgba8.assign(assets::kVtPhysicalTileRgba8Bytes, 128u);
        }
    }
}

void VirtualTextureRenderer::readback_slot_feedback_stats(uint32_t frame_slot) noexcept {
    if (!initialized_) return;
    FrameSlot& fs = slots_[frame_slot % kMaxFramesInFlight];
    if (!fs.feedback_submitted || fs.feedback_consumed || fs.feedback_stats_counted || !fs.readback_buf.alloc.mapped) {
        return;
    }
    const auto* raw = static_cast<const assets::VtFeedbackBucket*>(fs.readback_buf.alloc.mapped);
    uint32_t unique_count = 0u;
    for (uint32_t i = 0u; i < kFeedbackHashCap; ++i) {
        if ((raw[i].packed & 0x80000000u) != 0u && raw[i].hits > 0u) {
            ++unique_count;
        }
    }
    stats_.total_feedback_tiles += unique_count;
    fs.feedback_stats_counted = true;
    refresh_stats_summary();
}

Status VirtualTextureRenderer::process_feedback_and_prepare(uint32_t frame_slot, uint64_t frame_index) {
    if (!initialized_) {
        return {};
    }
    FrameSlot& fs = slots_[frame_slot % kMaxFramesInFlight];
    fs.pending_tile_copies.clear();
    fs.pending_pt_copies.clear();

    // 1. Read back screen-coverage weighted feedback buckets from the completed previous execution of this slot
    feedback_scratch_.clear();
    if (fs.feedback_submitted && !fs.feedback_consumed && fs.readback_buf.alloc.mapped) {
        const auto* raw = static_cast<const assets::VtFeedbackBucket*>(fs.readback_buf.alloc.mapped);
        for (uint32_t i = 0u; i < kFeedbackHashCap; ++i) {
            if ((raw[i].packed & 0x80000000u) != 0u && raw[i].hits > 0u) {
                feedback_scratch_.push_back(raw[i]);
            }
        }
        if (!fs.feedback_stats_counted) {
            stats_.total_feedback_tiles += feedback_scratch_.size();
            fs.feedback_stats_counted = true;
        }
        fs.feedback_consumed = true;
    }

    // 2. Collect tile uploads for this frame (initial pinned coarsest mips + weighted LRU streaming)
    std::vector<assets::VtTileUpload> frame_uploads;
    frame_uploads.reserve(max_uploads_per_frame_);

    while (!pending_initial_uploads_.empty() && frame_uploads.size() < max_uploads_per_frame_) {
        frame_uploads.push_back(pending_initial_uploads_.back());
        pending_initial_uploads_.pop_back();
    }

    if (!feedback_scratch_.empty() && frame_uploads.size() < max_uploads_per_frame_) {
        const auto requests = assets::decode_and_prioritize_weighted_feedback(
            feedback_scratch_, cache_, true, 512u);
        const uint32_t rem_budget = max_uploads_per_frame_ - static_cast<uint32_t>(frame_uploads.size());
        auto streamed = cache_.process_requests(requests, frame_index + 1u, rem_budget);
        for (const auto& up : streamed) {
            frame_uploads.push_back(up);
        }
    }

    // 3. Stage tile pixels into host-visible per-slot tile staging buffer and mark affected page-table slots dirty
    if (!frame_uploads.empty() && fs.tile_staging_buf.alloc.mapped) {
        auto* dst_base = static_cast<uint8_t*>(fs.tile_staging_buf.alloc.mapped);
        VkDeviceSize cursor = 0u;

        for (const assets::VtTileUpload& up : frame_uploads) {
            if (up.evicted_previous) {
                if (auto eit = sources_.find(up.evicted_tile.vt_slot); eit != sources_.end()) {
                    eit->second.pt_dirty = true;
                }
            }
            auto sit = sources_.find(up.tile.vt_slot);
            if (sit == sources_.end()) {
                continue;
            }
            if (cursor + assets::kVtPhysicalTileRgba8Bytes > fs.tile_staging_buf.size) {
                break;
            }
            decode_tile_into(sit->second, up.tile.mip, up.tile.tile_x, up.tile.tile_y, tile_scratch_);
            std::memcpy(dst_base + cursor, tile_scratch_.data(), assets::kVtPhysicalTileRgba8Bytes);

            VkBufferImageCopy copy{};
            copy.bufferOffset = cursor;
            copy.bufferRowLength = 0u;
            copy.bufferImageHeight = 0u;
            copy.imageSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            copy.imageOffset = VkOffset3D{
                static_cast<int32_t>(up.phys_x * assets::kVtPhysicalTileSize),
                static_cast<int32_t>(up.phys_y * assets::kVtPhysicalTileSize),
                0
            };
            copy.imageExtent = VkExtent3D{assets::kVtPhysicalTileSize, assets::kVtPhysicalTileSize, 1u};
            fs.pending_tile_copies.push_back(copy);

            sit->second.pt_dirty = true;
            cursor += assets::kVtPhysicalTileRgba8Bytes;
        }
    }

    // 4. Rebuild & stage R16G16_UINT indirection page-table mips per dirty slot (round-robin atomic staging, no livelock)
    if (fs.pt_staging_buf.alloc.mapped) {
        std::vector<uint32_t> dirty_slots;
        dirty_slots.reserve(sources_.size());
        for (const auto& [slot_id, src] : sources_) {
            if (src.pt_dirty) {
                dirty_slots.push_back(slot_id);
            }
        }
        if (!dirty_slots.empty()) {
            std::sort(dirty_slots.begin(), dirty_slots.end());
            auto rot = std::lower_bound(dirty_slots.begin(), dirty_slots.end(), pt_stage_cursor_);
            if (rot != dirty_slots.end() && rot != dirty_slots.begin()) {
                std::rotate(dirty_slots.begin(), rot, dirty_slots.end());
            }

            auto* pt_dst = static_cast<uint8_t*>(fs.pt_staging_buf.alloc.mapped);
            VkDeviceSize cursor = 0u;

            for (uint32_t slot_id : dirty_slots) {
                auto sit = sources_.find(slot_id);
                if (sit == sources_.end()) {
                    continue;
                }
                RegisteredVtSource& src = sit->second;
                auto pt_res = cache_.build_page_table_mips(slot_id);
                if (!pt_res) {
                    continue;
                }

                // Check total staged size for all mips of this slot atomically before copying
                VkDeviceSize sim_cursor = cursor;
                for (const assets::VtPageTableMip& pm : *pt_res) {
                    if (pm.mip >= kPageTableMipLevels || pm.width == 0u || pm.height == 0u) {
                        continue;
                    }
                    const VkDeviceSize byte_sz =
                        static_cast<VkDeviceSize>(pm.entries.size()) * sizeof(assets::VtPageTableEntry);
                    sim_cursor = ((sim_cursor + 3ULL) & ~3ULL) + byte_sz;
                }
                if (sim_cursor > fs.pt_staging_buf.size) {
                    pt_stage_cursor_ = slot_id;
                    break;
                }

                for (const assets::VtPageTableMip& pm : *pt_res) {
                    if (pm.mip >= kPageTableMipLevels || pm.width == 0u || pm.height == 0u) {
                        continue;
                    }
                    const VkDeviceSize byte_sz =
                        static_cast<VkDeviceSize>(pm.entries.size()) * sizeof(assets::VtPageTableEntry);
                    const VkDeviceSize aligned_off = (cursor + 3ULL) & ~3ULL;
                    std::memcpy(pt_dst + aligned_off, pm.entries.data(), static_cast<size_t>(byte_sz));

                    VkBufferImageCopy copy{};
                    copy.bufferOffset = aligned_off;
                    copy.bufferRowLength = 0u;
                    copy.bufferImageHeight = 0u;
                    copy.imageSubresource = VkImageSubresourceLayers{
                        VK_IMAGE_ASPECT_COLOR_BIT, pm.mip, src.pt_layer, 1u
                    };
                    copy.imageOffset = VkOffset3D{0, 0, 0};
                    copy.imageExtent = VkExtent3D{pm.width, pm.height, 1u};
                    fs.pending_pt_copies.push_back(copy);

                    cursor = aligned_off + byte_sz;
                }
                src.pt_dirty = false;
                pt_stage_cursor_ = (slot_id < assets::kVtMaxSlots) ? (slot_id + 1u) : 1u;
            }
        }
    }

    // 5. Update per-slot VtUBO
    GpuVtUniforms ubo{};
    ubo.enabled_fb_dims[0] = sources_.empty() ? 0u : 1u;
    ubo.enabled_fb_dims[1] = fb_width_;
    ubo.enabled_fb_dims[2] = fb_height_;
    ubo.enabled_fb_dims[3] = static_cast<uint32_t>(frame_index);
    ubo.atlas_params[0] = static_cast<float>(physical_atlas_img_.width);
    ubo.atlas_params[1] = static_cast<float>(physical_atlas_img_.height);
    ubo.atlas_params[2] = static_cast<float>(assets::kVtTileSize);
    ubo.atlas_params[3] = static_cast<float>(assets::kVtGutter);

    const uint32_t terrain_slot = (terrain_vt_asset_id_ != 0u) ? lookup_vt_slot(terrain_vt_asset_id_) : 0u;
    ubo.terrain_vt_params[0] = static_cast<float>(terrain_slot);
    ubo.terrain_vt_params[1] = terrain_vt_uv_scale_;
    ubo.terrain_vt_params[2] = (terrain_slot > 0u) ? terrain_vt_blend_ : 0.0f;
    ubo.terrain_vt_params[3] = mip_bias_;

    for (const auto& [slot_id, src] : sources_) {
        const assets::VtRegisteredTexture* reg = cache_.get_texture(slot_id);
        if (!reg || slot_id == 0u || slot_id > assets::kVtMaxSlots) continue;
        GpuVtSlotInfo& si = ubo.slots[slot_id - 1u];
        si.dims_mips_scale[0] = static_cast<float>(reg->virtual_width);
        si.dims_mips_scale[1] = static_cast<float>(reg->virtual_height);
        si.dims_mips_scale[2] = static_cast<float>(reg->mip_levels);
        si.dims_mips_scale[3] = src.uv_scale;
        si.tiles_and_layer[0] = static_cast<float>(reg->tiles_x_mip0);
        si.tiles_and_layer[1] = static_cast<float>(reg->tiles_y_mip0);
        si.tiles_and_layer[2] = static_cast<float>(src.pt_layer);
        const assets::VirtualTextureWrapMode wm = src.is_procedural ? src.procedural.wrap_mode : src.stvt.wrap_mode;
        si.tiles_and_layer[3] = static_cast<float>(wm);
    }

    if (fs.ubo_buf.alloc.mapped) {
        std::memcpy(fs.ubo_buf.alloc.mapped, &ubo, sizeof(ubo));
    }

    refresh_stats_summary();
    return {};
}

void VirtualTextureRenderer::record_prepare(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_) return;
    const auto& vk = ctx_->vk();
    FrameSlot& fs = slots_[frame_slot % kMaxFramesInFlight];

    // Clear 1/4x1/4 feedback image to 0u before PBR/Terrain/VGeo passes write new tile requests
    const VkImageSubresourceRange fb_rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    VkClearColorValue zero{};
    vk.cmd_clear_color_image(cmd, feedback_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1u, &fb_rng);

    // Upload newly streamed physical tiles into the physical atlas
    if (!fs.pending_tile_copies.empty()) {
        vk.cmd_copy_buffer_to_image(
            cmd,
            fs.tile_staging_buf.buffer,
            physical_atlas_img_.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            static_cast<uint32_t>(fs.pending_tile_copies.size()),
            fs.pending_tile_copies.data());
    }

    // Upload updated R16G16_UINT indirection page-table mips
    if (!fs.pending_pt_copies.empty()) {
        vk.cmd_copy_buffer_to_image(
            cmd,
            fs.pt_staging_buf.buffer,
            page_table_img_.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            static_cast<uint32_t>(fs.pending_pt_copies.size()),
            fs.pending_pt_copies.data());
    }
}

void VirtualTextureRenderer::record_feedback_resolve(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_) return;
    const auto& vk = ctx_->vk();
    FrameSlot& fs = slots_[frame_slot % kMaxFramesInFlight];

    // 1. Barrier before clearing device-local hash table buffer (prevents sync hazards across reuse)
    {
        VkBufferMemoryBarrier2 pre_clear{};
        pre_clear.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        pre_clear.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        pre_clear.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                  VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        pre_clear.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        pre_clear.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        pre_clear.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_clear.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_clear.buffer = fs.hash_buf.buffer;
        pre_clear.offset = 0u;
        pre_clear.size = VK_WHOLE_SIZE;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &pre_clear;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    vk.cmd_fill_buffer(cmd, fs.hash_buf.buffer, 0u, VK_WHOLE_SIZE, 0u);

    // 2. Barrier: transfer -> compute
    {
        VkBufferMemoryBarrier2 to_comp{};
        to_comp.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        to_comp.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        to_comp.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        to_comp.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        to_comp.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        to_comp.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_comp.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_comp.buffer = fs.hash_buf.buffer;
        to_comp.offset = 0u;
        to_comp.size = VK_WHOLE_SIZE;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &to_comp;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 3. Dispatch weighted feedback deduplication compute shader
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resolve_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resolve_pipe_layout_,
                                0u, 1u, &fs.resolve_set, 0u, nullptr);
    const VtResolvePush pc{fb_width_, fb_height_, kFeedbackHashCap, 0u};
    vk.cmd_push_constants(cmd, resolve_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vk.cmd_dispatch(cmd, (fb_width_ + 7u) / 8u, (fb_height_ + 7u) / 8u, 1u);

    // 4. Barrier: COMPUTE -> COPY into host-visible readback buffer
    {
        VkBufferMemoryBarrier2 to_copy{};
        to_copy.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        to_copy.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        to_copy.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        to_copy.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        to_copy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        to_copy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_copy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_copy.buffer = fs.hash_buf.buffer;
        to_copy.offset = 0u;
        to_copy.size = VK_WHOLE_SIZE;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &to_copy;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    const VkBufferCopy cpy{0u, 0u, fs.readback_buf.size};
    vk.cmd_copy_buffer(cmd, fs.hash_buf.buffer, fs.readback_buf.buffer, 1u, &cpy);

    // 5. Barrier: COPY -> HOST_READ
    {
        VkBufferMemoryBarrier2 to_host{};
        to_host.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        to_host.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        to_host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        to_host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        to_host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_host.buffer = fs.readback_buf.buffer;
        to_host.offset = 0u;
        to_host.size = VK_WHOLE_SIZE;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &to_host;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    fs.feedback_submitted = true;
    fs.feedback_consumed = false;
    fs.feedback_stats_counted = false;
}

void VirtualTextureRenderer::refresh_stats_summary() noexcept {
    const assets::VtCacheStats cst = cache_.stats();
    stats_.registered_textures = static_cast<uint32_t>(sources_.size());
    stats_.max_physical_tiles = cst.max_physical_tiles;
    stats_.atlas_tiles_x = cst.atlas_tiles_x;
    stats_.atlas_tiles_y = cst.atlas_tiles_y;
    stats_.resident_tiles = cst.resident_tiles;
    stats_.pinned_tiles = cst.pinned_tiles;
    stats_.streamed_tiles_last_frame = cst.uploaded_last_frame;
    stats_.evicted_tiles_last_frame = cst.evicted_last_frame;
    stats_.total_streamed_tiles = cst.total_uploads;
    stats_.total_evicted_tiles = cst.total_evictions;
    stats_.physical_atlas_bytes = physical_atlas_img_.alloc.size > 0ULL
        ? static_cast<uint64_t>(physical_atlas_img_.alloc.size)
        : cst.physical_vram_bytes;
    stats_.page_table_bytes = page_table_img_.alloc.size > 0ULL
        ? static_cast<uint64_t>(page_table_img_.alloc.size)
        : compute_page_table_bytes(kPageTableBaseDim, kPageTableMipLevels, page_table_layers_);
    stats_.feedback_bytes = feedback_img_.alloc.size > 0ULL
        ? static_cast<uint64_t>(feedback_img_.alloc.size)
        : (static_cast<uint64_t>(fb_width_) * fb_height_ * 4ULL);

    uint64_t bufs_bytes = 0ULL;
    for (const FrameSlot& fs : slots_) {
        bufs_bytes += fs.ubo_buf.alloc.size + fs.tile_staging_buf.alloc.size + fs.pt_staging_buf.alloc.size +
                      fs.hash_buf.alloc.size + fs.readback_buf.alloc.size;
    }
    const uint64_t sparse_bytes = sparse_probe_alloc_.is_valid() ? sparse_probe_alloc_.size : 0ULL;
    stats_.total_vt_vram_bytes =
        stats_.physical_atlas_bytes + stats_.page_table_bytes + stats_.feedback_bytes + bufs_bytes + sparse_bytes;
    stats_.virtual_footprint_bytes = cst.virtual_footprint_bytes;

    uint32_t finest = 255u;
    uint32_t dirty_pt_count = 0u;
    for (const auto& [slot_id, src] : sources_) {
        if (src.pt_dirty) {
            ++dirty_pt_count;
        }
        const assets::VtRegisteredTexture* reg = cache_.get_texture(slot_id);
        if (!reg) continue;
        for (uint32_t m = 0u; m < reg->mip_levels && m < finest; ++m) {
            const uint32_t tx_cnt = assets::vt_tiles_at_mip(reg->virtual_width, m);
            const uint32_t ty_cnt = assets::vt_tiles_at_mip(reg->virtual_height, m);
            bool found = false;
            for (uint32_t y = 0u; y < ty_cnt && !found; ++y) {
                for (uint32_t x = 0u; x < tx_cnt; ++x) {
                    if (cache_.is_tile_resident(assets::VtTileId{slot_id, static_cast<uint16_t>(x),
                                                                 static_cast<uint16_t>(y),
                                                                 static_cast<uint8_t>(m)})) {
                        finest = m;
                        found = true;
                        break;
                    }
                }
            }
        }
    }
    stats_.finest_resident_mip = finest;
    stats_.dirty_page_tables = dirty_pt_count;
    stats_.active = initialized_ && !sources_.empty();
}

void VirtualTextureRenderer::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        const auto& vk = ctx_->vk();
        VkDevice dev = ctx_->device();

        destroy_sparse_probe();

        for (FrameSlot& fs : slots_) {
            ctx_->destroy_buffer(fs.ubo_buf);
            ctx_->destroy_buffer(fs.tile_staging_buf);
            ctx_->destroy_buffer(fs.pt_staging_buf);
            ctx_->destroy_buffer(fs.hash_buf);
            ctx_->destroy_buffer(fs.readback_buf);
            fs.resolve_set = VK_NULL_HANDLE;
            fs.pending_tile_copies.clear();
            fs.pending_pt_copies.clear();
            fs.feedback_submitted = false;
            fs.feedback_consumed = false;
            fs.feedback_stats_counted = false;
        }

        if (resolve_pipeline_ != VK_NULL_HANDLE && vk.destroy_pipeline) {
            vk.destroy_pipeline(dev, resolve_pipeline_, nullptr);
            resolve_pipeline_ = VK_NULL_HANDLE;
        }
        if (resolve_pipe_layout_ != VK_NULL_HANDLE && vk.destroy_pipeline_layout) {
            vk.destroy_pipeline_layout(dev, resolve_pipe_layout_, nullptr);
            resolve_pipe_layout_ = VK_NULL_HANDLE;
        }
        if (resolve_set_layout_ != VK_NULL_HANDLE && vk.destroy_descriptor_set_layout) {
            vk.destroy_descriptor_set_layout(dev, resolve_set_layout_, nullptr);
            resolve_set_layout_ = VK_NULL_HANDLE;
        }
        if (desc_pool_ != VK_NULL_HANDLE && vk.destroy_descriptor_pool) {
            vk.destroy_descriptor_pool(dev, desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
        }
        if (atlas_sampler_ != VK_NULL_HANDLE && vk.destroy_sampler) {
            vk.destroy_sampler(dev, atlas_sampler_, nullptr);
            atlas_sampler_ = VK_NULL_HANDLE;
        }
        if (nearest_sampler_ != VK_NULL_HANDLE && vk.destroy_sampler) {
            vk.destroy_sampler(dev, nearest_sampler_, nullptr);
            nearest_sampler_ = VK_NULL_HANDLE;
        }

        destroy_feedback_image();
        ctx_->destroy_image(page_table_img_);
        ctx_->destroy_image(physical_atlas_img_);
    }

    cache_.reset();
    asset_to_slot_.clear();
    sources_.clear();
    pending_initial_uploads_.clear();
    tile_scratch_.clear();
    feedback_scratch_.clear();
    pt_stage_cursor_ = 1u;
    next_slot_ = 1u;
    max_allocated_uploads_ = 12u;
    terrain_vt_asset_id_ = 0u;
    terrain_vt_uv_scale_ = 1.0f;
    terrain_vt_blend_ = 0.0f;
    stats_ = {};
    ctx_ = nullptr;
    initialized_ = false;
}

} // namespace stratum::render
