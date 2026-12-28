#include "stratum/ui/ui_renderer.hpp"

#include "stratum/assets/texture_compress.hpp"
#include "stratum_ui_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace stratum::ui {

namespace {

struct RuntimeUiPush {
    float inv_w = 1.0f;
    float inv_h = 1.0f;
};

VkShaderModule create_shader_mod(const rhi::VkContext& ctx, const uint32_t* code, size_t bytes) {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = bytes;
    smci.pCode = code;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx.vk().create_shader_module(ctx.device(), &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

VkRect2D rect_to_clamped_scissor(const UiRect& r, uint32_t fb_w, uint32_t fb_h) noexcept {
    if (!std::isfinite(r.x) || !std::isfinite(r.y) || !std::isfinite(r.w) || !std::isfinite(r.h) ||
        r.w <= 0.0f || r.h <= 0.0f) {
        return VkRect2D{{0, 0}, {0u, 0u}};
    }
    const float max_w = static_cast<float>(fb_w);
    const float max_h = static_cast<float>(fb_h);
    const float fx0 = std::clamp(std::floor(r.x), 0.0f, max_w);
    const float fy0 = std::clamp(std::floor(r.y), 0.0f, max_h);
    const float fx1 = std::clamp(std::ceil(r.x + r.w), 0.0f, max_w);
    const float fy1 = std::clamp(std::ceil(r.y + r.h), 0.0f, max_h);
    const int32_t x0 = static_cast<int32_t>(fx0);
    const int32_t y0 = static_cast<int32_t>(fy0);
    const int32_t x1 = static_cast<int32_t>(fx1);
    const int32_t y1 = static_cast<int32_t>(fy1);
    const uint32_t w = (x1 > x0) ? static_cast<uint32_t>(x1 - x0) : 0u;
    const uint32_t h = (y1 > y0) ? static_cast<uint32_t>(y1 - y0) : 0u;
    return VkRect2D{{x0, y0}, {w, h}};
}

} // namespace

Status UiRenderer::upload_rgba8_image(const uint8_t* rgba8,
                                      uint32_t width,
                                      uint32_t height,
                                      rhi::GpuImage& out_img) {
    if (!ctx_ || !rgba8 || width == 0u || height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid UI image upload arguments"));
    }

    const size_t byte_size = static_cast<size_t>(width) * height * 4u;
    auto img_res = ctx_->create_image(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        1u);
    if (!img_res) {
        return std::unexpected(img_res.error());
    }
    out_img = *img_res;

    auto stg_res = ctx_->create_buffer(
        byte_size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0);
    if (!stg_res) {
        ctx_->destroy_image(out_img);
        return std::unexpected(stg_res.error());
    }
    rhi::GpuBuffer stg = *stg_res;
    std::memcpy(stg.alloc.mapped, rgba8, byte_size);

    const Status sub_st = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_->vk();
        VkImageMemoryBarrier2 to_dst{};
        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        to_dst.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        to_dst.srcAccessMask = VK_ACCESS_2_NONE;
        to_dst.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        to_dst.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = out_img.image;
        to_dst.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        VkDependencyInfo dep0{};
        dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep0.imageMemoryBarrierCount = 1;
        dep0.pImageMemoryBarriers = &to_dst;
        vk.cmd_pipeline_barrier2(cmd, &dep0);

        VkBufferImageCopy region{};
        region.imageSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = VkExtent3D{width, height, 1};
        vk.cmd_copy_buffer_to_image(cmd, stg.buffer, out_img.image,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        VkImageMemoryBarrier2 to_read{};
        to_read.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        to_read.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        to_read.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        to_read.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        to_read.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        to_read.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_read.image = out_img.image;
        to_read.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        VkDependencyInfo dep1{};
        dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep1.imageMemoryBarrierCount = 1;
        dep1.pImageMemoryBarriers = &to_read;
        vk.cmd_pipeline_barrier2(cmd, &dep1);
    });

    ctx_->destroy_buffer(stg);
    if (!sub_st) {
        ctx_->destroy_image(out_img);
        return sub_st;
    }
    out_img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return {};
}

Result<VkDescriptorSet> UiRenderer::allocate_texture_set(VkImageView view) {
    const auto& vk = ctx_->vk();
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!free_desc_sets_.empty()) {
        set = free_desc_sets_.back();
        free_desc_sets_.pop_back();
    } else {
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &desc_layout_;
        if (vk.allocate_descriptor_sets(ctx_->device(), &dsai, &set) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed allocating UI texture descriptor set"));
        }
    }

    const VkDescriptorImageInfo img_info{sampler_, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &img_info;
    vk.update_descriptor_sets(ctx_->device(), 1, &w, 0, nullptr);
    return set;
}

Status UiRenderer::init(rhi::VkContext* ctx, const FontAtlas& font_atlas) {
    shutdown();
    if (!ctx || !ctx->is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "UiRenderer requires initialized VkContext"));
    }
    if (!font_atlas.is_built()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "UiRenderer requires built FontAtlas"));
    }
    ctx_ = ctx;
    const auto& vk = ctx_->vk();

    // Linear sampler required for smooth SDF interpolation & scaled UI textures
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vk.create_sampler(ctx_->device(), &sci, nullptr, &sampler_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed creating UI sampler"));
    }

    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1;
    dslci.pBindings = &binding;
    if (vk.create_descriptor_set_layout(ctx_->device(), &dslci, nullptr, &desc_layout_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed creating UI descriptor set layout"));
    }

    const uint32_t max_sets = kMaxCachedTextures + 2u;
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, max_sets};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = max_sets;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    if (vk.create_descriptor_pool(ctx_->device(), &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed creating UI descriptor pool"));
    }

    // Upload SDF font atlas
    const std::vector<uint8_t> font_rgba = font_atlas.to_rgba8();
    if (auto st = upload_rgba8_image(font_rgba.data(), font_atlas.width(), font_atlas.height(), font_img_); !st) {
        shutdown();
        return st;
    }
    auto fset = allocate_texture_set(font_img_.view);
    if (!fset) {
        shutdown();
        return std::unexpected(fset.error());
    }
    font_desc_set_ = *fset;

    // Upload 1x1 white fallback texture
    const uint8_t white_px[4] = {255u, 255u, 255u, 255u};
    if (auto st = upload_rgba8_image(white_px, 1u, 1u, white_img_); !st) {
        shutdown();
        return st;
    }
    auto wset = allocate_texture_set(white_img_.view);
    if (!wset) {
        shutdown();
        return std::unexpected(wset.error());
    }
    white_desc_set_ = *wset;

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(RuntimeUiPush);

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &desc_layout_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vk.create_pipeline_layout(ctx_->device(), &plci, nullptr, &pipe_layout_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed creating UI pipeline layout"));
    }

    initialized_ = true;
    return {};
}

void UiRenderer::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        const auto& vk = ctx_->vk();
        if (vk.device_wait_idle) {
            vk.device_wait_idle(ctx_->device());
        }
        for (FrameBuffers& fb : frame_buffers_) {
            ctx_->destroy_buffer(fb.vtx_buf);
            ctx_->destroy_buffer(fb.idx_buf);
            fb.vtx_cap = 0;
            fb.idx_cap = 0;
        }
        for (auto& [id, ct] : cached_textures_) {
            (void)id;
            ctx_->destroy_image(ct.image);
        }
        cached_textures_.clear();
        free_desc_sets_.clear();

        ctx_->destroy_image(font_img_);
        ctx_->destroy_image(white_img_);
        font_desc_set_ = VK_NULL_HANDLE;
        white_desc_set_ = VK_NULL_HANDLE;

        if (pipeline_ != VK_NULL_HANDLE) {
            vk.destroy_pipeline(ctx_->device(), pipeline_, nullptr);
            pipeline_ = VK_NULL_HANDLE;
        }
        if (pipe_layout_ != VK_NULL_HANDLE) {
            vk.destroy_pipeline_layout(ctx_->device(), pipe_layout_, nullptr);
            pipe_layout_ = VK_NULL_HANDLE;
        }
        if (desc_pool_ != VK_NULL_HANDLE) {
            vk.destroy_descriptor_pool(ctx_->device(), desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
        }
        if (desc_layout_ != VK_NULL_HANDLE) {
            vk.destroy_descriptor_set_layout(ctx_->device(), desc_layout_, nullptr);
            desc_layout_ = VK_NULL_HANDLE;
        }
        if (sampler_ != VK_NULL_HANDLE) {
            vk.destroy_sampler(ctx_->device(), sampler_, nullptr);
            sampler_ = VK_NULL_HANDLE;
        }
    }
    pipeline_format_ = VK_FORMAT_UNDEFINED;
    ctx_ = nullptr;
    initialized_ = false;
}

Status UiRenderer::ensure_pipeline(VkFormat color_format) {
    if (pipeline_ != VK_NULL_HANDLE && pipeline_format_ == color_format) {
        return {};
    }
    const auto& vk = ctx_->vk();
    if (pipeline_ != VK_NULL_HANDLE) {
        vk.device_wait_idle(ctx_->device());
        vk.destroy_pipeline(ctx_->device(), pipeline_, nullptr);
        pipeline_ = VK_NULL_HANDLE;
    }

    VkShaderModule vert = create_shader_mod(*ctx_, shaders::runtime_ui_vert_spv, shaders::runtime_ui_vert_spv_size);
    VkShaderModule frag = create_shader_mod(*ctx_, shaders::runtime_ui_frag_spv, shaders::runtime_ui_frag_spv_size);
    if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE) {
        if (vert != VK_NULL_HANDLE) vk.destroy_shader_module(ctx_->device(), vert, nullptr);
        if (frag != VK_NULL_HANDLE) vk.destroy_shader_module(ctx_->device(), frag, nullptr);
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed creating runtime UI shader modules"));
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";

    VkVertexInputBindingDescription vbind{};
    vbind.binding = 0;
    vbind.stride = sizeof(UiVertex);
    vbind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription vattrs[4]{};
    vattrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(UiVertex, pos)};
    vattrs[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(UiVertex, uv)};
    vattrs[2] = {2, 0, VK_FORMAT_R32_UINT,      offsetof(UiVertex, color)};
    vattrs[3] = {3, 0, VK_FORMAT_R32_UINT,      offsetof(UiVertex, flags)};

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &vbind;
    vi.vertexAttributeDescriptionCount = 4;
    vi.pVertexAttributeDescriptions = vattrs;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    ds.dynamicStateCount = 2;
    ds.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo prci{};
    prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount = 1;
    prci.pColorAttachmentFormats = &color_format;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &prci;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &ds;
    gpci.layout = pipe_layout_;

    const VkResult res = vk.create_graphics_pipelines(ctx_->device(), ctx_->pipeline_cache(), 1, &gpci, nullptr, &pipeline_);
    vk.destroy_shader_module(ctx_->device(), vert, nullptr);
    vk.destroy_shader_module(ctx_->device(), frag, nullptr);
    if (res != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed creating runtime UI graphics pipeline"));
    }
    pipeline_format_ = color_format;
    return {};
}

Status UiRenderer::ensure_frame_buffers(FrameBuffers& fb, size_t vtx_count, size_t idx_count) {
    if (vtx_count > fb.vtx_cap) {
        if (fb.vtx_buf.buffer != VK_NULL_HANDLE) {
            ctx_->vk().device_wait_idle(ctx_->device());
            ctx_->destroy_buffer(fb.vtx_buf);
        }
        const size_t new_cap = std::max<size_t>(vtx_count, std::max<size_t>(1024u, fb.vtx_cap * 2u));
        auto res = ctx_->create_buffer(
            new_cap * sizeof(UiVertex),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0);
        if (!res) return std::unexpected(res.error());
        fb.vtx_buf = *res;
        fb.vtx_cap = new_cap;
    }

    if (idx_count > fb.idx_cap) {
        if (fb.idx_buf.buffer != VK_NULL_HANDLE) {
            ctx_->vk().device_wait_idle(ctx_->device());
            ctx_->destroy_buffer(fb.idx_buf);
        }
        const size_t new_cap = std::max<size_t>(idx_count, std::max<size_t>(2048u, fb.idx_cap * 2u));
        auto res = ctx_->create_buffer(
            new_cap * sizeof(uint32_t),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0);
        if (!res) return std::unexpected(res.error());
        fb.idx_buf = *res;
        fb.idx_cap = new_cap;
    }
    return {};
}

Status UiRenderer::prepare_textures(const UiDrawList& draw_list,
                                    const assets::AssetRegistry* assets) {
    if (!initialized_ || !assets) {
        return {};
    }
    for (const UiDrawCmd& cmd : draw_list.commands()) {
        if (cmd.is_sdf || cmd.texture_id == 0ULL) {
            continue;
        }
        if (cached_textures_.contains(cmd.texture_id)) {
            continue;
        }
        if (cached_textures_.size() >= kMaxCachedTextures) {
            continue;
        }
        const assets::TextureData* td = assets->get_texture(cmd.texture_id);
        if (!td || td->width == 0u || td->height == 0u) {
            continue;
        }

        const uint8_t* pixels = nullptr;
        uint32_t w = td->width;
        uint32_t h = td->height;
        assets::TextureData decoded{};
        if (td->is_block_compressed()) {
            auto dec = assets::decompress_texture_to_rgba8(*td, false);
            if (!dec || dec->rgba8.size() < static_cast<size_t>(dec->width) * dec->height * 4u) {
                continue;
            }
            decoded = std::move(*dec);
            pixels = decoded.rgba8.data();
            w = decoded.width;
            h = decoded.height;
        } else if (td->rgba8.size() >= static_cast<size_t>(w) * h * 4u) {
            pixels = td->rgba8.data();
        } else {
            continue;
        }

        CachedTex ct{};
        if (auto st = upload_rgba8_image(pixels, w, h, ct.image); !st) {
            return st;
        }
        auto dset = allocate_texture_set(ct.image.view);
        if (!dset) {
            ctx_->destroy_image(ct.image);
            return std::unexpected(dset.error());
        }
        ct.desc_set = *dset;
        cached_textures_.emplace(cmd.texture_id, ct);
    }
    return {};
}

bool UiRenderer::invalidate_texture(uint64_t texture_id) {
    if (!initialized_ || !ctx_) return false;
    auto it = cached_textures_.find(texture_id);
    if (it == cached_textures_.end()) return false;
    const auto& vk = ctx_->vk();
    if (vk.device_wait_idle) {
        vk.device_wait_idle(ctx_->device());
    }
    ctx_->destroy_image(it->second.image);
    if (it->second.desc_set != VK_NULL_HANDLE) {
        free_desc_sets_.push_back(it->second.desc_set);
    }
    cached_textures_.erase(it);
    return true;
}

Status UiRenderer::render(const render::OverlayRenderContext& ctx,
                          const UiDrawList& draw_list,
                          uint32_t frame_slot) {
    if (!initialized_ || !ctx_ || ctx.cmd == VK_NULL_HANDLE || ctx.target_view == VK_NULL_HANDLE) {
        return {};
    }
    if (draw_list.empty() || ctx.width == 0u || ctx.height == 0u) {
        return {};
    }
    if (auto st = ensure_pipeline(ctx.color_format); !st) {
        return st;
    }

    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    FrameBuffers& fb = frame_buffers_[slot];
    if (auto st = ensure_frame_buffers(fb, draw_list.vertices().size(), draw_list.indices().size()); !st) {
        return st;
    }

    std::memcpy(fb.vtx_buf.alloc.mapped,
                draw_list.vertices().data(),
                draw_list.vertices().size() * sizeof(UiVertex));
    std::memcpy(fb.idx_buf.alloc.mapped,
                draw_list.indices().data(),
                draw_list.indices().size() * sizeof(uint32_t));

    const auto& vk = ctx_->vk();

    VkRenderingAttachmentInfo color_att{};
    color_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color_att.imageView = ctx.target_view;
    color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = VkRect2D{{0, 0}, {ctx.width, ctx.height}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color_att;

    vk.cmd_begin_rendering(ctx.cmd, &ri);
    vk.cmd_bind_pipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);

    const RuntimeUiPush push{
        1.0f / static_cast<float>(ctx.width),
        1.0f / static_cast<float>(ctx.height)
    };
    vk.cmd_push_constants(ctx.cmd, pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);

    const VkViewport vp{0.0f, 0.0f, static_cast<float>(ctx.width), static_cast<float>(ctx.height), 0.0f, 1.0f};
    vk.cmd_set_viewport(ctx.cmd, 0, 1, &vp);

    const VkDeviceSize zero_off = 0;
    vk.cmd_bind_vertex_buffers(ctx.cmd, 0, 1, &fb.vtx_buf.buffer, &zero_off);
    vk.cmd_bind_index_buffer(ctx.cmd, fb.idx_buf.buffer, 0, VK_INDEX_TYPE_UINT32);

    VkDescriptorSet bound_set = VK_NULL_HANDLE;
    for (const UiDrawCmd& cmd : draw_list.commands()) {
        if (cmd.index_count == 0u) continue;
        const VkRect2D sc = rect_to_clamped_scissor(cmd.clip_rect, ctx.width, ctx.height);
        if (sc.extent.width == 0u || sc.extent.height == 0u) continue;

        VkDescriptorSet target_set = white_desc_set_;
        if (cmd.is_sdf) {
            target_set = font_desc_set_;
        } else if (cmd.texture_id != 0ULL) {
            if (auto it = cached_textures_.find(cmd.texture_id); it != cached_textures_.end()) {
                target_set = it->second.desc_set;
            }
        }
        if (target_set != bound_set) {
            vk.cmd_bind_descriptor_sets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        pipe_layout_, 0, 1, &target_set, 0, nullptr);
            bound_set = target_set;
        }
        vk.cmd_set_scissor(ctx.cmd, 0, 1, &sc);
        vk.cmd_draw_indexed(ctx.cmd, cmd.index_count, 1, cmd.index_offset, 0, 0);
    }

    vk.cmd_end_rendering(ctx.cmd);
    return {};
}

} // namespace stratum::ui
