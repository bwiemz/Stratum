#include "stratum/render/atmosphere_renderer.hpp"
#include "stratum/rhi/vk_barriers.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace stratum::render {

namespace {

struct CloudPush {
    uint32_t mode = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(CloudPush) == 16);

void emit_image_barrier(const rhi::VkDispatchTable& vk,
                        VkCommandBuffer cmd,
                        VkImage image,
                        VkPipelineStageFlags2 src_stage,
                        VkAccessFlags2 src_access,
                        VkImageLayout old_layout,
                        VkPipelineStageFlags2 dst_stage,
                        VkAccessFlags2 dst_access,
                        VkImageLayout new_layout) noexcept {
    VkImageMemoryBarrier2 imb{};
    imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    imb.srcStageMask = src_stage;
    imb.srcAccessMask = src_access;
    imb.dstStageMask = dst_stage;
    imb.dstAccessMask = dst_access;
    imb.oldLayout = old_layout;
    imb.newLayout = new_layout;
    imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.image = image;
    imb.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1u;
    dep.pImageMemoryBarriers = &imb;
    vk.cmd_pipeline_barrier2(cmd, &dep);
}

void clear_and_transition_to_read(const rhi::VkDispatchTable& vk,
                                  VkCommandBuffer cmd,
                                  VkImage image,
                                  const VkClearColorValue& clear_val) noexcept {
    emit_image_barrier(vk, cmd, image,
                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                       VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    vk.cmd_clear_color_image(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear_val, 1u, &range);

    emit_image_barrier(vk, cmd, image,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

} // namespace

AtmosphereRenderer::~AtmosphereRenderer() {
    shutdown();
}

Status AtmosphereRenderer::init(rhi::VkContext* ctx, uint32_t render_width, uint32_t render_height) {
    shutdown();
    if (!ctx || !ctx->is_initialized() || render_width == 0u || render_height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "AtmosphereRenderer::init invalid arguments"));
    }

    ctx_ = ctx;
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    auto make_sampler = [&](VkSamplerAddressMode mode_u,
                            VkSamplerAddressMode mode_v,
                            VkSamplerAddressMode mode_w,
                            VkSampler& out) -> Status {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = mode_u;
        sci.addressModeV = mode_v;
        sci.addressModeW = mode_w;
        sci.maxLod = 1.0f;
        if (vk.create_sampler(dev, &sci, nullptr, &out) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "AtmosphereRenderer failed to create sampler"));
        }
        return {};
    };

    if (auto st = make_sampler(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                               VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                               VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                               clamp_sampler_); !st) {
        shutdown();
        return st;
    }
    if (auto st = make_sampler(VK_SAMPLER_ADDRESS_MODE_REPEAT,
                               VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                               VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                               skyview_sampler_); !st) {
        shutdown();
        return st;
    }
    if (auto st = make_sampler(VK_SAMPLER_ADDRESS_MODE_REPEAT,
                               VK_SAMPLER_ADDRESS_MODE_REPEAT,
                               VK_SAMPLER_ADDRESS_MODE_REPEAT,
                               repeat_sampler_); !st) {
        shutdown();
        return st;
    }

    if (auto st = create_static_images(); !st) {
        shutdown();
        return st;
    }
    if (auto st = create_resolution_images(render_width, render_height); !st) {
        shutdown();
        return st;
    }
    if (auto st = create_pipelines(); !st) {
        shutdown();
        return st;
    }

    // Per-slot UBO buffers
    for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
        auto ubo_res = ctx_->create_buffer(
            sizeof(GpuAtmosphereUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ubo_res) {
            shutdown();
            return std::unexpected(ubo_res.error());
        }
        slots_[i].ubo_buf = *ubo_res;
        std::memset(slots_[i].ubo_buf.alloc.mapped, 0, sizeof(GpuAtmosphereUniforms));
    }

    write_static_descriptors();

    has_cached_atmo_params_ = false;
    noise_generated_ = false;
    force_reset_history_ = true;
    prev_clouds_on_ = false;
    stats_ = AtmosphereGpuStats{};
    stats_.render_width = render_width_;
    stats_.render_height = render_height_;
    stats_.half_width = half_width_;
    stats_.half_height = half_height_;
    initialized_ = true;
    return {};
}

Status AtmosphereRenderer::create_static_images() {
    const VkImageUsageFlags lut_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    auto mk2d = [&](uint32_t w, uint32_t h, VkFormat fmt, rhi::GpuImage& dst) -> Status {
        auto res = ctx_->create_image(w, h, fmt, lut_usage, VK_IMAGE_ASPECT_COLOR_BIT);
        if (!res) return std::unexpected(res.error());
        dst = *res;
        return {};
    };
    auto mk3d = [&](uint32_t w, uint32_t h, uint32_t d, VkFormat fmt, rhi::GpuImage& dst) -> Status {
        auto res = ctx_->create_image_ex(w, h, d, 1u, fmt, lut_usage,
                                         VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_3D);
        if (!res) return std::unexpected(res.error());
        dst = *res;
        return {};
    };

    if (auto st = mk2d(kAtmoTransmittanceWidth, kAtmoTransmittanceHeight,
                       VK_FORMAT_R16G16B16A16_SFLOAT, transmittance_img_); !st) return st;
    if (auto st = mk2d(kAtmoMultiScatterSize, kAtmoMultiScatterSize,
                       VK_FORMAT_R16G16B16A16_SFLOAT, multiscatter_img_); !st) return st;
    if (auto st = mk2d(kAtmoSkyViewWidth, kAtmoSkyViewHeight,
                       VK_FORMAT_R16G16B16A16_SFLOAT, skyview_img_); !st) return st;
    if (auto st = mk3d(kAtmoAerialWidth, kAtmoAerialHeight, kAtmoAerialDepth,
                       VK_FORMAT_R16G16B16A16_SFLOAT, aerial_img_); !st) return st;
    if (auto st = mk3d(kCloudBaseNoiseSize, kCloudBaseNoiseSize, kCloudBaseNoiseSize,
                       VK_FORMAT_R8G8B8A8_UNORM, base_noise_img_); !st) return st;
    if (auto st = mk3d(kCloudDetailNoiseSize, kCloudDetailNoiseSize, kCloudDetailNoiseSize,
                       VK_FORMAT_R8G8B8A8_UNORM, detail_noise_img_); !st) return st;
    if (auto st = mk2d(kCloudWeatherMapSize, kCloudWeatherMapSize,
                       VK_FORMAT_R8G8B8A8_UNORM, weather_map_img_); !st) return st;
    if (auto st = mk2d(kCloudShadowMapSize, kCloudShadowMapSize,
                       VK_FORMAT_R16_SFLOAT, cloud_shadow_img_); !st) return st;

    // Clear all static LUTs & noise volumes cleanly into SHADER_READ_ONLY_OPTIMAL
    return ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_->vk();
        const VkClearColorValue one_val{{1.0f, 1.0f, 1.0f, 1.0f}};
        const VkClearColorValue zero_a1{{0.0f, 0.0f, 0.0f, 1.0f}};
        clear_and_transition_to_read(vk, cmd, transmittance_img_.image, one_val);
        clear_and_transition_to_read(vk, cmd, multiscatter_img_.image, zero_a1);
        clear_and_transition_to_read(vk, cmd, skyview_img_.image, zero_a1);
        clear_and_transition_to_read(vk, cmd, aerial_img_.image, zero_a1);
        clear_and_transition_to_read(vk, cmd, base_noise_img_.image, zero_a1);
        clear_and_transition_to_read(vk, cmd, detail_noise_img_.image, zero_a1);
        clear_and_transition_to_read(vk, cmd, weather_map_img_.image, zero_a1);
        clear_and_transition_to_read(vk, cmd, cloud_shadow_img_.image, one_val);
    });
}

Status AtmosphereRenderer::create_resolution_images(uint32_t render_w, uint32_t render_h) {
    destroy_resolution_images();

    render_width_ = std::max(render_w, 1u);
    render_height_ = std::max(render_h, 1u);
    half_width_ = std::max((render_width_ + 1u) / 2u, 1u);
    half_height_ = std::max((render_height_ + 1u) / 2u, 1u);

    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
        auto res = ctx_->create_image(half_width_, half_height_, VK_FORMAT_R16G16B16A16_SFLOAT,
                                      usage, VK_IMAGE_ASPECT_COLOR_BIT);
        if (!res) {
            destroy_resolution_images();
            return std::unexpected(res.error());
        }
        cloud_history_imgs_[i] = *res;
    }

    Status st = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_->vk();
        const VkClearColorValue clear_cloud{{0.0f, 0.0f, 0.0f, 1.0f}};
        for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
            clear_and_transition_to_read(vk, cmd, cloud_history_imgs_[i].image, clear_cloud);
        }
    });
    if (!st) {
        destroy_resolution_images();
        return st;
    }

    force_reset_history_ = true;
    prev_clouds_on_ = false;
    stats_.render_width = render_width_;
    stats_.render_height = render_height_;
    stats_.half_width = half_width_;
    stats_.half_height = half_height_;
    return {};
}

void AtmosphereRenderer::destroy_resolution_images() noexcept {
    if (!ctx_ || !ctx_->is_initialized()) {
        return;
    }
    for (rhi::GpuImage& img : cloud_history_imgs_) {
        ctx_->destroy_image(img);
    }
}

Status AtmosphereRenderer::resize(uint32_t render_width, uint32_t render_height) {
    if (!initialized_) {
        return {};
    }
    if (render_width == render_width_ && render_height == render_height_) {
        return {};
    }
    ctx_->vk().device_wait_idle(ctx_->device());
    if (auto st = create_resolution_images(render_width, render_height); !st) {
        return st;
    }
    write_static_descriptors();
    return {};
}

void AtmosphereRenderer::reset_history() noexcept {
    force_reset_history_ = true;
    prev_clouds_on_ = false;
}

Status AtmosphereRenderer::create_pipelines() {
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    auto make_set_layout = [&](std::initializer_list<VkDescriptorSetLayoutBinding> bindings,
                               VkDescriptorSetLayout& out) -> Status {
        std::vector<VkDescriptorSetLayoutBinding> vec(bindings);
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = static_cast<uint32_t>(vec.size());
        dslci.pBindings = vec.data();
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &out) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "AtmosphereRenderer create_descriptor_set_layout failed"));
        }
        return {};
    };

    auto bnd = [](uint32_t idx, VkDescriptorType type) -> VkDescriptorSetLayoutBinding {
        return VkDescriptorSetLayoutBinding{idx, type, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    };

    if (auto st = make_set_layout({
            bnd(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            bnd(1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        }, trans_set_layout_); !st) return st;

    if (auto st = make_set_layout({
            bnd(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            bnd(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        }, ms_set_layout_); !st) return st;

    if (auto st = make_set_layout({
            bnd(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            bnd(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        }, skyview_set_layout_); !st) return st;

    if (auto st = make_set_layout({
            bnd(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            bnd(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        }, aerial_set_layout_); !st) return st;

    if (auto st = make_set_layout({
            bnd(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            bnd(1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
            bnd(2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
            bnd(3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        }, noise_set_layout_); !st) return st;

    if (auto st = make_set_layout({
            bnd(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            bnd(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(7u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
            bnd(9u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        }, cloud_set_layout_); !st) return st;

    if (auto st = make_set_layout({
            bnd(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            bnd(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(7u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            bnd(8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        }, composite_set_layout_); !st) return st;

    // Descriptor pool sized generously for 2 frame slots x 7 sets
    const VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 24u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 32u},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 24u;
    dpci.poolSizeCount = 3u;
    dpci.pPoolSizes = pool_sizes;
    if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "AtmosphereRenderer create_descriptor_pool failed"));
    }

    const VkDescriptorSetLayout slot_layouts[7] = {
        trans_set_layout_,
        ms_set_layout_,
        skyview_set_layout_,
        aerial_set_layout_,
        noise_set_layout_,
        cloud_set_layout_,
        composite_set_layout_,
    };
    for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
        VkDescriptorSet allocated[7]{};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 7u;
        dsai.pSetLayouts = slot_layouts;
        if (vk.allocate_descriptor_sets(dev, &dsai, allocated) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "AtmosphereRenderer allocate_descriptor_sets failed"));
        }
        slots_[i].trans_set = allocated[0];
        slots_[i].ms_set = allocated[1];
        slots_[i].skyview_set = allocated[2];
        slots_[i].aerial_set = allocated[3];
        slots_[i].noise_set = allocated[4];
        slots_[i].cloud_set = allocated[5];
        slots_[i].composite_set = allocated[6];
    }

    auto make_pipe = [&](VkDescriptorSetLayout set_layout,
                         uint32_t push_size,
                         const uint32_t* spv_code,
                         size_t spv_bytes,
                         VkPipelineLayout& out_layout,
                         VkPipeline& out_pipe) -> Status {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, push_size};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &set_layout;
        plci.pushConstantRangeCount = (push_size > 0u) ? 1u : 0u;
        plci.pPushConstantRanges = (push_size > 0u) ? &pcr : nullptr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &out_layout) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "AtmosphereRenderer create_pipeline_layout failed"));
        }

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv_bytes;
        smci.pCode = spv_code;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vk.create_shader_module(dev, &smci, nullptr, &mod) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "AtmosphereRenderer create_shader_module failed"));
        }

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = out_layout;
        const VkResult r = vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &out_pipe);
        vk.destroy_shader_module(dev, mod, nullptr);
        if (r != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "AtmosphereRenderer create_compute_pipelines failed"));
        }
        return {};
    };

    if (auto st = make_pipe(trans_set_layout_, 0u,
                            shaders::atmo_transmittance_comp_spv,
                            shaders::atmo_transmittance_comp_spv_size,
                            trans_pipe_layout_, trans_pipeline_); !st) return st;

    if (auto st = make_pipe(ms_set_layout_, 0u,
                            shaders::atmo_multiscatter_comp_spv,
                            shaders::atmo_multiscatter_comp_spv_size,
                            ms_pipe_layout_, ms_pipeline_); !st) return st;

    if (auto st = make_pipe(skyview_set_layout_, 0u,
                            shaders::atmo_skyview_comp_spv,
                            shaders::atmo_skyview_comp_spv_size,
                            skyview_pipe_layout_, skyview_pipeline_); !st) return st;

    if (auto st = make_pipe(aerial_set_layout_, 0u,
                            shaders::atmo_aerial_comp_spv,
                            shaders::atmo_aerial_comp_spv_size,
                            aerial_pipe_layout_, aerial_pipeline_); !st) return st;

    if (auto st = make_pipe(noise_set_layout_, sizeof(CloudPush),
                            shaders::cloud_noise_comp_spv,
                            shaders::cloud_noise_comp_spv_size,
                            noise_pipe_layout_, noise_pipeline_); !st) return st;

    if (auto st = make_pipe(cloud_set_layout_, sizeof(CloudPush),
                            shaders::volumetric_clouds_comp_spv,
                            shaders::volumetric_clouds_comp_spv_size,
                            cloud_pipe_layout_, cloud_pipeline_); !st) return st;

    if (auto st = make_pipe(composite_set_layout_, 0u,
                            shaders::sky_composite_comp_spv,
                            shaders::sky_composite_comp_spv_size,
                            composite_pipe_layout_, composite_pipeline_); !st) return st;

    return {};
}

void AtmosphereRenderer::destroy_pipelines() noexcept {
    if (!ctx_ || !ctx_->is_initialized()) {
        return;
    }
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    auto dp = [&](VkPipeline& p) {
        if (p != VK_NULL_HANDLE && vk.destroy_pipeline) {
            vk.destroy_pipeline(dev, p, nullptr);
            p = VK_NULL_HANDLE;
        }
    };
    auto dpl = [&](VkPipelineLayout& l) {
        if (l != VK_NULL_HANDLE && vk.destroy_pipeline_layout) {
            vk.destroy_pipeline_layout(dev, l, nullptr);
            l = VK_NULL_HANDLE;
        }
    };
    auto ddsl = [&](VkDescriptorSetLayout& l) {
        if (l != VK_NULL_HANDLE && vk.destroy_descriptor_set_layout) {
            vk.destroy_descriptor_set_layout(dev, l, nullptr);
            l = VK_NULL_HANDLE;
        }
    };

    dp(trans_pipeline_);
    dp(ms_pipeline_);
    dp(skyview_pipeline_);
    dp(aerial_pipeline_);
    dp(noise_pipeline_);
    dp(cloud_pipeline_);
    dp(composite_pipeline_);

    dpl(trans_pipe_layout_);
    dpl(ms_pipe_layout_);
    dpl(skyview_pipe_layout_);
    dpl(aerial_pipe_layout_);
    dpl(noise_pipe_layout_);
    dpl(cloud_pipe_layout_);
    dpl(composite_pipe_layout_);

    if (desc_pool_ != VK_NULL_HANDLE && vk.destroy_descriptor_pool) {
        vk.destroy_descriptor_pool(dev, desc_pool_, nullptr);
        desc_pool_ = VK_NULL_HANDLE;
    }

    ddsl(trans_set_layout_);
    ddsl(ms_set_layout_);
    ddsl(skyview_set_layout_);
    ddsl(aerial_set_layout_);
    ddsl(noise_set_layout_);
    ddsl(cloud_set_layout_);
    ddsl(composite_set_layout_);
}

void AtmosphereRenderer::write_static_descriptors() {
    std::vector<VkDescriptorBufferInfo> buf_infos;
    std::vector<VkDescriptorImageInfo> img_infos;
    buf_infos.reserve(24u);
    img_infos.reserve(96u);

    struct PendingWrite {
        VkDescriptorSet set;
        uint32_t binding;
        VkDescriptorType type;
        bool is_buf;
        size_t idx;
    };
    std::vector<PendingWrite> pending;
    pending.reserve(120u);

    auto add_buf = [&](VkDescriptorSet set, uint32_t binding, VkBuffer buf) {
        const size_t idx = buf_infos.size();
        buf_infos.push_back(VkDescriptorBufferInfo{buf, 0u, sizeof(GpuAtmosphereUniforms)});
        pending.push_back(PendingWrite{set, binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, true, idx});
    };
    auto add_img = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                       VkSampler sampler, VkImageView view, VkImageLayout layout) {
        const size_t idx = img_infos.size();
        img_infos.push_back(VkDescriptorImageInfo{sampler, view, layout});
        pending.push_back(PendingWrite{set, binding, type, false, idx});
    };

    for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
        const uint32_t prev_i = (i + kMaxFramesInFlight - 1u) % kMaxFramesInFlight;
        FrameSlot& fs = slots_[i];
        VkBuffer ubo = fs.ubo_buf.buffer;

        // Transmittance set
        add_buf(fs.trans_set, 0u, ubo);
        add_img(fs.trans_set, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                transmittance_img_.view, VK_IMAGE_LAYOUT_GENERAL);

        // Multi-scatter set
        add_buf(fs.ms_set, 0u, ubo);
        add_img(fs.ms_set, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                transmittance_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.ms_set, 2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                multiscatter_img_.view, VK_IMAGE_LAYOUT_GENERAL);

        // Sky-View set
        add_buf(fs.skyview_set, 0u, ubo);
        add_img(fs.skyview_set, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                transmittance_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.skyview_set, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                multiscatter_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.skyview_set, 3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                skyview_img_.view, VK_IMAGE_LAYOUT_GENERAL);

        // Aerial Perspective set
        add_buf(fs.aerial_set, 0u, ubo);
        add_img(fs.aerial_set, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                transmittance_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.aerial_set, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                multiscatter_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.aerial_set, 3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                aerial_img_.view, VK_IMAGE_LAYOUT_GENERAL);

        // Procedural 3D Cloud Noise & Weather set
        add_buf(fs.noise_set, 0u, ubo);
        add_img(fs.noise_set, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                base_noise_img_.view, VK_IMAGE_LAYOUT_GENERAL);
        add_img(fs.noise_set, 2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                detail_noise_img_.view, VK_IMAGE_LAYOUT_GENERAL);
        add_img(fs.noise_set, 3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                weather_map_img_.view, VK_IMAGE_LAYOUT_GENERAL);

        // Volumetric Clouds raymarch + shadow set (binding 1 depth_map written via update_pass_views)
        add_buf(fs.cloud_set, 0u, ubo);
        add_img(fs.cloud_set, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                transmittance_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.cloud_set, 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, skyview_sampler_,
                skyview_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.cloud_set, 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, repeat_sampler_,
                base_noise_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.cloud_set, 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, repeat_sampler_,
                detail_noise_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.cloud_set, 6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, repeat_sampler_,
                weather_map_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.cloud_set, 7u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                cloud_history_imgs_[prev_i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.cloud_set, 8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                cloud_history_imgs_[i].view, VK_IMAGE_LAYOUT_GENERAL);
        add_img(fs.cloud_set, 9u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                cloud_shadow_img_.view, VK_IMAGE_LAYOUT_GENERAL);

        // Sky Composite set (bindings 1, 2, 8 written via update_pass_views)
        add_buf(fs.composite_set, 0u, ubo);
        add_img(fs.composite_set, 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                transmittance_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.composite_set, 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, skyview_sampler_,
                skyview_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.composite_set, 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                aerial_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.composite_set, 6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                cloud_history_imgs_[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.composite_set, 7u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, clamp_sampler_,
                cloud_shadow_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(pending.size());
    for (const PendingWrite& pw : pending) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = pw.set;
        w.dstBinding = pw.binding;
        w.descriptorCount = 1u;
        w.descriptorType = pw.type;
        if (pw.is_buf) {
            w.pBufferInfo = &buf_infos[pw.idx];
        } else {
            w.pImageInfo = &img_infos[pw.idx];
        }
        writes.push_back(w);
    }

    ctx_->vk().update_descriptor_sets(ctx_->device(),
                                      static_cast<uint32_t>(writes.size()),
                                      writes.data(), 0u, nullptr);
}

void AtmosphereRenderer::update_pass_views(uint32_t slot,
                                           VkImageView scene_hdr_view,
                                           VkImageView depth_view,
                                           VkImageView out_hdr_view) {
    if (!initialized_ || slot >= kMaxFramesInFlight) {
        return;
    }
    if (scene_hdr_view == VK_NULL_HANDLE || depth_view == VK_NULL_HANDLE || out_hdr_view == VK_NULL_HANDLE) {
        return;
    }

    FrameSlot& fs = slots_[slot];
    const VkDescriptorImageInfo scene_info{clamp_sampler_, scene_hdr_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo depth_info{clamp_sampler_, depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo out_info{VK_NULL_HANDLE, out_hdr_view, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[4]{};
    // cloud_set binding 1: depth_map
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = fs.cloud_set;
    writes[0].dstBinding = 1u;
    writes[0].descriptorCount = 1u;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &depth_info;

    // composite_set binding 1: scene_hdr
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = fs.composite_set;
    writes[1].dstBinding = 1u;
    writes[1].descriptorCount = 1u;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &scene_info;

    // composite_set binding 2: depth_map
    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = fs.composite_set;
    writes[2].dstBinding = 2u;
    writes[2].descriptorCount = 1u;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &depth_info;

    // composite_set binding 8: out_hdr
    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = fs.composite_set;
    writes[3].dstBinding = 8u;
    writes[3].descriptorCount = 1u;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[3].pImageInfo = &out_info;

    ctx_->vk().update_descriptor_sets(ctx_->device(), 4u, writes, 0u, nullptr);
}

void AtmosphereRenderer::prepare_frame(uint32_t slot, const AtmosphereFrameInput& input) {
    if (!initialized_ || slot >= kMaxFramesInFlight) {
        return;
    }

    FrameSlot& fs = slots_[slot];
    const AtmosphereParams& ap = input.atmo_params;
    const VolumetricCloudParams& cp = input.cloud_params;

    const bool rebuild_luts = !has_cached_atmo_params_ || !(cached_atmo_params_ == ap);
    if (rebuild_luts) {
        cached_atmo_params_ = ap;
        has_cached_atmo_params_ = true;
        ++stats_.luts_rebuilt_count;
    }

    const bool clouds_on = input.enable_clouds && cp.enabled && cp.coverage > 0.001f;
    const bool rebuild_noise = clouds_on && (!noise_generated_ || cached_noise_seed_ != cp.noise_seed);
    if (rebuild_noise) {
        cached_noise_seed_ = cp.noise_seed;
        noise_generated_ = true;
    }

    const bool reset_hist = input.reset_history || force_reset_history_ || (clouds_on && !prev_clouds_on_);
    force_reset_history_ = false;
    prev_clouds_on_ = clouds_on;

    const Vec3 sun_to_sky = (length_sq(input.sun_light_dir) > 1e-8f)
        ? normalize(-input.sun_light_dir)
        : normalize(Vec3(0.4f, 0.8f, 0.3f));

    float sun_el_deg = 0.0f;
    float sun_az_deg = 0.0f;
    solar_angles_from_direction(input.sun_light_dir, sun_el_deg, sun_az_deg);

    const float cam_alt_km = std::max(input.camera_pos.y, 0.0f) * 0.001f + 0.005f;
    const float sun_rad_ang = std::clamp(ap.sun_angular_radius_deg, 0.1f, 5.0f) * (3.14159265358979323846f / 180.0f);

    GpuAtmosphereUniforms ubo{};
    ubo.view = input.view;
    ubo.proj = input.proj;
    ubo.view_proj = input.view_proj;
    ubo.inv_view_proj = input.jittered_view_proj.inverse();
    ubo.inv_unjittered_vp = input.view_proj.inverse();
    ubo.prev_view_proj = input.prev_view_proj;
    ubo.cloud_shadow_vp = Mat4::identity();

    ubo.camera_pos_near = Float4{input.camera_pos.x, input.camera_pos.y, input.camera_pos.z, input.near_z};
    ubo.camera_fwd_far = Float4{input.camera_fwd.x, input.camera_fwd.y, input.camera_fwd.z, input.far_z};
    ubo.sun_to_sky_dir_rad = Float4{sun_to_sky.x, sun_to_sky.y, sun_to_sky.z, sun_rad_ang};
    ubo.sun_color_illuminance = Float4{
        std::max(input.sun_color.x, 0.0f),
        std::max(input.sun_color.y, 0.0f),
        std::max(input.sun_color.z, 0.0f),
        std::max(ap.sun_illuminance, 0.0f)
    };

    ubo.planet_atmo_params = Float4{
        ap.planet_radius_km,
        ap.top_radius_km(),
        cam_alt_km,
        ap.multi_scattering_factor
    };
    ubo.rayleigh_scat_h = Float4{
        ap.rayleigh_scattering_km.x,
        ap.rayleigh_scattering_km.y,
        ap.rayleigh_scattering_km.z,
        ap.rayleigh_scale_height_km
    };
    ubo.mie_params = Float4{
        ap.mie_scattering_km,
        ap.mie_absorption_km,
        ap.mie_scale_height_km,
        ap.mie_anisotropy
    };
    ubo.ozone_abs_center = Float4{
        ap.ozone_absorption_km.x,
        ap.ozone_absorption_km.y,
        ap.ozone_absorption_km.z,
        ap.ozone_center_altitude_km
    };
    ubo.ground_albedo_ozone_hw = Float4{
        ap.ground_albedo.x,
        ap.ground_albedo.y,
        ap.ground_albedo.z,
        ap.ozone_half_width_km
    };
    ubo.aerial_params = Float4{
        ap.aerial_perspective_strength,
        ap.aerial_max_distance_km,
        input.exposure,
        input.time_sec
    };

    const float alt_bot = std::clamp(cp.altitude_bottom_m, 200.0f, 15000.0f);
    const float alt_top = std::max(cp.altitude_top_m, alt_bot + 200.0f);
    ubo.cloud_layer_params = Float4{
        alt_bot,
        alt_top,
        clouds_on ? std::clamp(cp.coverage, 0.0f, 1.0f) : 0.0f,
        std::clamp(cp.density, 0.001f, 0.5f)
    };
    ubo.cloud_phase_params = Float4{
        cp.silver_lining_g0,
        cp.silver_lining_g1,
        cp.phase_blend,
        cp.powder_strength
    };
    ubo.cloud_ms_params = Float4{
        cp.multi_scatter_atten,
        cp.multi_scatter_contrib,
        cp.multi_scatter_eccen,
        clouds_on ? std::clamp(cp.shadow_strength, 0.0f, 1.0f) : 0.0f
    };
    // Advect cloud coordinates smoothly with wind velocity * elapsed time
    ubo.cloud_wind_scale = Float4{
        cp.wind_velocity.x * input.time_sec,
        cp.wind_velocity.y * input.time_sec,
        cp.wind_velocity.z * input.time_sec,
        cp.shape_scale
    };
    ubo.cloud_detail_params = Float4{
        cp.detail_scale,
        cp.weather_scale,
        cp.temporal_blend,
        240.0f // Cloud shadow orthographic half-extent around camera in meters
    };
    ubo.ambient_sky_tint = Float4{
        input.sky_lighting.ambient_color.x,
        input.sky_lighting.ambient_color.y,
        input.sky_lighting.ambient_color.z,
        (clouds_on && cp.shadow_strength > 0.001f) ? 1.0f : 0.0f
    };

    ubo.dims_flags[0] = render_width_;
    ubo.dims_flags[1] = render_height_;
    ubo.dims_flags[2] = half_width_;
    ubo.dims_flags[3] = half_height_;

    uint32_t flags = 0u;
    if (input.enable_atmosphere) flags |= 1u;
    if (clouds_on) flags |= 2u;
    if (reset_hist) flags |= 4u;
    flags |= 8u;
    if (input.debug_view_active) flags |= 16u;
    ubo.frame_flags[0] = input.frame_index;
    ubo.frame_flags[1] = flags;
    ubo.frame_flags[2] = cp.noise_seed;
    ubo.frame_flags[3] = 0u;

    std::memcpy(fs.ubo_buf.alloc.mapped, &ubo, sizeof(ubo));

    fs.clouds_enabled = clouds_on;
    fs.rebuild_static_luts = rebuild_luts;
    fs.rebuild_noise = rebuild_noise;

    stats_.active = (input.enable_atmosphere || clouds_on);
    stats_.atmosphere_active = input.enable_atmosphere;
    stats_.clouds_active = clouds_on;
    stats_.noise_generated = noise_generated_;
    stats_.render_width = render_width_;
    stats_.render_height = render_height_;
    stats_.half_width = half_width_;
    stats_.half_height = half_height_;
    stats_.sun_elevation_deg = sun_el_deg;
    stats_.cloud_coverage = clouds_on ? cp.coverage : 0.0f;
}

void AtmosphereRenderer::record_all(VkCommandBuffer cmd, uint32_t slot) {
    if (!initialized_ || slot >= kMaxFramesInFlight) {
        return;
    }

    const auto& vk = ctx_->vk();
    FrameSlot& fs = slots_[slot];

    // 1. Lazy Transmittance (256x64) + Multi-Scattering (32x32) LUT generation
    if (fs.rebuild_static_luts) {
        emit_image_barrier(vk, cmd, transmittance_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL);

        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, trans_pipeline_);
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    trans_pipe_layout_, 0u, 1u, &fs.trans_set, 0u, nullptr);
        vk.cmd_dispatch(cmd, (kAtmoTransmittanceWidth + 7u) / 8u, (kAtmoTransmittanceHeight + 7u) / 8u, 1u);

        emit_image_barrier(vk, cmd, transmittance_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        emit_image_barrier(vk, cmd, multiscatter_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL);

        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ms_pipeline_);
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    ms_pipe_layout_, 0u, 1u, &fs.ms_set, 0u, nullptr);
        vk.cmd_dispatch(cmd, kAtmoMultiScatterSize, kAtmoMultiScatterSize, 1u);

        emit_image_barrier(vk, cmd, multiscatter_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    // 2. Lazy Procedural 3D Cloud Noise (128^3 base + 32^3 detail) & 256^2 Weather Map
    if (fs.rebuild_noise) {
        emit_image_barrier(vk, cmd, base_noise_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL);
        emit_image_barrier(vk, cmd, detail_noise_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL);
        emit_image_barrier(vk, cmd, weather_map_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL);

        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, noise_pipeline_);
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    noise_pipe_layout_, 0u, 1u, &fs.noise_set, 0u, nullptr);

        CloudPush pc0{0u, 0u, 0u, 0u};
        vk.cmd_push_constants(cmd, noise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc0), &pc0);
        vk.cmd_dispatch(cmd,
                        (kCloudBaseNoiseSize + 3u) / 4u,
                        (kCloudBaseNoiseSize + 3u) / 4u,
                        (kCloudBaseNoiseSize + 3u) / 4u);

        rhi::cmd_compute_write_barrier(vk, cmd);

        CloudPush pc1{1u, 0u, 0u, 0u};
        vk.cmd_push_constants(cmd, noise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc1), &pc1);
        vk.cmd_dispatch(cmd,
                        (kCloudDetailNoiseSize + 3u) / 4u,
                        (kCloudDetailNoiseSize + 3u) / 4u,
                        (kCloudDetailNoiseSize + 3u) / 4u);

        rhi::cmd_compute_write_barrier(vk, cmd);

        CloudPush pc2{2u, 0u, 0u, 0u};
        vk.cmd_push_constants(cmd, noise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc2), &pc2);
        vk.cmd_dispatch(cmd,
                        (kCloudWeatherMapSize + 3u) / 4u,
                        (kCloudWeatherMapSize + 3u) / 4u,
                        1u);

        emit_image_barrier(vk, cmd, base_noise_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        emit_image_barrier(vk, cmd, detail_noise_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        emit_image_barrier(vk, cmd, weather_map_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    // 3. Per-Frame Sky-View LUT (192x108) + 3D Aerial Perspective Froxel LUT (32x32x32)
    emit_image_barrier(vk, cmd, skyview_img_.image,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL);
    emit_image_barrier(vk, cmd, aerial_img_.image,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL);

    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skyview_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                skyview_pipe_layout_, 0u, 1u, &fs.skyview_set, 0u, nullptr);
    vk.cmd_dispatch(cmd, (kAtmoSkyViewWidth + 7u) / 8u, (kAtmoSkyViewHeight + 7u) / 8u, 1u);

    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, aerial_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                aerial_pipe_layout_, 0u, 1u, &fs.aerial_set, 0u, nullptr);
    vk.cmd_dispatch(cmd,
                    (kAtmoAerialWidth + 3u) / 4u,
                    (kAtmoAerialHeight + 3u) / 4u,
                    (kAtmoAerialDepth + 3u) / 4u);

    emit_image_barrier(vk, cmd, skyview_img_.image,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    emit_image_barrier(vk, cmd, aerial_img_.image,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // 4. Half-Res Temporal Multi-Scattering Volumetric Clouds + 256x256 Cloud Shadow Map
    if (fs.clouds_enabled) {
        emit_image_barrier(vk, cmd, cloud_history_imgs_[slot].image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL);
        emit_image_barrier(vk, cmd, cloud_shadow_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL);

        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cloud_pipeline_);
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    cloud_pipe_layout_, 0u, 1u, &fs.cloud_set, 0u, nullptr);

        CloudPush pc_march{0u, 0u, 0u, 0u};
        vk.cmd_push_constants(cmd, cloud_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                              0u, sizeof(pc_march), &pc_march);
        vk.cmd_dispatch(cmd, (half_width_ + 7u) / 8u, (half_height_ + 7u) / 8u, 1u);

        rhi::cmd_compute_write_barrier(vk, cmd);

        CloudPush pc_shadow{1u, 0u, 0u, 0u};
        vk.cmd_push_constants(cmd, cloud_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                              0u, sizeof(pc_shadow), &pc_shadow);
        vk.cmd_dispatch(cmd, (kCloudShadowMapSize + 7u) / 8u, (kCloudShadowMapSize + 7u) / 8u, 1u);

        emit_image_barrier(vk, cmd, cloud_history_imgs_[slot].image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        emit_image_barrier(vk, cmd, cloud_shadow_img_.image,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    // 5. Full Internal-Res Sky-View + Solar Disk + Bilateral Clouds + Aerial Perspective + Ground Cloud Shadows
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, composite_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                composite_pipe_layout_, 0u, 1u, &fs.composite_set, 0u, nullptr);
    vk.cmd_dispatch(cmd, (render_width_ + 7u) / 8u, (render_height_ + 7u) / 8u, 1u);
}

void AtmosphereRenderer::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        if (ctx_->vk().device_wait_idle) {
            ctx_->vk().device_wait_idle(ctx_->device());
        }
        destroy_pipelines();
        destroy_resolution_images();

        ctx_->destroy_image(transmittance_img_);
        ctx_->destroy_image(multiscatter_img_);
        ctx_->destroy_image(skyview_img_);
        ctx_->destroy_image(aerial_img_);
        ctx_->destroy_image(base_noise_img_);
        ctx_->destroy_image(detail_noise_img_);
        ctx_->destroy_image(weather_map_img_);
        ctx_->destroy_image(cloud_shadow_img_);

        for (FrameSlot& fs : slots_) {
            ctx_->destroy_buffer(fs.ubo_buf);
            fs = FrameSlot{};
        }

        auto ds = [&](VkSampler& s) {
            if (s != VK_NULL_HANDLE && ctx_->vk().destroy_sampler) {
                ctx_->vk().destroy_sampler(ctx_->device(), s, nullptr);
                s = VK_NULL_HANDLE;
            }
        };
        ds(clamp_sampler_);
        ds(skyview_sampler_);
        ds(repeat_sampler_);
    }

    ctx_ = nullptr;
    initialized_ = false;
    render_width_ = 0u;
    render_height_ = 0u;
    half_width_ = 0u;
    half_height_ = 0u;
    has_cached_atmo_params_ = false;
    noise_generated_ = false;
    force_reset_history_ = true;
    prev_clouds_on_ = false;
    stats_ = AtmosphereGpuStats{};
}

} // namespace stratum::render
