#include "stratum/render/renderer.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <vector>

namespace stratum::render {

namespace {

void pack_mat4_3x4(const Mat4& m, float out_rows[12]) noexcept {
    out_rows[0] = m.cols[0].x; out_rows[1] = m.cols[1].x; out_rows[2] = m.cols[2].x; out_rows[3] = m.cols[3].x;
    out_rows[4] = m.cols[0].y; out_rows[5] = m.cols[1].y; out_rows[6] = m.cols[2].y; out_rows[7] = m.cols[3].y;
    out_rows[8] = m.cols[0].z; out_rows[9] = m.cols[1].z; out_rows[10] = m.cols[2].z; out_rows[11] = m.cols[3].z;
}

float halton(uint32_t index, uint32_t base) noexcept {
    float f = 1.0f;
    float r = 0.0f;
    uint32_t i = index;
    while (i > 0u) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
        i /= base;
    }
    return r;
}

struct BloomDownPush {
    float inv_src_w = 0.0f;
    float inv_src_h = 0.0f;
    uint32_t dst_w = 1;
    uint32_t dst_h = 1;
    uint32_t is_first_pass = 0;
};

struct BloomUpPush {
    float inv_src_w = 0.0f;
    float inv_src_h = 0.0f;
    uint32_t dst_w = 1;
    uint32_t dst_h = 1;
    float filter_radius = 1.0f;
};

} // namespace

Renderer::~Renderer() {
    shutdown();
}

VkShaderModule Renderer::create_shader_module(const uint32_t* code, size_t size_bytes) {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = size_bytes;
    smci.pCode = code;

    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx_.vk().create_shader_module(ctx_.device(), &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

Status Renderer::init(const RendererConfig& config) {
    shutdown();

    if (config.width == 0 || config.height == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Renderer dimensions must be non-zero"));
    }
    if (!config.headless && config.window == nullptr) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Windowed renderer requires non-null PlatformWindow*"));
    }

    config_ = config;
    config_.shadow_map_size = std::max<uint32_t>(config_.shadow_map_size, 256u);

    rhi::VkContextConfig vcfg{};
    vcfg.app_name = "Stratum";
    vcfg.enable_validation = config_.enable_validation;
    vcfg.enable_surface = !config_.headless;
    vcfg.initial_slab_bytes = 4ULL * 1024ULL * 1024ULL;
    vcfg.slab_bytes = 16ULL * 1024ULL * 1024ULL;

    if (!config_.headless && config_.window) {
        vcfg.instance_extensions = config_.window->get_vulkan_instance_extensions();
    }

    if (auto st = ctx_.init_instance(vcfg); !st) {
        shutdown();
        return st;
    }

    if (!config_.headless && config_.window) {
        uint64_t surf_u64 = 0;
        if (!config_.window->create_vulkan_surface(ctx_.instance(), &surf_u64)) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "Failed to create Vulkan surface from PlatformWindow"));
        }
        surface_ = std::bit_cast<VkSurfaceKHR>(surf_u64);
    }

    if (auto st = ctx_.init_device(surface_); !st) {
        shutdown();
        return st;
    }

    max_tex_slots_ = ctx_.has_bindless_textures() ? kMaxBindlessTextures : kFallbackTextureSlots;
    next_bindless_slot_ = 4;

    // Samplers
    {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxAnisotropy = 1.0f;
        sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        if (ctx_.vk().create_sampler(ctx_.device(), &sci, nullptr, &linear_sampler_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create linear sampler"));
        }

        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        if (ctx_.vk().create_sampler(ctx_.device(), &sci, nullptr, &shadow_sampler_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create shadow sampler"));
        }

        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.maxLod = 16.0f;
        if (ctx_.vk().create_sampler(ctx_.device(), &sci, nullptr, &tex_sampler_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create texture sampler"));
        }

        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = 0.0f;
        if (ctx_.vk().create_sampler(ctx_.device(), &sci, nullptr, &depth_sampler_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create depth sampler"));
        }
    }

    if (auto st = create_default_textures(); !st) {
        shutdown();
        return st;
    }

    if (auto st = create_render_targets(config_.width, config_.height); !st) {
        shutdown();
        return st;
    }

    if (uses_nextgen_pbr() || config_.enable_bloom) {
        if (auto st = ensure_nextgen_targets(config_.width, config_.height); !st) {
            shutdown();
            return st;
        }
    }

    if (!config_.headless) {
        if (auto st = create_swapchain(config_.width, config_.height); !st) {
            shutdown();
            return st;
        }
    }

    if (auto st = ensure_mesh_buffers(64, 128, 16, 64); !st) {
        shutdown();
        return st;
    }

    if (auto st = create_pipelines(); !st) {
        shutdown();
        return st;
    }

    if (auto st = create_frame_resources(); !st) {
        shutdown();
        return st;
    }

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        if (auto st = rebuild_frame_graph(frames_[i], i); !st) {
            shutdown();
            return st;
        }
    }

    frame_index_ = 0;
    last_submitted_slot_ = 0;
    has_prev_frame_ = false;
    last_stats_ = FrameStats{};
    initialized_ = true;
    return {};
}

Status Renderer::create_default_textures() {
    auto make_1x1 = [&](rhi::GpuImage& out, VkFormat fmt, const uint8_t rgba[4]) -> Status {
        auto res = ctx_.create_image_ex(
            1, 1, 1, 1, fmt,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        if (!res) return std::unexpected(res.error());
        out = *res;
        return ctx_.upload_image_data(out, rgba, 4, false);
    };

    const uint8_t white[4] = {255, 255, 255, 255};
    const uint8_t flat_n[4] = {128, 128, 255, 255};
    const uint8_t def_orm[4] = {255, 255, 0, 255};
    const uint8_t black[4] = {0, 0, 0, 255};

    if (auto st = make_1x1(default_white_img_, VK_FORMAT_R8G8B8A8_SRGB, white); !st) return st;
    if (auto st = make_1x1(default_normal_img_, VK_FORMAT_R8G8B8A8_UNORM, flat_n); !st) return st;
    if (auto st = make_1x1(default_orm_img_, VK_FORMAT_R8G8B8A8_UNORM, def_orm); !st) return st;
    if (auto st = make_1x1(default_black_img_, VK_FORMAT_R8G8B8A8_SRGB, black); !st) return st;
    return {};
}

void Renderer::destroy_textures() noexcept {
    for (BindlessTextureSlot& slot : bindless_slots_) {
        if (slot.occupied) {
            ctx_.destroy_image(slot.image);
            slot.occupied = false;
            slot.asset_id = 0;
        }
    }
    bindless_slots_.clear();
    free_bindless_slots_.clear();
    asset_to_bindless_slot_.clear();
    next_bindless_slot_ = 4;

    ctx_.destroy_image(default_black_img_);
    ctx_.destroy_image(default_orm_img_);
    ctx_.destroy_image(default_normal_img_);
    ctx_.destroy_image(default_white_img_);
}

Status Renderer::create_render_targets(uint32_t width, uint32_t height) {
    destroy_render_targets();

    auto shadow_res = ctx_.create_image(
        config_.shadow_map_size, config_.shadow_map_size,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    if (!shadow_res) return std::unexpected(shadow_res.error());
    shadow_img_ = *shadow_res;

    auto hdr_res = ctx_.create_image(
        width, height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    if (!hdr_res) return std::unexpected(hdr_res.error());
    hdr_img_ = *hdr_res;

    auto depth_res = ctx_.create_image(
        width, height,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    if (!depth_res) return std::unexpected(depth_res.error());
    depth_img_ = *depth_res;

    auto ldr_res = ctx_.create_image(
        width, height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    if (!ldr_res) return std::unexpected(ldr_res.error());
    ldr_img_ = *ldr_res;

    shadow_state_ = RenderGraph::RGImageState{};
    hdr_state_ = RenderGraph::RGImageState{};
    depth_state_ = RenderGraph::RGImageState{};
    ldr_state_ = RenderGraph::RGImageState{};
    return {};
}

void Renderer::destroy_render_targets() noexcept {
    destroy_nextgen_targets();
    ctx_.destroy_image(ldr_img_);
    ctx_.destroy_image(depth_img_);
    ctx_.destroy_image(hdr_img_);
    ctx_.destroy_image(shadow_img_);
}

Status Renderer::ensure_nextgen_targets(uint32_t width, uint32_t height) {
    if (nextgen_targets_ready_ &&
        velocity_img_.width == width && velocity_img_.height == height) {
        return {};
    }
    destroy_nextgen_targets();

    auto vel_res = ctx_.create_image(
        width, height,
        VK_FORMAT_R16G16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    if (!vel_res) return std::unexpected(vel_res.error());
    velocity_img_ = *vel_res;

    auto nr_res = ctx_.create_image(
        width, height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    if (!nr_res) return std::unexpected(nr_res.error());
    normal_roughness_img_ = *nr_res;

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        auto taa_res = ctx_.create_image(
            width, height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        if (!taa_res) {
            destroy_nextgen_targets();
            return std::unexpected(taa_res.error());
        }
        taa_history_imgs_[i] = *taa_res;

        auto gi_res = ctx_.create_image_ex(
            32, 8, 32, 1,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_3D);
        if (!gi_res) {
            destroy_nextgen_targets();
            return std::unexpected(gi_res.error());
        }
        gi_probe_imgs_[i] = *gi_res;
    }

    // Initialize gi_probe_imgs_ & taa_history_imgs_ to SHADER_READ_ONLY_OPTIMAL
    Status st = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier2 bars[kMaxFramesInFlight * 2]{};
        for (uint32_t i = 0; i < kMaxFramesInFlight * 2; ++i) {
            bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            bars[i].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            bars[i].srcAccessMask = VK_ACCESS_2_NONE;
            bars[i].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bars[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bars[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            bars[i * 2 + 0].image = gi_probe_imgs_[i].image;
            bars[i * 2 + 1].image = taa_history_imgs_[i].image;
        }
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = kMaxFramesInFlight * 2;
        dep.pImageMemoryBarriers = bars;
        ctx_.vk().cmd_pipeline_barrier2(cmd, &dep);
    });
    if (!st) {
        destroy_nextgen_targets();
        return st;
    }

    velocity_state_ = RenderGraph::RGImageState{};
    normal_roughness_state_ = RenderGraph::RGImageState{};
    const RenderGraph::RGImageState init_ro{
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    };
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        gi_probe_imgs_[i].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        taa_history_imgs_[i].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        gi_probe_states_[i] = init_ro;
        taa_history_states_[i] = init_ro;
    }
    nextgen_targets_ready_ = true;
    return {};
}

void Renderer::destroy_nextgen_targets() noexcept {
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        ctx_.destroy_image(gi_probe_imgs_[i]);
        ctx_.destroy_image(taa_history_imgs_[i]);
        gi_probe_states_[i] = RenderGraph::RGImageState{};
        taa_history_states_[i] = RenderGraph::RGImageState{};
    }
    ctx_.destroy_image(normal_roughness_img_);
    ctx_.destroy_image(velocity_img_);
    velocity_state_ = RenderGraph::RGImageState{};
    normal_roughness_state_ = RenderGraph::RGImageState{};
    nextgen_targets_ready_ = false;
}

Status Renderer::create_swapchain(uint32_t width, uint32_t height) {
    destroy_swapchain();

    const auto& vk = ctx_.vk();
    VkSurfaceCapabilitiesKHR caps{};
    if (vk.get_physical_device_surface_capabilities_khr(ctx_.physical_device(), surface_, &caps) != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to query surface capabilities"));
    }

    uint32_t fmt_count = 0;
    vk.get_physical_device_surface_formats_khr(ctx_.physical_device(), surface_, &fmt_count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(fmt_count);
    if (fmt_count > 0) {
        vk.get_physical_device_surface_formats_khr(ctx_.physical_device(), surface_, &fmt_count, formats.data());
    }
    if (formats.empty()) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "No surface formats available"));
    }

    VkSurfaceFormatKHR chosen = formats[0];
    for (const VkSurfaceFormatKHR& sf : formats) {
        if ((sf.format == VK_FORMAT_B8G8R8A8_UNORM || sf.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            sf.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen = sf;
            break;
        }
    }

    uint32_t pm_count = 0;
    vk.get_physical_device_surface_present_modes_khr(ctx_.physical_device(), surface_, &pm_count, nullptr);
    std::vector<VkPresentModeKHR> pms(pm_count);
    if (pm_count > 0) {
        vk.get_physical_device_surface_present_modes_khr(ctx_.physical_device(), surface_, &pm_count, pms.data());
    }

    VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
    for (VkPresentModeKHR pm : pms) {
        if (pm == VK_PRESENT_MODE_MAILBOX_KHR) {
            present_mode = pm;
            break;
        }
        if (pm == VK_PRESENT_MODE_IMMEDIATE_KHR) {
            present_mode = pm;
        }
    }

    VkExtent2D extent{width, height};
    if (caps.currentExtent.width != UINT32_MAX) {
        extent = caps.currentExtent;
    } else {
        extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }

    uint32_t img_count = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && img_count > caps.maxImageCount) {
        img_count = caps.maxImageCount;
    }

    VkSwapchainCreateInfoKHR sci{};
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = surface_;
    sci.minImageCount = img_count;
    sci.imageFormat = chosen.format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = present_mode;
    sci.clipped = VK_TRUE;

    if (vk.create_swapchain_khr(ctx_.device(), &sci, nullptr, &swapchain_) != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateSwapchainKHR failed"));
    }

    swapchain_format_ = chosen.format;
    swapchain_extent_ = extent;

    uint32_t sw_count = 0;
    vk.get_swapchain_images_khr(ctx_.device(), swapchain_, &sw_count, nullptr);
    swapchain_images_.resize(sw_count);
    vk.get_swapchain_images_khr(ctx_.device(), swapchain_, &sw_count, swapchain_images_.data());
    swapchain_layouts_.assign(sw_count, VK_IMAGE_LAYOUT_UNDEFINED);
    swapchain_views_.resize(sw_count, VK_NULL_HANDLE);

    for (uint32_t i = 0; i < sw_count; ++i) {
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = swapchain_images_[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = swapchain_format_;
        ivci.components = VkComponentMapping{
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY
        };
        ivci.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vk.create_image_view(ctx_.device(), &ivci, nullptr, &swapchain_views_[i]) != VK_SUCCESS) {
            destroy_swapchain();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create swapchain image view"));
        }
    }

    return {};
}

void Renderer::destroy_swapchain() noexcept {
    if (!ctx_.is_initialized()) {
        swapchain_views_.clear();
        swapchain_images_.clear();
        swapchain_layouts_.clear();
        swapchain_ = VK_NULL_HANDLE;
        return;
    }
    const auto& vk = ctx_.vk();
    for (VkImageView v : swapchain_views_) {
        if (v != VK_NULL_HANDLE && vk.destroy_image_view) {
            vk.destroy_image_view(ctx_.device(), v, nullptr);
        }
    }
    swapchain_views_.clear();
    swapchain_images_.clear();
    swapchain_layouts_.clear();

    if (swapchain_ != VK_NULL_HANDLE && vk.destroy_swapchain_khr) {
        vk.destroy_swapchain_khr(ctx_.device(), swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
}

Status Renderer::create_pipelines() {
    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();

    // Descriptor Pool
    const VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ctx_.has_bindless_textures() ? 1280u : 256u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = ctx_.has_bindless_textures()
        ? static_cast<VkDescriptorPoolCreateFlags>(VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT)
        : 0u;
    dpci.maxSets = 64;
    dpci.poolSizeCount = 4;
    dpci.pPoolSizes = pool_sizes;
    if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateDescriptorPool failed"));
    }

    auto make_set_layout = [&](const VkDescriptorSetLayoutBinding* bindings, uint32_t count,
                               VkDescriptorSetLayout& out_layout) -> Status {
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = count;
        dslci.pBindings = bindings;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &out_layout) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateDescriptorSetLayout failed"));
        }
        return {};
    };

    // 1. Cull Set Layout (bindings 0..8)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 9, cull_set_layout_); !st) return st;
    }

    // 2. Meshlet Cull Set Layout (bindings 0..10)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 11, meshlet_cull_set_layout_); !st) return st;
    }

    // 3. Shadow Set Layout (bindings 0..2)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 3, shadow_set_layout_); !st) return st;
    }

    // 4. Baseline PBR Set Layout (bindings 0..4)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 5, pbr_set_layout_); !st) return st;
    }

    // 5. Next-Gen PBR Set 0 Layout (bindings 0..6) & Bindless Set 1 Layout (binding 0)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 7, pbr_nextgen_set_layout_); !st) return st;

        VkDescriptorSetLayoutBinding bindless_b{};
        bindless_b.binding = 0;
        bindless_b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindless_b.descriptorCount = max_tex_slots_;
        bindless_b.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        const VkDescriptorBindingFlags bind_flags =
            VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{};
        bfci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bfci.bindingCount = 1;
        bfci.pBindingFlags = &bind_flags;

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.pNext = ctx_.has_bindless_textures() ? &bfci : nullptr;
        dslci.flags = ctx_.has_bindless_textures()
            ? static_cast<VkDescriptorSetLayoutCreateFlags>(VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT)
            : 0u;
        dslci.bindingCount = 1;
        dslci.pBindings = &bindless_b;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &bindless_set_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create bindless set layout"));
        }

        // Allocate shared bindless descriptor set and initialize reserved slots 0..3
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &bindless_set_layout_;
        if (vk.allocate_descriptor_sets(dev, &dsai, &bindless_tex_set_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to allocate bindless descriptor set"));
        }

        const VkDescriptorImageInfo def_infos[4] = {
            {tex_sampler_, default_white_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {tex_sampler_, default_normal_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {tex_sampler_, default_orm_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {tex_sampler_, default_black_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        };
        std::vector<VkDescriptorImageInfo> init_imgs;
        const uint32_t init_cnt = ctx_.has_bindless_textures() ? 4u : max_tex_slots_;
        init_imgs.reserve(init_cnt);
        for (uint32_t i = 0; i < init_cnt; ++i) {
            init_imgs.push_back(i < 4 ? def_infos[i] : def_infos[0]);
        }
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = bindless_tex_set_;
        w.dstBinding = 0;
        w.dstArrayElement = 0;
        w.descriptorCount = init_cnt;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = init_imgs.data();
        vk.update_descriptor_sets(dev, 1, &w, 0, nullptr);
    }

    // 6. GI Probe Set Layout (bindings 0..1)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 2, gi_set_layout_); !st) return st;
    }

    // 7. SSAO Set Layout (bindings 0..3) & SSAO Blur Set Layout (bindings 0..2)
    {
        const VkDescriptorSetLayoutBinding b_ssao[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b_ssao, 4, ssao_set_layout_); !st) return st;

        const VkDescriptorSetLayoutBinding b_blur[] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b_blur, 3, ssao_blur_set_layout_); !st) return st;
    }

    // 8. SSR Set Layout (bindings 0..5)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 6, ssr_set_layout_); !st) return st;
    }

    // 9. TAA Set Layout (bindings 0..5)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 6, taa_set_layout_); !st) return st;
    }

    // 10. Bloom Downsample (bindings 0..1) & Upsample (bindings 0..2)
    {
        const VkDescriptorSetLayoutBinding b_down[] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b_down, 2, bloom_down_set_layout_); !st) return st;

        const VkDescriptorSetLayoutBinding b_up[] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b_up, 3, bloom_up_set_layout_); !st) return st;
    }

    // 11. Tonemap Set Layout (bindings 0..4)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 5, tonemap_set_layout_); !st) return st;
    }

    auto make_pipe_layout = [&](const VkDescriptorSetLayout* dsls, uint32_t dsl_count,
                                const VkPushConstantRange* pcr, uint32_t pcr_count,
                                VkPipelineLayout& out_pl) -> Status {
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = dsl_count;
        plci.pSetLayouts = dsls;
        plci.pushConstantRangeCount = pcr_count;
        plci.pPushConstantRanges = pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &out_pl) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreatePipelineLayout failed"));
        }
        return {};
    };

    if (auto st = make_pipe_layout(&cull_set_layout_, 1, nullptr, 0, cull_pipe_layout_); !st) return st;
    if (auto st = make_pipe_layout(&meshlet_cull_set_layout_, 1, nullptr, 0, meshlet_cull_pipe_layout_); !st) return st;
    if (auto st = make_pipe_layout(&shadow_set_layout_, 1, nullptr, 0, shadow_pipe_layout_); !st) return st;
    if (auto st = make_pipe_layout(&pbr_set_layout_, 1, nullptr, 0, pbr_pipe_layout_); !st) return st;
    {
        const VkDescriptorSetLayout ng_dsls[2] = {pbr_nextgen_set_layout_, bindless_set_layout_};
        if (auto st = make_pipe_layout(ng_dsls, 2, nullptr, 0, pbr_nextgen_pipe_layout_); !st) return st;
    }
    if (auto st = make_pipe_layout(&gi_set_layout_, 1, nullptr, 0, gi_pipe_layout_); !st) return st;
    if (auto st = make_pipe_layout(&ssao_set_layout_, 1, nullptr, 0, ssao_pipe_layout_); !st) return st;
    if (auto st = make_pipe_layout(&ssao_blur_set_layout_, 1, nullptr, 0, ssao_blur_pipe_layout_); !st) return st;
    if (auto st = make_pipe_layout(&ssr_set_layout_, 1, nullptr, 0, ssr_pipe_layout_); !st) return st;
    if (auto st = make_pipe_layout(&taa_set_layout_, 1, nullptr, 0, taa_pipe_layout_); !st) return st;
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BloomDownPush)};
        if (auto st = make_pipe_layout(&bloom_down_set_layout_, 1, &pcr, 1, bloom_down_pipe_layout_); !st) return st;
    }
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BloomUpPush)};
        if (auto st = make_pipe_layout(&bloom_up_set_layout_, 1, &pcr, 1, bloom_up_pipe_layout_); !st) return st;
    }
    if (auto st = make_pipe_layout(&tonemap_set_layout_, 1, nullptr, 0, tonemap_pipe_layout_); !st) return st;

    // Shader modules
    VkShaderModule cull_mod = create_shader_module(shaders::cull_comp_spv, shaders::cull_comp_spv_size);
    VkShaderModule meshlet_cull_mod = create_shader_module(shaders::meshlet_cull_comp_spv, shaders::meshlet_cull_comp_spv_size);
    VkShaderModule shadow_vert_mod = create_shader_module(shaders::shadow_vert_spv, shaders::shadow_vert_spv_size);
    VkShaderModule pbr_vert_mod = create_shader_module(shaders::pbr_vert_spv, shaders::pbr_vert_spv_size);
    VkShaderModule pbr_frag_mod = create_shader_module(shaders::pbr_frag_spv, shaders::pbr_frag_spv_size);
    VkShaderModule pbr_ng_vert_mod = create_shader_module(shaders::pbr_nextgen_vert_spv, shaders::pbr_nextgen_vert_spv_size);
    VkShaderModule pbr_ng_frag_mod = ctx_.has_bindless_textures()
        ? create_shader_module(shaders::pbr_nextgen_frag_spv, shaders::pbr_nextgen_frag_spv_size)
        : create_shader_module(shaders::pbr_nextgen_fallback_frag_spv, shaders::pbr_nextgen_fallback_frag_spv_size);
    VkShaderModule gi_mod = create_shader_module(shaders::gi_probe_comp_spv, shaders::gi_probe_comp_spv_size);
    VkShaderModule ssr_mod = create_shader_module(shaders::ssr_comp_spv, shaders::ssr_comp_spv_size);
    VkShaderModule ssao_mod = create_shader_module(shaders::ssao_comp_spv, shaders::ssao_comp_spv_size);
    VkShaderModule ssao_blur_mod = create_shader_module(shaders::ssao_blur_comp_spv, shaders::ssao_blur_comp_spv_size);
    VkShaderModule bloom_down_mod = create_shader_module(shaders::bloom_downsample_comp_spv, shaders::bloom_downsample_comp_spv_size);
    VkShaderModule bloom_up_mod = create_shader_module(shaders::bloom_upsample_comp_spv, shaders::bloom_upsample_comp_spv_size);
    VkShaderModule taa_mod = create_shader_module(shaders::taa_comp_spv, shaders::taa_comp_spv_size);
    VkShaderModule tonemap_mod = create_shader_module(shaders::tonemap_comp_spv, shaders::tonemap_comp_spv_size);

    auto cleanup_mods = [&]() {
        const VkShaderModule mods[] = {
            cull_mod, meshlet_cull_mod, shadow_vert_mod, pbr_vert_mod, pbr_frag_mod,
            pbr_ng_vert_mod, pbr_ng_frag_mod, gi_mod, ssr_mod, ssao_mod, ssao_blur_mod,
            bloom_down_mod, bloom_up_mod, taa_mod, tonemap_mod
        };
        for (VkShaderModule m : mods) {
            if (m) vk.destroy_shader_module(dev, m, nullptr);
        }
    };

    if (!cull_mod || !meshlet_cull_mod || !shadow_vert_mod || !pbr_vert_mod || !pbr_frag_mod ||
        !pbr_ng_vert_mod || !pbr_ng_frag_mod || !gi_mod || !ssr_mod || !ssao_mod || !ssao_blur_mod ||
        !bloom_down_mod || !bloom_up_mod || !taa_mod || !tonemap_mod) {
        cleanup_mods();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create VkShaderModule"));
    }

    auto make_compute_pipe = [&](VkShaderModule mod, VkPipelineLayout pl, VkPipeline& out_p) -> Status {
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        if (vk.create_compute_pipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &out_p) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create compute pipeline"));
        }
        return {};
    };

    if (auto st = make_compute_pipe(cull_mod, cull_pipe_layout_, cull_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(meshlet_cull_mod, meshlet_cull_pipe_layout_, meshlet_cull_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(gi_mod, gi_pipe_layout_, gi_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(ssr_mod, ssr_pipe_layout_, ssr_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(ssao_mod, ssao_pipe_layout_, ssao_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(ssao_blur_mod, ssao_blur_pipe_layout_, ssao_blur_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(bloom_down_mod, bloom_down_pipe_layout_, bloom_down_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(bloom_up_mod, bloom_up_pipe_layout_, bloom_up_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(taa_mod, taa_pipe_layout_, taa_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(tonemap_mod, tonemap_pipe_layout_, tonemap_pipeline_); !st) { cleanup_mods(); return st; }

    // Common PackedVertex binding (24-byte stride)
    const VkVertexInputBindingDescription vbind{0, sizeof(assets::PackedVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription shadow_attrs[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
    };
    const VkVertexInputAttributeDescription pbr_attrs[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32_UINT, 12},
        {2, 0, VK_FORMAT_R32_UINT, 16},
        {3, 0, VK_FORMAT_R32_UINT, 20},
    };

    VkPipelineInputAssemblyStateCreateInfo iasci{};
    iasci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    iasci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vsci.viewportCount = 1;
    vsci.scissorCount = 1;

    VkPipelineMultisampleStateCreateInfo msci{};
    msci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo dssci{};
    dssci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    dssci.depthTestEnable = VK_TRUE;
    dssci.depthWriteEnable = VK_TRUE;
    dssci.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    // Shadow Graphics Pipeline
    {
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = shadow_vert_mod;
        stage.pName = "main";

        VkPipelineVertexInputStateCreateInfo visci{};
        visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        visci.vertexBindingDescriptionCount = 1;
        visci.pVertexBindingDescriptions = &vbind;
        visci.vertexAttributeDescriptionCount = 1;
        visci.pVertexAttributeDescriptions = shadow_attrs;

        VkPipelineRasterizationStateCreateInfo rsci{};
        rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rsci.polygonMode = VK_POLYGON_MODE_FILL;
        rsci.cullMode = VK_CULL_MODE_BACK_BIT;
        rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rsci.depthBiasEnable = VK_TRUE;
        rsci.lineWidth = 1.0f;

        VkPipelineColorBlendStateCreateInfo cbsci{};
        cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbsci.attachmentCount = 0;

        const VkDynamicState dyn_states[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_DEPTH_BIAS
        };
        VkPipelineDynamicStateCreateInfo dsci{};
        dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dsci.dynamicStateCount = 3;
        dsci.pDynamicStates = dyn_states;

        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 0;
        prci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 1;
        gpci.pStages = &stage;
        gpci.pVertexInputState = &visci;
        gpci.pInputAssemblyState = &iasci;
        gpci.pViewportState = &vsci;
        gpci.pRasterizationState = &rsci;
        gpci.pMultisampleState = &msci;
        gpci.pDepthStencilState = &dssci;
        gpci.pColorBlendState = &cbsci;
        gpci.pDynamicState = &dsci;
        gpci.layout = shadow_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &shadow_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create shadow graphics pipeline"));
        }
    }

    // Baseline PBR Graphics Pipeline (1 color attachment)
    {
        const VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, pbr_vert_mod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, pbr_frag_mod, "main", nullptr},
        };

        VkPipelineVertexInputStateCreateInfo visci{};
        visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        visci.vertexBindingDescriptionCount = 1;
        visci.pVertexBindingDescriptions = &vbind;
        visci.vertexAttributeDescriptionCount = 4;
        visci.pVertexAttributeDescriptions = pbr_attrs;

        VkPipelineRasterizationStateCreateInfo rsci{};
        rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rsci.polygonMode = VK_POLYGON_MODE_FILL;
        rsci.cullMode = VK_CULL_MODE_BACK_BIT;
        rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rsci.lineWidth = 1.0f;

        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = VK_FALSE;
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo cbsci{};
        cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbsci.attachmentCount = 1;
        cbsci.pAttachments = &cba;

        const VkDynamicState dyn_states[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR
        };
        VkPipelineDynamicStateCreateInfo dsci{};
        dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dsci.dynamicStateCount = 2;
        dsci.pDynamicStates = dyn_states;

        const VkFormat color_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 1;
        prci.pColorAttachmentFormats = &color_fmt;
        prci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 2;
        gpci.pStages = stages;
        gpci.pVertexInputState = &visci;
        gpci.pInputAssemblyState = &iasci;
        gpci.pViewportState = &vsci;
        gpci.pRasterizationState = &rsci;
        gpci.pMultisampleState = &msci;
        gpci.pDepthStencilState = &dssci;
        gpci.pColorBlendState = &cbsci;
        gpci.pDynamicState = &dsci;
        gpci.layout = pbr_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pbr_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create PBR graphics pipeline"));
        }
    }

    // Next-Gen PBR Graphics Pipeline (3 color attachments: HDR, Velocity, Normal/Roughness)
    {
        const VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, pbr_ng_vert_mod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, pbr_ng_frag_mod, "main", nullptr},
        };

        VkPipelineVertexInputStateCreateInfo visci{};
        visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        visci.vertexBindingDescriptionCount = 1;
        visci.pVertexBindingDescriptions = &vbind;
        visci.vertexAttributeDescriptionCount = 4;
        visci.pVertexAttributeDescriptions = pbr_attrs;

        VkPipelineRasterizationStateCreateInfo rsci{};
        rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rsci.polygonMode = VK_POLYGON_MODE_FILL;
        rsci.cullMode = VK_CULL_MODE_BACK_BIT;
        rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rsci.lineWidth = 1.0f;

        VkPipelineColorBlendAttachmentState cbas[3]{};
        for (int i = 0; i < 3; ++i) {
            cbas[i].blendEnable = VK_FALSE;
            cbas[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                     VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        }

        VkPipelineColorBlendStateCreateInfo cbsci{};
        cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbsci.attachmentCount = 3;
        cbsci.pAttachments = cbas;

        const VkDynamicState dyn_states[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR
        };
        VkPipelineDynamicStateCreateInfo dsci{};
        dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dsci.dynamicStateCount = 2;
        dsci.pDynamicStates = dyn_states;

        const VkFormat color_fmts[3] = {
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R16G16_SFLOAT,
            VK_FORMAT_R16G16B16A16_SFLOAT,
        };
        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 3;
        prci.pColorAttachmentFormats = color_fmts;
        prci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 2;
        gpci.pStages = stages;
        gpci.pVertexInputState = &visci;
        gpci.pInputAssemblyState = &iasci;
        gpci.pViewportState = &vsci;
        gpci.pRasterizationState = &rsci;
        gpci.pMultisampleState = &msci;
        gpci.pDepthStencilState = &dssci;
        gpci.pColorBlendState = &cbsci;
        gpci.pDynamicState = &dsci;
        gpci.layout = pbr_nextgen_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pbr_nextgen_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create Next-Gen PBR graphics pipeline"));
        }
    }

    cleanup_mods();
    return {};
}

void Renderer::destroy_pipelines() noexcept {
    if (!ctx_.is_initialized()) {
        return;
    }
    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();

    auto destroy_pipe = [&](VkPipeline& p) {
        if (p != VK_NULL_HANDLE && vk.destroy_pipeline) {
            vk.destroy_pipeline(dev, p, nullptr);
            p = VK_NULL_HANDLE;
        }
    };
    auto destroy_pl = [&](VkPipelineLayout& pl) {
        if (pl != VK_NULL_HANDLE && vk.destroy_pipeline_layout) {
            vk.destroy_pipeline_layout(dev, pl, nullptr);
            pl = VK_NULL_HANDLE;
        }
    };
    auto destroy_dsl = [&](VkDescriptorSetLayout& dsl) {
        if (dsl != VK_NULL_HANDLE && vk.destroy_descriptor_set_layout) {
            vk.destroy_descriptor_set_layout(dev, dsl, nullptr);
            dsl = VK_NULL_HANDLE;
        }
    };

    destroy_pipe(cull_pipeline_);
    destroy_pipe(meshlet_cull_pipeline_);
    destroy_pipe(shadow_pipeline_);
    destroy_pipe(pbr_pipeline_);
    destroy_pipe(pbr_nextgen_pipeline_);
    destroy_pipe(gi_pipeline_);
    destroy_pipe(ssao_pipeline_);
    destroy_pipe(ssao_blur_pipeline_);
    destroy_pipe(ssr_pipeline_);
    destroy_pipe(taa_pipeline_);
    destroy_pipe(bloom_down_pipeline_);
    destroy_pipe(bloom_up_pipeline_);
    destroy_pipe(tonemap_pipeline_);

    destroy_pl(cull_pipe_layout_);
    destroy_pl(meshlet_cull_pipe_layout_);
    destroy_pl(shadow_pipe_layout_);
    destroy_pl(pbr_pipe_layout_);
    destroy_pl(pbr_nextgen_pipe_layout_);
    destroy_pl(gi_pipe_layout_);
    destroy_pl(ssao_pipe_layout_);
    destroy_pl(ssao_blur_pipe_layout_);
    destroy_pl(ssr_pipe_layout_);
    destroy_pl(taa_pipe_layout_);
    destroy_pl(bloom_down_pipe_layout_);
    destroy_pl(bloom_up_pipe_layout_);
    destroy_pl(tonemap_pipe_layout_);

    destroy_dsl(cull_set_layout_);
    destroy_dsl(meshlet_cull_set_layout_);
    destroy_dsl(shadow_set_layout_);
    destroy_dsl(pbr_set_layout_);
    destroy_dsl(pbr_nextgen_set_layout_);
    destroy_dsl(bindless_set_layout_);
    destroy_dsl(gi_set_layout_);
    destroy_dsl(ssao_set_layout_);
    destroy_dsl(ssao_blur_set_layout_);
    destroy_dsl(ssr_set_layout_);
    destroy_dsl(taa_set_layout_);
    destroy_dsl(bloom_down_set_layout_);
    destroy_dsl(bloom_up_set_layout_);
    destroy_dsl(tonemap_set_layout_);

    bindless_tex_set_ = VK_NULL_HANDLE;

    if (desc_pool_ != VK_NULL_HANDLE && vk.destroy_descriptor_pool) {
        vk.destroy_descriptor_pool(dev, desc_pool_, nullptr);
        desc_pool_ = VK_NULL_HANDLE;
    }
}

Status Renderer::create_frame_resources() {
    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        FrameResources& fr = frames_[i];
        fr.slot_index = i;

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = ctx_.graphics_queue_family();
        if (vk.create_command_pool(dev, &cpci, nullptr, &fr.cmd_pool) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateCommandPool failed"));
        }

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = fr.cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vk.allocate_command_buffers(dev, &cbai, &fr.cmd) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkAllocateCommandBuffers failed"));
        }

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (vk.create_fence(dev, &fci, nullptr, &fr.in_flight_fence) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateFence failed"));
        }

        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        if (vk.create_semaphore(dev, &sci, nullptr, &fr.image_available_sem) != VK_SUCCESS ||
            vk.create_semaphore(dev, &sci, nullptr, &fr.render_finished_sem) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateSemaphore failed"));
        }

        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 16;
        if (vk.create_query_pool(dev, &qpci, nullptr, &fr.timestamp_pool) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateQueryPool failed"));
        }

        auto ubo_res = ctx_.create_buffer(
            sizeof(GpuSceneUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ubo_res) return std::unexpected(ubo_res.error());
        fr.ubo_buf = *ubo_res;

        // 32 bytes: [0]=main_count, [1]=shadow_count, [2..4]=lod0..2 counts
        auto cnt_res = ctx_.create_buffer(
            32,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!cnt_res) return std::unexpected(cnt_res.error());
        fr.count_buf = *cnt_res;

        auto rb_res = ctx_.create_buffer(
            32,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!rb_res) return std::unexpected(rb_res.error());
        fr.count_readback_buf = *rb_res;

        fr.skinned_desc_capacity = 64;
        auto sk_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(fr.skinned_desc_capacity) * sizeof(GpuMeshDesc),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!sk_res) return std::unexpected(sk_res.error());
        fr.skinned_desc_staging_buf = *sk_res;

        const VkDescriptorSetLayout layouts[20] = {
            cull_set_layout_,
            meshlet_cull_set_layout_,
            shadow_set_layout_,
            pbr_set_layout_,
            pbr_nextgen_set_layout_,
            gi_set_layout_,
            ssao_set_layout_,
            ssao_blur_set_layout_,
            ssr_set_layout_,
            taa_set_layout_,
            bloom_down_set_layout_,
            bloom_down_set_layout_,
            bloom_down_set_layout_,
            bloom_down_set_layout_,
            bloom_down_set_layout_,
            bloom_up_set_layout_,
            bloom_up_set_layout_,
            bloom_up_set_layout_,
            bloom_up_set_layout_,
            tonemap_set_layout_,
        };
        VkDescriptorSet sets[20]{};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 20;
        dsai.pSetLayouts = layouts;
        if (vk.allocate_descriptor_sets(dev, &dsai, sets) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkAllocateDescriptorSets failed"));
        }
        fr.cull_set = sets[0];
        fr.meshlet_cull_set = sets[1];
        fr.shadow_set = sets[2];
        fr.pbr_set = sets[3];
        fr.pbr_nextgen_set = sets[4];
        fr.gi_set = sets[5];
        fr.ssao_set = sets[6];
        fr.ssao_blur_set = sets[7];
        fr.ssr_set = sets[8];
        fr.taa_set = sets[9];
        for (uint32_t m = 0; m < kBloomMips; ++m) fr.bloom_down_sets[m] = sets[10 + m];
        for (uint32_t m = 0; m < kBloomMips - 1; ++m) fr.bloom_up_sets[m] = sets[15 + m];
        fr.tonemap_set = sets[19];

        if (auto st = ensure_frame_capacity(fr, 64, 64, 64); !st) {
            return st;
        }
    }
    return {};
}

void Renderer::destroy_frame_resources() noexcept {
    if (!ctx_.is_initialized()) {
        return;
    }
    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();

    for (FrameResources& fr : frames_) {
        fr.graph.reset(&ctx_);
        ctx_.destroy_buffer(fr.ubo_buf);
        ctx_.destroy_buffer(fr.instance_buf);
        ctx_.destroy_buffer(fr.prev_instance_buf);
        ctx_.destroy_buffer(fr.material_buf);
        ctx_.destroy_buffer(fr.main_indirect_buf);
        ctx_.destroy_buffer(fr.main_visible_buf);
        ctx_.destroy_buffer(fr.shadow_indirect_buf);
        ctx_.destroy_buffer(fr.shadow_visible_buf);
        ctx_.destroy_buffer(fr.count_buf);
        ctx_.destroy_buffer(fr.count_readback_buf);
        ctx_.destroy_buffer(fr.skinned_desc_staging_buf);

        if (fr.timestamp_pool != VK_NULL_HANDLE && vk.destroy_query_pool) {
            vk.destroy_query_pool(dev, fr.timestamp_pool, nullptr);
            fr.timestamp_pool = VK_NULL_HANDLE;
        }
        if (fr.image_available_sem != VK_NULL_HANDLE && vk.destroy_semaphore) {
            vk.destroy_semaphore(dev, fr.image_available_sem, nullptr);
            fr.image_available_sem = VK_NULL_HANDLE;
        }
        if (fr.render_finished_sem != VK_NULL_HANDLE && vk.destroy_semaphore) {
            vk.destroy_semaphore(dev, fr.render_finished_sem, nullptr);
            fr.render_finished_sem = VK_NULL_HANDLE;
        }
        if (fr.in_flight_fence != VK_NULL_HANDLE && vk.destroy_fence) {
            vk.destroy_fence(dev, fr.in_flight_fence, nullptr);
            fr.in_flight_fence = VK_NULL_HANDLE;
        }
        if (fr.cmd_pool != VK_NULL_HANDLE && vk.destroy_command_pool) {
            vk.destroy_command_pool(dev, fr.cmd_pool, nullptr);
            fr.cmd_pool = VK_NULL_HANDLE;
        }
        fr.cmd = VK_NULL_HANDLE;
        fr.query_submitted = false;
        fr.submitted_instances = 0;
        fr.submitted_nextgen_mask = 0;
        fr.instance_capacity = 0;
        fr.material_capacity = 0;
        fr.draw_cmd_capacity = 0;
        fr.skinned_desc_capacity = 0;
        fr.graph_signature = 0;
        fr.cull_set = VK_NULL_HANDLE;
        fr.meshlet_cull_set = VK_NULL_HANDLE;
        fr.shadow_set = VK_NULL_HANDLE;
        fr.pbr_set = VK_NULL_HANDLE;
        fr.pbr_nextgen_set = VK_NULL_HANDLE;
        fr.gi_set = VK_NULL_HANDLE;
        fr.ssao_set = VK_NULL_HANDLE;
        fr.ssao_blur_set = VK_NULL_HANDLE;
        fr.ssr_set = VK_NULL_HANDLE;
        fr.taa_set = VK_NULL_HANDLE;
        fr.bloom_down_sets.fill(VK_NULL_HANDLE);
        fr.bloom_up_sets.fill(VK_NULL_HANDLE);
        fr.tonemap_set = VK_NULL_HANDLE;
    }
}

Status Renderer::ensure_frame_capacity(FrameResources& fr,
                                       uint32_t min_instances,
                                       uint32_t min_materials,
                                       uint32_t min_draw_cmds) {
    const uint32_t req_inst = std::max<uint32_t>(min_instances, 64u);
    const uint32_t req_mat = std::max<uint32_t>(min_materials, 64u);
    const uint32_t req_draws = std::max<uint32_t>(min_draw_cmds, req_inst);
    bool changed = false;

    if (req_inst > fr.instance_capacity) {
        const uint32_t new_cap = std::max<uint32_t>(req_inst, fr.instance_capacity * 2u);
        ctx_.destroy_buffer(fr.instance_buf);
        ctx_.destroy_buffer(fr.prev_instance_buf);

        auto inst_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(GpuInstanceData),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!inst_res) return std::unexpected(inst_res.error());
        fr.instance_buf = *inst_res;

        auto prev_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(GpuPrevTransform),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!prev_res) return std::unexpected(prev_res.error());
        fr.prev_instance_buf = *prev_res;

        fr.instance_capacity = new_cap;
        changed = true;
    }

    if (req_draws > fr.draw_cmd_capacity) {
        const uint32_t new_cap = std::max<uint32_t>(req_draws, fr.draw_cmd_capacity * 2u);
        ctx_.destroy_buffer(fr.main_indirect_buf);
        ctx_.destroy_buffer(fr.main_visible_buf);
        ctx_.destroy_buffer(fr.shadow_indirect_buf);
        ctx_.destroy_buffer(fr.shadow_visible_buf);

        auto mind_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(VkDrawIndexedIndirectCommand),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!mind_res) return std::unexpected(mind_res.error());
        fr.main_indirect_buf = *mind_res;

        auto mvis_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!mvis_res) return std::unexpected(mvis_res.error());
        fr.main_visible_buf = *mvis_res;

        auto sind_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(VkDrawIndexedIndirectCommand),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!sind_res) return std::unexpected(sind_res.error());
        fr.shadow_indirect_buf = *sind_res;

        auto svis_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!svis_res) return std::unexpected(svis_res.error());
        fr.shadow_visible_buf = *svis_res;

        fr.draw_cmd_capacity = new_cap;
        changed = true;
    }

    if (req_mat > fr.material_capacity) {
        const uint32_t new_cap = std::max<uint32_t>(req_mat, fr.material_capacity * 2u);
        ctx_.destroy_buffer(fr.material_buf);
        auto mat_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(GpuMaterialData),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!mat_res) return std::unexpected(mat_res.error());
        fr.material_buf = *mat_res;
        fr.material_capacity = new_cap;
        changed = true;
    }

    if (changed) {
        write_frame_descriptors(fr);
        if (fr.graph_signature != 0) {
            fr.graph.set_imported_buffer(fr.rg_main_ind, fr.main_indirect_buf.buffer, fr.main_indirect_buf.size);
            fr.graph.set_imported_buffer(fr.rg_main_vis, fr.main_visible_buf.buffer, fr.main_visible_buf.size);
            fr.graph.set_imported_buffer(fr.rg_shadow_ind, fr.shadow_indirect_buf.buffer, fr.shadow_indirect_buf.size);
            fr.graph.set_imported_buffer(fr.rg_shadow_vis, fr.shadow_visible_buf.buffer, fr.shadow_visible_buf.size);
            write_frame_postprocess_descriptors(fr);
        }
    }
    return {};
}

void Renderer::write_frame_descriptors(FrameResources& fr) {
    const uint32_t slot = fr.slot_index;
    const VkDescriptorBufferInfo ubo_info{fr.ubo_buf.buffer, 0, sizeof(GpuSceneUniforms)};
    const VkDescriptorBufferInfo inst_info{fr.instance_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo prev_inst_info{fr.prev_instance_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mesh_info{mesh_desc_buf_.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo lod_info{mesh_lod_buf_.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo meshlet_info{meshlet_buf_.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mat_info{fr.material_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mind_info{fr.main_indirect_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mvis_info{fr.main_visible_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mcnt_info{fr.count_buf.buffer, 0, 4};
    const VkDescriptorBufferInfo allcnt_info{fr.count_buf.buffer, 0, 32};
    const VkDescriptorBufferInfo sind_info{fr.shadow_indirect_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo svis_info{fr.shadow_visible_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo scnt_info{fr.count_buf.buffer, 4, 4};

    const VkDescriptorImageInfo shadow_img_info{
        shadow_sampler_, shadow_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo hdr_img_info{
        linear_sampler_, hdr_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ldr_img_info{
        VK_NULL_HANDLE, ldr_img_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo black_img_info{
        linear_sampler_, default_black_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo white_img_info{
        linear_sampler_, default_white_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo gi_samp_info{
        linear_sampler_,
        gi_probe_imgs_[slot].is_valid() ? gi_probe_imgs_[slot].view : default_white_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    auto make_buf_write = [](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                             const VkDescriptorBufferInfo* info) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = type;
        w.pBufferInfo = info;
        return w;
    };
    auto make_img_write = [](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                             const VkDescriptorImageInfo* info) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = type;
        w.pImageInfo = info;
        return w;
    };

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(48);

    // Cull
    writes.push_back(make_buf_write(fr.cull_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_info));
    writes.push_back(make_buf_write(fr.cull_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_info));
    writes.push_back(make_buf_write(fr.cull_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mesh_info));
    writes.push_back(make_buf_write(fr.cull_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mind_info));
    writes.push_back(make_buf_write(fr.cull_set, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mvis_info));
    writes.push_back(make_buf_write(fr.cull_set, 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mcnt_info));
    writes.push_back(make_buf_write(fr.cull_set, 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &sind_info));
    writes.push_back(make_buf_write(fr.cull_set, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &svis_info));
    writes.push_back(make_buf_write(fr.cull_set, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &scnt_info));

    // Meshlet Cull
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_info));
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_info));
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mesh_info));
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mind_info));
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mvis_info));
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &allcnt_info));
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &sind_info));
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &svis_info));
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &scnt_info));
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &lod_info));
    writes.push_back(make_buf_write(fr.meshlet_cull_set, 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &meshlet_info));

    // Shadow
    writes.push_back(make_buf_write(fr.shadow_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_info));
    writes.push_back(make_buf_write(fr.shadow_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_info));
    writes.push_back(make_buf_write(fr.shadow_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &svis_info));

    // Baseline PBR
    writes.push_back(make_buf_write(fr.pbr_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_info));
    writes.push_back(make_buf_write(fr.pbr_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_info));
    writes.push_back(make_buf_write(fr.pbr_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mvis_info));
    writes.push_back(make_buf_write(fr.pbr_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mat_info));
    writes.push_back(make_img_write(fr.pbr_set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &shadow_img_info));

    // Next-Gen PBR
    writes.push_back(make_buf_write(fr.pbr_nextgen_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_info));
    writes.push_back(make_buf_write(fr.pbr_nextgen_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_info));
    writes.push_back(make_buf_write(fr.pbr_nextgen_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mvis_info));
    writes.push_back(make_buf_write(fr.pbr_nextgen_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mat_info));
    writes.push_back(make_img_write(fr.pbr_nextgen_set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &shadow_img_info));
    if (gi_probe_imgs_[slot].is_valid()) {
        writes.push_back(make_img_write(fr.pbr_nextgen_set, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &gi_samp_info));
    }
    writes.push_back(make_buf_write(fr.pbr_nextgen_set, 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &prev_inst_info));

    // Tonemap baseline defaults (only before post-process graph takes ownership)
    writes.push_back(make_buf_write(fr.tonemap_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_info));
    if (fr.graph_signature == 0) {
        writes.push_back(make_img_write(fr.tonemap_set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &hdr_img_info));
        writes.push_back(make_img_write(fr.tonemap_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ldr_img_info));
        writes.push_back(make_img_write(fr.tonemap_set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &black_img_info));
        writes.push_back(make_img_write(fr.tonemap_set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &white_img_info));
    }

    ctx_.vk().update_descriptor_sets(ctx_.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void Renderer::write_frame_postprocess_descriptors(FrameResources& fr) {
    const uint32_t slot = fr.slot_index;
    const uint32_t prev_slot = (slot + kMaxFramesInFlight - 1u) % kMaxFramesInFlight;
    const bool ssr_active = config_.enable_ssr || config_.enable_gi;
    const VkDescriptorBufferInfo ubo_info{fr.ubo_buf.buffer, 0, sizeof(GpuSceneUniforms)};

    std::vector<VkDescriptorImageInfo> img_infos;
    img_infos.reserve(128);
    struct PendingImgWrite {
        VkDescriptorSet set;
        uint32_t binding;
        VkDescriptorType type;
        size_t img_idx;
    };
    std::vector<PendingImgWrite> pending_img_writes;
    pending_img_writes.reserve(128);
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(128);

    auto add_buf = [&](VkDescriptorSet set, uint32_t binding) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &ubo_info;
        writes.push_back(w);
    };

    auto add_img = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                       VkSampler sampler, VkImageView view, VkImageLayout layout) {
        const size_t idx = img_infos.size();
        img_infos.push_back(VkDescriptorImageInfo{sampler, view, layout});
        pending_img_writes.push_back(PendingImgWrite{set, binding, type, idx});
    };

    if (gi_probe_imgs_[slot].is_valid()) {
        add_buf(fr.gi_set, 0);
        add_img(fr.gi_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                gi_probe_imgs_[slot].view, VK_IMAGE_LAYOUT_GENERAL);
        add_img(fr.pbr_nextgen_set, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                gi_probe_imgs_[slot].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    if (config_.enable_ssao) {
        VkImageView raw_v = fr.graph.get_image_view(fr.rg_ssao_raw);
        VkImageView blur_v = fr.graph.get_image_view(fr.rg_ssao_blur);
        add_buf(fr.ssao_set, 0);
        add_img(fr.ssao_set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth_sampler_,
                depth_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.ssao_set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                normal_roughness_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.ssao_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                raw_v, VK_IMAGE_LAYOUT_GENERAL);

        add_img(fr.ssao_blur_set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                raw_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.ssao_blur_set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth_sampler_,
                depth_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.ssao_blur_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                blur_v, VK_IMAGE_LAYOUT_GENERAL);
    }

    if (ssr_active) {
        VkImageView lit_v = fr.graph.get_image_view(fr.rg_hdr_lit);
        add_buf(fr.ssr_set, 0);
        add_img(fr.ssr_set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                hdr_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.ssr_set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth_sampler_,
                depth_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.ssr_set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                normal_roughness_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.ssr_set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                gi_probe_imgs_[slot].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.ssr_set, 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                lit_v, VK_IMAGE_LAYOUT_GENERAL);
    }

    const VkImageView hdr_after_ssr = ssr_active ? fr.graph.get_image_view(fr.rg_hdr_lit) : hdr_img_.view;
    if (config_.enable_taa) {
        VkImageView taa_v = fr.graph.get_image_view(fr.rg_taa_out);
        add_buf(fr.taa_set, 0);
        add_img(fr.taa_set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                hdr_after_ssr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.taa_set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                velocity_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.taa_set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                taa_history_imgs_[prev_slot].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.taa_set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth_sampler_,
                depth_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.taa_set, 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                taa_v, VK_IMAGE_LAYOUT_GENERAL);
    }

    const VkImageView hdr_final = config_.enable_taa ? fr.graph.get_image_view(fr.rg_taa_out) : hdr_after_ssr;
    if (config_.enable_bloom) {
        for (uint32_t m = 0; m < kBloomMips; ++m) {
            VkImageView src_v = (m == 0) ? hdr_final : fr.graph.get_image_view(fr.rg_bloom_down[m - 1]);
            VkImageView dst_v = fr.graph.get_image_view(fr.rg_bloom_down[m]);
            add_img(fr.bloom_down_sets[m], 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                    src_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(fr.bloom_down_sets[m], 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                    dst_v, VK_IMAGE_LAYOUT_GENERAL);
        }
        for (int32_t m = static_cast<int32_t>(kBloomMips) - 2; m >= 0; --m) {
            VkImageView low_v = (m == static_cast<int32_t>(kBloomMips) - 2)
                ? fr.graph.get_image_view(fr.rg_bloom_down[kBloomMips - 1])
                : fr.graph.get_image_view(fr.rg_bloom_up[m + 1]);
            VkImageView cur_v = fr.graph.get_image_view(fr.rg_bloom_down[m]);
            VkImageView dst_v = fr.graph.get_image_view(fr.rg_bloom_up[m]);
            add_img(fr.bloom_up_sets[m], 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                    low_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(fr.bloom_up_sets[m], 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                    cur_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(fr.bloom_up_sets[m], 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                    dst_v, VK_IMAGE_LAYOUT_GENERAL);
        }
    }

    // Tonemap final bindings
    add_buf(fr.tonemap_set, 0);
    add_img(fr.tonemap_set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
            hdr_final, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    add_img(fr.tonemap_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
            ldr_img_.view, VK_IMAGE_LAYOUT_GENERAL);
    add_img(fr.tonemap_set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
            config_.enable_bloom ? fr.graph.get_image_view(fr.rg_bloom_up[0]) : default_black_img_.view,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    add_img(fr.tonemap_set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
            config_.enable_ssao ? fr.graph.get_image_view(fr.rg_ssao_blur) : default_white_img_.view,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    for (const PendingImgWrite& pw : pending_img_writes) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = pw.set;
        w.dstBinding = pw.binding;
        w.descriptorCount = 1;
        w.descriptorType = pw.type;
        w.pImageInfo = &img_infos[pw.img_idx];
        writes.push_back(w);
    }

    ctx_.vk().update_descriptor_sets(ctx_.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

uint64_t Renderer::compute_graph_signature() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_combine(h, config_.width);
    h = hash_combine(h, config_.height);
    h = hash_combine(h, config_.shadow_map_size);
    const uint64_t flags =
        (config_.enable_bindless_textures ? 1ULL : 0ULL) |
        (config_.enable_meshlets ? 2ULL : 0ULL) |
        (config_.enable_gi ? 4ULL : 0ULL) |
        (config_.enable_ssr ? 8ULL : 0ULL) |
        (config_.enable_ssao ? 16ULL : 0ULL) |
        (config_.enable_bloom ? 32ULL : 0ULL) |
        (config_.enable_taa ? 64ULL : 0ULL);
    h = hash_combine(h, flags);
    return h;
}

Status Renderer::rebuild_frame_graph(FrameResources& fr, uint32_t slot) {
    const uint32_t prev_slot = (slot + kMaxFramesInFlight - 1u) % kMaxFramesInFlight;
    const auto& vk = ctx_.vk();
    const bool nextgen_pbr = uses_nextgen_pbr() && pbr_nextgen_pipeline_ != VK_NULL_HANDLE;
    const bool ssr_active = config_.enable_ssr || config_.enable_gi;

    if (nextgen_pbr || config_.enable_bloom) {
        if (auto st = ensure_nextgen_targets(config_.width, config_.height); !st) {
            return st;
        }
    }

    fr.graph.reset(&ctx_);

    fr.rg_shadow = fr.graph.import_image(
        "ShadowMap", shadow_img_.image, shadow_img_.view,
        shadow_img_.width, shadow_img_.height, shadow_img_.format,
        VK_IMAGE_ASPECT_DEPTH_BIT, shadow_state_.layout);
    fr.rg_hdr = fr.graph.import_image(
        "HdrColor", hdr_img_.image, hdr_img_.view,
        hdr_img_.width, hdr_img_.height, hdr_img_.format,
        VK_IMAGE_ASPECT_COLOR_BIT, hdr_state_.layout);
    fr.rg_depth = fr.graph.import_image(
        "MainDepth", depth_img_.image, depth_img_.view,
        depth_img_.width, depth_img_.height, depth_img_.format,
        VK_IMAGE_ASPECT_DEPTH_BIT, depth_state_.layout);
    fr.rg_ldr = fr.graph.import_image(
        "LdrOutput", ldr_img_.image, ldr_img_.view,
        ldr_img_.width, ldr_img_.height, ldr_img_.format,
        VK_IMAGE_ASPECT_COLOR_BIT, ldr_state_.layout);
    fr.graph.mark_output(fr.rg_ldr);

    if (nextgen_pbr) {
        fr.rg_velocity = fr.graph.import_image(
            "Velocity", velocity_img_.image, velocity_img_.view,
            velocity_img_.width, velocity_img_.height, velocity_img_.format,
            VK_IMAGE_ASPECT_COLOR_BIT, velocity_state_.layout);
        fr.rg_normal_roughness = fr.graph.import_image(
            "NormalRoughness", normal_roughness_img_.image, normal_roughness_img_.view,
            normal_roughness_img_.width, normal_roughness_img_.height, normal_roughness_img_.format,
            VK_IMAGE_ASPECT_COLOR_BIT, normal_roughness_state_.layout);
        fr.rg_gi_probes = fr.graph.import_image(
            "GiProbes", gi_probe_imgs_[slot].image, gi_probe_imgs_[slot].view,
            gi_probe_imgs_[slot].width, gi_probe_imgs_[slot].height, gi_probe_imgs_[slot].format,
            VK_IMAGE_ASPECT_COLOR_BIT, gi_probe_states_[slot].layout,
            1, VK_IMAGE_VIEW_TYPE_3D, gi_probe_imgs_[slot].depth);
        fr.rg_taa_history_read = fr.graph.import_image(
            "TaaHistoryRead", taa_history_imgs_[prev_slot].image, taa_history_imgs_[prev_slot].view,
            taa_history_imgs_[prev_slot].width, taa_history_imgs_[prev_slot].height, taa_history_imgs_[prev_slot].format,
            VK_IMAGE_ASPECT_COLOR_BIT, taa_history_states_[prev_slot].layout);
        fr.rg_taa_history_write = fr.graph.import_image(
            "TaaHistoryWrite", taa_history_imgs_[slot].image, taa_history_imgs_[slot].view,
            taa_history_imgs_[slot].width, taa_history_imgs_[slot].height, taa_history_imgs_[slot].format,
            VK_IMAGE_ASPECT_COLOR_BIT, taa_history_states_[slot].layout);
    }

    fr.rg_main_ind = fr.graph.import_buffer(
        "MainIndirect", fr.main_indirect_buf.buffer, fr.main_indirect_buf.size);
    fr.rg_main_vis = fr.graph.import_buffer(
        "MainVisible", fr.main_visible_buf.buffer, fr.main_visible_buf.size);
    fr.rg_shadow_ind = fr.graph.import_buffer(
        "ShadowIndirect", fr.shadow_indirect_buf.buffer, fr.shadow_indirect_buf.size);
    fr.rg_shadow_vis = fr.graph.import_buffer(
        "ShadowVisible", fr.shadow_visible_buf.buffer, fr.shadow_visible_buf.size);
    fr.rg_counts = fr.graph.import_buffer(
        "DrawCounts", fr.count_buf.buffer, fr.count_buf.size);

    const RGBufferHandle rg_main_ind = fr.rg_main_ind;
    const RGBufferHandle rg_main_vis = fr.rg_main_vis;
    const RGBufferHandle rg_shadow_ind = fr.rg_shadow_ind;
    const RGBufferHandle rg_shadow_vis = fr.rg_shadow_vis;
    const RGBufferHandle rg_counts = fr.rg_counts;

    // Transient images
    if (config_.enable_ssao) {
        const uint32_t hw = std::max(1u, (config_.width + 1u) / 2u);
        const uint32_t hh = std::max(1u, (config_.height + 1u) / 2u);
        RGImageDesc d{};
        d.name = "SsaoRaw";
        d.width = hw;
        d.height = hh;
        d.format = VK_FORMAT_R8_UNORM;
        d.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        fr.rg_ssao_raw = fr.graph.create_image(d);

        d.name = "SsaoBlur";
        fr.rg_ssao_blur = fr.graph.create_image(d);
    } else {
        fr.rg_ssao_raw = {};
        fr.rg_ssao_blur = {};
    }

    if (ssr_active) {
        RGImageDesc d{};
        d.name = "HdrLit";
        d.width = config_.width;
        d.height = config_.height;
        d.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        d.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        fr.rg_hdr_lit = fr.graph.create_image(d);
    } else {
        fr.rg_hdr_lit = {};
    }

    if (config_.enable_taa) {
        RGImageDesc d{};
        d.name = "TaaOut";
        d.width = config_.width;
        d.height = config_.height;
        d.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        d.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        fr.rg_taa_out = fr.graph.create_image(d);
    } else {
        fr.rg_taa_out = {};
    }

    if (config_.enable_bloom) {
        uint32_t bw = config_.width;
        uint32_t bh = config_.height;
        for (uint32_t m = 0; m < kBloomMips; ++m) {
            bw = std::max(1u, bw / 2u);
            bh = std::max(1u, bh / 2u);
            RGImageDesc d{};
            d.name = std::format("BloomDown{}", m);
            d.width = bw;
            d.height = bh;
            d.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            d.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            fr.rg_bloom_down[m] = fr.graph.create_image(d);
            if (m < kBloomMips - 1) {
                d.name = std::format("BloomUp{}", m);
                fr.rg_bloom_up[m] = fr.graph.create_image(d);
            }
        }
    } else {
        fr.rg_bloom_down.fill({});
        fr.rg_bloom_up.fill({});
    }

    // Pass 0: ClearCounts (20 bytes: main, shadow, lod0, lod1, lod2)
    fr.graph.add_transfer_pass(
        "ClearCounts",
        [&](RGPassBuilder& b) {
            b.write(rg_counts, RGUsage::TransferDst);
        },
        [&](VkCommandBuffer cmd, const RenderGraph&) {
            vk.cmd_fill_buffer(cmd, fr.count_buf.buffer, 0, 20, 0);
        });

    // Optional Pass: GI Probe Update
    if (config_.enable_gi && nextgen_pbr) {
        fr.graph.add_compute_pass(
            "GiProbe",
            [&](RGPassBuilder& b) {
                b.write(fr.rg_gi_probes, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 8);
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gi_pipeline_);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            gi_pipe_layout_, 0, 1, &fr.gi_set, 0, nullptr);
                vk.cmd_dispatch(cmd, 8, 2, 8);
                vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 9);
            });
    }

    // Pass 1: Cull / MeshletCull
    fr.graph.add_compute_pass(
        "Cull",
        [&](RGPassBuilder& b) {
            b.write(rg_counts, RGUsage::StorageWrite);
            b.write(rg_main_ind, RGUsage::StorageWrite);
            b.write(rg_main_vis, RGUsage::StorageWrite);
            b.write(rg_shadow_ind, RGUsage::StorageWrite);
            b.write(rg_shadow_vis, RGUsage::StorageWrite);
        },
        [&](VkCommandBuffer cmd, const RenderGraph&) {
            vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 0);
            const uint32_t inst_count = fr.submitted_instances;
            if (inst_count > 0) {
                if (config_.enable_meshlets && meshlet_cull_pipeline_ != VK_NULL_HANDLE) {
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, meshlet_cull_pipeline_);
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                meshlet_cull_pipe_layout_, 0, 1, &fr.meshlet_cull_set, 0, nullptr);
                } else {
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipeline_);
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                cull_pipe_layout_, 0, 1, &fr.cull_set, 0, nullptr);
                }
                const uint32_t groups = (inst_count + 63u) / 64u;
                vk.cmd_dispatch(cmd, groups, 1, 1);
            }
            vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 1);
        });

    // Pass 2: Shadow
    fr.graph.add_graphics_pass(
        "Shadow",
        [&](RGPassBuilder& b) {
            b.read(rg_shadow_ind, RGUsage::IndirectRead);
            b.read(rg_shadow_vis, RGUsage::StorageRead);
            b.read(rg_counts, RGUsage::IndirectRead);
            b.write(fr.rg_shadow, RGUsage::DepthAttachment);
        },
        [&](VkCommandBuffer cmd, const RenderGraph&) {
            vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 2);

            VkRenderingAttachmentInfo depth_att{};
            depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depth_att.imageView = shadow_img_.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depth_att.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};

            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = VkRect2D{{0, 0}, {shadow_img_.width, shadow_img_.height}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 0;
            ri.pDepthAttachment = &depth_att;

            vk.cmd_begin_rendering(cmd, &ri);
            if (fr.submitted_instances > 0) {
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline_);
                VkViewport vp{0.0f, 0.0f, static_cast<float>(shadow_img_.width),
                              static_cast<float>(shadow_img_.height), 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {shadow_img_.width, shadow_img_.height}};
                vk.cmd_set_viewport(cmd, 0, 1, &vp);
                vk.cmd_set_scissor(cmd, 0, 1, &sc);
                vk.cmd_set_depth_bias(cmd, 1.25f, 0.0f, 1.75f);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            shadow_pipe_layout_, 0, 1, &fr.shadow_set, 0, nullptr);
                const VkDeviceSize zero_off = 0;
                vk.cmd_bind_vertex_buffers(cmd, 0, 1, &vertex_buf_.buffer, &zero_off);
                vk.cmd_bind_index_buffer(cmd, index_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);
                vk.cmd_draw_indexed_indirect_count(
                    cmd, fr.shadow_indirect_buf.buffer, 0,
                    fr.count_buf.buffer, 4, fr.draw_cmd_capacity,
                    sizeof(VkDrawIndexedIndirectCommand));
            }
            vk.cmd_end_rendering(cmd);
            vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fr.timestamp_pool, 3);
        });

    // Pass 3: Main PBR (Baseline or Next-Gen)
    fr.graph.add_graphics_pass(
        "PBR",
        [&](RGPassBuilder& b) {
            b.read(rg_main_ind, RGUsage::IndirectRead);
            b.read(rg_main_vis, RGUsage::StorageRead);
            b.read(rg_counts, RGUsage::IndirectRead);
            b.read(fr.rg_shadow, RGUsage::ShaderRead);
            if (nextgen_pbr && config_.enable_gi) {
                b.read(fr.rg_gi_probes, RGUsage::ShaderRead);
            }
            b.write(fr.rg_hdr, RGUsage::ColorAttachment);
            if (nextgen_pbr) {
                b.write(fr.rg_velocity, RGUsage::ColorAttachment);
                b.write(fr.rg_normal_roughness, RGUsage::ColorAttachment);
            }
            b.write(fr.rg_depth, RGUsage::DepthAttachment);
        },
        [&, nextgen_pbr](VkCommandBuffer cmd, const RenderGraph&) {
            vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 4);

            VkRenderingAttachmentInfo color_atts[3]{};
            color_atts[0].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            color_atts[0].imageView = hdr_img_.view;
            color_atts[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            color_atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            color_atts[0].clearValue.color.float32[0] = 0.04f;
            color_atts[0].clearValue.color.float32[1] = 0.06f;
            color_atts[0].clearValue.color.float32[2] = 0.10f;
            color_atts[0].clearValue.color.float32[3] = 1.0f;

            if (nextgen_pbr) {
                color_atts[1].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                color_atts[1].imageView = velocity_img_.view;
                color_atts[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                color_atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;

                color_atts[2].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                color_atts[2].imageView = normal_roughness_img_.view;
                color_atts[2].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_atts[2].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                color_atts[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                color_atts[2].clearValue.color.float32[0] = 0.5f;
                color_atts[2].clearValue.color.float32[1] = 1.0f;
                color_atts[2].clearValue.color.float32[2] = 0.5f;
                color_atts[2].clearValue.color.float32[3] = 1.0f;
            }

            VkRenderingAttachmentInfo depth_att{};
            depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depth_att.imageView = depth_img_.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depth_att.storeOp = nextgen_pbr ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
            depth_att.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};

            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = VkRect2D{{0, 0}, {hdr_img_.width, hdr_img_.height}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = nextgen_pbr ? 3u : 1u;
            ri.pColorAttachments = color_atts;
            ri.pDepthAttachment = &depth_att;

            vk.cmd_begin_rendering(cmd, &ri);
            if (fr.submitted_instances > 0) {
                if (nextgen_pbr) {
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbr_nextgen_pipeline_);
                    const VkDescriptorSet sets[2] = {fr.pbr_nextgen_set, bindless_tex_set_};
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                pbr_nextgen_pipe_layout_, 0, 2, sets, 0, nullptr);
                } else {
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbr_pipeline_);
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                pbr_pipe_layout_, 0, 1, &fr.pbr_set, 0, nullptr);
                }
                VkViewport vp{0.0f, 0.0f, static_cast<float>(hdr_img_.width),
                              static_cast<float>(hdr_img_.height), 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {hdr_img_.width, hdr_img_.height}};
                vk.cmd_set_viewport(cmd, 0, 1, &vp);
                vk.cmd_set_scissor(cmd, 0, 1, &sc);
                const VkDeviceSize zero_off = 0;
                vk.cmd_bind_vertex_buffers(cmd, 0, 1, &vertex_buf_.buffer, &zero_off);
                vk.cmd_bind_index_buffer(cmd, index_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);
                vk.cmd_draw_indexed_indirect_count(
                    cmd, fr.main_indirect_buf.buffer, 0,
                    fr.count_buf.buffer, 0, fr.draw_cmd_capacity,
                    sizeof(VkDrawIndexedIndirectCommand));
            }
            vk.cmd_end_rendering(cmd);
            vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fr.timestamp_pool, 5);
        });

    // Optional Pass: SSAO + Bilateral Blur (transient R8_UNORM)
    if (config_.enable_ssao) {
        const uint32_t hw = std::max(1u, (config_.width + 1u) / 2u);
        const uint32_t hh = std::max(1u, (config_.height + 1u) / 2u);

        fr.graph.add_compute_pass(
            "SSAO",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.read(fr.rg_normal_roughness, RGUsage::ShaderRead);
                b.write(fr.rg_ssao_raw, RGUsage::StorageWrite);
            },
            [&, hw, hh](VkCommandBuffer cmd, const RenderGraph&) {
                vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 10);
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ssao_pipeline_);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            ssao_pipe_layout_, 0, 1, &fr.ssao_set, 0, nullptr);
                vk.cmd_dispatch(cmd, (hw + 7u) / 8u, (hh + 7u) / 8u, 1);
            });

        fr.graph.add_compute_pass(
            "SSAOBlur",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_ssao_raw, RGUsage::ShaderRead);
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.write(fr.rg_ssao_blur, RGUsage::StorageWrite);
            },
            [&, hw, hh](VkCommandBuffer cmd, const RenderGraph&) {
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ssao_blur_pipeline_);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            ssao_blur_pipe_layout_, 0, 1, &fr.ssao_blur_set, 0, nullptr);
                vk.cmd_dispatch(cmd, (hw + 7u) / 8u, (hh + 7u) / 8u, 1);
                vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 11);
            });
    }

    // Optional Pass: Hazard-Free Post-PBR SSR
    if (ssr_active) {
        fr.graph.add_compute_pass(
            "SSR",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_hdr, RGUsage::ShaderRead);
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.read(fr.rg_normal_roughness, RGUsage::ShaderRead);
                b.read(fr.rg_gi_probes, RGUsage::ShaderRead);
                b.write(fr.rg_hdr_lit, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ssr_pipeline_);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            ssr_pipe_layout_, 0, 1, &fr.ssr_set, 0, nullptr);
                vk.cmd_dispatch(cmd, (config_.width + 7u) / 8u, (config_.height + 7u) / 8u, 1);
            });
    }

    const RGImageHandle rg_hdr_after_ssr = ssr_active ? fr.rg_hdr_lit : fr.rg_hdr;

    // Optional Pass: TAA + History Copy (ping-pong across frames)
    if (config_.enable_taa) {
        fr.graph.add_compute_pass(
            "TAA",
            [&](RGPassBuilder& b) {
                b.read(rg_hdr_after_ssr, RGUsage::ShaderRead);
                b.read(fr.rg_velocity, RGUsage::ShaderRead);
                b.read(fr.rg_taa_history_read, RGUsage::ShaderRead);
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.write(fr.rg_taa_out, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 14);
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taa_pipeline_);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            taa_pipe_layout_, 0, 1, &fr.taa_set, 0, nullptr);
                vk.cmd_dispatch(cmd, (config_.width + 7u) / 8u, (config_.height + 7u) / 8u, 1);
                vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 15);
            });

        fr.graph.add_transfer_pass(
            "CopyTaaHistory",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_taa_out, RGUsage::TransferSrc);
                b.write(fr.rg_taa_history_write, RGUsage::TransferDst);
                b.set_side_effect(true);
            },
            [&, slot](VkCommandBuffer cmd, const RenderGraph& rg) {
                VkImageBlit blit{};
                blit.srcSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.srcOffsets[0] = VkOffset3D{0, 0, 0};
                blit.srcOffsets[1] = VkOffset3D{static_cast<int32_t>(config_.width),
                                                static_cast<int32_t>(config_.height), 1};
                blit.dstSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.dstOffsets[0] = VkOffset3D{0, 0, 0};
                blit.dstOffsets[1] = VkOffset3D{static_cast<int32_t>(taa_history_imgs_[slot].width),
                                                static_cast<int32_t>(taa_history_imgs_[slot].height), 1};
                vk.cmd_blit_image(cmd,
                                  rg.get_image(fr.rg_taa_out), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  taa_history_imgs_[slot].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  1, &blit, VK_FILTER_NEAREST);
            });
    }

    const RGImageHandle rg_hdr_final = config_.enable_taa ? fr.rg_taa_out : rg_hdr_after_ssr;

    // Optional Pass: 5-mip Karis Bloom
    if (config_.enable_bloom) {
        uint32_t src_w = config_.width;
        uint32_t src_h = config_.height;
        uint32_t mip_w[kBloomMips]{};
        uint32_t mip_h[kBloomMips]{};
        for (uint32_t m = 0; m < kBloomMips; ++m) {
            const uint32_t dst_w = std::max(1u, src_w / 2u);
            const uint32_t dst_h = std::max(1u, src_h / 2u);
            mip_w[m] = dst_w;
            mip_h[m] = dst_h;
            const RGImageHandle src_hnd = (m == 0) ? rg_hdr_final : fr.rg_bloom_down[m - 1];
            const RGImageHandle dst_hnd = fr.rg_bloom_down[m];
            const BloomDownPush pc{
                1.0f / static_cast<float>(src_w),
                1.0f / static_cast<float>(src_h),
                dst_w, dst_h, (m == 0) ? 1u : 0u
            };
            fr.graph.add_compute_pass(
                std::format("BloomDown{}", m),
                [&](RGPassBuilder& b) {
                    b.read(src_hnd, RGUsage::ShaderRead);
                    b.write(dst_hnd, RGUsage::StorageWrite);
                },
                [&, m, pc](VkCommandBuffer cmd, const RenderGraph&) {
                    if (m == 0) {
                        vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 12);
                    }
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_down_pipeline_);
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                bloom_down_pipe_layout_, 0, 1, &fr.bloom_down_sets[m], 0, nullptr);
                    vk.cmd_push_constants(cmd, bloom_down_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(pc), &pc);
                    vk.cmd_dispatch(cmd, (pc.dst_w + 7u) / 8u, (pc.dst_h + 7u) / 8u, 1);
                });
            src_w = dst_w;
            src_h = dst_h;
        }

        for (int32_t m = static_cast<int32_t>(kBloomMips) - 2; m >= 0; --m) {
            const RGImageHandle low_hnd = (m == static_cast<int32_t>(kBloomMips) - 2)
                ? fr.rg_bloom_down[kBloomMips - 1]
                : fr.rg_bloom_up[m + 1];
            const RGImageHandle cur_hnd = fr.rg_bloom_down[m];
            const RGImageHandle dst_hnd = fr.rg_bloom_up[m];
            const BloomUpPush pc{
                1.0f / static_cast<float>(mip_w[m + 1]),
                1.0f / static_cast<float>(mip_h[m + 1]),
                mip_w[m], mip_h[m], 1.0f
            };
            fr.graph.add_compute_pass(
                std::format("BloomUp{}", m),
                [&](RGPassBuilder& b) {
                    b.read(low_hnd, RGUsage::ShaderRead);
                    b.read(cur_hnd, RGUsage::ShaderRead);
                    b.write(dst_hnd, RGUsage::StorageWrite);
                },
                [&, m, pc](VkCommandBuffer cmd, const RenderGraph&) {
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_up_pipeline_);
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                bloom_up_pipe_layout_, 0, 1, &fr.bloom_up_sets[m], 0, nullptr);
                    vk.cmd_push_constants(cmd, bloom_up_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                          0, sizeof(pc), &pc);
                    vk.cmd_dispatch(cmd, (pc.dst_w + 7u) / 8u, (pc.dst_h + 7u) / 8u, 1);
                    if (m == 0) {
                        vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 13);
                    }
                });
        }
    }

    // Final Pass: Tonemap -> LDR
    fr.graph.add_compute_pass(
        "Tonemap",
        [&](RGPassBuilder& b) {
            b.read(rg_hdr_final, RGUsage::ShaderRead);
            if (config_.enable_bloom) {
                b.read(fr.rg_bloom_up[0], RGUsage::ShaderRead);
            }
            if (config_.enable_ssao) {
                b.read(fr.rg_ssao_blur, RGUsage::ShaderRead);
            }
            b.write(fr.rg_ldr, RGUsage::StorageWrite);
        },
        [&](VkCommandBuffer cmd, const RenderGraph&) {
            vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 6);
            vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tonemap_pipeline_);
            vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        tonemap_pipe_layout_, 0, 1, &fr.tonemap_set, 0, nullptr);
            vk.cmd_dispatch(cmd, (config_.width + 7u) / 8u, (config_.height + 7u) / 8u, 1);
            vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 7);
        });

    if (auto st = fr.graph.compile(&ctx_); !st) {
        return st;
    }

    fr.graph_signature = compute_graph_signature();
    write_frame_postprocess_descriptors(fr);

    last_alias_savings_bytes_ = fr.graph.alias_savings_bytes();
    last_aliased_bytes_ = fr.graph.total_aliased_bytes();
    last_unaliased_bytes_ = fr.graph.total_unaliased_bytes();
    return {};
}

Status Renderer::ensure_mesh_buffers(size_t vertex_count,
                                     size_t index_count,
                                     size_t mesh_desc_count,
                                     size_t meshlet_count) {
    bool reallocated = false;

    if (vertex_count > gpu_vertex_capacity_) {
        const size_t new_cap = std::max<size_t>(vertex_count, gpu_vertex_capacity_ * 2);
        ctx_.destroy_buffer(vertex_buf_);
        auto res = ctx_.create_buffer(
            new_cap * sizeof(assets::PackedVertex),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!res) return std::unexpected(res.error());
        vertex_buf_ = *res;
        gpu_vertex_capacity_ = new_cap;
        uploaded_vertices_ = 0;
        reallocated = true;
    }

    if (index_count > gpu_index_capacity_) {
        const size_t new_cap = std::max<size_t>(index_count, gpu_index_capacity_ * 2);
        ctx_.destroy_buffer(index_buf_);
        auto res = ctx_.create_buffer(
            new_cap * sizeof(uint32_t),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!res) return std::unexpected(res.error());
        index_buf_ = *res;
        gpu_index_capacity_ = new_cap;
        uploaded_indices_ = 0;
        reallocated = true;
    }

    if (mesh_desc_count > gpu_mesh_desc_capacity_) {
        const size_t new_cap = std::max<size_t>(mesh_desc_count, gpu_mesh_desc_capacity_ * 2);
        ctx_.destroy_buffer(mesh_desc_buf_);
        ctx_.destroy_buffer(mesh_lod_buf_);

        auto res = ctx_.create_buffer(
            new_cap * sizeof(GpuMeshDesc),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!res) return std::unexpected(res.error());
        mesh_desc_buf_ = *res;

        auto lres = ctx_.create_buffer(
            new_cap * sizeof(GpuMeshLodDesc),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!lres) return std::unexpected(lres.error());
        mesh_lod_buf_ = *lres;

        // Zero-initialize mesh_lod_buf_ so dynamic skinned slots have lod_count == 0
        Status zst = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
            ctx_.vk().cmd_fill_buffer(cmd, mesh_lod_buf_.buffer, 0, mesh_lod_buf_.size, 0);
        });
        if (!zst) return zst;

        gpu_mesh_desc_capacity_ = new_cap;
        uploaded_mesh_descs_ = 0;
        uploaded_mesh_lods_ = 0;
        reallocated = true;
    }

    if (meshlet_count > gpu_meshlet_capacity_) {
        const size_t new_cap = std::max<size_t>(meshlet_count, gpu_meshlet_capacity_ * 2);
        ctx_.destroy_buffer(meshlet_buf_);
        auto res = ctx_.create_buffer(
            new_cap * sizeof(assets::MeshletDesc),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!res) return std::unexpected(res.error());
        meshlet_buf_ = *res;
        gpu_meshlet_capacity_ = new_cap;
        uploaded_meshlets_ = 0;
        reallocated = true;
    }

    if (reallocated && initialized_) {
        ctx_.vk().device_wait_idle(ctx_.device());
        for (FrameResources& fr : frames_) {
            write_frame_descriptors(fr);
            if (fr.graph_signature != 0) {
                write_frame_postprocess_descriptors(fr);
            }
        }
    }
    return {};
}

Status Renderer::sync_mesh_pool(const assets::AssetRegistry& assets, uint32_t min_skinned_verts) {
    const std::vector<uint64_t> ids = assets.all_mesh_ids();
    bool has_new = false;
    size_t min_dirty_lod = uploaded_mesh_lods_;

    for (uint64_t id : ids) {
        if (asset_to_gpu_mesh_.find(id) != asset_to_gpu_mesh_.end()) {
            continue;
        }
        const assets::MeshData* md = assets.get_mesh(id);
        if (!md || md->vertices.empty() || md->indices.empty()) {
            continue;
        }

        const uint32_t gpu_id = static_cast<uint32_t>(cpu_mesh_descs_.size());
        const uint32_t idx_off = static_cast<uint32_t>(cpu_indices_.size());
        const int32_t vtx_off = static_cast<int32_t>(cpu_vertices_.size());

        cpu_vertices_.insert(cpu_vertices_.end(), md->vertices.begin(), md->vertices.end());
        cpu_indices_.insert(cpu_indices_.end(), md->indices.begin(), md->indices.end());

        GpuMeshDesc desc{};
        desc.sphere[0] = md->bounding_sphere.x;
        desc.sphere[1] = md->bounding_sphere.y;
        desc.sphere[2] = md->bounding_sphere.z;
        desc.sphere[3] = md->bounding_sphere.w;
        desc.index_offset = idx_off;
        desc.index_count = static_cast<uint32_t>(md->indices.size());
        desc.vertex_offset = vtx_off;
        cpu_mesh_descs_.push_back(desc);
        cpu_mesh_lod_descs_.push_back(GpuMeshLodDesc{});
        mesh_has_meshlets_.push_back(false);

        asset_to_gpu_mesh_.emplace(id, gpu_id);
        has_new = true;
    }

    // Build meshlets for any mesh lacking them whenever enable_meshlets is active
    if (config_.enable_meshlets) {
        for (uint64_t id : ids) {
            auto it = asset_to_gpu_mesh_.find(id);
            if (it == asset_to_gpu_mesh_.end()) continue;
            const uint32_t gpu_id = it->second;
            if (gpu_id < mesh_has_meshlets_.size() && mesh_has_meshlets_[gpu_id]) {
                continue;
            }
            const assets::MeshData* md = assets.get_mesh(id);
            if (!md || md->vertices.empty() || md->indices.empty()) continue;

            const assets::MeshletBuildResult mb = assets::build_mesh_lods_and_meshlets(*md);
            const uint32_t ml_idx_base = static_cast<uint32_t>(cpu_indices_.size());
            const uint32_t ml_desc_base = static_cast<uint32_t>(cpu_meshlets_.size());
            const int32_t vtx_off = cpu_mesh_descs_[gpu_id].vertex_offset;

            cpu_indices_.insert(cpu_indices_.end(), mb.indices.begin(), mb.indices.end());
            for (assets::MeshletDesc mdesc : mb.meshlets) {
                mdesc.vertex_offset = static_cast<uint32_t>(vtx_off);
                mdesc.triangle_offset += ml_idx_base;
                cpu_meshlets_.push_back(mdesc);
            }

            GpuMeshLodDesc lod_desc{};
            lod_desc.lod_count = assets::kMaxMeshLods;
            for (uint32_t l = 0; l < assets::kMaxMeshLods; ++l) {
                lod_desc.lods[l] = mb.lods[l];
                lod_desc.lods[l].meshlet_offset += ml_desc_base;
                lod_desc.lods[l].index_offset += ml_idx_base;
            }
            cpu_mesh_lod_descs_[gpu_id] = lod_desc;
            mesh_has_meshlets_[gpu_id] = true;
            min_dirty_lod = std::min<size_t>(min_dirty_lod, gpu_id);
            has_new = true;
        }
    }

    // Reserve dynamic skinning tail if skinning callback is registered
    uint32_t req_skin_slot_cap = 0;
    uint32_t req_skin_desc_cap = 0;
    if (skinning_cb_ != nullptr) {
        req_skin_slot_cap = std::max<uint32_t>({skinned_slot_vertex_cap_, min_skinned_verts, 16384u});
        req_skin_desc_cap = frames_[0].skinned_desc_capacity;
    }
    skinned_slot_vertex_cap_ = req_skin_slot_cap;

    const size_t req_vtx = cpu_vertices_.size() + static_cast<size_t>(kMaxFramesInFlight) * req_skin_slot_cap;
    const size_t req_desc = cpu_mesh_descs_.size() + static_cast<size_t>(kMaxFramesInFlight) * req_skin_desc_cap;
    const size_t req_ml = std::max<size_t>(cpu_meshlets_.size(), 16);

    const bool need_grow =
        req_vtx > gpu_vertex_capacity_ ||
        cpu_indices_.size() > gpu_index_capacity_ ||
        req_desc > gpu_mesh_desc_capacity_ ||
        req_ml > gpu_meshlet_capacity_;

    if (need_grow) {
        if (auto st = ensure_mesh_buffers(req_vtx, cpu_indices_.size(), req_desc, req_ml); !st) {
            return st;
        }
        min_dirty_lod = std::min<size_t>(min_dirty_lod, uploaded_mesh_lods_);
    } else if (has_new && initialized_) {
        // Ensure no in-flight frame is reading/writing vertex_buf_ or mesh_lod_buf_ during static upload
        ctx_.vk().device_wait_idle(ctx_.device());
    }

    const size_t v_delta = cpu_vertices_.size() - uploaded_vertices_;
    const size_t i_delta = cpu_indices_.size() - uploaded_indices_;
    const size_t d_delta = cpu_mesh_descs_.size() - uploaded_mesh_descs_;
    const size_t l_start = std::min(min_dirty_lod, cpu_mesh_lod_descs_.size());
    const size_t l_delta = cpu_mesh_lod_descs_.size() - l_start;
    const size_t m_delta = cpu_meshlets_.size() - uploaded_meshlets_;

    if (!has_new && v_delta == 0 && i_delta == 0 && d_delta == 0 && l_delta == 0 && m_delta == 0) {
        return {};
    }

    const VkDeviceSize v_bytes = v_delta * sizeof(assets::PackedVertex);
    const VkDeviceSize i_bytes = i_delta * sizeof(uint32_t);
    const VkDeviceSize d_bytes = d_delta * sizeof(GpuMeshDesc);
    const VkDeviceSize l_bytes = l_delta * sizeof(GpuMeshLodDesc);
    const VkDeviceSize m_bytes = m_delta * sizeof(assets::MeshletDesc);
    const VkDeviceSize total_bytes = v_bytes + i_bytes + d_bytes + l_bytes + m_bytes;
    if (total_bytes == 0) {
        return {};
    }

    auto staging_res = ctx_.create_buffer(
        total_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!staging_res) return std::unexpected(staging_res.error());
    rhi::GpuBuffer staging = *staging_res;

    uint8_t* dst = static_cast<uint8_t*>(staging.alloc.mapped);
    VkDeviceSize cursor = 0;
    const VkDeviceSize v_src_off = cursor;
    if (v_bytes > 0) {
        std::memcpy(dst + cursor, cpu_vertices_.data() + uploaded_vertices_, v_bytes);
        cursor += v_bytes;
    }
    const VkDeviceSize i_src_off = cursor;
    if (i_bytes > 0) {
        std::memcpy(dst + cursor, cpu_indices_.data() + uploaded_indices_, i_bytes);
        cursor += i_bytes;
    }
    const VkDeviceSize d_src_off = cursor;
    if (d_bytes > 0) {
        std::memcpy(dst + cursor, cpu_mesh_descs_.data() + uploaded_mesh_descs_, d_bytes);
        cursor += d_bytes;
    }
    const VkDeviceSize l_src_off = cursor;
    if (l_bytes > 0) {
        std::memcpy(dst + cursor, cpu_mesh_lod_descs_.data() + l_start, l_bytes);
        cursor += l_bytes;
    }
    const VkDeviceSize m_src_off = cursor;
    if (m_bytes > 0) {
        std::memcpy(dst + cursor, cpu_meshlets_.data() + uploaded_meshlets_, m_bytes);
    }

    const VkDeviceSize v_dst_off = uploaded_vertices_ * sizeof(assets::PackedVertex);
    const VkDeviceSize i_dst_off = uploaded_indices_ * sizeof(uint32_t);
    const VkDeviceSize d_dst_off = uploaded_mesh_descs_ * sizeof(GpuMeshDesc);
    const VkDeviceSize l_dst_off = l_start * sizeof(GpuMeshLodDesc);
    const VkDeviceSize m_dst_off = uploaded_meshlets_ * sizeof(assets::MeshletDesc);

    Status st = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_.vk();
        if (v_bytes > 0) {
            VkBufferCopy cpy{v_src_off, v_dst_off, v_bytes};
            vk.cmd_copy_buffer(cmd, staging.buffer, vertex_buf_.buffer, 1, &cpy);
        }
        if (i_bytes > 0) {
            VkBufferCopy cpy{i_src_off, i_dst_off, i_bytes};
            vk.cmd_copy_buffer(cmd, staging.buffer, index_buf_.buffer, 1, &cpy);
        }
        if (d_bytes > 0) {
            VkBufferCopy cpy{d_src_off, d_dst_off, d_bytes};
            vk.cmd_copy_buffer(cmd, staging.buffer, mesh_desc_buf_.buffer, 1, &cpy);
        }
        if (l_bytes > 0) {
            VkBufferCopy cpy{l_src_off, l_dst_off, l_bytes};
            vk.cmd_copy_buffer(cmd, staging.buffer, mesh_lod_buf_.buffer, 1, &cpy);
        }
        if (m_bytes > 0) {
            VkBufferCopy cpy{m_src_off, m_dst_off, m_bytes};
            vk.cmd_copy_buffer(cmd, staging.buffer, meshlet_buf_.buffer, 1, &cpy);
        }
    });

    ctx_.destroy_buffer(staging);
    if (!st) return st;

    uploaded_vertices_ = cpu_vertices_.size();
    uploaded_indices_ = cpu_indices_.size();
    uploaded_mesh_descs_ = cpu_mesh_descs_.size();
    uploaded_mesh_lods_ = cpu_mesh_lod_descs_.size();
    uploaded_meshlets_ = cpu_meshlets_.size();
    return {};
}

Status Renderer::sync_texture_pool(const assets::AssetRegistry& assets) {
    if (!config_.enable_bindless_textures && !uses_nextgen_pbr()) {
        return {};
    }
    const std::vector<uint64_t> ids = assets.all_texture_ids();
    std::vector<VkDescriptorImageInfo> new_infos;
    std::vector<uint32_t> new_slots;

    for (uint64_t id : ids) {
        if (asset_to_bindless_slot_.find(id) != asset_to_bindless_slot_.end()) {
            continue;
        }
        if (free_bindless_slots_.empty() && next_bindless_slot_ >= max_tex_slots_) {
            core::log_warn("Render", "Bindless texture slot limit ({}) reached", max_tex_slots_);
            break;
        }
        const assets::TextureData* td = assets.get_texture(id);
        if (!td || td->width == 0 || td->height == 0 || !td->has_pixel_payload()) {
            continue;
        }

        rhi::GpuImage gpu_img{};
        if (td->is_block_compressed()) {
            if (ctx_.has_texture_compression_bc()) {
                VkFormat fmt = VK_FORMAT_UNDEFINED;
                if (td->format == assets::TextureFormat::BC1) {
                    fmt = td->srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
                } else if (td->format == assets::TextureFormat::BC3) {
                    fmt = td->srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
                } else if (td->format == assets::TextureFormat::BC5) {
                    fmt = VK_FORMAT_BC5_UNORM_BLOCK;
                }
                const uint32_t mips = std::max(1u, static_cast<uint32_t>(
                    td->mips.empty() ? td->mip_levels : td->mips.size()));
                auto img_res = ctx_.create_image_ex(
                    td->width, td->height, 1, mips, fmt,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT);
                if (!img_res) {
                    return std::unexpected(img_res.error());
                }
                gpu_img = *img_res;

                std::vector<rhi::ImageMipCopy> copies;
                if (!td->mips.empty()) {
                    copies.reserve(td->mips.size());
                    for (uint32_t m = 0; m < td->mips.size(); ++m) {
                        copies.push_back(rhi::ImageMipCopy{
                            m,
                            td->mips[m].width,
                            td->mips[m].height,
                            td->mips[m].data_offset,
                            td->mips[m].data_size
                        });
                    }
                } else {
                    uint32_t mw = td->width;
                    uint32_t mh = td->height;
                    size_t off = 0;
                    for (uint32_t m = 0; m < mips; ++m) {
                        const size_t sz = assets::compute_mip_byte_size(mw, mh, td->format);
                        copies.push_back(rhi::ImageMipCopy{m, mw, mh, off, sz});
                        off += sz;
                        mw = std::max(1u, mw / 2u);
                        mh = std::max(1u, mh / 2u);
                    }
                }

                if (auto ust = ctx_.upload_image_mips(
                        gpu_img, td->compressed_data.data(), td->compressed_data.size(), copies); !ust) {
                    ctx_.destroy_image(gpu_img);
                    return ust;
                }
            } else {
                // Automatic CPU-decompress fallback for GPUs lacking textureCompressionBC
                auto dec_res = assets::decompress_texture_to_rgba8(*td, false);
                if (!dec_res) {
                    return std::unexpected(dec_res.error());
                }
                const VkFormat fmt = dec_res->srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
                const uint32_t mips = std::max(1u, static_cast<uint32_t>(dec_res->mips.size()));
                auto img_res = ctx_.create_image_ex(
                    dec_res->width, dec_res->height, 1, mips, fmt,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT);
                if (!img_res) {
                    return std::unexpected(img_res.error());
                }
                gpu_img = *img_res;
                std::vector<rhi::ImageMipCopy> copies;
                copies.reserve(dec_res->mips.size());
                for (uint32_t m = 0; m < dec_res->mips.size(); ++m) {
                    copies.push_back(rhi::ImageMipCopy{
                        m,
                        dec_res->mips[m].width,
                        dec_res->mips[m].height,
                        dec_res->mips[m].data_offset,
                        dec_res->mips[m].data_size
                    });
                }
                if (auto ust = ctx_.upload_image_mips(
                        gpu_img, dec_res->compressed_data.data(), dec_res->compressed_data.size(), copies); !ust) {
                    ctx_.destroy_image(gpu_img);
                    return ust;
                }
            }
        } else {
            const VkFormat fmt = td->srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
            const bool has_cpu_mips = !td->compressed_data.empty() && !td->mips.empty();
            const uint32_t mips = has_cpu_mips
                ? std::max(1u, static_cast<uint32_t>(td->mips.size()))
                : std::max(1u, td->mip_levels);
            const VkImageUsageFlags usage = has_cpu_mips
                ? (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                : (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
            auto img_res = ctx_.create_image_ex(
                td->width, td->height, 1, mips, fmt, usage, VK_IMAGE_ASPECT_COLOR_BIT);
            if (!img_res) {
                return std::unexpected(img_res.error());
            }
            gpu_img = *img_res;

            if (has_cpu_mips) {
                std::vector<rhi::ImageMipCopy> copies;
                copies.reserve(td->mips.size());
                for (uint32_t m = 0; m < td->mips.size(); ++m) {
                    copies.push_back(rhi::ImageMipCopy{
                        m,
                        td->mips[m].width,
                        td->mips[m].height,
                        td->mips[m].data_offset,
                        td->mips[m].data_size
                    });
                }
                if (auto ust = ctx_.upload_image_mips(
                        gpu_img, td->compressed_data.data(), td->compressed_data.size(), copies); !ust) {
                    ctx_.destroy_image(gpu_img);
                    return ust;
                }
            } else {
                if (auto ust = ctx_.upload_image_data(gpu_img, td->rgba8.data(), td->rgba8.size(), mips > 1); !ust) {
                    ctx_.destroy_image(gpu_img);
                    return ust;
                }
            }
        }

        uint32_t slot_idx = 0;
        if (!free_bindless_slots_.empty()) {
            slot_idx = free_bindless_slots_.back();
            free_bindless_slots_.pop_back();
        } else {
            slot_idx = next_bindless_slot_++;
        }
        if (slot_idx >= bindless_slots_.size()) {
            bindless_slots_.resize(slot_idx + 1u);
        }
        bindless_slots_[slot_idx] = BindlessTextureSlot{gpu_img, id, true};
        asset_to_bindless_slot_.emplace(id, slot_idx);
        new_infos.push_back(VkDescriptorImageInfo{
            tex_sampler_, gpu_img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        });
        new_slots.push_back(slot_idx);
    }

    if (!new_slots.empty() && bindless_tex_set_ != VK_NULL_HANDLE) {
        std::vector<VkWriteDescriptorSet> writes(new_slots.size());
        for (size_t i = 0; i < new_slots.size(); ++i) {
            VkWriteDescriptorSet& w = writes[i];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = bindless_tex_set_;
            w.dstBinding = 0;
            w.dstArrayElement = new_slots[i];
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &new_infos[i];
        }
        ctx_.vk().update_descriptor_sets(ctx_.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    return {};
}

uint32_t Renderer::evict_unused_textures(const assets::AssetRegistry& assets) {
    if (!initialized_) {
        return 0u;
    }

    std::vector<std::pair<uint64_t, uint32_t>> to_evict;
    for (const auto& [asset_id, slot_idx] : asset_to_bindless_slot_) {
        if (assets.get_texture(asset_id) == nullptr) {
            to_evict.emplace_back(asset_id, slot_idx);
        }
    }
    if (to_evict.empty()) {
        return 0u;
    }

    if (ctx_.is_initialized() && ctx_.vk().device_wait_idle) {
        ctx_.vk().device_wait_idle(ctx_.device());
    }

    const VkDescriptorImageInfo fallback_info{
        tex_sampler_, default_white_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    };
    std::vector<VkWriteDescriptorSet> writes;
    if (bindless_tex_set_ != VK_NULL_HANDLE) {
        writes.reserve(to_evict.size());
        for (const auto& [asset_id, slot_idx] : to_evict) {
            (void)asset_id;
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = bindless_tex_set_;
            w.dstBinding = 0;
            w.dstArrayElement = slot_idx;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &fallback_info;
            writes.push_back(w);
        }
        ctx_.vk().update_descriptor_sets(
            ctx_.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    for (const auto& [asset_id, slot_idx] : to_evict) {
        if (slot_idx < bindless_slots_.size() && bindless_slots_[slot_idx].occupied) {
            ctx_.destroy_image(bindless_slots_[slot_idx].image);
            bindless_slots_[slot_idx].occupied = false;
            bindless_slots_[slot_idx].asset_id = 0;
        }
        free_bindless_slots_.push_back(slot_idx);
        asset_to_bindless_slot_.erase(asset_id);
    }

    return static_cast<uint32_t>(to_evict.size());
}

bool Renderer::invalidate_mesh(uint64_t mesh_asset_id) {
    if (!initialized_) {
        return false;
    }
    auto it = asset_to_gpu_mesh_.find(mesh_asset_id);
    if (it == asset_to_gpu_mesh_.end()) {
        return false;
    }
    if (ctx_.is_initialized() && ctx_.vk().device_wait_idle) {
        ctx_.vk().device_wait_idle(ctx_.device());
    }
    asset_to_gpu_mesh_.erase(it);
    return true;
}

bool Renderer::invalidate_texture(uint64_t texture_asset_id) {
    if (!initialized_) {
        return false;
    }
    auto it = asset_to_bindless_slot_.find(texture_asset_id);
    if (it == asset_to_bindless_slot_.end()) {
        return false;
    }
    const uint32_t slot_idx = it->second;

    if (ctx_.is_initialized() && ctx_.vk().device_wait_idle) {
        ctx_.vk().device_wait_idle(ctx_.device());
    }

    if (bindless_tex_set_ != VK_NULL_HANDLE) {
        const VkDescriptorImageInfo fallback_info{
            tex_sampler_, default_white_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = bindless_tex_set_;
        w.dstBinding = 0;
        w.dstArrayElement = slot_idx;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &fallback_info;
        ctx_.vk().update_descriptor_sets(ctx_.device(), 1, &w, 0, nullptr);
    }

    if (slot_idx < bindless_slots_.size() && bindless_slots_[slot_idx].occupied) {
        ctx_.destroy_image(bindless_slots_[slot_idx].image);
        bindless_slots_[slot_idx].occupied = false;
        bindless_slots_[slot_idx].asset_id = 0;
    }
    free_bindless_slots_.push_back(slot_idx);
    asset_to_bindless_slot_.erase(it);
    return true;
}

std::optional<uint32_t> Renderer::texture_bindless_slot(uint64_t texture_asset_id) const noexcept {
    auto it = asset_to_bindless_slot_.find(texture_asset_id);
    if (it == asset_to_bindless_slot_.end()) {
        return std::nullopt;
    }
    return it->second;
}

VkFormat Renderer::texture_gpu_format(uint64_t texture_asset_id) const noexcept {
    auto it = asset_to_bindless_slot_.find(texture_asset_id);
    if (it == asset_to_bindless_slot_.end()) {
        return VK_FORMAT_UNDEFINED;
    }
    const uint32_t slot_idx = it->second;
    if (slot_idx >= bindless_slots_.size() || !bindless_slots_[slot_idx].occupied) {
        return VK_FORMAT_UNDEFINED;
    }
    return bindless_slots_[slot_idx].image.format;
}

Status Renderer::set_config(const RendererConfig& config) {
    if (!initialized_) {
        config_ = config;
        return {};
    }
    ctx_.vk().device_wait_idle(ctx_.device());
    const uint32_t old_w = config_.width;
    const uint32_t old_h = config_.height;
    const uint32_t old_s = config_.shadow_map_size;
    config_ = config;
    config_.shadow_map_size = std::max<uint32_t>(config_.shadow_map_size, 256u);

    if (config_.width != old_w || config_.height != old_h || config_.shadow_map_size != old_s) {
        if (auto st = create_render_targets(config_.width, config_.height); !st) return st;
        if (!config_.headless) {
            if (auto st = create_swapchain(config_.width, config_.height); !st) return st;
        }
        for (FrameResources& fr : frames_) {
            write_frame_descriptors(fr);
        }
    }

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        if (frames_[i].graph_signature != compute_graph_signature()) {
            if (auto st = rebuild_frame_graph(frames_[i], i); !st) return st;
        }
    }
    return {};
}

void Renderer::set_skinning_callback(SkinningCallback cb, void* user_data) noexcept {
    skinning_cb_ = cb;
    skinning_user_data_ = user_data;
}

Result<SkinnedTargetSlice> Renderer::allocate_skinned_mesh_instance(uint64_t entity_packed,
                                                                    uint64_t base_mesh_asset_id,
                                                                    uint32_t vertex_count) {
    if (!initialized_ || vertex_count == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid skinned mesh slice request"));
    }
    auto it = asset_to_gpu_mesh_.find(base_mesh_asset_id);
    if (it == asset_to_gpu_mesh_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Base mesh asset not synced for skinning"));
    }
    FrameResources& fr = frames_[active_skinning_slot_];
    if (active_skinning_vtx_cursor_ + vertex_count > skinned_slot_vertex_cap_) {
        return std::unexpected(make_error(ErrorCode::OutOfMemory, "Per-frame skinned vertex slice exhausted"));
    }
    if (active_skinning_desc_cursor_ >= fr.skinned_desc_capacity) {
        return std::unexpected(make_error(ErrorCode::OutOfMemory, "Per-frame skinned mesh descriptor limit reached"));
    }

    const uint32_t vtx_offset =
        static_cast<uint32_t>(cpu_vertices_.size()) +
        active_skinning_slot_ * skinned_slot_vertex_cap_ +
        active_skinning_vtx_cursor_;
    const uint32_t gpu_mesh_id =
        static_cast<uint32_t>(cpu_mesh_descs_.size()) +
        active_skinning_slot_ * fr.skinned_desc_capacity +
        active_skinning_desc_cursor_;

    GpuMeshDesc desc = cpu_mesh_descs_[it->second];
    desc.vertex_offset = static_cast<int32_t>(vtx_offset);
    // Conservative bounds expansion for dynamic skinned poses (1.5x radius)
    desc.sphere[3] *= 1.5f;

    auto* staging_descs = static_cast<GpuMeshDesc*>(fr.skinned_desc_staging_buf.alloc.mapped);
    staging_descs[active_skinning_desc_cursor_] = desc;

    skinned_entity_mesh_override_[entity_packed] = gpu_mesh_id;
    active_skinning_vtx_cursor_ += vertex_count;
    active_skinning_desc_cursor_ += 1;

    SkinnedTargetSlice slice{};
    slice.vertex_buffer = vertex_buf_.buffer;
    slice.byte_offset = static_cast<VkDeviceSize>(vtx_offset) * sizeof(assets::PackedVertex);
    slice.vertex_offset = vtx_offset;
    slice.gpu_mesh_id = gpu_mesh_id;
    return slice;
}

void Renderer::set_overlay_callback(OverlayCallback cb, void* user_data) noexcept {
    if (legacy_overlay_handle_ != 0u) {
        remove_overlay_callback(legacy_overlay_handle_);
        legacy_overlay_handle_ = 0u;
    }
    if (cb != nullptr) {
        legacy_overlay_handle_ = add_overlay_callback(cb, user_data, 100);
    }
}

uint32_t Renderer::add_overlay_callback(OverlayCallback cb, void* user_data, int32_t order) {
    if (cb == nullptr) {
        return 0u;
    }
    const uint32_t h = next_overlay_handle_++;
    if (next_overlay_handle_ == 0u) next_overlay_handle_ = 1u;
    overlay_callbacks_.push_back(OverlayEntry{h, order, cb, user_data});
    std::stable_sort(overlay_callbacks_.begin(), overlay_callbacks_.end(),
                     [](const OverlayEntry& a, const OverlayEntry& b) {
                         return a.order < b.order;
                     });
    return h;
}

void Renderer::remove_overlay_callback(uint32_t handle) noexcept {
    if (handle == 0u) return;
    overlay_callbacks_.erase(
        std::remove_if(overlay_callbacks_.begin(), overlay_callbacks_.end(),
                       [handle](const OverlayEntry& e) { return e.handle == handle; }),
        overlay_callbacks_.end());
    if (legacy_overlay_handle_ == handle) {
        legacy_overlay_handle_ = 0u;
    }
}

void Renderer::clear_overlay_callbacks() noexcept {
    overlay_callbacks_.clear();
    legacy_overlay_handle_ = 0u;
}

Result<FrameStats> Renderer::render_world(const ecs::World& world,
                                          const assets::AssetRegistry& assets) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }

    const auto cpu_start = std::chrono::steady_clock::now();

    // Handle swapchain resize in windowed mode
    if (!config_.headless && config_.window && config_.window->was_resized()) {
        const uint32_t nw = config_.window->width();
        const uint32_t nh = config_.window->height();
        if (nw > 0 && nh > 0) {
            ctx_.vk().device_wait_idle(ctx_.device());
            config_.width = nw;
            config_.height = nh;
            if (auto st = create_render_targets(nw, nh); !st) return std::unexpected(st.error());
            if (auto st = create_swapchain(nw, nh); !st) return std::unexpected(st.error());
            for (FrameResources& f : frames_) {
                write_frame_descriptors(f);
            }
            config_.window->clear_resized();
        }
    }

    const uint32_t slot = static_cast<uint32_t>(frame_index_ % kMaxFramesInFlight);
    const uint32_t prev_slot = (slot + kMaxFramesInFlight - 1u) % kMaxFramesInFlight;
    FrameResources& fr = frames_[slot];
    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();

    if (const VkResult r = vk.wait_for_fences(dev, 1, &fr.in_flight_fence, VK_TRUE, UINT64_MAX);
        r != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "vkWaitForFences failed"));
    }

    // Estimate skinned vertices needed if skinning callback is registered
    uint32_t est_skinned_verts = 0;
    if (skinning_cb_ != nullptr) {
        world.each<ecs::SkinnedMeshComponent, ecs::MeshRendererComponent>(
            [&](ecs::Entity, const ecs::SkinnedMeshComponent&, const ecs::MeshRendererComponent& mr) {
                if (const auto* md = assets.get_mesh(mr.mesh_asset_id)) {
                    est_skinned_verts += static_cast<uint32_t>(md->vertices.size());
                }
            });
    }

    if (auto st = sync_mesh_pool(assets, est_skinned_verts); !st) {
        return std::unexpected(st.error());
    }
    if (auto st = sync_texture_pool(assets); !st) {
        return std::unexpected(st.error());
    }

    // Non-stalling readback of timestamps & draw counts from slot's previous execution
    if (fr.query_submitted) {
        uint64_t ts[16]{};
        const VkResult qr = vk.get_query_pool_results(
            dev, fr.timestamp_pool, 0, 8, 8 * sizeof(uint64_t), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        const double ns_to_ms = static_cast<double>(ctx_.timestamp_period_ns()) * 1e-6;
        if (qr == VK_SUCCESS) {
            last_stats_.cull_ms = static_cast<float>((ts[1] - ts[0]) * ns_to_ms);
            last_stats_.shadow_ms = static_cast<float>((ts[3] - ts[2]) * ns_to_ms);
            last_stats_.pbr_ms = static_cast<float>((ts[5] - ts[4]) * ns_to_ms);
            last_stats_.tonemap_ms = static_cast<float>((ts[7] - ts[6]) * ns_to_ms);
            last_stats_.total_gpu_ms = static_cast<float>((ts[7] - ts[0]) * ns_to_ms);
        }
        auto read_opt_pair = [&](uint32_t bit, uint32_t q_start, float& out_ms) {
            if ((fr.submitted_nextgen_mask & bit) != 0u) {
                uint64_t pair[2]{};
                if (vk.get_query_pool_results(dev, fr.timestamp_pool, q_start, 2, sizeof(pair), pair,
                                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                    out_ms = static_cast<float>((pair[1] - pair[0]) * ns_to_ms);
                }
            } else {
                out_ms = 0.0f;
            }
        };
        read_opt_pair(1u << 2, 8, last_stats_.gi_ms);
        read_opt_pair(1u << 4, 10, last_stats_.ssao_ms);
        read_opt_pair(1u << 5, 12, last_stats_.bloom_ms);
        read_opt_pair(1u << 6, 14, last_stats_.taa_ms);

        if (fr.count_readback_buf.alloc.mapped) {
            const uint32_t* counts = static_cast<const uint32_t*>(fr.count_readback_buf.alloc.mapped);
            last_stats_.main_visible_draws = counts[0];
            last_stats_.shadow_visible_draws = counts[1];
            last_stats_.meshlet_visible_draws = ((fr.submitted_nextgen_mask & 2u) != 0u) ? counts[0] : 0u;
            last_stats_.lod_draw_counts[0] = counts[2];
            last_stats_.lod_draw_counts[1] = counts[3];
            last_stats_.lod_draw_counts[2] = counts[4];
        }
    }

    // Rebuild this slot's cached RenderGraph only if init/resize/toggles changed
    const uint64_t want_sig = compute_graph_signature();
    if (fr.graph_signature != want_sig) {
        vk.device_wait_idle(dev);
        if (auto st = rebuild_frame_graph(fr, slot); !st) {
            return std::unexpected(st.error());
        }
    }

    // Acquire swapchain image if windowed
    uint32_t swap_idx = 0;
    if (!config_.headless) {
        const VkResult acq = vk.acquire_next_image_khr(
            dev, swapchain_, UINT64_MAX, fr.image_available_sem, VK_NULL_HANDLE, &swap_idx);
        if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
            ctx_.vk().device_wait_idle(dev);
            if (auto st = create_swapchain(config_.width, config_.height); !st) {
                return std::unexpected(st.error());
            }
            return last_stats_;
        }
        if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkAcquireNextImageKHR failed"));
        }
    }

    // Begin command buffer so optional M2 skinning callback can record directly into vertex_buf_
    vk.reset_fences(dev, 1, &fr.in_flight_fence);
    vk.reset_command_pool(dev, fr.cmd_pool, 0);

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.begin_command_buffer(fr.cmd, &cbbi);
    vk.cmd_reset_query_pool(fr.cmd, fr.timestamp_pool, 0, 16);

    // M2 Skinning Hook
    skinned_entity_mesh_override_.clear();
    if (skinning_cb_ != nullptr) {
        active_skinning_slot_ = slot;
        active_skinning_vtx_cursor_ = 0;
        active_skinning_desc_cursor_ = 0;

        SkinningDispatchContext sctx{fr.cmd, slot, &vk};
        skinning_cb_(sctx, skinning_user_data_);

        if (active_skinning_desc_cursor_ > 0) {
            const VkDeviceSize copy_bytes =
                static_cast<VkDeviceSize>(active_skinning_desc_cursor_) * sizeof(GpuMeshDesc);
            const VkDeviceSize dst_off =
                static_cast<VkDeviceSize>(cpu_mesh_descs_.size() + slot * fr.skinned_desc_capacity) * sizeof(GpuMeshDesc);
            VkBufferCopy cpy{0, dst_off, copy_bytes};
            vk.cmd_copy_buffer(fr.cmd, fr.skinned_desc_staging_buf.buffer, mesh_desc_buf_.buffer, 1, &cpy);

            VkBufferMemoryBarrier2 bmbs[2]{};
            bmbs[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            bmbs[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bmbs[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bmbs[0].dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
            bmbs[0].dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
            bmbs[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmbs[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmbs[0].buffer = vertex_buf_.buffer;
            bmbs[0].offset = 0;
            bmbs[0].size = VK_WHOLE_SIZE;

            bmbs[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            bmbs[1].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            bmbs[1].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            bmbs[1].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bmbs[1].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            bmbs[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmbs[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmbs[1].buffer = mesh_desc_buf_.buffer;
            bmbs[1].offset = 0;
            bmbs[1].size = VK_WHOLE_SIZE;

            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.bufferMemoryBarrierCount = 2;
            dep.pBufferMemoryBarriers = bmbs;
            vk.cmd_pipeline_barrier2(fr.cmd, &dep);
        }
    }

    // Extract camera & directional light from ECS
    Vec3 cam_pos(0.0f, 5.0f, 15.0f);
    Vec3 cam_fwd(0.0f, -0.25f, -1.0f);
    Vec3 cam_up(0.0f, 1.0f, 0.0f);
    float fov_deg = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    bool found_primary_cam = false;

    world.each<ecs::CameraComponent, ecs::TransformComponent>(
        [&](ecs::Entity, const ecs::CameraComponent& cc, const ecs::TransformComponent& tf) {
            if (!found_primary_cam || cc.primary) {
                const Mat4 wm = tf.dirty
                    ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(1.0f))
                    : tf.world_matrix;
                cam_pos = wm.cols[3].xyz();
                cam_up = normalize(wm.cols[1].xyz());
                cam_fwd = normalize(-wm.cols[2].xyz());
                fov_deg = cc.fov_y_deg;
                near_z = std::max(cc.near_z, 0.01f);
                far_z = std::max(cc.far_z, near_z + 1.0f);
                found_primary_cam = true;
            }
        });

    Vec3 sun_dir = normalize(Vec3(-0.4f, -1.0f, -0.3f));
    Float3 sun_color{1.0f, 0.96f, 0.9f};
    float sun_intensity = 3.0f;
    bool found_light = false;
    world.each<ecs::DirectionalLightComponent>(
        [&](ecs::Entity, const ecs::DirectionalLightComponent& lc) {
            if (!found_light) {
                sun_dir = normalize(Vec3(lc.direction));
                if (length_sq(sun_dir) < 1e-6f) {
                    sun_dir = normalize(Vec3(-0.4f, -1.0f, -0.3f));
                }
                sun_color = lc.color;
                sun_intensity = lc.intensity;
                found_light = true;
            }
        });

    auto resolve_tex_slot = [&](uint64_t tex_id, uint32_t fallback) -> uint32_t {
        if (tex_id == 0) return fallback;
        auto tit = asset_to_bindless_slot_.find(tex_id);
        return (tit != asset_to_bindless_slot_.end()) ? tit->second : fallback;
    };

    // Gather renderable instances + materials + previous transforms from ECS
    cpu_instances_.clear();
    cpu_prev_instances_.clear();
    cpu_materials_.clear();
    cpu_materials_.push_back(GpuMaterialData{});

    uint32_t max_draw_cmds = 0;

    world.each<ecs::TransformComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::MeshRendererComponent& mr) {
            if (!mr.visible) {
                return;
            }

            uint32_t gpu_mesh_id = UINT32_MAX;
            bool is_skinned_override = false;
            if (auto oit = skinned_entity_mesh_override_.find(e.packed());
                oit != skinned_entity_mesh_override_.end()) {
                gpu_mesh_id = oit->second;
                is_skinned_override = true;
            } else {
                auto it = asset_to_gpu_mesh_.find(mr.mesh_asset_id);
                if (it == asset_to_gpu_mesh_.end()) {
                    return;
                }
                gpu_mesh_id = it->second;
            }

            const Mat4 wm = tf.dirty
                ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(tf.scale))
                : tf.world_matrix;

            uint32_t mat_id = 0;
            if (const auto* mc = world.get<ecs::MaterialComponent>(e)) {
                mat_id = static_cast<uint32_t>(cpu_materials_.size());
                GpuMaterialData gm{};
                gm.base_color[0] = mc->base_color.x;
                gm.base_color[1] = mc->base_color.y;
                gm.base_color[2] = mc->base_color.z;
                gm.base_color[3] = mc->base_color.w;
                gm.metallic = mc->metallic;
                gm.roughness = mc->roughness;
                gm.emissive = mc->emissive;
                gm.flags = mc->flags;
                gm.albedo_tex_idx = resolve_tex_slot(mc->albedo_tex_id, 0u);
                gm.normal_tex_idx = resolve_tex_slot(mc->normal_tex_id, 1u);
                gm.orm_tex_idx = resolve_tex_slot(mc->orm_tex_id, 2u);
                gm.emissive_tex_idx = resolve_tex_slot(mc->emissive_tex_id, 3u);
                cpu_materials_.push_back(gm);
            }

            GpuInstanceData inst{};
            pack_mat4_3x4(wm, inst.model_rows);
            inst.mesh_id = gpu_mesh_id;
            inst.material_id = mat_id;
            inst.color_rgba8 = 0xFFFFFFFFu;
            inst.flags = 1u | (mr.cast_shadows ? 2u : 0u) | ((mr.lod_bias & 3u) << 8u);
            cpu_instances_.push_back(inst);

            GpuPrevTransform prev_t{};
            auto pit = prev_entity_models_.find(e.packed());
            if (pit != prev_entity_models_.end()) {
                std::memcpy(prev_t.model_rows, pit->second.data(), sizeof(prev_t.model_rows));
            } else {
                std::memcpy(prev_t.model_rows, inst.model_rows, sizeof(prev_t.model_rows));
            }
            cpu_prev_instances_.push_back(prev_t);

            std::array<float, 12> cur_arr{};
            std::memcpy(cur_arr.data(), inst.model_rows, sizeof(inst.model_rows));
            prev_entity_models_[e.packed()] = cur_arr;

            if (config_.enable_meshlets && !is_skinned_override && gpu_mesh_id < cpu_mesh_lod_descs_.size()) {
                const GpuMeshLodDesc& ldesc = cpu_mesh_lod_descs_[gpu_mesh_id];
                uint32_t m_max = 1;
                for (uint32_t l = 0; l < ldesc.lod_count; ++l) {
                    m_max = std::max(m_max, ldesc.lods[l].meshlet_count);
                }
                max_draw_cmds += m_max;
            } else {
                max_draw_cmds += 1u;
            }
        });

    const uint32_t inst_count = static_cast<uint32_t>(cpu_instances_.size());
    const uint32_t mat_count = static_cast<uint32_t>(cpu_materials_.size());

    if (auto st = ensure_frame_capacity(fr, inst_count, mat_count, max_draw_cmds); !st) {
        return std::unexpected(st.error());
    }

    // Build camera & directional light matrices (+ Halton jitter for TAA)
    const float aspect = static_cast<float>(config_.width) / static_cast<float>(config_.height);
    const Mat4 view = Mat4::look_at(cam_pos, cam_pos + cam_fwd, cam_up);
    const Mat4 proj = Mat4::perspective_vk(radians(fov_deg), aspect, near_z, far_z);
    const Mat4 view_proj = proj * view;

    float jx = 0.0f;
    float jy = 0.0f;
    Mat4 jittered_proj = proj;
    if (config_.enable_taa) {
        const uint32_t sample_idx = static_cast<uint32_t>((frame_index_ % 16u) + 1u);
        jx = (halton(sample_idx, 2) - 0.5f) * 2.0f / static_cast<float>(config_.width);
        jy = (halton(sample_idx, 3) - 0.5f) * 2.0f / static_cast<float>(config_.height);
        jittered_proj.cols[2].x += jx;
        jittered_proj.cols[2].y += jy;
    }
    const Mat4 jittered_view_proj = jittered_proj * view;
    const Frustum cam_frustum = Frustum::from_view_proj(view_proj);

    const Vec3 shadow_focus = cam_pos + cam_fwd * 12.0f;
    const Vec3 light_up = (std::abs(dot(sun_dir, Vec3(0.0f, 1.0f, 0.0f))) > 0.98f)
        ? Vec3(0.0f, 0.0f, 1.0f)
        : Vec3(0.0f, 1.0f, 0.0f);
    const float ext = config_.shadow_ortho_half_extent;
    const Mat4 light_view = Mat4::look_at(shadow_focus - sun_dir * 60.0f, shadow_focus, light_up);
    const Mat4 light_proj = Mat4::ortho_vk(-ext, ext, -ext, ext, 0.5f, 160.0f);
    const Mat4 light_view_proj = light_proj * light_view;
    const Frustum light_frustum = Frustum::from_view_proj(light_view_proj);

    const uint32_t ng_mask =
        (config_.enable_bindless_textures ? 1u : 0u) |
        (config_.enable_meshlets ? 2u : 0u) |
        (config_.enable_gi ? 4u : 0u) |
        ((config_.enable_ssr || config_.enable_gi) ? 8u : 0u) |
        (config_.enable_ssao ? 16u : 0u) |
        (config_.enable_bloom ? 32u : 0u) |
        (config_.enable_taa ? 64u : 0u);

    GpuSceneUniforms ubo{};
    ubo.view = view;
    ubo.proj = proj;
    ubo.view_proj = view_proj;
    ubo.light_view_proj = light_view_proj;
    for (int i = 0; i < 6; ++i) {
        ubo.cam_frustum[i] = cam_frustum.planes[i];
        ubo.light_frustum[i] = light_frustum.planes[i];
    }
    ubo.camera_pos = Float4{cam_pos.x, cam_pos.y, cam_pos.z, config_.exposure};
    ubo.sun_dir = Float4{sun_dir.x, sun_dir.y, sun_dir.z, sun_intensity};
    ubo.sun_color = Float4{sun_color.x, sun_color.y, sun_color.z, config_.shadow_bias};
    ubo.ambient_color = Float4{config_.ambient_color.x, config_.ambient_color.y, config_.ambient_color.z, 1.0f};
    ubo.instance_count = inst_count;
    ubo.width = config_.width;
    ubo.height = config_.height;
    ubo.shadow_res = config_.shadow_map_size;
    ubo.inv_proj = proj.inverse();
    ubo.inv_view_proj = view_proj.inverse();
    ubo.prev_view_proj = has_prev_frame_ ? prev_view_proj_ : view_proj;
    ubo.jittered_view_proj = jittered_view_proj;
    ubo.gi_origin = Float4{-32.0f, -4.0f, -32.0f, 2.0f};
    ubo.gi_extent = Float4{64.0f, 16.0f, 64.0f, static_cast<float>(frame_index_)};
    ubo.post_params = Float4{
        config_.enable_ssao ? 0.65f : 0.0f,
        config_.enable_bloom ? 0.12f : 0.0f,
        config_.enable_taa ? 0.85f : 0.0f,
        (config_.enable_ssr || config_.enable_gi) ? 0.75f : 0.0f
    };
    ubo.nextgen_flags = ng_mask;
    ubo.frame_index = static_cast<uint32_t>(frame_index_);
    ubo.jitter_x = jx;
    ubo.jitter_y = jy;

    std::memcpy(fr.ubo_buf.alloc.mapped, &ubo, sizeof(ubo));
    if (inst_count > 0) {
        std::memcpy(fr.instance_buf.alloc.mapped, cpu_instances_.data(), inst_count * sizeof(GpuInstanceData));
        std::memcpy(fr.prev_instance_buf.alloc.mapped, cpu_prev_instances_.data(), inst_count * sizeof(GpuPrevTransform));
    }
    if (mat_count > 0) {
        std::memcpy(fr.material_buf.alloc.mapped, cpu_materials_.data(), mat_count * sizeof(GpuMaterialData));
    }

    fr.submitted_instances = inst_count;
    fr.submitted_nextgen_mask = ng_mask;

    // Sync external layouts & stages into cached RenderGraph and execute with zero per-frame allocs
    fr.graph.reset_transient_states();
    fr.graph.set_image_state(fr.rg_shadow, shadow_state_);
    fr.graph.set_image_state(fr.rg_hdr, hdr_state_);
    fr.graph.set_image_state(fr.rg_depth, depth_state_);
    fr.graph.set_image_state(fr.rg_ldr, ldr_state_);
    if (uses_nextgen_pbr() && pbr_nextgen_pipeline_ != VK_NULL_HANDLE) {
        fr.graph.set_image_state(fr.rg_velocity, velocity_state_);
        fr.graph.set_image_state(fr.rg_normal_roughness, normal_roughness_state_);
        fr.graph.set_image_state(fr.rg_gi_probes, gi_probe_states_[slot]);
        fr.graph.set_image_state(fr.rg_taa_history_read, taa_history_states_[prev_slot]);
        fr.graph.set_image_state(fr.rg_taa_history_write, taa_history_states_[slot]);
    }

    fr.graph.execute(fr.cmd, vk);

    // Sync persistent layouts & barrier states after graph execution
    shadow_state_ = fr.graph.get_image_state(fr.rg_shadow);
    hdr_state_ = fr.graph.get_image_state(fr.rg_hdr);
    depth_state_ = fr.graph.get_image_state(fr.rg_depth);
    ldr_state_ = fr.graph.get_image_state(fr.rg_ldr);
    shadow_img_.layout = shadow_state_.layout;
    hdr_img_.layout = hdr_state_.layout;
    depth_img_.layout = depth_state_.layout;
    ldr_img_.layout = ldr_state_.layout;
    if (uses_nextgen_pbr() && pbr_nextgen_pipeline_ != VK_NULL_HANDLE) {
        velocity_state_ = fr.graph.get_image_state(fr.rg_velocity);
        normal_roughness_state_ = fr.graph.get_image_state(fr.rg_normal_roughness);
        gi_probe_states_[slot] = fr.graph.get_image_state(fr.rg_gi_probes);
        taa_history_states_[prev_slot] = fr.graph.get_image_state(fr.rg_taa_history_read);
        taa_history_states_[slot] = fr.graph.get_image_state(fr.rg_taa_history_write);
        velocity_img_.layout = velocity_state_.layout;
        normal_roughness_img_.layout = normal_roughness_state_.layout;
        gi_probe_imgs_[slot].layout = gi_probe_states_[slot].layout;
        taa_history_imgs_[prev_slot].layout = taa_history_states_[prev_slot].layout;
        taa_history_imgs_[slot].layout = taa_history_states_[slot].layout;
    }

    // M3 / Rank 9 Overlay Hooks + Windowed Blit
    if (config_.headless) {
        if (!overlay_callbacks_.empty()) {
            VkImageMemoryBarrier2 bars[2]{};
            uint32_t bar_cnt = 0;

            bars[bar_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            bars[bar_cnt].srcStageMask = ldr_state_.stage == 0 ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : ldr_state_.stage;
            bars[bar_cnt].srcAccessMask = ldr_state_.access;
            bars[bar_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            bars[bar_cnt].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            bars[bar_cnt].oldLayout = ldr_state_.layout;
            bars[bar_cnt].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            bars[bar_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[bar_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[bar_cnt].image = ldr_img_.image;
            bars[bar_cnt].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ++bar_cnt;

            if (depth_state_.layout != VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
                bars[bar_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                bars[bar_cnt].srcStageMask = depth_state_.stage == 0 ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : depth_state_.stage;
                bars[bar_cnt].srcAccessMask = depth_state_.access;
                bars[bar_cnt].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                bars[bar_cnt].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                bars[bar_cnt].oldLayout = depth_state_.layout;
                bars[bar_cnt].newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                bars[bar_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bars[bar_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bars[bar_cnt].image = depth_img_.image;
                bars[bar_cnt].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                ++bar_cnt;
                depth_state_.layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                depth_state_.stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                depth_state_.access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                depth_img_.layout = depth_state_.layout;
            }

            VkDependencyInfo dep0{};
            dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep0.imageMemoryBarrierCount = bar_cnt;
            dep0.pImageMemoryBarriers = bars;
            vk.cmd_pipeline_barrier2(fr.cmd, &dep0);

            OverlayRenderContext octx{
                fr.cmd, ldr_img_.view, VK_FORMAT_R8G8B8A8_UNORM,
                depth_img_.view, depth_img_.format,
                config_.width, config_.height, view_proj
            };
            for (const OverlayEntry& ov : overlay_callbacks_) {
                if (ov.cb) {
                    ov.cb(octx, ov.user_data);
                }
            }

            VkImageMemoryBarrier2 to_src{};
            to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_src.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            to_src.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            to_src.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            to_src.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            to_src.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            to_src.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_src.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_src.image = ldr_img_.image;
            to_src.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

            VkDependencyInfo dep1{};
            dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep1.imageMemoryBarrierCount = 1;
            dep1.pImageMemoryBarriers = &to_src;
            vk.cmd_pipeline_barrier2(fr.cmd, &dep1);
            ldr_state_ = RenderGraph::RGImageState{
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT
            };
            ldr_img_.layout = ldr_state_.layout;
        }
    } else {
        VkImageMemoryBarrier2 pre_blit[2]{};
        pre_blit[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        pre_blit[0].srcStageMask = ldr_state_.stage == 0 ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : ldr_state_.stage;
        pre_blit[0].srcAccessMask = ldr_state_.access;
        pre_blit[0].dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        pre_blit[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        pre_blit[0].oldLayout = ldr_state_.layout;
        pre_blit[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        pre_blit[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_blit[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_blit[0].image = ldr_img_.image;
        pre_blit[0].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        pre_blit[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        pre_blit[1].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        pre_blit[1].srcAccessMask = VK_ACCESS_2_NONE;
        pre_blit[1].dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        pre_blit[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        pre_blit[1].oldLayout = swapchain_layouts_[swap_idx];
        pre_blit[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        pre_blit[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_blit[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_blit[1].image = swapchain_images_[swap_idx];
        pre_blit[1].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        VkDependencyInfo dep_pre{};
        dep_pre.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep_pre.imageMemoryBarrierCount = 2;
        dep_pre.pImageMemoryBarriers = pre_blit;
        vk.cmd_pipeline_barrier2(fr.cmd, &dep_pre);

        VkImageBlit blit{};
        blit.srcSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[0] = VkOffset3D{0, 0, 0};
        blit.srcOffsets[1] = VkOffset3D{static_cast<int32_t>(ldr_img_.width),
                                        static_cast<int32_t>(ldr_img_.height), 1};
        blit.dstSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[0] = VkOffset3D{0, 0, 0};
        blit.dstOffsets[1] = VkOffset3D{static_cast<int32_t>(swapchain_extent_.width),
                                        static_cast<int32_t>(swapchain_extent_.height), 1};
        vk.cmd_blit_image(fr.cmd, ldr_img_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          swapchain_images_[swap_idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          1, &blit, VK_FILTER_LINEAR);
        ldr_state_ = RenderGraph::RGImageState{
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT
        };
        ldr_img_.layout = ldr_state_.layout;

        if (!overlay_callbacks_.empty()) {
            VkImageMemoryBarrier2 bars[2]{};
            uint32_t bar_cnt = 0;

            bars[bar_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            bars[bar_cnt].srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            bars[bar_cnt].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            bars[bar_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            bars[bar_cnt].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            bars[bar_cnt].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bars[bar_cnt].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            bars[bar_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[bar_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[bar_cnt].image = swapchain_images_[swap_idx];
            bars[bar_cnt].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ++bar_cnt;

            if (depth_state_.layout != VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
                bars[bar_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                bars[bar_cnt].srcStageMask = depth_state_.stage == 0 ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : depth_state_.stage;
                bars[bar_cnt].srcAccessMask = depth_state_.access;
                bars[bar_cnt].dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                bars[bar_cnt].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                bars[bar_cnt].oldLayout = depth_state_.layout;
                bars[bar_cnt].newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                bars[bar_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bars[bar_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bars[bar_cnt].image = depth_img_.image;
                bars[bar_cnt].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                ++bar_cnt;
                depth_state_.layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                depth_state_.stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                depth_state_.access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                depth_img_.layout = depth_state_.layout;
            }

            VkDependencyInfo dep_att{};
            dep_att.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep_att.imageMemoryBarrierCount = bar_cnt;
            dep_att.pImageMemoryBarriers = bars;
            vk.cmd_pipeline_barrier2(fr.cmd, &dep_att);

            OverlayRenderContext octx{
                fr.cmd, swapchain_views_[swap_idx], swapchain_format_,
                depth_img_.view, depth_img_.format,
                swapchain_extent_.width, swapchain_extent_.height, view_proj
            };
            for (const OverlayEntry& ov : overlay_callbacks_) {
                if (ov.cb) {
                    ov.cb(octx, ov.user_data);
                }
            }

            VkImageMemoryBarrier2 to_pres{};
            to_pres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_pres.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            to_pres.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            to_pres.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
            to_pres.dstAccessMask = VK_ACCESS_2_NONE;
            to_pres.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            to_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            to_pres.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_pres.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_pres.image = swapchain_images_[swap_idx];
            to_pres.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

            VkDependencyInfo dep_pres{};
            dep_pres.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep_pres.imageMemoryBarrierCount = 1;
            dep_pres.pImageMemoryBarriers = &to_pres;
            vk.cmd_pipeline_barrier2(fr.cmd, &dep_pres);
        } else {
            VkImageMemoryBarrier2 to_pres{};
            to_pres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_pres.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            to_pres.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            to_pres.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
            to_pres.dstAccessMask = VK_ACCESS_2_NONE;
            to_pres.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            to_pres.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_pres.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_pres.image = swapchain_images_[swap_idx];
            to_pres.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

            VkDependencyInfo dep_pres{};
            dep_pres.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep_pres.imageMemoryBarrierCount = 1;
            dep_pres.pImageMemoryBarriers = &to_pres;
            vk.cmd_pipeline_barrier2(fr.cmd, &dep_pres);
        }
        swapchain_layouts_[swap_idx] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    }

    // Copy 20 bytes of draw counts to host-visible readback buffer for non-stalling stats
    {
        VkBufferMemoryBarrier2 bmb{};
        bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        bmb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        bmb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.buffer = fr.count_buf.buffer;
        bmb.offset = 0;
        bmb.size = 20;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers = &bmb;
        vk.cmd_pipeline_barrier2(fr.cmd, &dep);

        VkBufferCopy cpy{0, 0, 20};
        vk.cmd_copy_buffer(fr.cmd, fr.count_buf.buffer, fr.count_readback_buf.buffer, 1, &cpy);
    }

    vk.end_command_buffer(fr.cmd);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &fr.cmd;

    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (!config_.headless) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &fr.image_available_sem;
        si.pWaitDstStageMask = &wait_stage;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &fr.render_finished_sem;
    }

    if (const VkResult r = vk.queue_submit(ctx_.graphics_queue(), 1, &si, fr.in_flight_fence); r != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "vkQueueSubmit failed"));
    }

    if (!config_.headless) {
        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &fr.render_finished_sem;
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain_;
        pi.pImageIndices = &swap_idx;
        const VkResult pres = vk.queue_present_khr(ctx_.graphics_queue(), &pi);
        if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
            ctx_.vk().device_wait_idle(dev);
            (void)create_swapchain(config_.width, config_.height);
        } else if (pres != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkQueuePresentKHR failed"));
        }
    }

    prev_view_proj_ = view_proj;
    has_prev_frame_ = true;

    fr.query_submitted = true;
    last_submitted_slot_ = slot;
    ++frame_index_;

    const auto cpu_end = std::chrono::steady_clock::now();
    last_stats_.total_instances = inst_count;
    last_stats_.cpu_record_ms = std::chrono::duration<float, std::milli>(cpu_end - cpu_start).count();
    if (ctx_.validation_required()) {
        if (auto vst = ctx_.check_validation_errors(); !vst) {
            return std::unexpected(vst.error());
        }
    }
    return last_stats_;
}

Status Renderer::flush_and_readback_stats(FrameStats& out_stats) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (frame_index_ == 0) {
        out_stats = FrameStats{};
        return {};
    }

    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();
    const FrameResources& fr = frames_[last_submitted_slot_];

    if (const VkResult r = vk.wait_for_fences(dev, 1, &fr.in_flight_fence, VK_TRUE, UINT64_MAX);
        r != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "vkWaitForFences failed"));
    }

    if (fr.query_submitted) {
        uint64_t ts[8]{};
        const VkResult qr = vk.get_query_pool_results(
            dev, fr.timestamp_pool, 0, 8, sizeof(ts), ts, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        const double ns_to_ms = static_cast<double>(ctx_.timestamp_period_ns()) * 1e-6;
        if (qr == VK_SUCCESS) {
            last_stats_.cull_ms = static_cast<float>((ts[1] - ts[0]) * ns_to_ms);
            last_stats_.shadow_ms = static_cast<float>((ts[3] - ts[2]) * ns_to_ms);
            last_stats_.pbr_ms = static_cast<float>((ts[5] - ts[4]) * ns_to_ms);
            last_stats_.tonemap_ms = static_cast<float>((ts[7] - ts[6]) * ns_to_ms);
            last_stats_.total_gpu_ms = static_cast<float>((ts[7] - ts[0]) * ns_to_ms);
        }
        auto read_opt_pair = [&](uint32_t bit, uint32_t q_start, float& out_ms) {
            if ((fr.submitted_nextgen_mask & bit) != 0u) {
                uint64_t pair[2]{};
                if (vk.get_query_pool_results(dev, fr.timestamp_pool, q_start, 2, sizeof(pair), pair,
                                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    out_ms = static_cast<float>((pair[1] - pair[0]) * ns_to_ms);
                }
            } else {
                out_ms = 0.0f;
            }
        };
        read_opt_pair(1u << 2, 8, last_stats_.gi_ms);
        read_opt_pair(1u << 4, 10, last_stats_.ssao_ms);
        read_opt_pair(1u << 5, 12, last_stats_.bloom_ms);
        read_opt_pair(1u << 6, 14, last_stats_.taa_ms);

        if (fr.count_readback_buf.alloc.mapped) {
            const uint32_t* counts = static_cast<const uint32_t*>(fr.count_readback_buf.alloc.mapped);
            last_stats_.main_visible_draws = counts[0];
            last_stats_.shadow_visible_draws = counts[1];
            last_stats_.meshlet_visible_draws = ((fr.submitted_nextgen_mask & 2u) != 0u) ? counts[0] : 0u;
            last_stats_.lod_draw_counts[0] = counts[2];
            last_stats_.lod_draw_counts[1] = counts[3];
            last_stats_.lod_draw_counts[2] = counts[4];
        }
        last_stats_.total_instances = fr.submitted_instances;
    }

    out_stats = last_stats_;
    if (ctx_.validation_required()) {
        if (auto vst = ctx_.check_validation_errors(); !vst) {
            return vst;
        }
    }
    return {};
}

Status Renderer::dump_ppm(const std::filesystem::path& out_path) {
    if (!initialized_ || !ldr_img_.is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }

    const auto& vk = ctx_.vk();
    vk.device_wait_idle(ctx_.device());

    const uint32_t w = ldr_img_.width;
    const uint32_t h = ldr_img_.height;
    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(w) * h * 4ULL;

    auto staging_res = ctx_.create_buffer(
        byte_size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!staging_res) return std::unexpected(staging_res.error());
    rhi::GpuBuffer staging = *staging_res;

    const VkImageLayout prev_layout = ldr_img_.layout;
    Status st = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        if (prev_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier2 imb{};
            imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            imb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            imb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            imb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            imb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            imb.oldLayout = prev_layout;
            imb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.image = ldr_img_.image;
            imb.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &imb;
            vk.cmd_pipeline_barrier2(cmd, &dep);
        }

        VkBufferImageCopy region{};
        region.bufferOffset = 0;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageOffset = VkOffset3D{0, 0, 0};
        region.imageExtent = VkExtent3D{w, h, 1};
        vk.cmd_copy_image_to_buffer(cmd, ldr_img_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    staging.buffer, 1, &region);
    });

    if (!st) {
        ctx_.destroy_buffer(staging);
        return st;
    }
    ldr_state_ = RenderGraph::RGImageState{
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_READ_BIT
    };
    ldr_img_.layout = ldr_state_.layout;

    if (out_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_path.parent_path(), ec);
    }

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        ctx_.destroy_buffer(staging);
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to open PPM output path: " + out_path.string()));
    }

    const std::string header = std::format("P6\n{} {}\n255\n", w, h);
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));

    const uint8_t* rgba = static_cast<const uint8_t*>(staging.alloc.mapped);
    std::vector<uint8_t> rgb_row(static_cast<size_t>(w) * 3);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* src_row = rgba + static_cast<size_t>(y) * w * 4;
        for (uint32_t x = 0; x < w; ++x) {
            rgb_row[x * 3 + 0] = src_row[x * 4 + 0];
            rgb_row[x * 3 + 1] = src_row[x * 4 + 1];
            rgb_row[x * 3 + 2] = src_row[x * 4 + 2];
        }
        ofs.write(reinterpret_cast<const char*>(rgb_row.data()), static_cast<std::streamsize>(rgb_row.size()));
    }

    const bool ok = ofs.good();
    ctx_.destroy_buffer(staging);
    if (!ok) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed writing PPM pixels"));
    }
    return {};
}

rhi::VramStats Renderer::vram_stats() const {
    return ctx_.allocator().query_vram_stats();
}

void Renderer::shutdown() noexcept {
    if (ctx_.is_initialized() && ctx_.vk().device_wait_idle) {
        ctx_.vk().device_wait_idle(ctx_.device());
    }

    destroy_frame_resources();
    destroy_pipelines();

    if (ctx_.is_initialized()) {
        ctx_.destroy_buffer(vertex_buf_);
        ctx_.destroy_buffer(index_buf_);
        ctx_.destroy_buffer(mesh_desc_buf_);
        ctx_.destroy_buffer(mesh_lod_buf_);
        ctx_.destroy_buffer(meshlet_buf_);
        destroy_textures();

        auto destroy_samp = [&](VkSampler& s) {
            if (s != VK_NULL_HANDLE && ctx_.vk().destroy_sampler) {
                ctx_.vk().destroy_sampler(ctx_.device(), s, nullptr);
                s = VK_NULL_HANDLE;
            }
        };
        destroy_samp(linear_sampler_);
        destroy_samp(shadow_sampler_);
        destroy_samp(tex_sampler_);
        destroy_samp(depth_sampler_);
    }

    destroy_render_targets();
    destroy_swapchain();

    if (surface_ != VK_NULL_HANDLE && ctx_.instance() != VK_NULL_HANDLE && ctx_.vk().destroy_surface_khr) {
        ctx_.vk().destroy_surface_khr(ctx_.instance(), surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }

    ctx_.shutdown();

    asset_to_gpu_mesh_.clear();
    cpu_vertices_.clear();
    cpu_indices_.clear();
    cpu_mesh_descs_.clear();
    cpu_mesh_lod_descs_.clear();
    cpu_meshlets_.clear();
    cpu_instances_.clear();
    cpu_prev_instances_.clear();
    cpu_materials_.clear();
    prev_entity_models_.clear();
    skinned_entity_mesh_override_.clear();
    gpu_vertex_capacity_ = 0;
    gpu_index_capacity_ = 0;
    gpu_mesh_desc_capacity_ = 0;
    gpu_meshlet_capacity_ = 0;
    uploaded_vertices_ = 0;
    uploaded_indices_ = 0;
    uploaded_mesh_descs_ = 0;
    uploaded_mesh_lods_ = 0;
    uploaded_meshlets_ = 0;
    mesh_has_meshlets_.clear();
    skinned_slot_vertex_cap_ = 0;
    has_prev_frame_ = false;
    frame_index_ = 0;
    last_alias_savings_bytes_ = 0;
    last_aliased_bytes_ = 0;
    last_unaliased_bytes_ = 0;
    clear_overlay_callbacks();
    initialized_ = false;
}

} // namespace stratum::render
