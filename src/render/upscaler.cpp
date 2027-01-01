#include "stratum/render/upscaler.hpp"

#include "stratum/core/log.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <cstring>
#include <format>
#include <vector>

namespace stratum::render {

namespace {

[[nodiscard]] Result<VkShaderModule> create_upscaler_shader_module(rhi::VkContext& ctx,
                                                                   const uint32_t* spirv,
                                                                   size_t byte_size) {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = byte_size;
    smci.pCode = spirv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx.vk().create_shader_module(ctx.device(), &smci, nullptr, &mod) != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscaler shader module"));
    }
    return mod;
}

[[nodiscard]] VkImageMemoryBarrier2 make_img_barrier(VkImage img,
                                                     VkImageLayout old_l,
                                                     VkImageLayout new_l,
                                                     VkPipelineStageFlags2 src_stage,
                                                     VkAccessFlags2 src_access,
                                                     VkPipelineStageFlags2 dst_stage,
                                                     VkAccessFlags2 dst_access) noexcept {
    VkImageMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    b.oldLayout = old_l;
    b.newLayout = new_l;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    return b;
}

// Adapter wrapping an external PluginManager upscaler provider into ITemporalUpscaler.
class PluginUpscalerAdapter final : public ITemporalUpscaler {
public:
    explicit PluginUpscalerAdapter(plugin::RegisteredUpscalerProviderInfo info)
        : info_(std::move(info)) {}

    ~PluginUpscalerAdapter() override { shutdown(); }

    [[nodiscard]] UpscalerBackend backend() const noexcept override { return UpscalerBackend::Plugin; }
    [[nodiscard]] std::string_view name() const noexcept override { return info_.name; }
    [[nodiscard]] bool is_initialized() const noexcept override { return initialized_; }
    [[nodiscard]] bool runtime_detected() const noexcept override { return true; }
    [[nodiscard]] bool sdk_payload_present() const noexcept override { return true; }
    [[nodiscard]] bool hardware_supported() const noexcept override { return supported_; }
    [[nodiscard]] std::string_view probe_detail() const noexcept override { return detail_; }

    [[nodiscard]] Status init(rhi::VkContext& ctx, const UpscalerCreateDesc& desc) override {
        shutdown();
        ctx_ = &ctx;
        desc_ = desc;
        cached_views_.fill(UpscalerPassViews{});

        StratumPluginUpscalerInitDesc init_desc{};
        init_desc.struct_size = static_cast<uint32_t>(sizeof(StratumPluginUpscalerInitDesc));
        init_desc.render_width = desc.render_width;
        init_desc.render_height = desc.render_height;
        init_desc.display_width = desc.display_width;
        init_desc.display_height = desc.display_height;
        init_desc.quality_mode = static_cast<uint32_t>(desc.quality);
        init_desc.sharpness = desc.sharpness;
        init_desc.vk_instance = reinterpret_cast<void*>(ctx.instance());
        init_desc.vk_physical_device = reinterpret_cast<void*>(ctx.physical_device());
        init_desc.vk_device = reinterpret_cast<void*>(ctx.device());
        init_desc.vk_get_instance_proc_addr = reinterpret_cast<void*>(ctx.vk().get_instance_proc_addr);
        init_desc.vk_get_device_proc_addr = reinterpret_cast<void*>(ctx.vk().get_device_proc_addr);

        if (info_.is_supported && info_.is_supported(&init_desc, info_.user_data) == 0) {
            supported_ = false;
            detail_ = std::format("Plugin upscaler '{}' reported unsupported on current device", info_.name);
            return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
        }

        const int32_t rc = info_.init ? info_.init(&init_desc, info_.user_data) : STRATUM_PLUGIN_ERR_INTERNAL;
        if (rc != STRATUM_PLUGIN_OK) {
            supported_ = false;
            detail_ = std::format("Plugin upscaler '{}' init failed (code {})", info_.name, rc);
            return std::unexpected(make_error(ErrorCode::PluginError, detail_));
        }

        supported_ = true;
        initialized_ = true;
        healthy_detail_ = std::format("Plugin '{}' upscaler '{}' active", info_.plugin_name, info_.name);
        detail_ = healthy_detail_;
        return {};
    }

    [[nodiscard]] Status resize(const UpscalerCreateDesc& desc) override {
        if (!ctx_) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Plugin upscaler not bound to VkContext"));
        }
        return init(*ctx_, desc);
    }

    void update_pass_views(uint32_t slot, const UpscalerPassViews& views) override {
        if (slot < cached_views_.size()) {
            cached_views_[slot] = views;
        }
    }

    void prepare_frame(uint32_t slot, const UpscalerDispatchDesc& desc) override {
        (void)slot;
        (void)desc;
    }

    [[nodiscard]] Status record_upscale(VkCommandBuffer cmd, uint32_t slot, const UpscalerDispatchDesc& desc) override {
        if (!initialized_) {
            detail_ = std::format("Plugin upscaler '{}' not initialized", info_.name);
            return std::unexpected(make_error(ErrorCode::PluginError, detail_));
        }
        const UpscalerPassViews& v =
            (desc.views.curr_hdr_view != VK_NULL_HANDLE)
                ? desc.views
                : cached_views_[slot % cached_views_.size()];
        StratumPluginUpscalerDispatchDesc d{};
        d.struct_size = static_cast<uint32_t>(sizeof(StratumPluginUpscalerDispatchDesc));
        d.vk_command_buffer = reinterpret_cast<void*>(cmd);
        d.render_width = desc_.render_width;
        d.render_height = desc_.render_height;
        d.display_width = desc_.display_width;
        d.display_height = desc_.display_height;
        d.frame_index = desc.frame_index;
        d.reset_history = desc.reset_history ? 1u : 0u;
        d.jitter_x_px = desc.curr_jitter_px.x;
        d.jitter_y_px = desc.curr_jitter_px.y;
        d.sharpness = desc.sharpness;
        d.exposure = desc.exposure;
        d.near_z = desc.near_z;
        d.far_z = desc.far_z;
        d.color_image = reinterpret_cast<void*>(v.curr_hdr_image);
        d.color_view = reinterpret_cast<void*>(v.curr_hdr_view);
        d.depth_image = reinterpret_cast<void*>(v.depth_image);
        d.depth_view = reinterpret_cast<void*>(v.depth_view);
        d.velocity_image = reinterpret_cast<void*>(v.velocity_image);
        d.velocity_view = reinterpret_cast<void*>(v.velocity_view);
        d.output_image = reinterpret_cast<void*>(v.out_upscaled_image);
        d.output_view = reinterpret_cast<void*>(v.out_upscaled_view);
        Status st = evaluate_plugin_upscaler_dispatch(info_.evaluate, d, info_.user_data, info_.name);
        if (!st) {
            detail_ = st.error().message;
            return st;
        }
        detail_ = healthy_detail_;
        return {};
    }

    void shutdown() noexcept override {
        if (initialized_ && info_.shutdown) {
            info_.shutdown(info_.user_data);
        }
        initialized_ = false;
        ctx_ = nullptr;
    }

private:
    plugin::RegisteredUpscalerProviderInfo info_{};
    rhi::VkContext* ctx_ = nullptr;
    UpscalerCreateDesc desc_{};
    std::array<UpscalerPassViews, 2> cached_views_{};
    bool supported_ = false;
    bool initialized_ = false;
    std::string healthy_detail_;
    std::string detail_;
};

} // namespace

// ============================================================================
// NativeTsrUpscaler Implementation
// ============================================================================

Status NativeTsrUpscaler::init(rhi::VkContext& ctx, const UpscalerCreateDesc& desc) {
    shutdown();
    ctx_ = &ctx;
    desc_ = desc;
    res_ = UpscalerResolution{
        std::max(desc.render_width, 2u),
        std::max(desc.render_height, 2u),
        std::max(desc.display_width, 2u),
        std::max(desc.display_height, 2u),
        static_cast<float>(std::max(desc.render_width, 2u)) / static_cast<float>(std::max(desc.display_width, 2u)),
        compute_upscaler_mip_lod_bias(desc.render_width, desc.display_width),
        compute_jitter_phase_count(desc.render_width, desc.display_width)
    };

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    // Create linear & nearest samplers
    {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = 0.0f;
        if (vk.create_sampler(dev, &sci, nullptr, &linear_sampler_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscaler linear sampler"));
        }

        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        if (vk.create_sampler(dev, &sci, nullptr, &nearest_sampler_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscaler nearest sampler"));
        }
    }

    if (auto st = create_pipelines(); !st) {
        shutdown();
        return st;
    }

    // Allocate per-slot UBOs & descriptor pool
    {
        const VkDescriptorPoolSize pool_sizes[3] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxSlots * 3u},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxSlots * 14u},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxSlots * 6u},
        };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kMaxSlots * 3u;
        dpci.poolSizeCount = 3u;
        dpci.pPoolSizes = pool_sizes;
        if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscaler descriptor pool"));
        }

        for (uint32_t s = 0u; s < kMaxSlots; ++s) {
            auto ubo_res = ctx_->create_buffer(
                sizeof(GpuUpscaleUniforms),
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (!ubo_res) {
                shutdown();
                return std::unexpected(ubo_res.error());
            }
            slots_[s].ubo_buf = *ubo_res;

            const VkDescriptorSetLayout layouts[3] = {
                prepare_set_layout_, accum_set_layout_, rcas_set_layout_
            };
            VkDescriptorSet sets[3]{};
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = desc_pool_;
            dsai.descriptorSetCount = 3u;
            dsai.pSetLayouts = layouts;
            if (vk.allocate_descriptor_sets(dev, &dsai, sets) != VK_SUCCESS) {
                shutdown();
                return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to allocate upscaler descriptor sets"));
            }
            slots_[s].prepare_set = sets[0];
            slots_[s].accum_set = sets[1];
            slots_[s].rcas_set = sets[2];
        }
    }

    if (auto st = allocate_images(); !st) {
        shutdown();
        return st;
    }

    for (uint32_t s = 0u; s < kMaxSlots; ++s) {
        write_static_descriptors(s);
    }

    history_needs_reset_ = true;
    initialized_ = true;
    detail_ = std::format("NativeTSR+RCAS ({}x{} -> {}x{}, {:.0f}% scale, lod_bias={:.2f}, {} phases)",
                          res_.render_width, res_.render_height,
                          res_.display_width, res_.display_height,
                          static_cast<double>(res_.scale_factor * 100.0f),
                          static_cast<double>(res_.mip_lod_bias),
                          res_.jitter_phase_count);
    return {};
}

Status NativeTsrUpscaler::create_pipelines() {
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    auto make_binding = [](uint32_t b, VkDescriptorType t) {
        VkDescriptorSetLayoutBinding lb{};
        lb.binding = b;
        lb.descriptorType = t;
        lb.descriptorCount = 1u;
        lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        return lb;
    };

    // 1. Prepare layout (0=UBO, 1..6=sampled, 7..10=storage)
    {
        const VkDescriptorSetLayoutBinding bindings[11] = {
            make_binding(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            make_binding(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
            make_binding(8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
            make_binding(9u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
            make_binding(10u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        };
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 11u;
        dslci.pBindings = bindings;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &prepare_set_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscale_prepare DSL"));
        }

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &prepare_set_layout_;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &prepare_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscale_prepare layout"));
        }

        auto sm = create_upscaler_shader_module(*ctx_, shaders::upscale_prepare_comp_spv,
                                                shaders::upscale_prepare_comp_spv_size);
        if (!sm) return std::unexpected(sm.error());
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = VkPipelineShaderStageCreateInfo{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
            VK_SHADER_STAGE_COMPUTE_BIT, *sm, "main", nullptr};
        cpci.layout = prepare_pipe_layout_;
        const VkResult r = vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &prepare_pipeline_);
        vk.destroy_shader_module(dev, *sm, nullptr);
        if (r != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscale_prepare pipeline"));
        }
    }

    // 2. Accumulate layout (0=UBO, 1..7=sampled, 8=storage)
    {
        const VkDescriptorSetLayoutBinding bindings[9] = {
            make_binding(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            make_binding(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(7u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        };
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 9u;
        dslci.pBindings = bindings;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &accum_set_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscale_accumulate DSL"));
        }

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &accum_set_layout_;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &accum_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscale_accumulate layout"));
        }

        auto sm = create_upscaler_shader_module(*ctx_, shaders::upscale_accumulate_comp_spv,
                                                shaders::upscale_accumulate_comp_spv_size);
        if (!sm) return std::unexpected(sm.error());
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = VkPipelineShaderStageCreateInfo{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
            VK_SHADER_STAGE_COMPUTE_BIT, *sm, "main", nullptr};
        cpci.layout = accum_pipe_layout_;
        const VkResult r = vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &accum_pipeline_);
        vk.destroy_shader_module(dev, *sm, nullptr);
        if (r != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscale_accumulate pipeline"));
        }
    }

    // 3. RCAS layout (0=UBO, 1=sampled, 2=storage)
    {
        const VkDescriptorSetLayoutBinding bindings[3] = {
            make_binding(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            make_binding(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            make_binding(2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        };
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 3u;
        dslci.pBindings = bindings;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &rcas_set_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscale_rcas DSL"));
        }

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &rcas_set_layout_;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &rcas_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscale_rcas layout"));
        }

        auto sm = create_upscaler_shader_module(*ctx_, shaders::upscale_rcas_comp_spv,
                                                shaders::upscale_rcas_comp_spv_size);
        if (!sm) return std::unexpected(sm.error());
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = VkPipelineShaderStageCreateInfo{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
            VK_SHADER_STAGE_COMPUTE_BIT, *sm, "main", nullptr};
        cpci.layout = rcas_pipe_layout_;
        const VkResult r = vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &rcas_pipeline_);
        vk.destroy_shader_module(dev, *sm, nullptr);
        if (r != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create upscale_rcas pipeline"));
        }
    }

    return {};
}

Status NativeTsrUpscaler::allocate_images() {
    destroy_images();

    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    auto z0 = ctx_->create_image(1u, 1u, VK_FORMAT_R8_UNORM,
                                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT);
    if (!z0) return std::unexpected(z0.error());
    default_zero_r8_img_ = *z0;

    auto dv = ctx_->create_image(res_.render_width, res_.render_height,
                                 VK_FORMAT_R16G16_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    if (!dv) {
        destroy_images();
        return std::unexpected(dv.error());
    }
    dilated_vel_img_ = *dv;

    auto rv = ctx_->create_image(res_.render_width, res_.render_height,
                                 VK_FORMAT_R8_UNORM, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    if (!rv) {
        destroy_images();
        return std::unexpected(rv.error());
    }
    reactive_img_ = *rv;

    auto tv = ctx_->create_image(res_.render_width, res_.render_height,
                                 VK_FORMAT_R8_UNORM, usage, VK_IMAGE_ASPECT_COLOR_BIT);
    if (!tv) {
        destroy_images();
        return std::unexpected(tv.error());
    }
    transparency_img_ = *tv;

    for (uint32_t i = 0u; i < kMaxSlots; ++i) {
        auto pd = ctx_->create_image(res_.render_width, res_.render_height,
                                     VK_FORMAT_R32_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT);
        if (!pd) {
            destroy_images();
            return std::unexpected(pd.error());
        }
        prev_depth_imgs_[i] = *pd;

        auto hi = ctx_->create_image(res_.display_width, res_.display_height,
                                     VK_FORMAT_R16G16B16A16_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT);
        if (!hi) {
            destroy_images();
            return std::unexpected(hi.error());
        }
        history_imgs_[i] = *hi;
    }

    // Clear all 8 internal images and transition cleanly into SHADER_READ_ONLY_OPTIMAL
    Status st = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_->vk();
        VkImage imgs[8] = {
            default_zero_r8_img_.image,
            dilated_vel_img_.image,
            reactive_img_.image,
            transparency_img_.image,
            prev_depth_imgs_[0].image,
            prev_depth_imgs_[1].image,
            history_imgs_[0].image,
            history_imgs_[1].image
        };

        VkImageMemoryBarrier2 to_dst[8]{};
        for (uint32_t i = 0u; i < 8u; ++i) {
            to_dst[i] = make_img_barrier(
                imgs[i],
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0ULL,
                VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        }
        VkDependencyInfo dep0{};
        dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep0.imageMemoryBarrierCount = 8u;
        dep0.pImageMemoryBarriers = to_dst;
        vk.cmd_pipeline_barrier2(cmd, &dep0);

        const VkClearColorValue zero_col{{0.0f, 0.0f, 0.0f, 0.0f}};
        const VkClearColorValue far_col{{500.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        for (uint32_t i = 0u; i < 8u; ++i) {
            const VkClearColorValue& cv = (i == 4u || i == 5u) ? far_col : zero_col;
            vk.cmd_clear_color_image(cmd, imgs[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1u, &rng);
        }

        VkImageMemoryBarrier2 to_ro[8]{};
        for (uint32_t i = 0u; i < 8u; ++i) {
            to_ro[i] = make_img_barrier(
                imgs[i],
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
        VkDependencyInfo dep1{};
        dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep1.imageMemoryBarrierCount = 8u;
        dep1.pImageMemoryBarriers = to_ro;
        vk.cmd_pipeline_barrier2(cmd, &dep1);
    });
    if (!st) {
        destroy_images();
        return st;
    }

    default_zero_r8_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    dilated_vel_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    reactive_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    transparency_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    prev_depth_imgs_[0].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    prev_depth_imgs_[1].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    history_imgs_[0].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    history_imgs_[1].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return {};
}

void NativeTsrUpscaler::destroy_images() noexcept {
    if (!ctx_) return;
    for (rhi::GpuImage& hi : history_imgs_) {
        ctx_->destroy_image(hi);
    }
    for (rhi::GpuImage& pd : prev_depth_imgs_) {
        ctx_->destroy_image(pd);
    }
    ctx_->destroy_image(transparency_img_);
    ctx_->destroy_image(reactive_img_);
    ctx_->destroy_image(dilated_vel_img_);
    ctx_->destroy_image(default_zero_r8_img_);
}

void NativeTsrUpscaler::write_static_descriptors(uint32_t slot) {
    if (!ctx_ || slot >= kMaxSlots) return;
    const SlotResources& sr = slots_[slot];
    const uint32_t read_slot = (slot + 1u) % kMaxSlots;
    const uint32_t write_slot = slot % kMaxSlots;

    const VkDescriptorBufferInfo ubo_bi{sr.ubo_buf.buffer, 0ULL, sizeof(GpuUpscaleUniforms)};
    const VkDescriptorImageInfo dv_st{VK_NULL_HANDLE, dilated_vel_img_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo rv_st{VK_NULL_HANDLE, reactive_img_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo tv_st{VK_NULL_HANDLE, transparency_img_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo pd_st{VK_NULL_HANDLE, prev_depth_imgs_[write_slot].view, VK_IMAGE_LAYOUT_GENERAL};

    const VkDescriptorImageInfo dv_sp{linear_sampler_, dilated_vel_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo rv_sp{linear_sampler_, reactive_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo tv_sp{linear_sampler_, transparency_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo pd_sp{linear_sampler_, prev_depth_imgs_[read_slot].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo hist_rd{linear_sampler_, history_imgs_[read_slot].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo hist_wr{VK_NULL_HANDLE, history_imgs_[write_slot].view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo hist_rcas{nearest_sampler_, history_imgs_[write_slot].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(16);
    auto push_b = [&](VkDescriptorSet s, uint32_t b, const VkDescriptorBufferInfo* bi) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = s;
        w.dstBinding = b;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = bi;
        writes.push_back(w);
    };
    auto push_i = [&](VkDescriptorSet s, uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* ii) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = s;
        w.dstBinding = b;
        w.descriptorCount = 1u;
        w.descriptorType = t;
        w.pImageInfo = ii;
        writes.push_back(w);
    };

    push_b(sr.prepare_set, 0u, &ubo_bi);
    push_i(sr.prepare_set, 7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dv_st);
    push_i(sr.prepare_set, 8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &rv_st);
    push_i(sr.prepare_set, 9u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &tv_st);
    push_i(sr.prepare_set, 10u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pd_st);

    push_b(sr.accum_set, 0u, &ubo_bi);
    push_i(sr.accum_set, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dv_sp);
    push_i(sr.accum_set, 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &rv_sp);
    push_i(sr.accum_set, 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &hist_rd);
    push_i(sr.accum_set, 6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &tv_sp);
    push_i(sr.accum_set, 7u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &pd_sp);
    push_i(sr.accum_set, 8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &hist_wr);

    push_b(sr.rcas_set, 0u, &ubo_bi);
    push_i(sr.rcas_set, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &hist_rcas);

    ctx_->vk().update_descriptor_sets(
        ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

Status NativeTsrUpscaler::resize(const UpscalerCreateDesc& desc) {
    if (!initialized_ || !ctx_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "NativeTsrUpscaler not initialized"));
    }
    const uint32_t new_rw = std::max(desc.render_width, 2u);
    const uint32_t new_rh = std::max(desc.render_height, 2u);
    const uint32_t new_dw = std::max(desc.display_width, 2u);
    const uint32_t new_dh = std::max(desc.display_height, 2u);
    const bool dims_changed =
        (new_rw != res_.render_width) || (new_rh != res_.render_height) ||
        (new_dw != res_.display_width) || (new_dh != res_.display_height);

    desc_ = desc;
    res_ = UpscalerResolution{
        new_rw, new_rh, new_dw, new_dh,
        static_cast<float>(new_rw) / static_cast<float>(new_dw),
        compute_upscaler_mip_lod_bias(new_rw, new_dw),
        compute_jitter_phase_count(new_rw, new_dw)
    };

    if (dims_changed) {
        ctx_->vk().device_wait_idle(ctx_->device());
        if (auto st = allocate_images(); !st) {
            return st;
        }
        for (uint32_t s = 0u; s < kMaxSlots; ++s) {
            slots_[s].cached_views = UpscalerPassViews{};
            write_static_descriptors(s);
        }
        history_needs_reset_ = true;
    }

    detail_ = std::format("NativeTSR+RCAS ({}x{} -> {}x{}, {:.0f}% scale, lod_bias={:.2f}, {} phases)",
                          res_.render_width, res_.render_height,
                          res_.display_width, res_.display_height,
                          static_cast<double>(res_.scale_factor * 100.0f),
                          static_cast<double>(res_.mip_lod_bias),
                          res_.jitter_phase_count);
    return {};
}

void NativeTsrUpscaler::update_pass_views(uint32_t slot, const UpscalerPassViews& views) {
    if (!initialized_ || !ctx_ || slot >= kMaxSlots) return;
    if (views.curr_hdr_view == VK_NULL_HANDLE || views.depth_view == VK_NULL_HANDLE ||
        views.velocity_view == VK_NULL_HANDLE || views.normal_roughness_view == VK_NULL_HANDLE ||
        views.out_upscaled_view == VK_NULL_HANDLE) {
        return;
    }

    SlotResources& sr = slots_[slot];
    sr.cached_views = views;

    const VkImageView r_view = (views.reactive_view != VK_NULL_HANDLE)
        ? views.reactive_view : default_zero_r8_img_.view;
    const VkImageView t_view = (views.transparency_view != VK_NULL_HANDLE)
        ? views.transparency_view : default_zero_r8_img_.view;

    const VkDescriptorImageInfo hdr_lin{linear_sampler_, views.curr_hdr_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo depth_n{nearest_sampler_, views.depth_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo vel_n{nearest_sampler_, views.velocity_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo nr_n{nearest_sampler_, views.normal_roughness_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo react_n{nearest_sampler_, r_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo transp_n{nearest_sampler_, t_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo out_st{VK_NULL_HANDLE, views.out_upscaled_view, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[9]{};
    auto set_i = [&](uint32_t idx, VkDescriptorSet s, uint32_t b, VkDescriptorType t, const VkDescriptorImageInfo* ii) {
        writes[idx].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[idx].dstSet = s;
        writes[idx].dstBinding = b;
        writes[idx].descriptorCount = 1u;
        writes[idx].descriptorType = t;
        writes[idx].pImageInfo = ii;
    };

    set_i(0u, sr.prepare_set, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &hdr_lin);
    set_i(1u, sr.prepare_set, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth_n);
    set_i(2u, sr.prepare_set, 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &vel_n);
    set_i(3u, sr.prepare_set, 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &nr_n);
    set_i(4u, sr.prepare_set, 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &react_n);
    set_i(5u, sr.prepare_set, 6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &transp_n);

    set_i(6u, sr.accum_set, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &hdr_lin);
    set_i(7u, sr.accum_set, 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth_n);

    set_i(8u, sr.rcas_set, 2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &out_st);

    ctx_->vk().update_descriptor_sets(ctx_->device(), 9u, writes, 0u, nullptr);
}

void NativeTsrUpscaler::prepare_frame(uint32_t slot, const UpscalerDispatchDesc& desc) {
    if (!initialized_ || slot >= kMaxSlots || !slots_[slot].ubo_buf.alloc.mapped) {
        return;
    }
    const bool do_reset = desc.reset_history || history_needs_reset_;
    history_needs_reset_ = false;
    const GpuUpscaleUniforms u = build_upscale_uniforms(
        res_,
        desc.curr_jitter_px,
        desc.prev_jitter_px,
        desc.sharpness,
        desc.near_z,
        desc.far_z,
        desc.exposure,
        desc.frame_index,
        do_reset,
        desc.bilinear_only,
        desc.inv_view_proj,
        desc.prev_view_proj);
    std::memcpy(slots_[slot].ubo_buf.alloc.mapped, &u, sizeof(u));
}

Status NativeTsrUpscaler::record_upscale(VkCommandBuffer cmd, uint32_t slot, const UpscalerDispatchDesc& desc) {
    (void)desc;
    if (!initialized_ || !ctx_ || slot >= kMaxSlots) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "NativeTsrUpscaler not initialized for slot"));
    }
    if (cmd == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "NativeTsrUpscaler received null command buffer"));
    }
    const SlotResources& sr = slots_[slot];
    if (sr.cached_views.out_upscaled_view == VK_NULL_HANDLE || sr.cached_views.curr_hdr_view == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "NativeTsrUpscaler pass views not bound for slot"));
    }
    const auto& vk = ctx_->vk();
    const uint32_t write_slot = slot % kMaxSlots;

    // 1. Transition internal scratch, current linear-depth & target history SHADER_READ_ONLY_OPTIMAL -> GENERAL
    {
        const VkImageMemoryBarrier2 bars[5] = {
            make_img_barrier(dilated_vel_img_.image,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            make_img_barrier(reactive_img_.image,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            make_img_barrier(transparency_img_.image,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            make_img_barrier(prev_depth_imgs_[write_slot].image,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            make_img_barrier(history_imgs_[write_slot].image,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
        };
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 5u;
        dep.pImageMemoryBarriers = bars;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 2. Pass 1 (internal render resolution): Dilated velocity + sky MV + fused reactive/transparency + linear depth
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prepare_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                prepare_pipe_layout_, 0u, 1u, &sr.prepare_set, 0u, nullptr);
    vk.cmd_dispatch(cmd, (res_.render_width + 7u) / 8u, (res_.render_height + 7u) / 8u, 1u);

    // 3. Barrier: dilated_vel, reactive, transparency, prev_depth[write] GENERAL -> SHADER_READ_ONLY_OPTIMAL
    {
        const VkImageMemoryBarrier2 bars[4] = {
            make_img_barrier(dilated_vel_img_.image,
                             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
            make_img_barrier(reactive_img_.image,
                             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
            make_img_barrier(transparency_img_.image,
                             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
            make_img_barrier(prev_depth_imgs_[write_slot].image,
                             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
        };
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 4u;
        dep.pImageMemoryBarriers = bars;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 4. Pass 2 (display resolution): Lanczos-2 + Catmull-Rom history + depth disocc + YCoCg clip -> history[write]
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, accum_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                accum_pipe_layout_, 0u, 1u, &sr.accum_set, 0u, nullptr);
    vk.cmd_dispatch(cmd, (res_.display_width + 7u) / 8u, (res_.display_height + 7u) / 8u, 1u);

    // 5. Barrier: history[write] GENERAL -> SHADER_READ_ONLY_OPTIMAL
    {
        const VkImageMemoryBarrier2 bar = make_img_barrier(
            history_imgs_[write_slot].image,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 1u;
        dep.pImageMemoryBarriers = &bar;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 6. Pass 3 (display resolution): HDR-safe RCAS sharpening -> out_upscaled_hdr
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rcas_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                rcas_pipe_layout_, 0u, 1u, &sr.rcas_set, 0u, nullptr);
    vk.cmd_dispatch(cmd, (res_.display_width + 7u) / 8u, (res_.display_height + 7u) / 8u, 1u);
    return {};
}

void NativeTsrUpscaler::shutdown() noexcept {
    if (!ctx_) {
        initialized_ = false;
        return;
    }
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();
    if (ctx_->is_initialized()) {
        vk.device_wait_idle(dev);
    }

    destroy_images();
    for (SlotResources& sr : slots_) {
        ctx_->destroy_buffer(sr.ubo_buf);
        sr.prepare_set = VK_NULL_HANDLE;
        sr.accum_set = VK_NULL_HANDLE;
        sr.rcas_set = VK_NULL_HANDLE;
        sr.cached_views = {};
    }

    if (desc_pool_ != VK_NULL_HANDLE) {
        vk.destroy_descriptor_pool(dev, desc_pool_, nullptr);
        desc_pool_ = VK_NULL_HANDLE;
    }
    if (rcas_pipeline_ != VK_NULL_HANDLE) {
        vk.destroy_pipeline(dev, rcas_pipeline_, nullptr);
        rcas_pipeline_ = VK_NULL_HANDLE;
    }
    if (rcas_pipe_layout_ != VK_NULL_HANDLE) {
        vk.destroy_pipeline_layout(dev, rcas_pipe_layout_, nullptr);
        rcas_pipe_layout_ = VK_NULL_HANDLE;
    }
    if (rcas_set_layout_ != VK_NULL_HANDLE) {
        vk.destroy_descriptor_set_layout(dev, rcas_set_layout_, nullptr);
        rcas_set_layout_ = VK_NULL_HANDLE;
    }
    if (accum_pipeline_ != VK_NULL_HANDLE) {
        vk.destroy_pipeline(dev, accum_pipeline_, nullptr);
        accum_pipeline_ = VK_NULL_HANDLE;
    }
    if (accum_pipe_layout_ != VK_NULL_HANDLE) {
        vk.destroy_pipeline_layout(dev, accum_pipe_layout_, nullptr);
        accum_pipe_layout_ = VK_NULL_HANDLE;
    }
    if (accum_set_layout_ != VK_NULL_HANDLE) {
        vk.destroy_descriptor_set_layout(dev, accum_set_layout_, nullptr);
        accum_set_layout_ = VK_NULL_HANDLE;
    }
    if (prepare_pipeline_ != VK_NULL_HANDLE) {
        vk.destroy_pipeline(dev, prepare_pipeline_, nullptr);
        prepare_pipeline_ = VK_NULL_HANDLE;
    }
    if (prepare_pipe_layout_ != VK_NULL_HANDLE) {
        vk.destroy_pipeline_layout(dev, prepare_pipe_layout_, nullptr);
        prepare_pipe_layout_ = VK_NULL_HANDLE;
    }
    if (prepare_set_layout_ != VK_NULL_HANDLE) {
        vk.destroy_descriptor_set_layout(dev, prepare_set_layout_, nullptr);
        prepare_set_layout_ = VK_NULL_HANDLE;
    }
    if (nearest_sampler_ != VK_NULL_HANDLE) {
        vk.destroy_sampler(dev, nearest_sampler_, nullptr);
        nearest_sampler_ = VK_NULL_HANDLE;
    }
    if (linear_sampler_ != VK_NULL_HANDLE) {
        vk.destroy_sampler(dev, linear_sampler_, nullptr);
        linear_sampler_ = VK_NULL_HANDLE;
    }

    initialized_ = false;
    history_needs_reset_ = true;
    ctx_ = nullptr;
}

// ============================================================================
// UpscalerManager Implementation
// ============================================================================

Status UpscalerManager::init(rhi::VkContext& ctx,
                             UpscalerBackend requested_backend,
                             const UpscalerCreateDesc& desc,
                             const plugin::PluginManager* plugin_mgr) {
    shutdown();
    ctx_ = &ctx;
    last_plugin_mgr_ = plugin_mgr;
    requested_backend_ = requested_backend;
    desc_ = desc;
    res_ = UpscalerResolution{
        std::max(desc.render_width, 2u),
        std::max(desc.render_height, 2u),
        std::max(desc.display_width, 2u),
        std::max(desc.display_height, 2u),
        static_cast<float>(std::max(desc.render_width, 2u)) / static_cast<float>(std::max(desc.display_width, 2u)),
        compute_upscaler_mip_lod_bias(desc.render_width, desc.display_width),
        compute_jitter_phase_count(desc.render_width, desc.display_width)
    };

    if (auto st = fallback_tsr_.init(ctx, desc); !st) {
        shutdown();
        return st;
    }

    recovery_.reset_all(desc.circuit_breaker_threshold);
    cached_views_.fill(UpscalerPassViews{});
    slot_effective_reset_.fill(true);

    if (auto st = select_and_init_backend(requested_backend, desc, plugin_mgr, /*preserve_lifetime_counters=*/false); !st) {
        shutdown();
        return st;
    }

    initialized_ = true;
    core::log_info("Upscaler",
                   "Initialized {} ({}x{} -> {}x{}, quality={}, lod_bias={:.2f}, phases={}, cb_thresh={}, ngx_rt={}, fsr_rt={}, xess_rt={}, detail={})",
                   stats_.active_backend_name,
                   res_.render_width, res_.render_height,
                   res_.display_width, res_.display_height,
                   upscaler_quality_name(desc.quality),
                   static_cast<double>(res_.mip_lod_bias),
                   res_.jitter_phase_count,
                   stats_.circuit_breaker_threshold,
                   stats_.ngx_runtime_detected ? "yes" : "no",
                   stats_.fsr_runtime_detected ? "yes" : "no",
                   stats_.xess_runtime_detected ? "yes" : "no",
                   stats_.probe_detail);
    return {};
}

Status UpscalerManager::select_and_init_backend(UpscalerBackend requested,
                                                const UpscalerCreateDesc& desc,
                                                const plugin::PluginManager* plugin_mgr,
                                                bool preserve_lifetime_counters) {
    if (active_) {
        if (ctx_ && ctx_->is_initialized()) {
            ctx_->vk().device_wait_idle(ctx_->device());
        }
        active_->shutdown();
        active_.reset();
    }
    using_fallback_ = false;
    const uint64_t saved_dispatch_failures = stats_.dispatch_failures;
    const uint64_t saved_recovery_fallbacks = stats_.recovery_fallbacks;
    const uint64_t saved_history_resets = stats_.history_resets;
    const uint64_t saved_camera_cut_resets = stats_.camera_cut_reset_count;
    const UpscalerBackend saved_last_failed_backend = stats_.last_failed_backend;
    auto saved_vendors = std::move(stats_.vendors);
    const bool saved_stand_in_used = stats_.vendor_stand_in_used;

    stats_ = UpscalerStats{};
    if (preserve_lifetime_counters) {
        stats_.dispatch_failures = saved_dispatch_failures;
        stats_.recovery_fallbacks = saved_recovery_fallbacks;
        stats_.history_resets = saved_history_resets;
        stats_.camera_cut_reset_count = saved_camera_cut_resets;
        stats_.last_failed_backend = saved_last_failed_backend;
        stats_.vendors = std::move(saved_vendors);
        stats_.vendor_stand_in_used = saved_stand_in_used;
    }
    recovery_.reset_for_reconfigure(stats_, desc.circuit_breaker_threshold, preserve_lifetime_counters);

    stats_.active = false; // stays false until prepare_frame executes
    stats_.requested_backend = requested;
    stats_.quality = desc.quality;
    stats_.render_width = res_.render_width;
    stats_.render_height = res_.render_height;
    stats_.display_width = res_.display_width;
    stats_.display_height = res_.display_height;
    stats_.scale_factor = res_.scale_factor;
    stats_.mip_lod_bias = res_.mip_lod_bias;
    stats_.sharpness = desc.sharpness;
    stats_.jitter_phase_count = res_.jitter_phase_count;
    stats_.bilinear_only = desc.bilinear_only;
    stats_.native_tsr_reason = std::string(fallback_tsr_.probe_detail());

    bool probed_dlss = false;
    bool probed_fsr = false;
    bool probed_xess = false;

    auto populate_unprobed_vendor_status = [&]() {
        if (!probed_dlss) {
            if (auto dlss = create_dlss_ngx_upscaler()) {
                dlss->probe_availability(*ctx_);
                stats_.ngx_runtime_detected = dlss->runtime_detected();
                stats_.ngx_sdk_payload_present = dlss->sdk_payload_present();
                stats_.ngx_dlss_supported = dlss->hardware_supported();
                stats_.dlss_reason = std::string(dlss->probe_detail());
            }
            probed_dlss = true;
        }
        if (!probed_fsr) {
            if (auto fsr = create_fsr_dynamic_upscaler()) {
                fsr->probe_availability(*ctx_);
                stats_.fsr_runtime_detected = fsr->runtime_detected();
                stats_.fsr_sdk_payload_present = fsr->sdk_payload_present();
                stats_.fsr_supported = fsr->hardware_supported();
                stats_.fsr_reason = std::string(fsr->probe_detail());
            }
            probed_fsr = true;
        }
        if (!probed_xess) {
            if (auto xess = create_xess_dynamic_upscaler()) {
                xess->probe_availability(*ctx_);
                stats_.xess_runtime_detected = xess->runtime_detected();
                stats_.xess_sdk_payload_present = xess->sdk_payload_present();
                stats_.xess_supported = xess->hardware_supported();
                stats_.xess_reason = std::string(xess->probe_detail());
            }
            probed_xess = true;
        }
    };

    // Bilinear-only A/B mode always routes cleanly through NativeTSR bilinear path
    if (desc.bilinear_only) {
        using_fallback_ = true;
        stats_.active_backend = UpscalerBackend::NativeTsr;
        stats_.active_backend_name = "Bilinear";
        stats_.probe_detail = "Unjittered bilinear upsample baseline";
        populate_unprobed_vendor_status();
        return {};
    }

    const auto note_start = [&](const ITemporalUpscaler& u, const Status& st) {
        stats_.vendor_stand_in_used |= u.is_test_stand_in();
        if (!u.is_vendor_library()) return;
        note_vendor_start(stats_, u.backend(), st.has_value() && u.is_initialized(), u.vendor_start_failed(),
                          st ? u.probe_detail() : std::string_view(st.error().message));
    };

    auto try_dlss = [&]() -> bool {
        probed_dlss = true;
        auto dlss = create_dlss_ngx_upscaler();
        if (!dlss) return false;
        Status st = dlss->init(*ctx_, desc);
        note_start(*dlss, st);
        stats_.ngx_runtime_detected = dlss->runtime_detected();
        stats_.ngx_sdk_payload_present = dlss->sdk_payload_present();
        stats_.ngx_dlss_supported = dlss->hardware_supported();
        stats_.dlss_reason = std::string(dlss->probe_detail());
        if (!stats_.probe_detail.empty()) stats_.probe_detail += "; ";
        stats_.probe_detail += stats_.dlss_reason;
        if (st.has_value() && dlss->is_initialized()) {
            active_ = std::move(dlss);
            stats_.active_backend = UpscalerBackend::Dlss;
            stats_.active_backend_name = std::string(active_->name());
            return true;
        }
        dlss->shutdown();
        return false;
    };

    auto try_fsr = [&]() -> bool {
        probed_fsr = true;
        auto fsr = create_fsr_dynamic_upscaler();
        if (!fsr) return false;
        Status st = fsr->init(*ctx_, desc);
        note_start(*fsr, st);
        stats_.fsr_runtime_detected = fsr->runtime_detected();
        stats_.fsr_sdk_payload_present = fsr->sdk_payload_present();
        stats_.fsr_supported = fsr->hardware_supported();
        stats_.fsr_reason = std::string(fsr->probe_detail());
        if (!stats_.probe_detail.empty()) stats_.probe_detail += "; ";
        stats_.probe_detail += stats_.fsr_reason;
        if (st.has_value() && fsr->is_initialized()) {
            active_ = std::move(fsr);
            stats_.active_backend = UpscalerBackend::Fsr;
            stats_.active_backend_name = std::string(active_->name());
            return true;
        }
        fsr->shutdown();
        return false;
    };

    auto try_xess = [&]() -> bool {
        probed_xess = true;
        auto xess = create_xess_dynamic_upscaler();
        if (!xess) return false;
        Status st = xess->init(*ctx_, desc);
        note_start(*xess, st);
        stats_.xess_runtime_detected = xess->runtime_detected();
        stats_.xess_sdk_payload_present = xess->sdk_payload_present();
        stats_.xess_supported = xess->hardware_supported();
        stats_.xess_reason = std::string(xess->probe_detail());
        if (!stats_.probe_detail.empty()) stats_.probe_detail += "; ";
        stats_.probe_detail += stats_.xess_reason;
        if (st.has_value() && xess->is_initialized()) {
            active_ = std::move(xess);
            stats_.active_backend = UpscalerBackend::Xess;
            stats_.active_backend_name = std::string(active_->name());
            return true;
        }
        xess->shutdown();
        return false;
    };

    auto try_plugin = [&]() -> bool {
        if (!plugin_mgr) return false;
        const auto providers = plugin_mgr->upscaler_providers();
        for (const auto& info : providers) {
            auto adapter = std::make_unique<PluginUpscalerAdapter>(info);
            Status st = adapter->init(*ctx_, desc);
            if (st.has_value() && adapter->is_initialized()) {
                stats_.plugin_provider_active = true;
                stats_.active_backend = UpscalerBackend::Plugin;
                stats_.active_backend_name = std::string(adapter->name());
                stats_.probe_detail = std::string(adapter->probe_detail());
                active_ = std::move(adapter);
                return true;
            }
            adapter->shutdown();
        }
        return false;
    };

    bool selected = false;
    switch (requested) {
        case UpscalerBackend::NativeTsr:
            using_fallback_ = true;
            stats_.active_backend = UpscalerBackend::NativeTsr;
            stats_.active_backend_name = "NativeTSR";
            stats_.probe_detail = std::string(fallback_tsr_.probe_detail());
            selected = true;
            break;
        case UpscalerBackend::Dlss:
            selected = try_dlss();
            break;
        case UpscalerBackend::Fsr:
            selected = try_fsr();
            break;
        case UpscalerBackend::Xess:
            selected = try_xess();
            break;
        case UpscalerBackend::Plugin:
            selected = try_plugin();
            if (!selected) {
                stats_.probe_detail = "No active plugin upscaler provider registered";
            }
            break;
        case UpscalerBackend::Auto:
        default:
            selected = try_dlss() || try_fsr() || try_xess() || try_plugin();
            break;
    }

    if (!selected) {
        using_fallback_ = true;
        stats_.active_backend = UpscalerBackend::NativeTsr;
        stats_.active_backend_name = "NativeTSR";
        if (stats_.probe_detail.empty()) {
            stats_.probe_detail = std::string(fallback_tsr_.probe_detail());
        } else {
            stats_.probe_detail += " -> fallback NativeTSR";
        }
        recovery_.on_init_fallback(stats_, requested, stats_.probe_detail);
    }

    fallback_tsr_.force_history_reset();
    populate_unprobed_vendor_status();
    return {};
}

Status UpscalerManager::reconfigure(UpscalerBackend requested_backend,
                                    const UpscalerCreateDesc& desc,
                                    const plugin::PluginManager* plugin_mgr) {
    if (!initialized_ || !ctx_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "UpscalerManager not initialized"));
    }

    const uint32_t new_rw = std::max(desc.render_width, 2u);
    const uint32_t new_rh = std::max(desc.render_height, 2u);
    const uint32_t new_dw = std::max(desc.display_width, 2u);
    const uint32_t new_dh = std::max(desc.display_height, 2u);
    const bool dims_changed =
        (new_rw != res_.render_width) || (new_rh != res_.render_height) ||
        (new_dw != res_.display_width) || (new_dh != res_.display_height);

    const bool plugin_mgr_changed = (plugin_mgr != last_plugin_mgr_);
    const bool backend_changed =
        (requested_backend != requested_backend_) ||
        (desc.bilinear_only != desc_.bilinear_only) ||
        (plugin_mgr_changed && (requested_backend == UpscalerBackend::Plugin ||
                                requested_backend == UpscalerBackend::Auto ||
                                stats_.plugin_provider_active));
    const bool breaker_or_fallback_recovery =
        stats_.circuit_breaker_tripped ||
        (using_fallback_ && requested_backend != UpscalerBackend::NativeTsr && !desc.bilinear_only);

    last_plugin_mgr_ = plugin_mgr;
    requested_backend_ = requested_backend;
    desc_ = desc;
    res_ = UpscalerResolution{
        new_rw, new_rh, new_dw, new_dh,
        static_cast<float>(new_rw) / static_cast<float>(new_dw),
        compute_upscaler_mip_lod_bias(new_rw, new_dw),
        compute_jitter_phase_count(new_rw, new_dw)
    };

    if (ctx_->is_initialized()) {
        ctx_->vk().device_wait_idle(ctx_->device());
    }

    if (auto st = fallback_tsr_.resize(desc); !st) {
        return st;
    }
    // Always invalidate fallback TSR history on reconfigure, even when dimensions are unchanged.
    fallback_tsr_.force_history_reset();
    recovery_.arm_all_history_resets();

    if (backend_changed || breaker_or_fallback_recovery) {
        if (auto st = select_and_init_backend(requested_backend, desc, plugin_mgr, /*preserve_lifetime_counters=*/true); !st) {
            return st;
        }
    } else if (active_ && !using_fallback_) {
        recovery_.reset_for_reconfigure(stats_, desc.circuit_breaker_threshold, /*preserve_lifetime_counters=*/true);
        if (auto st = active_->resize(desc); !st) {
            const UpscalerBackend failed_backend = active_->backend();
            const std::string failed_name(active_->name());
            // It ran until now, so whatever stopped it is a failure.
            if (active_->is_vendor_library()) note_vendor_start(stats_, failed_backend, false, true, st.error().message);
            active_->shutdown();
            active_.reset();
            using_fallback_ = true;
            fallback_tsr_.force_history_reset();
            recovery_.on_resize_failure(stats_, failed_backend, failed_name, st.error());
            core::log_warn("Upscaler", "{}", stats_.fallback_reason);
        } else {
            const std::string_view active_det = active_->probe_detail();
            if (!active_det.empty()) {
                stats_.probe_detail = std::string(active_det);
                if (active_->backend() == UpscalerBackend::Dlss) {
                    stats_.dlss_reason = stats_.probe_detail;
                } else if (active_->backend() == UpscalerBackend::Fsr) {
                    stats_.fsr_reason = stats_.probe_detail;
                } else if (active_->backend() == UpscalerBackend::Xess) {
                    stats_.xess_reason = stats_.probe_detail;
                }
            }
        }
    } else {
        const bool was_bilinear = desc.bilinear_only;
        recovery_.reset_for_reconfigure(stats_, desc.circuit_breaker_threshold, /*preserve_lifetime_counters=*/true);
        using_fallback_ = true;
        if (!was_bilinear) {
            recovery_.on_init_fallback(stats_, requested_backend, stats_.probe_detail);
        }
    }

    if (dims_changed) {
        cached_views_.fill(UpscalerPassViews{});
    } else {
        // Re-bind cached pass views when dimensions did not change (vendor resize/re-init clears internal caches).
        for (uint32_t s = 0u; s < NativeTsrUpscaler::kMaxSlots; ++s) {
            if (cached_views_[s].out_upscaled_view != VK_NULL_HANDLE) {
                fallback_tsr_.update_pass_views(s, cached_views_[s]);
                if (active_ && !using_fallback_) {
                    active_->update_pass_views(s, cached_views_[s]);
                }
            }
        }
    }

    slot_effective_reset_.fill(true);
    stats_.requested_backend = requested_backend_;
    stats_.quality = desc.quality;
    stats_.render_width = res_.render_width;
    stats_.render_height = res_.render_height;
    stats_.display_width = res_.display_width;
    stats_.display_height = res_.display_height;
    stats_.scale_factor = res_.scale_factor;
    stats_.mip_lod_bias = res_.mip_lod_bias;
    stats_.sharpness = desc.sharpness;
    stats_.jitter_phase_count = res_.jitter_phase_count;
    stats_.bilinear_only = desc.bilinear_only;
    stats_.circuit_breaker_threshold = recovery_.threshold();
    stats_.native_tsr_reason = std::string(fallback_tsr_.probe_detail());
    return {};
}

void UpscalerManager::set_circuit_breaker_threshold(uint32_t threshold) noexcept {
    desc_.circuit_breaker_threshold = std::max(threshold, 1u);
    recovery_.set_threshold(desc_.circuit_breaker_threshold);
    stats_.circuit_breaker_threshold = recovery_.threshold();
}

Status UpscalerManager::reset_circuit_breaker() {
    if (!initialized_ || !ctx_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "UpscalerManager not initialized"));
    }
    return reconfigure(requested_backend_, desc_, last_plugin_mgr_);
}

void UpscalerManager::update_pass_views(uint32_t slot, const UpscalerPassViews& views) {
    if (!initialized_) return;
    const uint32_t s = slot % NativeTsrUpscaler::kMaxSlots;
    cached_views_[s] = views;
    fallback_tsr_.update_pass_views(s, views);
    if (active_ && !using_fallback_) {
        active_->update_pass_views(s, views);
    }
}

void UpscalerManager::prepare_frame(uint32_t slot, const UpscalerDispatchDesc& desc) {
    if (!initialized_) return;
    const uint32_t s = slot % NativeTsrUpscaler::kMaxSlots;
    stats_.active = true;
    stats_.sharpness = desc.sharpness;
    stats_.pre_exposure = desc.exposure;
    stats_.bilinear_only = desc.bilinear_only;
    stats_.camera_cut_reset_last_frame = desc.reset_history;
    if (desc.reset_history) {
        ++stats_.camera_cut_reset_count;
    }

    if (active_ && !using_fallback_) {
        const bool active_reset = recovery_.effective_active_reset(desc.reset_history);
        slot_effective_reset_[s] = active_reset;
        UpscalerDispatchDesc active_desc = desc;
        active_desc.reset_history = active_reset;
        active_->prepare_frame(s, active_desc);

        // Keep fallback_tsr_ per-slot UBO completely valid & history-reset armed so mid-frame
        // vendor failure can immediately dispatch NativeTSR in the exact same RenderGraph pass.
        UpscalerDispatchDesc fb_desc = desc;
        fb_desc.reset_history = true;
        fallback_tsr_.force_history_reset();
        fallback_tsr_.prepare_frame(s, fb_desc);
    } else {
        const bool fb_reset = recovery_.effective_fallback_reset(desc.reset_history);
        slot_effective_reset_[s] = fb_reset;
        UpscalerDispatchDesc fb_desc = desc;
        fb_desc.reset_history = fb_reset;
        if (fb_reset) {
            fallback_tsr_.force_history_reset();
        }
        fallback_tsr_.prepare_frame(s, fb_desc);
    }
}

Status UpscalerManager::record_upscale(VkCommandBuffer cmd, uint32_t slot, const UpscalerDispatchDesc& desc) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "UpscalerManager not initialized"));
    }
    if (cmd == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "UpscalerManager received null command buffer"));
    }
    const uint32_t s = slot % NativeTsrUpscaler::kMaxSlots;

    if (active_ && !using_fallback_) {
        const bool active_reset = slot_effective_reset_[s] || recovery_.effective_active_reset(desc.reset_history);
        UpscalerDispatchDesc active_desc = desc;
        active_desc.reset_history = active_reset;

        Status st = active_->record_upscale(cmd, s, active_desc);
        if (st.has_value()) {
            if (active_->is_vendor_library()) note_vendor_dispatch(stats_, active_->backend(), st);
            recovery_.on_active_dispatch_success(stats_, active_reset, active_->probe_detail());
            fallback_tsr_.force_history_reset();
            return {};
        }

        // Vendor/plugin dispatch failed -> record telemetry, invalidate history, trip circuit breaker
        // if consecutive failures reached threshold, and immediately recover same-frame via NativeTSR!
        const UpscalerBackend failed_backend = active_->backend();
        const std::string failed_name(active_->name());
        if (active_->is_vendor_library()) note_vendor_dispatch(stats_, failed_backend, st);
        const bool tripped = recovery_.on_active_dispatch_failure(stats_, failed_backend, failed_name, st.error());
        if (tripped) {
            // Latch fallback without calling active_->shutdown() inside active command recording
            // (deferred safely to reconfigure() / shutdown() after vkDeviceWaitIdle).
            using_fallback_ = true;
        }
        core::log_warn("Upscaler", "{}", stats_.fallback_reason);

        // Defensive Sync2 barrier on out_upscaled_image (GENERAL -> GENERAL) in case a misbehaving
        // vendor/plugin issued writes before returning an error code.
        const VkImage out_img = (desc.views.out_upscaled_image != VK_NULL_HANDLE)
            ? desc.views.out_upscaled_image
            : cached_views_[s].out_upscaled_image;
        if (ctx_ && out_img != VK_NULL_HANDLE) {
            const VkImageMemoryBarrier2 guard_bar = make_img_barrier(
                out_img,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers = &guard_bar;
            ctx_->vk().cmd_pipeline_barrier2(cmd, &dep);
        }

        UpscalerDispatchDesc fb_desc = desc;
        fb_desc.reset_history = true;
        fallback_tsr_.force_history_reset();
        fallback_tsr_.prepare_frame(s, fb_desc);
        Status fb_st = fallback_tsr_.record_upscale(cmd, s, fb_desc);
        if (!fb_st) {
            stats_.fallback_reason += " [NativeTSR fallback failed: " + fb_st.error().message + "]";
            core::log_error("Upscaler", "Same-frame NativeTSR fallback also failed: {}", fb_st.error().message);
            return fb_st;
        }
        recovery_.on_recovery_fallback_dispatched(stats_);
        return {};
    }

    const bool fb_reset = slot_effective_reset_[s] || recovery_.effective_fallback_reset(desc.reset_history);
    UpscalerDispatchDesc fb_desc = desc;
    fb_desc.reset_history = fb_reset;
    Status fb_st = fallback_tsr_.record_upscale(cmd, s, fb_desc);
    if (!fb_st) {
        return fb_st;
    }
    recovery_.on_fallback_dispatch_success(stats_, fb_reset);
    return {};
}

void UpscalerManager::mark_inactive() noexcept {
    stats_.active = false;
}

void UpscalerManager::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        ctx_->vk().device_wait_idle(ctx_->device());
    }
    if (active_) {
        active_->shutdown();
        active_.reset();
    }
    fallback_tsr_.shutdown();
    using_fallback_ = false;
    initialized_ = false;
    stats_ = UpscalerStats{};
    recovery_.reset_all(1u);
    cached_views_.fill(UpscalerPassViews{});
    slot_effective_reset_.fill(false);
    last_plugin_mgr_ = nullptr;
    ctx_ = nullptr;
}

} // namespace stratum::render
