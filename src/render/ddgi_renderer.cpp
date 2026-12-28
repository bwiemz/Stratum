#include "stratum/render/ddgi_renderer.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stratum::render {

namespace {

struct DdgiModePush {
    uint32_t mode = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(DdgiModePush) == 16);

VkShaderModule make_ddgi_shader_mod(const rhi::VkContext& ctx,
                                    const uint32_t* words,
                                    size_t bytes) noexcept {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = bytes;
    smci.pCode = words;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx.vk().create_shader_module(ctx.device(), &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

bool sphere_intersects_aabb_3d(const float rows[12],
                               const float local_s[4],
                               const Float3& box_min,
                               const Float3& box_max) noexcept {
    const float cx = rows[0] * local_s[0] + rows[1] * local_s[1] + rows[2] * local_s[2] + rows[3];
    const float cy = rows[4] * local_s[0] + rows[5] * local_s[1] + rows[6] * local_s[2] + rows[7];
    const float cz = rows[8] * local_s[0] + rows[9] * local_s[1] + rows[10] * local_s[2] + rows[11];
    const float sx = std::sqrt(rows[0] * rows[0] + rows[4] * rows[4] + rows[8] * rows[8]);
    const float sy = std::sqrt(rows[1] * rows[1] + rows[5] * rows[5] + rows[9] * rows[9]);
    const float sz = std::sqrt(rows[2] * rows[2] + rows[6] * rows[6] + rows[10] * rows[10]);
    const float rad = local_s[3] * std::max({sx, sy, sz, 1e-4f});
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz) || !std::isfinite(rad)) {
        return false;
    }
    const float qx = std::clamp(cx, box_min.x, box_max.x);
    const float qy = std::clamp(cy, box_min.y, box_max.y);
    const float qz = std::clamp(cz, box_min.z, box_max.z);
    const float dx = cx - qx;
    const float dy = cy - qy;
    const float dz = cz - qz;
    return (dx * dx + dy * dy + dz * dz) <= (rad * rad + 1e-3f);
}

} // namespace

Status DdgiRenderer::init(const DdgiRendererInit& info) {
    shutdown();
    if (!info.ctx || !info.ctx->is_initialized() ||
        info.bindless_set_layout == VK_NULL_HANDLE ||
        info.bindless_tex_set == VK_NULL_HANDLE ||
        info.linear_sampler == VK_NULL_HANDLE ||
        info.shadow_sampler == VK_NULL_HANDLE ||
        info.ibl_sampler == VK_NULL_HANDLE ||
        info.scene_ubo_buffers[0] == VK_NULL_HANDLE ||
        info.scene_ubo_buffers[1] == VK_NULL_HANDLE ||
        info.lighting_ubo_buffers[0] == VK_NULL_HANDLE ||
        info.lighting_ubo_buffers[1] == VK_NULL_HANDLE ||
        info.light_buffers[0] == VK_NULL_HANDLE ||
        info.light_buffers[1] == VK_NULL_HANDLE ||
        info.default_black_view == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "DdgiRenderer::init missing Vulkan handles"));
    }

    ctx_ = info.ctx;
    bindless_set_layout_ = info.bindless_set_layout;
    bindless_tex_set_ = info.bindless_tex_set;
    linear_sampler_ = info.linear_sampler;
    shadow_sampler_ = info.shadow_sampler;
    ibl_sampler_ = info.ibl_sampler;
    default_black_view_ = info.default_black_view;
    scene_ubo_buffers_ = info.scene_ubo_buffers;
    scene_ubo_size_ = info.scene_ubo_size;
    lighting_ubo_buffers_ = info.lighting_ubo_buffers;
    lighting_ubo_size_ = info.lighting_ubo_size;
    light_buffers_ = info.light_buffers;
    config_ = info.volume_config;

    const GpuDdgiUniforms init_u = build_ddgi_uniforms(config_, true, 0u, true, 0u, 0u);
    probe_count_x_ = init_u.probe_counts[0];
    probe_count_y_ = init_u.probe_counts[1];
    probe_count_z_ = init_u.probe_counts[2];

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    // Descriptor Pool: 2 frames * (voxelize + trace + update) = 6 sets
    const VkDescriptorPoolSize pool_sizes[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 24u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 24u},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 8u;
    dpci.poolSizeCount = 4u;
    dpci.pPoolSizes = pool_sizes;
    if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "DdgiRenderer vkCreateDescriptorPool failed"));
    }

    auto make_dsl = [&](const VkDescriptorSetLayoutBinding* bindings, uint32_t count,
                        VkDescriptorSetLayout& out_dsl) -> Status {
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = count;
        dslci.pBindings = bindings;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &out_dsl) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "DdgiRenderer set layout failed"));
        }
        return {};
    };

    // 1. Voxelize Set 0 Layout (bindings 0..15)
    {
        const VkDescriptorSetLayoutBinding b[16] = {
            {0u,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2u,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {13u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {14u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {15u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_dsl(b, 16u, voxelize_set_layout_); !st) { shutdown(); return st; }
    }

    // 2. Trace Probes Set 0 Layout (bindings 0..7)
    {
        const VkDescriptorSetLayoutBinding b[8] = {
            {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_dsl(b, 8u, trace_set_layout_); !st) { shutdown(); return st; }
    }

    // 3. Probe Update Set 0 Layout (bindings 0..4)
    {
        const VkDescriptorSetLayoutBinding b[5] = {
            {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_dsl(b, 5u, update_set_layout_); !st) { shutdown(); return st; }
    }

    // Pipeline Layouts
    {
        const VkDescriptorSetLayout dsls[2] = {voxelize_set_layout_, bindless_set_layout_};
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(DdgiModePush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 2u;
        plci.pSetLayouts = dsls;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &voxelize_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "DdgiRenderer voxelize pipe layout failed"));
        }
    }
    {
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &trace_set_layout_;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &trace_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "DdgiRenderer trace pipe layout failed"));
        }
    }
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(DdgiModePush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &update_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &update_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "DdgiRenderer update pipe layout failed"));
        }
    }

    // Shader Modules & Compute Pipelines
    VkShaderModule vox_mod = ctx_->has_bindless_textures()
        ? make_ddgi_shader_mod(*ctx_, shaders::gi_voxelize_comp_spv, shaders::gi_voxelize_comp_spv_size)
        : make_ddgi_shader_mod(*ctx_, shaders::gi_voxelize_fallback_comp_spv, shaders::gi_voxelize_fallback_comp_spv_size);
    VkShaderModule trace_mod = make_ddgi_shader_mod(
        *ctx_, shaders::gi_trace_probes_comp_spv, shaders::gi_trace_probes_comp_spv_size);
    VkShaderModule upd_mod = make_ddgi_shader_mod(
        *ctx_, shaders::gi_probe_update_comp_spv, shaders::gi_probe_update_comp_spv_size);

    auto cleanup_mods = [&]() noexcept {
        if (vox_mod) vk.destroy_shader_module(dev, vox_mod, nullptr);
        if (trace_mod) vk.destroy_shader_module(dev, trace_mod, nullptr);
        if (upd_mod) vk.destroy_shader_module(dev, upd_mod, nullptr);
    };
    if (!vox_mod || !trace_mod || !upd_mod) {
        cleanup_mods();
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "DdgiRenderer shader module creation failed"));
    }

    auto make_compute_pipe = [&](VkShaderModule mod, VkPipelineLayout pl, VkPipeline& out_p) -> Status {
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        if (vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &out_p) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "DdgiRenderer compute pipeline creation failed"));
        }
        return {};
    };

    if (auto st = make_compute_pipe(vox_mod, voxelize_pipe_layout_, voxelize_pipeline_); !st) {
        cleanup_mods(); shutdown(); return st;
    }
    if (auto st = make_compute_pipe(trace_mod, trace_pipe_layout_, trace_pipeline_); !st) {
        cleanup_mods(); shutdown(); return st;
    }
    if (auto st = make_compute_pipe(upd_mod, update_pipe_layout_, update_pipeline_); !st) {
        cleanup_mods(); shutdown(); return st;
    }
    cleanup_mods();

    // Allocate voxel cache & probe atlases
    if (auto st = create_voxel_resources(); !st) { shutdown(); return st; }
    if (auto st = create_probe_resources(); !st) { shutdown(); return st; }

    // Per-slot UBO, instance buffer, and descriptor sets
    for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
        SlotBuffers& sb = slots_[i];
        auto ubo_res = ctx_->create_buffer(
            sizeof(GpuDdgiUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ubo_res) { shutdown(); return std::unexpected(ubo_res.error()); }
        sb.ddgi_ubo_buf = *ubo_res;
        std::memcpy(sb.ddgi_ubo_buf.alloc.mapped, &init_u, sizeof(init_u));

        const VkDescriptorSetLayout dsls[3] = {
            voxelize_set_layout_,
            trace_set_layout_,
            update_set_layout_,
        };
        VkDescriptorSet sets[3]{};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 3u;
        dsai.pSetLayouts = dsls;
        if (vk.allocate_descriptor_sets(dev, &dsai, sets) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "DdgiRenderer allocate descriptor sets failed"));
        }
        sb.voxelize_set = sets[0];
        sb.trace_set = sets[1];
        sb.update_set = sets[2];

        if (auto st = ensure_slot_instance_capacity(i, 64u); !st) {
            shutdown();
            return st;
        }
        write_static_descriptors(i);
    }

    history_reset_pending_ = true;
    gpu_stats_ = DdgiGpuStats{};
    gpu_stats_.probe_count = probe_count_x_ * probe_count_y_ * probe_count_z_;
    gpu_stats_.rays_per_probe = kDdgiRaysPerProbe;
    gpu_stats_.active = true;
    initialized_ = true;
    return {};
}

Status DdgiRenderer::create_voxel_resources() {
    destroy_voxel_resources();

    // 6-card 3D surface radiance volume: 64 x (32*6=192) x 64 RGBA16F
    auto cards_res = ctx_->create_image_ex(
        kDdgiVoxelDimX, kDdgiVoxelDimY * kDdgiVoxelFaces, kDdgiVoxelDimZ, 1u,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_VIEW_TYPE_3D);
    if (!cards_res) return std::unexpected(cards_res.error());
    voxel_cards_img_ = *cards_res;

    // 3D occupancy volume: 64 x 32 x 64 R8_UNORM
    auto occ_res = ctx_->create_image_ex(
        kDdgiVoxelDimX, kDdgiVoxelDimY, kDdgiVoxelDimZ, 1u,
        VK_FORMAT_R8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_VIEW_TYPE_3D);
    if (!occ_res) { destroy_voxel_resources(); return std::unexpected(occ_res.error()); }
    voxel_occ_img_ = *occ_res;

    // Atomic accumulation SSBOs (cleared via vkCmdFillBuffer each frame)
    auto accum_res = ctx_->create_buffer(
        static_cast<VkDeviceSize>(kDdgiVoxelCardCount) * 4u * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!accum_res) { destroy_voxel_resources(); return std::unexpected(accum_res.error()); }
    voxel_accum_buf_ = *accum_res;

    auto occ_buf_res = ctx_->create_buffer(
        static_cast<VkDeviceSize>(kDdgiVoxelCount) * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!occ_buf_res) { destroy_voxel_resources(); return std::unexpected(occ_buf_res.error()); }
    voxel_occ_buf_ = *occ_buf_res;

    // Transition voxel 3D images once to GENERAL layout (kept permanently in GENERAL)
    Status st = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_->vk();
        VkImageMemoryBarrier2 bars[2]{};
        for (int i = 0; i < 2; ++i) {
            bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            bars[i].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            bars[i].srcAccessMask = VK_ACCESS_2_NONE;
            bars[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bars[i].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        }
        bars[0].image = voxel_cards_img_.image;
        bars[1].image = voxel_occ_img_.image;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 2u;
        dep.pImageMemoryBarriers = bars;
        vk.cmd_pipeline_barrier2(cmd, &dep);

        vk.cmd_fill_buffer(cmd, voxel_accum_buf_.buffer, 0u, voxel_accum_buf_.size, 0u);
        vk.cmd_fill_buffer(cmd, voxel_occ_buf_.buffer, 0u, voxel_occ_buf_.size, 0u);
    });
    if (!st) {
        destroy_voxel_resources();
        return st;
    }
    voxel_cards_img_.layout = VK_IMAGE_LAYOUT_GENERAL;
    voxel_occ_img_.layout = VK_IMAGE_LAYOUT_GENERAL;
    return {};
}

void DdgiRenderer::destroy_voxel_resources() noexcept {
    if (!ctx_ || !ctx_->is_initialized()) {
        voxel_cards_img_ = {};
        voxel_occ_img_ = {};
        voxel_accum_buf_ = {};
        voxel_occ_buf_ = {};
        return;
    }
    ctx_->destroy_buffer(voxel_occ_buf_);
    ctx_->destroy_buffer(voxel_accum_buf_);
    ctx_->destroy_image(voxel_occ_img_);
    ctx_->destroy_image(voxel_cards_img_);
}

Status DdgiRenderer::create_probe_resources() {
    destroy_probe_resources();

    const uint32_t cols = probe_count_x_ * probe_count_y_;
    const uint32_t rows = probe_count_z_;
    const uint32_t total_probes = cols * rows;

    const uint32_t irr_w = cols * kDdgiIrradianceTile;
    const uint32_t irr_h = rows * kDdgiIrradianceTile;
    const uint32_t vis_w = cols * kDdgiVisibilityTile;
    const uint32_t vis_h = rows * kDdgiVisibilityTile;

    auto irr_res = ctx_->create_image_ex(
        irr_w, irr_h, 1u, 1u,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_VIEW_TYPE_2D);
    if (!irr_res) return std::unexpected(irr_res.error());
    irradiance_atlas_ = *irr_res;

    auto vis_res = ctx_->create_image_ex(
        vis_w, vis_h, 1u, 1u,
        VK_FORMAT_R16G16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_VIEW_TYPE_2D);
    if (!vis_res) { destroy_probe_resources(); return std::unexpected(vis_res.error()); }
    visibility_atlas_ = *vis_res;

    auto pd_res = ctx_->create_image_ex(
        cols, rows, 1u, 1u,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_VIEW_TYPE_2D);
    if (!pd_res) { destroy_probe_resources(); return std::unexpected(pd_res.error()); }
    probe_data_img_ = *pd_res;

    auto ray_res = ctx_->create_buffer(
        static_cast<VkDeviceSize>(total_probes) * kDdgiRaysPerProbe * sizeof(Float4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!ray_res) { destroy_probe_resources(); return std::unexpected(ray_res.error()); }
    ray_buf_ = *ray_res;

    // Clear atlases with vkCmdClearColorImage & transition to SHADER_READ_ONLY_OPTIMAL
    Status st = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_->vk();
        const VkImageSubresourceRange color_range{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

        VkImageMemoryBarrier2 to_clear[3]{};
        for (int i = 0; i < 3; ++i) {
            to_clear[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_clear[i].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            to_clear[i].srcAccessMask = VK_ACCESS_2_NONE;
            to_clear[i].dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            to_clear[i].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            to_clear[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            to_clear[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_clear[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_clear[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_clear[i].subresourceRange = color_range;
        }
        to_clear[0].image = irradiance_atlas_.image;
        to_clear[1].image = visibility_atlas_.image;
        to_clear[2].image = probe_data_img_.image;

        VkDependencyInfo dep0{};
        dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep0.imageMemoryBarrierCount = 3u;
        dep0.pImageMemoryBarriers = to_clear;
        vk.cmd_pipeline_barrier2(cmd, &dep0);

        VkClearColorValue clear_zero{};
        clear_zero.float32[0] = 0.0f;
        clear_zero.float32[1] = 0.0f;
        clear_zero.float32[2] = 0.0f;
        clear_zero.float32[3] = 1.0f;
        vk.cmd_clear_color_image(cmd, irradiance_atlas_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear_zero, 1u, &color_range);
        vk.cmd_clear_color_image(cmd, visibility_atlas_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear_zero, 1u, &color_range);
        vk.cmd_clear_color_image(cmd, probe_data_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear_zero, 1u, &color_range);

        VkImageMemoryBarrier2 to_ro[3]{};
        for (int i = 0; i < 3; ++i) {
            to_ro[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_ro[i].srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            to_ro[i].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            to_ro[i].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            to_ro[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            to_ro[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_ro[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_ro[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_ro[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_ro[i].subresourceRange = color_range;
        }
        to_ro[0].image = irradiance_atlas_.image;
        to_ro[1].image = visibility_atlas_.image;
        to_ro[2].image = probe_data_img_.image;

        VkDependencyInfo dep1{};
        dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep1.imageMemoryBarrierCount = 3u;
        dep1.pImageMemoryBarriers = to_ro;
        vk.cmd_pipeline_barrier2(cmd, &dep1);

        vk.cmd_fill_buffer(cmd, ray_buf_.buffer, 0u, ray_buf_.size, 0u);
    });
    if (!st) {
        destroy_probe_resources();
        return st;
    }

    irradiance_atlas_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    visibility_atlas_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    probe_data_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return {};
}

void DdgiRenderer::destroy_probe_resources() noexcept {
    if (!ctx_ || !ctx_->is_initialized()) {
        irradiance_atlas_ = {};
        visibility_atlas_ = {};
        probe_data_img_ = {};
        ray_buf_ = {};
        return;
    }
    ctx_->destroy_buffer(ray_buf_);
    ctx_->destroy_image(probe_data_img_);
    ctx_->destroy_image(visibility_atlas_);
    ctx_->destroy_image(irradiance_atlas_);
}

Status DdgiRenderer::ensure_slot_instance_capacity(uint32_t slot, uint32_t need_instances) {
    SlotBuffers& sb = slots_[slot];
    const uint32_t req = std::max(need_instances, 1u);
    if (req <= sb.voxel_inst_capacity && sb.voxel_inst_buf.is_valid()) {
        return {};
    }
    const uint32_t new_cap = std::max(req, std::max(sb.voxel_inst_capacity * 2u, 64u));
    ctx_->destroy_buffer(sb.voxel_inst_buf);
    auto res = ctx_->create_buffer(
        static_cast<VkDeviceSize>(new_cap) * sizeof(GpuDdgiVoxelInstance),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!res) {
        sb.voxel_inst_capacity = 0u;
        return std::unexpected(res.error());
    }
    sb.voxel_inst_buf = *res;
    sb.voxel_inst_capacity = new_cap;

    if (sb.voxelize_set != VK_NULL_HANDLE) {
        const VkDescriptorBufferInfo bi{sb.voxel_inst_buf.buffer, 0u, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = sb.voxelize_set;
        w.dstBinding = 7u;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi;
        ctx_->vk().update_descriptor_sets(ctx_->device(), 1u, &w, 0u, nullptr);
    }
    return {};
}

void DdgiRenderer::write_static_descriptors(uint32_t slot) {
    SlotBuffers& sb = slots_[slot];
    const VkDescriptorBufferInfo scene_ubo_bi{scene_ubo_buffers_[slot], 0u, scene_ubo_size_};
    const VkDescriptorBufferInfo lgt_ubo_bi{lighting_ubo_buffers_[slot], 0u, lighting_ubo_size_};
    const VkDescriptorBufferInfo ddgi_ubo_bi{sb.ddgi_ubo_buf.buffer, 0u, sizeof(GpuDdgiUniforms)};
    const VkDescriptorBufferInfo light_bi{light_buffers_[slot], 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo vinst_bi{sb.voxel_inst_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo vaccum_bi{voxel_accum_buf_.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo vocc_bi{voxel_occ_buf_.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo ray_bi{ray_buf_.buffer, 0u, VK_WHOLE_SIZE};

    const VkDescriptorImageInfo vcards_img{VK_NULL_HANDLE, voxel_cards_img_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo vocc_img{VK_NULL_HANDLE, voxel_occ_img_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo irr_img{VK_NULL_HANDLE, irradiance_atlas_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo vis_img{VK_NULL_HANDLE, visibility_atlas_.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo pd_img{VK_NULL_HANDLE, probe_data_img_.view, VK_IMAGE_LAYOUT_GENERAL};

    auto make_buf = [](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                       const VkDescriptorBufferInfo* bi) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1u;
        w.descriptorType = type;
        w.pBufferInfo = bi;
        return w;
    };
    auto make_img = [](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                       const VkDescriptorImageInfo* ii) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1u;
        w.descriptorType = type;
        w.pImageInfo = ii;
        return w;
    };

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(24);

    // Voxelize set static bindings (0..3, 7..9, 13..15)
    writes.push_back(make_buf(sb.voxelize_set, 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &scene_ubo_bi));
    writes.push_back(make_buf(sb.voxelize_set, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &lgt_ubo_bi));
    writes.push_back(make_buf(sb.voxelize_set, 2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ddgi_ubo_bi));
    writes.push_back(make_buf(sb.voxelize_set, 3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &light_bi));
    writes.push_back(make_buf(sb.voxelize_set, 7u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &vinst_bi));
    writes.push_back(make_buf(sb.voxelize_set, 8u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &vaccum_bi));
    writes.push_back(make_buf(sb.voxelize_set, 9u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &vocc_bi));
    writes.push_back(make_img(sb.voxelize_set, 13u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &vcards_img));
    writes.push_back(make_img(sb.voxelize_set, 14u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &vocc_img));
    writes.push_back(make_img(sb.voxelize_set, 15u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &irr_img));

    // Trace set static bindings (0..5, 7)
    writes.push_back(make_buf(sb.trace_set, 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &scene_ubo_bi));
    writes.push_back(make_buf(sb.trace_set, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &lgt_ubo_bi));
    writes.push_back(make_buf(sb.trace_set, 2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ddgi_ubo_bi));
    writes.push_back(make_img(sb.trace_set, 3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &vcards_img));
    writes.push_back(make_img(sb.trace_set, 4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &vocc_img));
    writes.push_back(make_img(sb.trace_set, 5u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pd_img));
    writes.push_back(make_buf(sb.trace_set, 7u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ray_bi));

    // Update set (all bindings 0..4)
    writes.push_back(make_buf(sb.update_set, 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ddgi_ubo_bi));
    writes.push_back(make_buf(sb.update_set, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ray_bi));
    writes.push_back(make_img(sb.update_set, 2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &irr_img));
    writes.push_back(make_img(sb.update_set, 3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &vis_img));
    writes.push_back(make_img(sb.update_set, 4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pd_img));

    ctx_->vk().update_descriptor_sets(
        ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

void DdgiRenderer::update_scene_descriptors(uint32_t slot,
                                            VkBuffer vertex_buf,
                                            VkBuffer index_buf,
                                            VkBuffer material_buf,
                                            VkImageView shadow_view,
                                            VkImageView csm_view,
                                            VkImageView local_atlas_view,
                                            VkImageView ibl_irradiance_view) {
    if (!initialized_ || slot >= kMaxFramesInFlight) {
        return;
    }
    SlotBuffers& sb = slots_[slot];
    sb.bound_vertex_buf = vertex_buf;
    sb.bound_index_buf = index_buf;
    sb.bound_material_buf = material_buf;
    sb.bound_shadow_view = shadow_view;
    sb.bound_csm_view = csm_view;
    sb.bound_local_atlas_view = local_atlas_view;
    sb.bound_ibl_view = ibl_irradiance_view;

    const VkDescriptorBufferInfo mat_bi{material_buf, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo vtx_bi{vertex_buf, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo idx_bi{index_buf, 0u, VK_WHOLE_SIZE};
    const VkDescriptorImageInfo sh_ii{
        shadow_sampler_, shadow_view != VK_NULL_HANDLE ? shadow_view : default_black_view_,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo csm_ii{
        shadow_sampler_, csm_view != VK_NULL_HANDLE ? csm_view : default_black_view_,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo lat_ii{
        shadow_sampler_, local_atlas_view != VK_NULL_HANDLE ? local_atlas_view : default_black_view_,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ibl_ii{
        ibl_sampler_, ibl_irradiance_view != VK_NULL_HANDLE ? ibl_irradiance_view : default_black_view_,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(8);
    auto push_buf = [&](VkDescriptorSet set, uint32_t b, const VkDescriptorBufferInfo* bi) {
        if (bi->buffer == VK_NULL_HANDLE) return;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = b;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = bi;
        writes.push_back(w);
    };
    auto push_img = [&](VkDescriptorSet set, uint32_t b, const VkDescriptorImageInfo* ii) {
        if (ii->imageView == VK_NULL_HANDLE) return;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = b;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = ii;
        writes.push_back(w);
    };

    push_buf(sb.voxelize_set, 4u, &mat_bi);
    push_buf(sb.voxelize_set, 5u, &vtx_bi);
    push_buf(sb.voxelize_set, 6u, &idx_bi);
    push_img(sb.voxelize_set, 10u, &sh_ii);
    if (csm_view != VK_NULL_HANDLE) {
        push_img(sb.voxelize_set, 11u, &csm_ii);
    }
    push_img(sb.voxelize_set, 12u, &lat_ii);
    if (ibl_irradiance_view != VK_NULL_HANDLE) {
        push_img(sb.trace_set, 6u, &ibl_ii);
    }

    if (!writes.empty()) {
        ctx_->vk().update_descriptor_sets(
            ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
    }
}

Status DdgiRenderer::set_config(const DdgiVolumeConfig& cfg, bool& out_atlases_recreated) {
    out_atlases_recreated = false;
    const GpuDdgiUniforms next_u = build_ddgi_uniforms(cfg, true, 0u, true, 0u, 0u);
    const bool dims_changed = (next_u.probe_counts[0] != probe_count_x_) ||
                              (next_u.probe_counts[1] != probe_count_y_) ||
                              (next_u.probe_counts[2] != probe_count_z_);
    const bool bounds_changed = (cfg.volume_min != config_.volume_min) ||
                                (cfg.volume_max != config_.volume_max);
    config_ = cfg;
    if (!initialized_) {
        return {};
    }
    if (dims_changed) {
        ctx_->vk().device_wait_idle(ctx_->device());
        probe_count_x_ = next_u.probe_counts[0];
        probe_count_y_ = next_u.probe_counts[1];
        probe_count_z_ = next_u.probe_counts[2];
        if (auto st = create_probe_resources(); !st) {
            return st;
        }
        for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
            write_static_descriptors(i);
            update_scene_descriptors(
                i,
                slots_[i].bound_vertex_buf,
                slots_[i].bound_index_buf,
                slots_[i].bound_material_buf,
                slots_[i].bound_shadow_view,
                slots_[i].bound_csm_view,
                slots_[i].bound_local_atlas_view,
                slots_[i].bound_ibl_view);
        }
        gpu_stats_.probe_count = probe_count_x_ * probe_count_y_ * probe_count_z_;
        history_reset_pending_ = true;
        out_atlases_recreated = true;
    } else if (bounds_changed) {
        history_reset_pending_ = true;
    }
    return {};
}

void DdgiRenderer::reset_history() noexcept {
    history_reset_pending_ = true;
    gpu_stats_.volume_frame_count = 0u;
}

Status DdgiRenderer::prepare_frame(uint32_t frame_slot,
                                   uint32_t frame_index,
                                   std::span<const GpuInstanceData> instances,
                                   std::span<const GpuMeshDesc> static_mesh_descs,
                                   std::span<const GpuMeshDesc> skinned_mesh_descs,
                                   uint32_t skinned_desc_base,
                                   uint32_t opaque_count,
                                   uint32_t custom_opaque_count) {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) {
        return {};
    }

    const uint32_t vox_count = std::min<uint32_t>(
        opaque_count + custom_opaque_count, static_cast<uint32_t>(instances.size()));
    cpu_voxel_instances_.clear();
    cpu_voxel_instances_.reserve(vox_count);

    const GpuDdgiUniforms base_u = build_ddgi_uniforms(config_, true, frame_index, history_reset_pending_, 0u, 0u);
    const Float3 vmin{base_u.voxel_min_bias.x, base_u.voxel_min_bias.y, base_u.voxel_min_bias.z};
    const Float3 vmax{
        vmin.x + base_u.voxel_size_view_bias.x,
        vmin.y + base_u.voxel_size_view_bias.y,
        vmin.z + base_u.voxel_size_view_bias.z
    };

    uint32_t total_tris = 0u;
    constexpr uint32_t kMaxTotalTris = 262144u;

    for (uint32_t i = 0u; i < vox_count; ++i) {
        const GpuInstanceData& inst = instances[i];
        if ((inst.flags & 1u) == 0u) {
            continue;
        }
        const GpuMeshDesc* mdesc = nullptr;
        if (inst.mesh_id < static_mesh_descs.size()) {
            mdesc = &static_mesh_descs[inst.mesh_id];
        } else if (inst.mesh_id >= skinned_desc_base) {
            const uint32_t sk_idx = inst.mesh_id - skinned_desc_base;
            if (sk_idx < skinned_mesh_descs.size()) {
                mdesc = &skinned_mesh_descs[sk_idx];
            }
        }
        if (!mdesc || mdesc->index_count < 3u) {
            continue;
        }
        if (!sphere_intersects_aabb_3d(inst.model_rows, mdesc->sphere, vmin, vmax)) {
            continue;
        }
        const uint32_t tri_cnt = mdesc->index_count / 3u;
        if (tri_cnt == 0u || total_tris + tri_cnt > kMaxTotalTris) {
            continue;
        }
        total_tris += tri_cnt;

        GpuDdgiVoxelInstance vi{};
        std::memcpy(vi.model_rows, inst.model_rows, sizeof(vi.model_rows));
        vi.index_offset = mdesc->index_offset;
        vi.tri_count = tri_cnt;
        vi.vertex_offset = mdesc->vertex_offset;
        vi.material_id = inst.material_id;
        vi.tri_prefix_end = total_tris;
        vi.flags = inst.flags;
        cpu_voxel_instances_.push_back(vi);
    }

    const uint32_t active_insts = static_cast<uint32_t>(cpu_voxel_instances_.size());
    if (auto st = ensure_slot_instance_capacity(frame_slot, std::max(active_insts, 1u)); !st) {
        return st;
    }

    SlotBuffers& sb = slots_[frame_slot];
    if (active_insts > 0u && sb.voxel_inst_buf.alloc.mapped) {
        std::memcpy(sb.voxel_inst_buf.alloc.mapped,
                    cpu_voxel_instances_.data(),
                    static_cast<size_t>(active_insts) * sizeof(GpuDdgiVoxelInstance));
    }

    const GpuDdgiUniforms u = build_ddgi_uniforms(
        config_, true, frame_index, history_reset_pending_, active_insts, total_tris);
    if (sb.ddgi_ubo_buf.alloc.mapped) {
        std::memcpy(sb.ddgi_ubo_buf.alloc.mapped, &u, sizeof(u));
    }

    sb.submitted_instances = active_insts;
    sb.submitted_tris = total_tris;
    history_reset_pending_ = false;

    gpu_stats_.probe_count = probe_count_x_ * probe_count_y_ * probe_count_z_;
    gpu_stats_.rays_per_probe = kDdgiRaysPerProbe;
    gpu_stats_.voxelized_instances = active_insts;
    gpu_stats_.voxelized_triangles = total_tris;
    gpu_stats_.volume_frame_count += 1u;
    gpu_stats_.active = true;
    return {};
}

void DdgiRenderer::record_update(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) {
        return;
    }
    const auto& vk = ctx_->vk();
    const SlotBuffers& sb = slots_[frame_slot];
    const uint32_t cols = probe_count_x_ * probe_count_y_;
    const uint32_t rows = probe_count_z_;
    const uint32_t total_probes = cols * rows;

    // 0. Synchronize previous frame's compute reads/writes of shared voxel buffers before vkCmdFillBuffer
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 1. Clear atomic voxel accumulation & occupancy SSBOs
    vk.cmd_fill_buffer(cmd, voxel_accum_buf_.buffer, 0u, voxel_accum_buf_.size, 0u);
    vk.cmd_fill_buffer(cmd, voxel_occ_buf_.buffer, 0u, voxel_occ_buf_.size, 0u);

    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 2. Voxelize opaque triangles into 6-direction voxel cards (mode 0) + resolve to 3D images (mode 1)
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, voxelize_pipeline_);
    const VkDescriptorSet vox_sets[2] = {sb.voxelize_set, bindless_tex_set_};
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                voxelize_pipe_layout_, 0u, 2u, vox_sets, 0u, nullptr);

    if (sb.submitted_tris > 0u) {
        const DdgiModePush pc0{0u, 0u, 0u, 0u};
        vk.cmd_push_constants(cmd, voxelize_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc0), &pc0);
        vk.cmd_dispatch(cmd, (sb.submitted_tris + 63u) / 64u, 1u, 1u);

        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    {
        const DdgiModePush pc1{1u, 0u, 0u, 0u};
        vk.cmd_push_constants(cmd, voxelize_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc1), &pc1);
        vk.cmd_dispatch(cmd, (kDdgiVoxelCount + 63u) / 64u, 1u, 1u);
    }

    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 3. Trace 64 rotated Fibonacci rays per probe via exact 3D Amanatides-Woo DDA
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, trace_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                trace_pipe_layout_, 0u, 1u, &sb.trace_set, 0u, nullptr);
    vk.cmd_dispatch(cmd, total_probes, 1u, 1u);

    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 4. Update octahedral irradiance (8x8 + 1px border) & Chebyshev visibility (16x16 + 1px border) + relocation
    record_probe_update_only(cmd, frame_slot);
}

void DdgiRenderer::prepare_frame_rt_only(uint32_t frame_slot,
                                         uint32_t frame_index,
                                         uint32_t tlas_instances) noexcept {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) {
        return;
    }
    SlotBuffers& sb = slots_[frame_slot];
    const GpuDdgiUniforms u = build_ddgi_uniforms(
        config_, true, frame_index, history_reset_pending_, tlas_instances, 0u);
    if (sb.ddgi_ubo_buf.alloc.mapped) {
        std::memcpy(sb.ddgi_ubo_buf.alloc.mapped, &u, sizeof(u));
    }
    sb.submitted_instances = tlas_instances;
    sb.submitted_tris = 0u;
    history_reset_pending_ = false;

    gpu_stats_.probe_count = probe_count_x_ * probe_count_y_ * probe_count_z_;
    gpu_stats_.rays_per_probe = kDdgiRaysPerProbe;
    gpu_stats_.voxelized_instances = tlas_instances;
    gpu_stats_.voxelized_triangles = 0u;
    gpu_stats_.volume_frame_count += 1u;
    gpu_stats_.active = true;
}

void DdgiRenderer::record_probe_update_only(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) {
        return;
    }
    const auto& vk = ctx_->vk();
    const SlotBuffers& sb = slots_[frame_slot];
    const uint32_t cols = probe_count_x_ * probe_count_y_;
    const uint32_t rows = probe_count_z_;

    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, update_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                update_pipe_layout_, 0u, 1u, &sb.update_set, 0u, nullptr);
    {
        const DdgiModePush pc_irr{0u, 0u, 0u, 0u};
        vk.cmd_push_constants(cmd, update_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_irr), &pc_irr);
        vk.cmd_dispatch(cmd, cols, rows, 1u);

        const DdgiModePush pc_vis{1u, 0u, 0u, 0u};
        vk.cmd_push_constants(cmd, update_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc_vis), &pc_vis);
        vk.cmd_dispatch(cmd, cols, rows, 1u);
    }
}

void DdgiRenderer::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        const auto& vk = ctx_->vk();
        VkDevice dev = ctx_->device();
        if (vk.device_wait_idle) {
            vk.device_wait_idle(dev);
        }

        for (SlotBuffers& sb : slots_) {
            ctx_->destroy_buffer(sb.ddgi_ubo_buf);
            ctx_->destroy_buffer(sb.voxel_inst_buf);
            sb = SlotBuffers{};
        }
        destroy_probe_resources();
        destroy_voxel_resources();

        auto destroy_pipe = [&](VkPipeline& p) noexcept {
            if (p != VK_NULL_HANDLE && vk.destroy_pipeline) {
                vk.destroy_pipeline(dev, p, nullptr);
                p = VK_NULL_HANDLE;
            }
        };
        auto destroy_pl = [&](VkPipelineLayout& pl) noexcept {
            if (pl != VK_NULL_HANDLE && vk.destroy_pipeline_layout) {
                vk.destroy_pipeline_layout(dev, pl, nullptr);
                pl = VK_NULL_HANDLE;
            }
        };
        auto destroy_dsl = [&](VkDescriptorSetLayout& dsl) noexcept {
            if (dsl != VK_NULL_HANDLE && vk.destroy_descriptor_set_layout) {
                vk.destroy_descriptor_set_layout(dev, dsl, nullptr);
                dsl = VK_NULL_HANDLE;
            }
        };

        destroy_pipe(update_pipeline_);
        destroy_pipe(trace_pipeline_);
        destroy_pipe(voxelize_pipeline_);
        destroy_pl(update_pipe_layout_);
        destroy_pl(trace_pipe_layout_);
        destroy_pl(voxelize_pipe_layout_);
        destroy_dsl(update_set_layout_);
        destroy_dsl(trace_set_layout_);
        destroy_dsl(voxelize_set_layout_);

        if (desc_pool_ != VK_NULL_HANDLE && vk.destroy_descriptor_pool) {
            vk.destroy_descriptor_pool(dev, desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
        }
    } else {
        for (SlotBuffers& sb : slots_) {
            sb = SlotBuffers{};
        }
        voxel_cards_img_ = {};
        voxel_occ_img_ = {};
        voxel_accum_buf_ = {};
        voxel_occ_buf_ = {};
        irradiance_atlas_ = {};
        visibility_atlas_ = {};
        probe_data_img_ = {};
        ray_buf_ = {};
        voxelize_pipeline_ = trace_pipeline_ = update_pipeline_ = VK_NULL_HANDLE;
        voxelize_pipe_layout_ = trace_pipe_layout_ = update_pipe_layout_ = VK_NULL_HANDLE;
        voxelize_set_layout_ = trace_set_layout_ = update_set_layout_ = VK_NULL_HANDLE;
        desc_pool_ = VK_NULL_HANDLE;
    }

    cpu_voxel_instances_.clear();
    cpu_voxel_instances_.shrink_to_fit();
    ctx_ = nullptr;
    gpu_stats_ = DdgiGpuStats{};
    history_reset_pending_ = true;
    initialized_ = false;
}

} // namespace stratum::render
