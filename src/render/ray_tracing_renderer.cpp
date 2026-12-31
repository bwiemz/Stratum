#include "stratum/render/ray_tracing_renderer.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/render/gi_core.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_barriers.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <cstring>

namespace stratum::render {

namespace {

struct RtDenoisePush {
    uint32_t mode = 0u;
    int32_t step_size = 1;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(RtDenoisePush) == 16);

VkShaderModule make_rt_shader_mod(const rhi::VkContext& ctx,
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

rhi::RtBlasBuildDesc make_mesh_blas_desc(const rhi::GpuBuffer& vertex_buf,
                                         const rhi::GpuBuffer& index_buf,
                                         const GpuMeshDesc& mdesc,
                                         bool allow_update,
                                         bool allow_compaction) noexcept {
    rhi::RtBlasBuildDesc d{};
    const uint64_t total_verts = vertex_buf.size / sizeof(assets::PackedVertex);
    const uint64_t v_off = (mdesc.vertex_offset > 0) ? static_cast<uint64_t>(mdesc.vertex_offset) : 0ULL;
    const uint64_t avail_verts = (v_off < total_verts) ? (total_verts - v_off) : 1ULL;

    d.vertex_address = vertex_buf.device_address + v_off * sizeof(assets::PackedVertex);
    d.vertex_stride = sizeof(assets::PackedVertex);
    d.max_vertex = static_cast<uint32_t>(avail_verts > 0ULL ? (avail_verts - 1ULL) : 0ULL);
    d.vertex_format = VK_FORMAT_R32G32B32_SFLOAT;
    d.index_address = index_buf.device_address + static_cast<VkDeviceSize>(mdesc.index_offset) * sizeof(uint32_t);
    d.index_type = VK_INDEX_TYPE_UINT32;
    d.primitive_count = mdesc.index_count / 3u;
    d.first_vertex = 0u;
    d.primitive_offset_bytes = 0u;
    d.opaque = true;
    d.allow_update = allow_update;
    d.allow_compaction = allow_compaction && !allow_update;
    d.prefer_fast_trace = !allow_update;
    return d;
}

VkDeviceSize rt_scratch_align(const rhi::VkContext& ctx) noexcept {
    const uint32_t a = ctx.acceleration_structure_properties().minAccelerationStructureScratchOffsetAlignment;
    return std::max<VkDeviceSize>(a, 256ULL);
}

} // namespace

Status RayTracingRenderer::init(const RayTracingRendererInit& info) {
    shutdown();
    if (!info.ctx || !info.ctx->is_initialized() ||
        info.bindless_set_layout == VK_NULL_HANDLE ||
        info.bindless_tex_set == VK_NULL_HANDLE ||
        info.linear_sampler == VK_NULL_HANDLE ||
        info.depth_sampler == VK_NULL_HANDLE ||
        info.ibl_sampler == VK_NULL_HANDLE ||
        info.scene_ubo_buffers[0] == VK_NULL_HANDLE ||
        info.scene_ubo_buffers[1] == VK_NULL_HANDLE ||
        info.lighting_ubo_buffers[0] == VK_NULL_HANDLE ||
        info.lighting_ubo_buffers[1] == VK_NULL_HANDLE ||
        info.light_buffers[0] == VK_NULL_HANDLE ||
        info.light_buffers[1] == VK_NULL_HANDLE ||
        info.default_black_view == VK_NULL_HANDLE ||
        info.default_white_view == VK_NULL_HANDLE ||
        info.default_black_cube_view == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "RayTracingRenderer::init missing Vulkan handles"));
    }

    if (!info.ctx->has_acceleration_structure() ||
        (!info.ctx->has_ray_query() && !info.ctx->has_ray_tracing_pipeline())) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "Hardware ray tracing extensions unavailable on current Vulkan device"));
    }

    ctx_ = info.ctx;
    bindless_set_layout_ = info.bindless_set_layout;
    bindless_tex_set_ = info.bindless_tex_set;
    linear_sampler_ = info.linear_sampler;
    depth_sampler_ = info.depth_sampler;
    ibl_sampler_ = info.ibl_sampler;
    default_black_view_ = info.default_black_view;
    default_white_view_ = info.default_white_view;
    default_black_cube_view_ = info.default_black_cube_view;
    scene_ubo_buffers_ = info.scene_ubo_buffers;
    scene_ubo_size_ = info.scene_ubo_size;
    lighting_ubo_buffers_ = info.lighting_ubo_buffers;
    lighting_ubo_size_ = info.lighting_ubo_size;
    light_buffers_ = info.light_buffers;
    width_ = std::max(info.width, 1u);
    height_ = std::max(info.height, 1u);
    quality_ = info.quality;
    has_ray_query_ = ctx_->has_ray_query();
    has_rt_pipeline_ = ctx_->has_ray_tracing_pipeline();

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    // 1x1 dummy storage images (permanently GENERAL) for strict typed image bindings in rt_denoise.comp
    {
        auto ds = ctx_->create_image_ex(
            1u, 1u, 1u, 1u, VK_FORMAT_R16G16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        if (!ds) { shutdown(); return std::unexpected(ds.error()); }
        dummy_shadow_storage_ = *ds;

        auto dc = ctx_->create_image_ex(
            1u, 1u, 1u, 1u, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        if (!dc) { shutdown(); return std::unexpected(dc.error()); }
        dummy_color_storage_ = *dc;

        Status tst = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
            VkImageMemoryBarrier2 bars[2]{};
            for (int i = 0; i < 2; ++i) {
                bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                bars[i].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                bars[i].srcAccessMask = VK_ACCESS_2_NONE;
                bars[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
                bars[i].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                bars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bars[i].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            }
            bars[0].image = dummy_shadow_storage_.image;
            bars[1].image = dummy_color_storage_.image;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 2u;
            dep.pImageMemoryBarriers = bars;
            vk.cmd_pipeline_barrier2(cmd, &dep);
        });
        if (!tst) { shutdown(); return tst; }
        dummy_shadow_storage_.layout = VK_IMAGE_LAYOUT_GENERAL;
        dummy_color_storage_.layout = VK_IMAGE_LAYOUT_GENERAL;

        auto dubo = ctx_->create_buffer(
            sizeof(GpuDdgiUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!dubo) { shutdown(); return std::unexpected(dubo.error()); }
        dummy_ddgi_ubo_ = *dubo;
        const GpuDdgiUniforms zddgi{};
        std::memcpy(dummy_ddgi_ubo_.alloc.mapped, &zddgi, sizeof(zddgi));

        auto dray = ctx_->create_buffer(
            256ULL,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!dray) { shutdown(); return std::unexpected(dray.error()); }
        dummy_ddgi_ray_buf_ = *dray;
    }

    // Descriptor Pool (2 slots x 10 sets = 20 sets)
    {
        const VkDescriptorPoolSize pool_sizes[5] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64u},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64u},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 96u},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64u},
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 16u},
        };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 24u;
        dpci.poolSizeCount = 5u;
        dpci.pPoolSizes = pool_sizes;
        if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "RayTracingRenderer descriptor pool failed"));
        }
    }

    auto make_dsl = [&](const VkDescriptorSetLayoutBinding* bindings, uint32_t count,
                        VkDescriptorSetLayout& out_dsl) -> Status {
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = count;
        dslci.pBindings = bindings;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &out_dsl) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "RayTracingRenderer set layout failed"));
        }
        return {};
    };

    // 1. rt_shadows.comp Set 0 (bindings 0..6)
    {
        const VkDescriptorSetLayoutBinding b[7] = {
            {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3u, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_dsl(b, 7u, shadows_set_layout_); !st) { shutdown(); return st; }
    }

    // 2. rt_denoise.comp Set 0 (bindings 0..7)
    {
        const VkDescriptorSetLayoutBinding b[8] = {
            {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_dsl(b, 8u, denoise_set_layout_); !st) { shutdown(); return st; }
    }

    // 3. rt_reflections.{rgen,rmiss,rchit} Set 0 (bindings 0..13)
    {
        const VkShaderStageFlags rt_all =
            VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        const VkDescriptorSetLayoutBinding b[14] = {
            {0u,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, rt_all, nullptr},
            {1u,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, rt_all, nullptr},
            {2u,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, rt_all, nullptr},
            {3u,  VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1u, rt_all, nullptr},
            {4u,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {5u,  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {6u,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr},
            {7u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr},
            {8u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr},
            {9u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr},
            {10u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr},
            {11u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr},
            {12u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_MISS_BIT_KHR, nullptr},
            {13u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr},
        };
        if (auto st = make_dsl(b, 14u, refl_set_layout_); !st) { shutdown(); return st; }
    }

    // 4. rt_gi_trace.comp Set 0 (bindings 0..13)
    {
        const VkDescriptorSetLayoutBinding b[14] = {
            {0u,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2u,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3u,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4u,  VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9u,  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {13u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_dsl(b, 14u, gi_set_layout_); !st) { shutdown(); return st; }
    }

    // Pipeline Layouts
    {
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &shadows_set_layout_;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &shadows_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "RayTracingRenderer shadows pipe layout failed"));
        }
    }
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(RtDenoisePush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &denoise_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &denoise_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "RayTracingRenderer denoise pipe layout failed"));
        }
    }
    {
        const VkDescriptorSetLayout dsls[2] = {refl_set_layout_, bindless_set_layout_};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 2u;
        plci.pSetLayouts = dsls;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &refl_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "RayTracingRenderer refl pipe layout failed"));
        }
    }
    {
        const VkDescriptorSetLayout dsls[2] = {gi_set_layout_, bindless_set_layout_};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 2u;
        plci.pSetLayouts = dsls;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &gi_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "RayTracingRenderer gi pipe layout failed"));
        }
    }

    // Compute Pipelines: rt_denoise, rt_shadows, rt_gi_trace
    auto make_compute = [&](const uint32_t* words, size_t bytes, VkPipelineLayout pl, VkPipeline& out_p) -> Status {
        VkShaderModule mod = make_rt_shader_mod(*ctx_, words, bytes);
        if (!mod) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "RayTracingRenderer shader module failed"));
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        const VkResult r = vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &out_p);
        vk.destroy_shader_module(dev, mod, nullptr);
        if (r != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "RayTracingRenderer compute pipeline failed"));
        }
        return {};
    };

    if (auto st = make_compute(shaders::rt_denoise_comp_spv, shaders::rt_denoise_comp_spv_size,
                               denoise_pipe_layout_, denoise_pipeline_); !st) {
        shutdown();
        return st;
    }

    if (has_ray_query_) {
        if (auto st = make_compute(shaders::rt_shadows_comp_spv, shaders::rt_shadows_comp_spv_size,
                                   shadows_pipe_layout_, shadows_pipeline_); !st) {
            shutdown();
            return st;
        }
        const uint32_t* gi_words = ctx_->has_bindless_textures()
            ? shaders::rt_gi_trace_comp_spv
            : shaders::rt_gi_trace_fallback_comp_spv;
        const size_t gi_bytes = ctx_->has_bindless_textures()
            ? shaders::rt_gi_trace_comp_spv_size
            : shaders::rt_gi_trace_fallback_comp_spv_size;
        if (auto st = make_compute(gi_words, gi_bytes, gi_pipe_layout_, gi_pipeline_); !st) {
            shutdown();
            return st;
        }
    }

    // Ray Tracing Pipeline + Aligned SBT: rt_reflections.{rgen, rmiss, rchit}
    if (has_rt_pipeline_) {
        VkShaderModule rgen_mod = make_rt_shader_mod(
            *ctx_, shaders::rt_reflections_rgen_spv, shaders::rt_reflections_rgen_spv_size);
        VkShaderModule rmiss_mod = make_rt_shader_mod(
            *ctx_, shaders::rt_reflections_rmiss_spv, shaders::rt_reflections_rmiss_spv_size);
        VkShaderModule rchit_mod = ctx_->has_bindless_textures()
            ? make_rt_shader_mod(*ctx_, shaders::rt_reflections_rchit_spv, shaders::rt_reflections_rchit_spv_size)
            : make_rt_shader_mod(*ctx_, shaders::rt_reflections_fallback_rchit_spv, shaders::rt_reflections_fallback_rchit_spv_size);

        if (!rgen_mod || !rmiss_mod || !rchit_mod) {
            if (rgen_mod) vk.destroy_shader_module(dev, rgen_mod, nullptr);
            if (rmiss_mod) vk.destroy_shader_module(dev, rmiss_mod, nullptr);
            if (rchit_mod) vk.destroy_shader_module(dev, rchit_mod, nullptr);
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "RT reflection shader module creation failed"));
        }

        const VkPipelineShaderStageCreateInfo stages[3] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u, VK_SHADER_STAGE_RAYGEN_BIT_KHR, rgen_mod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u, VK_SHADER_STAGE_MISS_BIT_KHR, rmiss_mod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, rchit_mod, "main", nullptr},
        };

        const VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
            {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr,
             VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 0u, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, nullptr},
            {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr,
             VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 1u, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, nullptr},
            {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr,
             VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR, 2u, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, nullptr},
        };

        VkRayTracingPipelineCreateInfoKHR rtpci{};
        rtpci.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
        rtpci.stageCount = 3u;
        rtpci.pStages = stages;
        rtpci.groupCount = 3u;
        rtpci.pGroups = groups;
        rtpci.maxPipelineRayRecursionDepth = 1u;
        rtpci.layout = refl_pipe_layout_;

        const VkResult rres = vk.create_ray_tracing_pipelines_khr(
            dev, VK_NULL_HANDLE, ctx_->pipeline_cache(), 1u, &rtpci, nullptr, &refl_pipeline_);
        vk.destroy_shader_module(dev, rchit_mod, nullptr);
        vk.destroy_shader_module(dev, rmiss_mod, nullptr);
        vk.destroy_shader_module(dev, rgen_mod, nullptr);

        if (rres != VK_SUCCESS || refl_pipeline_ == VK_NULL_HANDLE) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateRayTracingPipelinesKHR failed"));
        }

        if (auto sbt_st = rhi::create_sbt(*ctx_, refl_pipeline_, 1u, 1u, 1u, 0u, refl_sbt_); !sbt_st) {
            shutdown();
            return sbt_st;
        }
    }

    // Per-slot UBO, double-buffered TLAS, instance buffers, scratch buffers, and descriptor sets
    for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
        FrameSlot& fs = slots_[s];
        auto ubo_res = ctx_->create_buffer(
            sizeof(GpuRtUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ubo_res) { shutdown(); return std::unexpected(ubo_res.error()); }
        fs.rt_ubo_buf = *ubo_res;
        const GpuRtUniforms init_u = build_rt_uniforms(quality_, 0u, 0u, 0u, width_, height_, UINT32_MAX, 1.0f);
        std::memcpy(fs.rt_ubo_buf.alloc.mapped, &init_u, sizeof(init_u));

        const VkDescriptorSetLayout dsls[10] = {
            shadows_set_layout_,
            refl_set_layout_,
            gi_set_layout_,
            denoise_set_layout_,
            denoise_set_layout_,
            denoise_set_layout_,
            denoise_set_layout_,
            denoise_set_layout_,
            denoise_set_layout_,
            denoise_set_layout_,
        };
        VkDescriptorSet sets[10]{};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 10u;
        dsai.pSetLayouts = dsls;
        if (vk.allocate_descriptor_sets(dev, &dsai, sets) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "RayTracingRenderer allocate descriptor sets failed"));
        }
        fs.shadows_set = sets[0];
        fs.refl_set = sets[1];
        fs.gi_set = sets[2];
        fs.denoise_shadow_sets = {sets[3], sets[4], sets[5], sets[6]};
        fs.denoise_refl_sets = {sets[7], sets[8]};
        fs.composite_refl_set = sets[9];

        if (auto st = ensure_slot_tlas_capacity(s, 256u); !st) {
            shutdown();
            return st;
        }
        if (auto st = ensure_slot_blas_scratch(s, 65536ULL); !st) {
            shutdown();
            return st;
        }
        write_slot_tlas_and_static_descriptors(s);
    }

    gpu_stats_ = RtGpuStats{};
    gpu_stats_.active = false;
    gpu_stats_.has_acceleration_structure = true;
    gpu_stats_.has_ray_query = has_ray_query_;
    gpu_stats_.has_ray_tracing_pipeline = has_rt_pipeline_;
    gpu_stats_.sbt_bytes = refl_sbt_.layout.total_bytes;

    core::log_info("RT", "Initialized RayTracingRenderer ({}x{}, ray_query={}, rt_pipeline={}, sbt={}B, scratch_align={}B)",
                   width_, height_,
                   has_ray_query_ ? "yes" : "no",
                   has_rt_pipeline_ ? "yes" : "no",
                   refl_sbt_.layout.total_bytes,
                   rt_scratch_align(*ctx_));

    initialized_ = true;
    return {};
}

Status RayTracingRenderer::ensure_slot_tlas_capacity(uint32_t slot, uint32_t need_instances) {
    FrameSlot& fs = slots_[slot];
    const uint32_t req = std::max(need_instances, 1u);
    if (req <= fs.inst_capacity && fs.tlas.is_valid() && fs.tlas_inst_buf.is_valid() &&
        fs.tlas_scratch_buf.is_valid() && fs.rt_inst_desc_buf.is_valid()) {
        return {};
    }

    if (initialized_) {
        ctx_->vk().device_wait_idle(ctx_->device());
    }

    const uint32_t new_cap = std::max(req, std::max(fs.inst_capacity * 2u, 256u));

    rhi::destroy_acceleration_structure(*ctx_, fs.tlas);
    ctx_->destroy_buffer(fs.tlas_inst_buf);
    ctx_->destroy_buffer(fs.tlas_scratch_buf);
    ctx_->destroy_buffer(fs.rt_inst_desc_buf);
    fs.inst_capacity = 0u;

    if (auto st = rhi::allocate_tlas(*ctx_, new_cap, fs.tlas); !st) {
        return st;
    }

    auto inst_res = ctx_->create_buffer_aligned(
        static_cast<VkDeviceSize>(new_cap) * sizeof(VkAccelerationStructureInstanceKHR),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        16ULL);
    if (!inst_res) {
        rhi::destroy_acceleration_structure(*ctx_, fs.tlas);
        return std::unexpected(inst_res.error());
    }
    fs.tlas_inst_buf = *inst_res;

    const VkDeviceSize s_align = rt_scratch_align(*ctx_);
    const VkDeviceSize scratch_sz = std::max<VkDeviceSize>(fs.tlas.build_scratch_size, 256ULL) + s_align;
    auto scr_res = ctx_->create_buffer_aligned(
        scratch_sz,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        s_align);
    if (!scr_res) {
        ctx_->destroy_buffer(fs.tlas_inst_buf);
        rhi::destroy_acceleration_structure(*ctx_, fs.tlas);
        return std::unexpected(scr_res.error());
    }
    fs.tlas_scratch_buf = *scr_res;

    auto desc_res = ctx_->create_buffer(
        static_cast<VkDeviceSize>(new_cap) * sizeof(GpuRtInstanceDesc),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!desc_res) {
        ctx_->destroy_buffer(fs.tlas_scratch_buf);
        ctx_->destroy_buffer(fs.tlas_inst_buf);
        rhi::destroy_acceleration_structure(*ctx_, fs.tlas);
        return std::unexpected(desc_res.error());
    }
    fs.rt_inst_desc_buf = *desc_res;
    fs.inst_capacity = new_cap;

    // Build an initial empty 0-instance TLAS immediately so descriptors referencing `fs.tlas` are
    // valid on the very first submission even if a pass queries it before non-empty geometry arrives.
    Status init_tlas = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const VkDeviceAddress scr_addr = stratum::align_up(fs.tlas_scratch_buf.device_address, s_align);
        rhi::record_tlas_build(cmd, *ctx_, fs.tlas, fs.tlas_inst_buf.device_address, 0u, scr_addr);
    });
    if (!init_tlas) {
        return init_tlas;
    }

    if (fs.shadows_set != VK_NULL_HANDLE) {
        write_slot_tlas_and_static_descriptors(slot);
    }
    return {};
}

Status RayTracingRenderer::ensure_slot_blas_scratch(uint32_t slot, VkDeviceSize need_bytes) {
    FrameSlot& fs = slots_[slot];
    const VkDeviceSize s_align = rt_scratch_align(*ctx_);
    const VkDeviceSize req = std::max<VkDeviceSize>(need_bytes, 4096ULL) + s_align;
    if (fs.blas_scratch_buf.is_valid() && fs.blas_scratch_buf.size >= req) {
        return {};
    }
    if (initialized_) {
        ctx_->vk().device_wait_idle(ctx_->device());
    }
    const VkDeviceSize prev_size = fs.blas_scratch_buf.size;
    ctx_->destroy_buffer(fs.blas_scratch_buf);
    auto res = ctx_->create_buffer_aligned(
        std::max<VkDeviceSize>(req, prev_size * 2ULL),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        s_align);
    if (!res) {
        return std::unexpected(res.error());
    }
    fs.blas_scratch_buf = *res;
    return {};
}

void RayTracingRenderer::write_slot_tlas_and_static_descriptors(uint32_t slot) {
    FrameSlot& fs = slots_[slot];
    const VkDescriptorBufferInfo scene_ubo_bi{scene_ubo_buffers_[slot], 0ULL, scene_ubo_size_};
    const VkDescriptorBufferInfo lgt_ubo_bi{lighting_ubo_buffers_[slot], 0ULL, lighting_ubo_size_};
    const VkDescriptorBufferInfo rt_ubo_bi{fs.rt_ubo_buf.buffer, 0ULL, sizeof(GpuRtUniforms)};
    const VkDescriptorBufferInfo light_bi{light_buffers_[slot], 0ULL, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo inst_desc_bi{fs.rt_inst_desc_buf.buffer, 0ULL, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo ddgi_ubo_bi{
        fs.bound_ddgi_ubo_buf != VK_NULL_HANDLE ? fs.bound_ddgi_ubo_buf : dummy_ddgi_ubo_.buffer,
        0ULL, sizeof(GpuDdgiUniforms)};
    const VkDescriptorBufferInfo ddgi_ray_bi{
        fs.bound_ddgi_ray_buf != VK_NULL_HANDLE ? fs.bound_ddgi_ray_buf : dummy_ddgi_ray_buf_.buffer,
        0ULL, VK_WHOLE_SIZE};

    const VkDescriptorImageInfo dummy_pd_ii{
        VK_NULL_HANDLE,
        fs.bound_ddgi_probe_data_view != VK_NULL_HANDLE ? fs.bound_ddgi_probe_data_view : dummy_color_storage_.view,
        VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo dummy_irr_ii{
        VK_NULL_HANDLE,
        fs.bound_ddgi_irradiance_view != VK_NULL_HANDLE ? fs.bound_ddgi_irradiance_view : dummy_color_storage_.view,
        VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo ibl_pref_ii{
        ibl_sampler_,
        fs.bound_ibl_prefilter_view != VK_NULL_HANDLE ? fs.bound_ibl_prefilter_view : default_black_cube_view_,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ibl_irr_ii{
        ibl_sampler_,
        fs.bound_ibl_irradiance_view != VK_NULL_HANDLE ? fs.bound_ibl_irradiance_view : default_black_cube_view_,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    VkWriteDescriptorSetAccelerationStructureKHR as_write{};
    as_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    as_write.accelerationStructureCount = 1u;
    as_write.pAccelerationStructures = &fs.tlas.handle;

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(40);

    auto push_buf = [&](VkDescriptorSet set, uint32_t b, VkDescriptorType type, const VkDescriptorBufferInfo* bi) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = b;
        w.descriptorCount = 1u;
        w.descriptorType = type;
        w.pBufferInfo = bi;
        writes.push_back(w);
    };
    auto push_img = [&](VkDescriptorSet set, uint32_t b, VkDescriptorType type, const VkDescriptorImageInfo* ii) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = b;
        w.descriptorCount = 1u;
        w.descriptorType = type;
        w.pImageInfo = ii;
        writes.push_back(w);
    };
    auto push_as = [&](VkDescriptorSet set, uint32_t b) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.pNext = &as_write;
        w.dstSet = set;
        w.dstBinding = b;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        writes.push_back(w);
    };

    // shadows_set (0, 1, 2, 3, 5)
    push_buf(fs.shadows_set, 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &scene_ubo_bi);
    push_buf(fs.shadows_set, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &lgt_ubo_bi);
    push_buf(fs.shadows_set, 2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &rt_ubo_bi);
    push_as(fs.shadows_set, 3u);
    push_buf(fs.shadows_set, 5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &light_bi);

    // refl_set (0, 1, 2, 3, 10, 11, 12, 13)
    push_buf(fs.refl_set, 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &scene_ubo_bi);
    push_buf(fs.refl_set, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &lgt_ubo_bi);
    push_buf(fs.refl_set, 2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &rt_ubo_bi);
    push_as(fs.refl_set, 3u);
    push_buf(fs.refl_set, 10u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_desc_bi);
    push_buf(fs.refl_set, 11u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &light_bi);
    push_img(fs.refl_set, 12u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ibl_pref_ii);
    push_img(fs.refl_set, 13u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ibl_irr_ii);

    // gi_set (0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13)
    push_buf(fs.gi_set, 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &scene_ubo_bi);
    push_buf(fs.gi_set, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &lgt_ubo_bi);
    push_buf(fs.gi_set, 2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ddgi_ubo_bi);
    push_buf(fs.gi_set, 3u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &rt_ubo_bi);
    push_as(fs.gi_set, 4u);
    push_buf(fs.gi_set, 8u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_desc_bi);
    push_buf(fs.gi_set, 9u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &light_bi);
    push_img(fs.gi_set, 10u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dummy_pd_ii);
    push_img(fs.gi_set, 11u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dummy_irr_ii);
    push_img(fs.gi_set, 12u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ibl_irr_ii);
    push_buf(fs.gi_set, 13u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ddgi_ray_bi);

    // Denoise/composite UBOs (0, 1)
    for (VkDescriptorSet ds : fs.denoise_shadow_sets) {
        push_buf(ds, 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &scene_ubo_bi);
        push_buf(ds, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &rt_ubo_bi);
    }
    for (VkDescriptorSet ds : fs.denoise_refl_sets) {
        push_buf(ds, 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &scene_ubo_bi);
        push_buf(ds, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &rt_ubo_bi);
    }
    push_buf(fs.composite_refl_set, 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &scene_ubo_bi);
    push_buf(fs.composite_refl_set, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &rt_ubo_bi);

    ctx_->vk().update_descriptor_sets(
        ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

void RayTracingRenderer::update_scene_descriptors(uint32_t slot,
                                                  VkBuffer vertex_buf,
                                                  VkBuffer index_buf,
                                                  VkBuffer material_buf,
                                                  VkImageView ibl_prefilter_view,
                                                  VkImageView ibl_irradiance_view,
                                                  VkBuffer ddgi_ubo_buf,
                                                  VkImageView ddgi_probe_data_view,
                                                  VkImageView ddgi_irradiance_view,
                                                  VkBuffer ddgi_ray_buf) {
    if (!initialized_ || slot >= kMaxFramesInFlight) {
        return;
    }
    FrameSlot& fs = slots_[slot];
    fs.bound_vertex_buf = vertex_buf;
    fs.bound_index_buf = index_buf;
    fs.bound_material_buf = material_buf;
    fs.bound_ibl_prefilter_view = ibl_prefilter_view;
    fs.bound_ibl_irradiance_view = ibl_irradiance_view;
    fs.bound_ddgi_ubo_buf = ddgi_ubo_buf;
    fs.bound_ddgi_probe_data_view = ddgi_probe_data_view;
    fs.bound_ddgi_irradiance_view = ddgi_irradiance_view;
    fs.bound_ddgi_ray_buf = ddgi_ray_buf;

    const VkDescriptorBufferInfo vtx_bi{vertex_buf, 0ULL, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo idx_bi{index_buf, 0ULL, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mat_bi{material_buf, 0ULL, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo ddgi_ubo_bi{
        ddgi_ubo_buf != VK_NULL_HANDLE ? ddgi_ubo_buf : dummy_ddgi_ubo_.buffer,
        0ULL, sizeof(GpuDdgiUniforms)};
    const VkDescriptorBufferInfo ddgi_ray_bi{
        ddgi_ray_buf != VK_NULL_HANDLE ? ddgi_ray_buf : dummy_ddgi_ray_buf_.buffer,
        0ULL, VK_WHOLE_SIZE};

    const VkDescriptorImageInfo ibl_pref_ii{
        ibl_sampler_,
        ibl_prefilter_view != VK_NULL_HANDLE ? ibl_prefilter_view : default_black_cube_view_,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ibl_irr_ii{
        ibl_sampler_,
        ibl_irradiance_view != VK_NULL_HANDLE ? ibl_irradiance_view : default_black_cube_view_,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo pd_ii{
        VK_NULL_HANDLE,
        ddgi_probe_data_view != VK_NULL_HANDLE ? ddgi_probe_data_view : dummy_color_storage_.view,
        VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo irr_ii{
        VK_NULL_HANDLE,
        ddgi_irradiance_view != VK_NULL_HANDLE ? ddgi_irradiance_view : dummy_color_storage_.view,
        VK_IMAGE_LAYOUT_GENERAL};

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(16);

    auto push_buf = [&](VkDescriptorSet set, uint32_t b, VkDescriptorType type, const VkDescriptorBufferInfo* bi) {
        if (bi->buffer == VK_NULL_HANDLE) return;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = b;
        w.descriptorCount = 1u;
        w.descriptorType = type;
        w.pBufferInfo = bi;
        writes.push_back(w);
    };
    auto push_img = [&](VkDescriptorSet set, uint32_t b, VkDescriptorType type, const VkDescriptorImageInfo* ii) {
        if (ii->imageView == VK_NULL_HANDLE) return;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = b;
        w.descriptorCount = 1u;
        w.descriptorType = type;
        w.pImageInfo = ii;
        writes.push_back(w);
    };

    // refl_set (7, 8, 9, 12, 13)
    push_buf(fs.refl_set, 7u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &vtx_bi);
    push_buf(fs.refl_set, 8u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &idx_bi);
    push_buf(fs.refl_set, 9u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mat_bi);
    push_img(fs.refl_set, 12u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ibl_pref_ii);
    push_img(fs.refl_set, 13u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ibl_irr_ii);

    // gi_set (2, 5, 6, 7, 10, 11, 12, 13)
    push_buf(fs.gi_set, 2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ddgi_ubo_bi);
    push_buf(fs.gi_set, 5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &vtx_bi);
    push_buf(fs.gi_set, 6u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &idx_bi);
    push_buf(fs.gi_set, 7u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mat_bi);
    push_img(fs.gi_set, 10u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pd_ii);
    push_img(fs.gi_set, 11u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &irr_ii);
    push_img(fs.gi_set, 12u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ibl_irr_ii);
    push_buf(fs.gi_set, 13u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ddgi_ray_bi);

    if (!writes.empty()) {
        ctx_->vk().update_descriptor_sets(
            ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
    }
}

void RayTracingRenderer::update_pass_views(uint32_t slot,
                                           VkImageView prepass_depth_view,
                                           VkImageView main_depth_view,
                                           VkImageView normal_roughness_view,
                                           VkImageView hdr_input_view,
                                           VkImageView hdr_lit_output_view,
                                           VkImageView shadow_raw_view,
                                           VkImageView shadow_ping_view,
                                           VkImageView shadow_denoised_view,
                                           VkImageView refl_raw_view,
                                           VkImageView refl_ping_view) {
    if (!initialized_ || slot >= kMaxFramesInFlight) {
        return;
    }
    FrameSlot& fs = slots_[slot];

    std::vector<VkDescriptorImageInfo> imgs;
    imgs.reserve(64);
    struct PendingW {
        VkDescriptorSet set;
        uint32_t binding;
        VkDescriptorType type;
        size_t idx;
    };
    std::vector<PendingW> pw;
    pw.reserve(64);

    auto add_img = [&](VkDescriptorSet set, uint32_t b, VkDescriptorType t,
                       VkSampler s, VkImageView v, VkImageLayout l) {
        const size_t i = imgs.size();
        imgs.push_back(VkDescriptorImageInfo{s, v, l});
        pw.push_back(PendingW{set, b, t, i});
    };

    const VkImageView safe_nr = (normal_roughness_view != VK_NULL_HANDLE) ? normal_roughness_view : default_white_view_;
    const VkImageView safe_hdr = (hdr_input_view != VK_NULL_HANDLE) ? hdr_input_view : default_black_view_;
    const VkImageView safe_pre_d = (prepass_depth_view != VK_NULL_HANDLE) ? prepass_depth_view : default_white_view_;
    const VkImageView safe_main_d = (main_depth_view != VK_NULL_HANDLE) ? main_depth_view : default_white_view_;

    // 1. rt_shadows.comp views (bindings 4, 6)
    if (shadow_raw_view != VK_NULL_HANDLE) {
        add_img(fs.shadows_set, 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                depth_sampler_, safe_pre_d, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.shadows_set, 6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_NULL_HANDLE, shadow_raw_view, VK_IMAGE_LAYOUT_GENERAL);
    }

    // 2. Shadow À-Trous denoise variants:
    //    0: raw -> ping, 1: ping -> denoised, 2: raw -> denoised, 3: denoised -> ping
    //    Check per-variant so diters == 0 or 1 (where RenderGraph culls unused RtShadowPing)
    //    still binds variant 2 (raw -> denoised) cleanly!
    {
        const VkImageView src_views[4] = {shadow_raw_view, shadow_ping_view, shadow_raw_view, shadow_denoised_view};
        const VkImageView dst_views[4] = {shadow_ping_view, shadow_denoised_view, shadow_denoised_view, shadow_ping_view};
        for (uint32_t v = 0u; v < 4u; ++v) {
            if (src_views[v] == VK_NULL_HANDLE || dst_views[v] == VK_NULL_HANDLE) {
                continue;
            }
            VkDescriptorSet ds = fs.denoise_shadow_sets[v];
            add_img(ds, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    depth_sampler_, safe_pre_d, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(ds, 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, default_white_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(ds, 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    depth_sampler_, src_views[v], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(ds, 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, default_black_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(ds, 6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_NULL_HANDLE, dst_views[v], VK_IMAGE_LAYOUT_GENERAL);
            add_img(ds, 7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_NULL_HANDLE, dummy_color_storage_.view, VK_IMAGE_LAYOUT_GENERAL);
        }
    }

    // 3. rt_reflections views (bindings 4, 5, 6) + reflection denoise (0: raw->ping, 1: ping->raw) + composite
    if (refl_raw_view != VK_NULL_HANDLE) {
        add_img(fs.refl_set, 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                depth_sampler_, safe_main_d, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.refl_set, 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                linear_sampler_, safe_nr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fs.refl_set, 6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_NULL_HANDLE, refl_raw_view, VK_IMAGE_LAYOUT_GENERAL);

        if (refl_ping_view != VK_NULL_HANDLE) {
            const VkImageView rsrc[2] = {refl_raw_view, refl_ping_view};
            const VkImageView rdst[2] = {refl_ping_view, refl_raw_view};
            for (uint32_t v = 0u; v < 2u; ++v) {
                VkDescriptorSet ds = fs.denoise_refl_sets[v];
                add_img(ds, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        depth_sampler_, safe_main_d, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                add_img(ds, 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        linear_sampler_, safe_nr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                add_img(ds, 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        linear_sampler_, rsrc[v], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                add_img(ds, 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        linear_sampler_, default_black_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                add_img(ds, 6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                        VK_NULL_HANDLE, dummy_shadow_storage_.view, VK_IMAGE_LAYOUT_GENERAL);
                add_img(ds, 7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                        VK_NULL_HANDLE, rdst[v], VK_IMAGE_LAYOUT_GENERAL);
            }
        }

        if (hdr_lit_output_view != VK_NULL_HANDLE) {
            VkDescriptorSet cs = fs.composite_refl_set;
            add_img(cs, 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    depth_sampler_, safe_main_d, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(cs, 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, safe_nr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(cs, 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, refl_raw_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(cs, 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    linear_sampler_, safe_hdr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(cs, 6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_NULL_HANDLE, dummy_shadow_storage_.view, VK_IMAGE_LAYOUT_GENERAL);
            add_img(cs, 7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_NULL_HANDLE, hdr_lit_output_view, VK_IMAGE_LAYOUT_GENERAL);
        }
    }

    if (pw.empty()) {
        return;
    }
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(pw.size());
    for (const PendingW& item : pw) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = item.set;
        w.dstBinding = item.binding;
        w.descriptorCount = 1u;
        w.descriptorType = item.type;
        w.pImageInfo = &imgs[item.idx];
        writes.push_back(w);
    }
    ctx_->vk().update_descriptor_sets(
        ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

void RayTracingRenderer::mark_mesh_dynamic(uint32_t gpu_mesh_id) {
    if (gpu_mesh_id >= static_blases_.size()) {
        static_blases_.resize(static_cast<size_t>(gpu_mesh_id) + 1u);
    }
    StaticBlasEntry& e = static_blases_[gpu_mesh_id];
    e.is_dynamic = true;
    e.needs_refit = true;
}

void RayTracingRenderer::invalidate_mesh(uint32_t gpu_mesh_id) noexcept {
    if (!ctx_ || gpu_mesh_id >= static_blases_.size()) {
        return;
    }
    if (ctx_->is_initialized() && static_blases_[gpu_mesh_id].blas.is_valid()) {
        ctx_->vk().device_wait_idle(ctx_->device());
        rhi::destroy_acceleration_structure(*ctx_, static_blases_[gpu_mesh_id].blas);
    }
    static_blases_[gpu_mesh_id].built_once = false;
    static_blases_[gpu_mesh_id].uncompacted_bytes = 0ULL;
}

void RayTracingRenderer::truncate_static_blases(size_t new_count) noexcept {
    if (new_count >= static_blases_.size()) {
        return;
    }
    if (ctx_ && ctx_->is_initialized()) {
        bool any_valid = false;
        for (size_t i = new_count; i < static_blases_.size(); ++i) {
            if (static_blases_[i].blas.is_valid()) {
                any_valid = true;
                break;
            }
        }
        if (any_valid) {
            ctx_->vk().device_wait_idle(ctx_->device());
            for (size_t i = new_count; i < static_blases_.size(); ++i) {
                if (static_blases_[i].blas.is_valid()) {
                    rhi::destroy_acceleration_structure(*ctx_, static_blases_[i].blas);
                }
            }
        }
    }
    static_blases_.resize(new_count);
}

void RayTracingRenderer::reset_static_blases() noexcept {
    truncate_static_blases(0u);
}

Status RayTracingRenderer::sync_static_blases(const rhi::GpuBuffer& vertex_buf,
                                              const rhi::GpuBuffer& index_buf,
                                              std::span<const GpuMeshDesc> mesh_descs) {
    if (!initialized_ || vertex_buf.device_address == 0ULL || index_buf.device_address == 0ULL) {
        return {};
    }

    const bool buf_addr_changed =
        (vertex_buf.device_address != cached_vertex_buf_addr_) ||
        (index_buf.device_address != cached_index_buf_addr_);

    if (buf_addr_changed && !static_blases_.empty()) {
        ctx_->vk().device_wait_idle(ctx_->device());
        for (StaticBlasEntry& e : static_blases_) {
            rhi::destroy_acceleration_structure(*ctx_, e.blas);
            e.built_once = false;
            e.uncompacted_bytes = 0ULL;
        }
    }
    cached_vertex_buf_addr_ = vertex_buf.device_address;
    cached_index_buf_addr_ = index_buf.device_address;

    if (static_blases_.size() < mesh_descs.size()) {
        static_blases_.resize(mesh_descs.size());
    }

    uint32_t built_count = 0u;
    uint32_t dyn_count = 0u;
    uint64_t total_compacted = 0ULL;
    uint64_t total_uncompacted = 0ULL;

    for (uint32_t i = 0u; i < static_cast<uint32_t>(mesh_descs.size()); ++i) {
        const GpuMeshDesc& md = mesh_descs[i];
        StaticBlasEntry& e = static_blases_[i];
        if (md.index_count < 3u) {
            continue;
        }

        const bool topo_changed =
            (e.index_offset != md.index_offset) ||
            (e.index_count != md.index_count) ||
            (e.vertex_offset != md.vertex_offset);
        const bool mode_changed = e.is_dynamic && e.blas.is_valid() && !e.blas.allow_update;

        if (!e.blas.is_valid() || topo_changed || mode_changed) {
            if (e.blas.is_valid()) {
                ctx_->vk().device_wait_idle(ctx_->device());
                rhi::destroy_acceleration_structure(*ctx_, e.blas);
            }
            const rhi::RtBlasBuildDesc desc = make_mesh_blas_desc(
                vertex_buf, index_buf, md,
                e.is_dynamic,
                quality_.enable_blas_compaction && !e.is_dynamic);

            uint64_t uncomp = 0ULL;
            if (auto st = rhi::build_blas_immediate(*ctx_, desc, e.blas, &uncomp); !st) {
                return st;
            }
            e.uncompacted_bytes = uncomp;
            e.index_offset = md.index_offset;
            e.index_count = md.index_count;
            e.vertex_offset = md.vertex_offset;
            e.built_once = true;
            e.needs_refit = false;
        }

        if (e.blas.is_valid()) {
            ++built_count;
            if (e.is_dynamic) ++dyn_count;
            total_compacted += e.blas.size;
            total_uncompacted += e.uncompacted_bytes;
        }
    }

    gpu_stats_.blas_count = built_count;
    gpu_stats_.dynamic_blas_count = dyn_count;
    gpu_stats_.compacted_blas_bytes = total_compacted;
    gpu_stats_.uncompacted_blas_bytes = total_uncompacted;
    return {};
}

Status RayTracingRenderer::prepare_frame(uint32_t frame_slot,
                                         uint32_t frame_index,
                                         const rhi::GpuBuffer& vertex_buf,
                                         const rhi::GpuBuffer& index_buf,
                                         std::span<const GpuInstanceData> instances,
                                         std::span<const GpuMeshDesc> static_mesh_descs,
                                         std::span<const GpuMeshDesc> skinned_mesh_descs,
                                         uint32_t skinned_desc_base,
                                         uint32_t tlas_instance_limit,
                                         bool rt_shadows_on,
                                         bool rt_reflections_on,
                                         bool rt_gi_on,
                                         uint32_t primary_local_light_idx,
                                         float sky_intensity) {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) {
        return {};
    }

    FrameSlot& fs = slots_[frame_slot];
    fs.pending_blas_builds.clear();
    cpu_tlas_instances_.clear();
    cpu_rt_inst_descs_.clear();

    const uint32_t scan_count = std::min<uint32_t>(tlas_instance_limit, static_cast<uint32_t>(instances.size()));
    cpu_tlas_instances_.reserve(scan_count);
    cpu_rt_inst_descs_.reserve(scan_count);

    VkDeviceSize max_blas_scratch_need = 0ULL;
    uint32_t refit_count = 0u;
    uint32_t active_skinned_blases = 0u;

    // Enqueue any static-id meshes marked dynamic & dirty for UPDATE_KHR refit
    for (uint32_t i = 0u; i < static_cast<uint32_t>(static_blases_.size()) && i < static_mesh_descs.size(); ++i) {
        StaticBlasEntry& se = static_blases_[i];
        if (!se.is_dynamic || !se.needs_refit || !se.blas.is_valid()) {
            continue;
        }
        const GpuMeshDesc& md = static_mesh_descs[i];
        if (md.index_count < 3u) continue;

        const rhi::RtBlasBuildDesc desc = make_mesh_blas_desc(vertex_buf, index_buf, md, true, false);
        const bool is_upd = se.built_once && se.blas.allow_update;
        max_blas_scratch_need = std::max(max_blas_scratch_need,
                                         is_upd ? se.blas.update_scratch_size : se.blas.build_scratch_size);
        fs.pending_blas_builds.push_back(PendingBlasBuild{desc, &se.blas, &se.built_once, is_upd});
        se.needs_refit = false;
        if (is_upd) {
            ++refit_count;
        }
    }

    for (uint32_t i = 0u; i < scan_count; ++i) {
        const GpuInstanceData& inst = instances[i];
        if ((inst.flags & 1u) == 0u) {
            continue;
        }

        const GpuMeshDesc* mdesc = nullptr;
        VkDeviceAddress blas_addr = 0ULL;

        if (inst.mesh_id < static_mesh_descs.size() && inst.mesh_id < static_blases_.size()) {
            mdesc = &static_mesh_descs[inst.mesh_id];
            if (static_blases_[inst.mesh_id].blas.is_valid()) {
                blas_addr = static_blases_[inst.mesh_id].blas.device_address;
            }
        } else if (inst.mesh_id >= skinned_desc_base) {
            const uint32_t sk_idx = inst.mesh_id - skinned_desc_base;
            if (sk_idx < skinned_mesh_descs.size()) {
                mdesc = &skinned_mesh_descs[sk_idx];
                if (mdesc->index_count >= 3u) {
                    DynamicBlasEntry& de = fs.skinned_blases[sk_idx];
                    const uint32_t tri_count = mdesc->index_count / 3u;
                    const bool topo_changed =
                        de.index_offset != mdesc->index_offset ||
                        de.index_count != mdesc->index_count ||
                        de.vertex_offset != mdesc->vertex_offset ||
                        de.vertex_buf_addr != vertex_buf.device_address ||
                        de.index_buf_addr != index_buf.device_address;
                    const bool needs_alloc =
                        !de.blas.is_valid() ||
                        !de.blas.allow_update ||
                        tri_count > de.blas.max_primitives;
                    const rhi::RtBlasBuildDesc desc = make_mesh_blas_desc(vertex_buf, index_buf, *mdesc, true, false);
                    if (needs_alloc) {
                        if (auto ast = rhi::allocate_blas(*ctx_, desc, de.blas); !ast) {
                            return ast;
                        }
                        de.built_once = false;
                    } else if (topo_changed) {
                        // Reuse existing VkAccelerationStructureKHR storage; perform a fresh BUILD_KHR.
                        de.built_once = false;
                    }
                    if (needs_alloc || topo_changed) {
                        de.index_offset = mdesc->index_offset;
                        de.index_count = mdesc->index_count;
                        de.vertex_offset = mdesc->vertex_offset;
                        de.vertex_buf_addr = vertex_buf.device_address;
                        de.index_buf_addr = index_buf.device_address;
                    }
                    const bool is_upd = de.built_once && de.blas.allow_update;
                    max_blas_scratch_need = std::max(max_blas_scratch_need,
                                                     is_upd ? de.blas.update_scratch_size : de.blas.build_scratch_size);
                    fs.pending_blas_builds.push_back(PendingBlasBuild{desc, &de.blas, &de.built_once, is_upd});
                    if (is_upd) {
                        ++refit_count;
                    }
                    blas_addr = de.blas.device_address;
                    ++active_skinned_blases;
                }
            }
        }

        if (!mdesc || blas_addr == 0ULL || mdesc->index_count < 3u) {
            continue;
        }

        const uint32_t custom_idx = static_cast<uint32_t>(cpu_rt_inst_descs_.size());

        VkAccelerationStructureInstanceKHR ti{};
        pack_rt_transform_3x4(inst.model_rows, ti.transform.matrix);
        // Bit 0 (0x01): primary visibility (reflections, DDGI probes); Bit 1 (0x02): cast_shadows
        const uint8_t vis_mask = ((inst.flags & 2u) != 0u) ? 0xFFu : 0xFDu;
        ti.instanceCustomIndexAndMask = pack_rt_custom_index_and_mask(custom_idx, vis_mask);
        ti.instanceSbtOffsetAndFlags = pack_rt_sbt_offset_and_flags(
            0u, static_cast<uint8_t>(VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR));
        ti.accelerationStructureReference = blas_addr;
        cpu_tlas_instances_.push_back(ti);

        GpuRtInstanceDesc idesc{};
        compute_normal_matrix_rows(inst.model_rows, idesc.normal_rows);
        idesc.index_offset = mdesc->index_offset;
        idesc.vertex_offset = mdesc->vertex_offset;
        idesc.material_id = inst.material_id;
        idesc.flags = inst.flags;
        cpu_rt_inst_descs_.push_back(idesc);
    }

    const uint32_t tlas_count = static_cast<uint32_t>(cpu_tlas_instances_.size());
    if (auto st = ensure_slot_tlas_capacity(frame_slot, std::max(tlas_count, 1u)); !st) {
        return st;
    }
    if (max_blas_scratch_need > 0ULL) {
        if (auto st = ensure_slot_blas_scratch(frame_slot, max_blas_scratch_need); !st) {
            return st;
        }
    }

    if (tlas_count > 0u) {
        std::memcpy(fs.tlas_inst_buf.alloc.mapped,
                    cpu_tlas_instances_.data(),
                    static_cast<size_t>(tlas_count) * sizeof(VkAccelerationStructureInstanceKHR));
        std::memcpy(fs.rt_inst_desc_buf.alloc.mapped,
                    cpu_rt_inst_descs_.data(),
                    static_cast<size_t>(tlas_count) * sizeof(GpuRtInstanceDesc));
    }
    fs.submitted_tlas_instances = tlas_count;

    uint32_t enabled_flags = 0u;
    if (rt_shadows_on && has_ray_query_) enabled_flags |= kRtFlagShadows;
    if (rt_reflections_on && has_rt_pipeline_) enabled_flags |= kRtFlagReflections;
    if (rt_gi_on && has_ray_query_) enabled_flags |= kRtFlagGi;
    if (tlas_count > 0u) enabled_flags |= kRtFlagHasTlas;

    const GpuRtUniforms u = build_rt_uniforms(
        quality_,
        enabled_flags,
        tlas_count,
        frame_index,
        width_,
        height_,
        primary_local_light_idx,
        sky_intensity);
    std::memcpy(fs.rt_ubo_buf.alloc.mapped, &u, sizeof(u));

    gpu_stats_.active = true;
    gpu_stats_.rt_shadows_active = (enabled_flags & kRtFlagShadows) != 0u;
    gpu_stats_.rt_reflections_active = (enabled_flags & kRtFlagReflections) != 0u;
    gpu_stats_.rt_gi_active = (enabled_flags & kRtFlagGi) != 0u;
    gpu_stats_.tlas_instances = tlas_count;
    gpu_stats_.blas_refits_last_frame = refit_count;
    gpu_stats_.dynamic_blas_count = active_skinned_blases;
    for (const StaticBlasEntry& se : static_blases_) {
        if (se.is_dynamic && se.blas.is_valid()) {
            ++gpu_stats_.dynamic_blas_count;
        }
    }
    return {};
}

void RayTracingRenderer::record_accel_builds(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) {
        return;
    }
    const auto& vk = ctx_->vk();
    FrameSlot& fs = slots_[frame_slot];
    const VkDeviceSize s_align = rt_scratch_align(*ctx_);

    // Ensure prior frame RT reads / skinning writes complete before BLAS refit or TLAS build
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                          VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                          VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                           VK_ACCESS_2_TRANSFER_WRITE_BIT |
                           VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                           VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
                           VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                           VK_ACCESS_2_SHADER_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 1. Dynamic BLAS builds / UPDATE_KHR refits (serialized on shared per-slot scratch buffer)
    if (!fs.pending_blas_builds.empty() && fs.blas_scratch_buf.is_valid()) {
        const VkDeviceAddress blas_scr_addr = stratum::align_up(fs.blas_scratch_buf.device_address, s_align);
        for (const PendingBlasBuild& job : fs.pending_blas_builds) {
            if (!job.target || !job.target->is_valid()) continue;
            rhi::record_blas_build_or_refit(cmd, *ctx_, job.desc, *job.target, blas_scr_addr, job.is_update);
            if (job.built_once_flag) {
                *job.built_once_flag = true;
            }
            // Synchronize scratch reuse + make BLAS visible to TLAS build
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                               VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers = &mb;
            vk.cmd_pipeline_barrier2(cmd, &dep);
        }
    }

    // 2. Per-frame TLAS build
    const VkDeviceAddress tlas_scr_addr = stratum::align_up(fs.tlas_scratch_buf.device_address, s_align);
    rhi::record_tlas_build(
        cmd, *ctx_, fs.tlas,
        fs.tlas_inst_buf.device_address,
        fs.submitted_tlas_instances,
        tlas_scr_addr);

    // 3. Make TLAS visible to compute ray queries & ray tracing pipeline shaders
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
        mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }
}

void RayTracingRenderer::record_rt_shadows(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_ || !has_ray_query_ || shadows_pipeline_ == VK_NULL_HANDLE || frame_slot >= kMaxFramesInFlight) {
        return;
    }
    const auto& vk = ctx_->vk();
    const FrameSlot& fs = slots_[frame_slot];
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shadows_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                shadows_pipe_layout_, 0u, 1u, &fs.shadows_set, 0u, nullptr);
    vk.cmd_dispatch(cmd, (width_ + 7u) / 8u, (height_ + 7u) / 8u, 1u);
}

void RayTracingRenderer::record_shadow_denoise_step(VkCommandBuffer cmd,
                                                    uint32_t frame_slot,
                                                    uint32_t variant,
                                                    int32_t step_size) {
    if (!initialized_ || denoise_pipeline_ == VK_NULL_HANDLE || frame_slot >= kMaxFramesInFlight || variant >= 4u) {
        return;
    }
    const auto& vk = ctx_->vk();
    const FrameSlot& fs = slots_[frame_slot];
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                denoise_pipe_layout_, 0u, 1u, &fs.denoise_shadow_sets[variant], 0u, nullptr);
    const RtDenoisePush pc{0u, step_size, 0u, 0u};
    vk.cmd_push_constants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    // The output this mode leaves alone is a placeholder image that the previous step also bound
    rhi::cmd_compute_write_barrier(vk, cmd);
    vk.cmd_dispatch(cmd, (width_ + 7u) / 8u, (height_ + 7u) / 8u, 1u);
}

void RayTracingRenderer::record_rt_reflections(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_ || !has_rt_pipeline_ || refl_pipeline_ == VK_NULL_HANDLE ||
        !refl_sbt_.is_valid() || frame_slot >= kMaxFramesInFlight) {
        return;
    }
    const auto& vk = ctx_->vk();
    const FrameSlot& fs = slots_[frame_slot];
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, refl_pipeline_);
    const VkDescriptorSet sets[2] = {fs.refl_set, bindless_tex_set_};
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                                refl_pipe_layout_, 0u, 2u, sets, 0u, nullptr);
    vk.cmd_trace_rays_khr(cmd,
                          &refl_sbt_.raygen_region,
                          &refl_sbt_.miss_region,
                          &refl_sbt_.hit_region,
                          &refl_sbt_.callable_region,
                          width_, height_, 1u);
}

void RayTracingRenderer::record_refl_denoise_step(VkCommandBuffer cmd,
                                                  uint32_t frame_slot,
                                                  uint32_t variant,
                                                  int32_t step_size) {
    if (!initialized_ || denoise_pipeline_ == VK_NULL_HANDLE || frame_slot >= kMaxFramesInFlight || variant >= 2u) {
        return;
    }
    const auto& vk = ctx_->vk();
    const FrameSlot& fs = slots_[frame_slot];
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                denoise_pipe_layout_, 0u, 1u, &fs.denoise_refl_sets[variant], 0u, nullptr);
    const RtDenoisePush pc{1u, step_size, 0u, 0u};
    vk.cmd_push_constants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    // The output this mode leaves alone is a placeholder image that the previous step also bound
    rhi::cmd_compute_write_barrier(vk, cmd);
    vk.cmd_dispatch(cmd, (width_ + 7u) / 8u, (height_ + 7u) / 8u, 1u);
}

void RayTracingRenderer::record_refl_composite(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_ || denoise_pipeline_ == VK_NULL_HANDLE || frame_slot >= kMaxFramesInFlight) {
        return;
    }
    const auto& vk = ctx_->vk();
    const FrameSlot& fs = slots_[frame_slot];
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, denoise_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                denoise_pipe_layout_, 0u, 1u, &fs.composite_refl_set, 0u, nullptr);
    const RtDenoisePush pc{2u, 0, 0u, 0u};
    vk.cmd_push_constants(cmd, denoise_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    // The output this mode leaves alone is a placeholder image that the previous step also bound
    rhi::cmd_compute_write_barrier(vk, cmd);
    vk.cmd_dispatch(cmd, (width_ + 7u) / 8u, (height_ + 7u) / 8u, 1u);
}

void RayTracingRenderer::record_rt_gi_trace(VkCommandBuffer cmd, uint32_t frame_slot, uint32_t total_probes) {
    if (!initialized_ || !has_ray_query_ || gi_pipeline_ == VK_NULL_HANDLE ||
        frame_slot >= kMaxFramesInFlight || total_probes == 0u) {
        return;
    }
    const auto& vk = ctx_->vk();
    const FrameSlot& fs = slots_[frame_slot];
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gi_pipeline_);
    const VkDescriptorSet sets[2] = {fs.gi_set, bindless_tex_set_};
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                gi_pipe_layout_, 0u, 2u, sets, 0u, nullptr);
    vk.cmd_dispatch(cmd, total_probes, 1u, 1u);

    // Make RayBuffer writes visible to DdgiRenderer::record_probe_update_only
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

void RayTracingRenderer::destroy_all_blases() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        for (StaticBlasEntry& e : static_blases_) {
            rhi::destroy_acceleration_structure(*ctx_, e.blas);
        }
        for (FrameSlot& fs : slots_) {
            for (auto& [id, de] : fs.skinned_blases) {
                (void)id;
                rhi::destroy_acceleration_structure(*ctx_, de.blas);
            }
            fs.skinned_blases.clear();
            fs.pending_blas_builds.clear();
        }
    }
    static_blases_.clear();
    static_blases_.shrink_to_fit();
    cached_vertex_buf_addr_ = 0ULL;
    cached_index_buf_addr_ = 0ULL;
}

void RayTracingRenderer::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        const auto& vk = ctx_->vk();
        VkDevice dev = ctx_->device();
        if (vk.device_wait_idle) {
            vk.device_wait_idle(dev);
        }

        destroy_all_blases();
        rhi::destroy_sbt(*ctx_, refl_sbt_);

        for (FrameSlot& fs : slots_) {
            rhi::destroy_acceleration_structure(*ctx_, fs.tlas);
            ctx_->destroy_buffer(fs.tlas_inst_buf);
            ctx_->destroy_buffer(fs.tlas_scratch_buf);
            ctx_->destroy_buffer(fs.blas_scratch_buf);
            ctx_->destroy_buffer(fs.rt_inst_desc_buf);
            ctx_->destroy_buffer(fs.rt_ubo_buf);
            fs = FrameSlot{};
        }

        ctx_->destroy_buffer(dummy_ddgi_ray_buf_);
        ctx_->destroy_buffer(dummy_ddgi_ubo_);
        ctx_->destroy_image(dummy_color_storage_);
        ctx_->destroy_image(dummy_shadow_storage_);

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

        destroy_pipe(gi_pipeline_);
        destroy_pipe(refl_pipeline_);
        destroy_pipe(denoise_pipeline_);
        destroy_pipe(shadows_pipeline_);
        destroy_pl(gi_pipe_layout_);
        destroy_pl(refl_pipe_layout_);
        destroy_pl(denoise_pipe_layout_);
        destroy_pl(shadows_pipe_layout_);
        destroy_dsl(gi_set_layout_);
        destroy_dsl(refl_set_layout_);
        destroy_dsl(denoise_set_layout_);
        destroy_dsl(shadows_set_layout_);

        if (desc_pool_ != VK_NULL_HANDLE && vk.destroy_descriptor_pool) {
            vk.destroy_descriptor_pool(dev, desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
        }
    } else {
        for (FrameSlot& fs : slots_) {
            fs = FrameSlot{};
        }
        static_blases_.clear();
        refl_sbt_ = {};
        dummy_shadow_storage_ = {};
        dummy_color_storage_ = {};
        dummy_ddgi_ubo_ = {};
        dummy_ddgi_ray_buf_ = {};
        shadows_pipeline_ = denoise_pipeline_ = refl_pipeline_ = gi_pipeline_ = VK_NULL_HANDLE;
        shadows_pipe_layout_ = denoise_pipe_layout_ = refl_pipe_layout_ = gi_pipe_layout_ = VK_NULL_HANDLE;
        shadows_set_layout_ = denoise_set_layout_ = refl_set_layout_ = gi_set_layout_ = VK_NULL_HANDLE;
        desc_pool_ = VK_NULL_HANDLE;
    }

    cpu_tlas_instances_.clear();
    cpu_tlas_instances_.shrink_to_fit();
    cpu_rt_inst_descs_.clear();
    cpu_rt_inst_descs_.shrink_to_fit();
    ctx_ = nullptr;
    gpu_stats_ = RtGpuStats{};
    has_ray_query_ = false;
    has_rt_pipeline_ = false;
    initialized_ = false;
}

} // namespace stratum::render
