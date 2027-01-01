#include "stratum/render/foliage_renderer.hpp"

#include "stratum/assets/mesh.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stratum::render {

namespace {

struct FoliageCullPush {
    uint32_t instance_count = 0u;
    uint32_t layer_count = 0u;
    uint32_t csm_active = 0u;
    uint32_t sun_cast_shadows = 1u;
};
static_assert(sizeof(FoliageCullPush) == 16);

struct FoliageDrawPush {
    float time_sec = 0.0f;
    float prev_time_sec = 0.0f;
    float pad0 = 0.0f;
    float pad1 = 0.0f;
};
static_assert(sizeof(FoliageDrawPush) == 16);

struct FoliageShadowPush {
    Mat4 light_vp{Mat4::identity()};
    float time_sec = 0.0f;
    float pad0 = 0.0f;
    float pad1 = 0.0f;
    float pad2 = 0.0f;
};
static_assert(sizeof(FoliageShadowPush) == 80);

VkShaderModule make_foliage_shader_mod(const rhi::VkContext& ctx,
                                       const uint32_t* code,
                                       size_t size_bytes) {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = size_bytes;
    smci.pCode = code;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx.vk().create_shader_module(ctx.device(), &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

[[nodiscard]] inline float sanitize_clamped(float v, float lo, float hi, float fallback) noexcept {
    if (!std::isfinite(v)) return fallback;
    return std::clamp(v, lo, hi);
}

[[nodiscard]] inline bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool is_valid_quat(Quat q) noexcept {
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
        return false;
    }
    const float len_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return std::isfinite(len_sq) && len_sq > 1e-8f;
}

} // namespace

Status FoliageRenderer::init(const FoliageRendererInit& info) {
    shutdown();
    if (!info.ctx || !info.ctx->is_initialized() ||
        info.pbr_nextgen_set_layout == VK_NULL_HANDLE ||
        info.bindless_set_layout == VK_NULL_HANDLE ||
        info.scene_ubo_buffers[0] == VK_NULL_HANDLE ||
        info.scene_ubo_buffers[1] == VK_NULL_HANDLE ||
        info.scene_ubo_size == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "FoliageRenderer::init missing Vulkan handles"));
    }

    ctx_ = info.ctx;
    scene_ubo_buffers_ = info.scene_ubo_buffers;
    scene_ubo_size_ = info.scene_ubo_size;
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    // Descriptor pool: 2 frames * (1 cull set + 1 draw set + 1 shadow_draw set) = 6 sets
    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32u},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 8u;
    dpci.poolSizeCount = 2u;
    dpci.pPoolSizes = pool_sizes;
    if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer vkCreateDescriptorPool failed"));
    }

    // Cull set layout (Set 0 of foliage_cull.comp): 1 UBO + 7 SSBOs
    {
        const VkDescriptorSetLayoutBinding bindings[8] = {
            {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 8u;
        dslci.pBindings = bindings;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &cull_set_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer cull set layout failed"));
        }
    }

    // Draw set layout (Set 2 of foliage.vert/frag and Set 0 of foliage_shadow.vert): 3 SSBOs
    {
        const VkDescriptorSetLayoutBinding bindings[3] = {
            {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 3u;
        dslci.pBindings = bindings;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &draw_set_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer draw set layout failed"));
        }
    }

    // Pipeline layouts
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(FoliageCullPush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &cull_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &cull_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer cull pipe layout failed"));
        }
    }
    {
        const VkDescriptorSetLayout dsls[3] = {
            info.pbr_nextgen_set_layout,
            info.bindless_set_layout,
            draw_set_layout_
        };
        const VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(FoliageDrawPush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 3u;
        plci.pSetLayouts = dsls;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &draw_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer draw pipe layout failed"));
        }
    }
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(FoliageShadowPush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &draw_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &shadow_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer shadow pipe layout failed"));
        }
    }

    // Shader modules
    VkShaderModule cull_mod = make_foliage_shader_mod(
        *ctx_, shaders::foliage_cull_comp_spv, shaders::foliage_cull_comp_spv_size);
    VkShaderModule vert_mod = make_foliage_shader_mod(
        *ctx_, shaders::foliage_vert_spv, shaders::foliage_vert_spv_size);
    VkShaderModule shadow_vert_mod = make_foliage_shader_mod(
        *ctx_, shaders::foliage_shadow_vert_spv, shaders::foliage_shadow_vert_spv_size);
    VkShaderModule ng_frag_mod = ctx_->has_bindless_textures()
        ? make_foliage_shader_mod(*ctx_, shaders::foliage_frag_spv, shaders::foliage_frag_spv_size)
        : make_foliage_shader_mod(*ctx_, shaders::foliage_fallback_frag_spv, shaders::foliage_fallback_frag_spv_size);
    VkShaderModule base_frag_mod = ctx_->has_bindless_textures()
        ? make_foliage_shader_mod(*ctx_, shaders::foliage_base_frag_spv, shaders::foliage_base_frag_spv_size)
        : make_foliage_shader_mod(*ctx_, shaders::foliage_base_fallback_frag_spv, shaders::foliage_base_fallback_frag_spv_size);

    auto cleanup_mods = [&]() noexcept {
        if (cull_mod) vk.destroy_shader_module(dev, cull_mod, nullptr);
        if (vert_mod) vk.destroy_shader_module(dev, vert_mod, nullptr);
        if (shadow_vert_mod) vk.destroy_shader_module(dev, shadow_vert_mod, nullptr);
        if (ng_frag_mod) vk.destroy_shader_module(dev, ng_frag_mod, nullptr);
        if (base_frag_mod) vk.destroy_shader_module(dev, base_frag_mod, nullptr);
    };
    if (!cull_mod || !vert_mod || !shadow_vert_mod || !ng_frag_mod || !base_frag_mod) {
        cleanup_mods();
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer shader module creation failed"));
    }

    // 1. Compute cull pipeline
    {
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = cull_mod;
        cpci.stage.pName = "main";
        cpci.layout = cull_pipe_layout_;
        if (vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &cull_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer compute cull pipeline failed"));
        }
    }

    // Shared vertex input matching Renderer's PackedVertex (24 bytes)
    VkVertexInputBindingDescription vbind{};
    vbind.binding = 0u;
    vbind.stride = sizeof(assets::PackedVertex);
    vbind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    const VkVertexInputAttributeDescription vattrs[4] = {
        {0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(assets::PackedVertex, pos))},
        {1u, 0u, VK_FORMAT_R32_UINT,         static_cast<uint32_t>(offsetof(assets::PackedVertex, normal_oct))},
        {2u, 0u, VK_FORMAT_R32_UINT,         static_cast<uint32_t>(offsetof(assets::PackedVertex, tangent_oct))},
        {3u, 0u, VK_FORMAT_R32_UINT,         static_cast<uint32_t>(offsetof(assets::PackedVertex, uv))},
    };

    VkPipelineVertexInputStateCreateInfo pvi{};
    pvi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    pvi.vertexBindingDescriptionCount = 1u;
    pvi.pVertexBindingDescriptions = &vbind;
    pvi.vertexAttributeDescriptionCount = 4u;
    pvi.pVertexAttributeDescriptions = vattrs;

    VkPipelineInputAssemblyStateCreateInfo pia{};
    pia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    pia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo pvs{};
    pvs.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    pvs.viewportCount = 1u;
    pvs.scissorCount = 1u;

    VkPipelineRasterizationStateCreateInfo prs{};
    prs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    prs.polygonMode = VK_POLYGON_MODE_FILL;
    prs.cullMode = VK_CULL_MODE_NONE; // Double-sided foliage blades with gl_FrontFacing normal flip
    prs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    prs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo pms{};
    pms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    pms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo pds{};
    pds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    pds.depthTestEnable = VK_TRUE;
    pds.depthWriteEnable = VK_TRUE;
    pds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo pdyn{};
    pdyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    pdyn.dynamicStateCount = 2u;
    pdyn.pDynamicStates = dyn_states;

    // 2. Baseline 1-attachment PBR foliage pipeline
    {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vert_mod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = base_frag_mod;
        stages[1].pName = "main";

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo pcb{};
        pcb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        pcb.attachmentCount = 1u;
        pcb.pAttachments = &cba;

        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 1u;
        prci.pColorAttachmentFormats = &info.hdr_format;
        prci.depthAttachmentFormat = info.depth_format;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 2u;
        gpci.pStages = stages;
        gpci.pVertexInputState = &pvi;
        gpci.pInputAssemblyState = &pia;
        gpci.pViewportState = &pvs;
        gpci.pRasterizationState = &prs;
        gpci.pMultisampleState = &pms;
        gpci.pDepthStencilState = &pds;
        gpci.pColorBlendState = &pcb;
        gpci.pDynamicState = &pdyn;
        gpci.layout = draw_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &draw_base_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer base pipeline failed"));
        }

        if (ctx_->has_fill_mode_non_solid()) {
            VkPipelineRasterizationStateCreateInfo wf_prs = prs;
            wf_prs.polygonMode = VK_POLYGON_MODE_LINE;
            wf_prs.cullMode = VK_CULL_MODE_NONE;
            gpci.pRasterizationState = &wf_prs;
            if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &draw_base_wireframe_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                shutdown();
                return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer base wireframe pipeline failed"));
            }
            gpci.pRasterizationState = &prs;
        }

        {
            VkPipelineDepthStencilStateCreateInfo od_pds = pds;
            od_pds.depthTestEnable = VK_FALSE;
            od_pds.depthWriteEnable = VK_FALSE;
            VkPipelineColorBlendAttachmentState od_cba = cba;
            od_cba.blendEnable = VK_TRUE;
            od_cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cba.colorBlendOp = VK_BLEND_OP_ADD;
            od_cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cba.alphaBlendOp = VK_BLEND_OP_ADD;
            VkPipelineColorBlendStateCreateInfo od_pcb = pcb;
            od_pcb.pAttachments = &od_cba;
            gpci.pDepthStencilState = &od_pds;
            gpci.pColorBlendState = &od_pcb;
            if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &draw_base_overdraw_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                shutdown();
                return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer base overdraw pipeline failed"));
            }
        }
    }

    // 3. NextGen 3-attachment PBR foliage pipeline (HDR + Velocity + Normal/Roughness)
    {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vert_mod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = ng_frag_mod;
        stages[1].pName = "main";

        VkPipelineColorBlendAttachmentState cbas[4]{};
        for (auto& cba : cbas) {
            cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        }
        VkPipelineColorBlendStateCreateInfo pcb{};
        pcb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        pcb.attachmentCount = 4u;
        pcb.pAttachments = cbas;

        const VkFormat color_fmts[4] = {
            info.hdr_format,
            info.velocity_format,
            info.normal_roughness_format,
            VK_FORMAT_R8_UNORM
        };
        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 4u;
        prci.pColorAttachmentFormats = color_fmts;
        prci.depthAttachmentFormat = info.depth_format;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 2u;
        gpci.pStages = stages;
        gpci.pVertexInputState = &pvi;
        gpci.pInputAssemblyState = &pia;
        gpci.pViewportState = &pvs;
        gpci.pRasterizationState = &prs;
        gpci.pMultisampleState = &pms;
        gpci.pDepthStencilState = &pds;
        gpci.pColorBlendState = &pcb;
        gpci.pDynamicState = &pdyn;
        gpci.layout = draw_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &draw_nextgen_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer nextgen pipeline failed"));
        }

        if (ctx_->has_fill_mode_non_solid()) {
            VkPipelineRasterizationStateCreateInfo wf_prs = prs;
            wf_prs.polygonMode = VK_POLYGON_MODE_LINE;
            wf_prs.cullMode = VK_CULL_MODE_NONE;
            gpci.pRasterizationState = &wf_prs;
            if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &draw_nextgen_wireframe_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                shutdown();
                return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer nextgen wireframe pipeline failed"));
            }
            gpci.pRasterizationState = &prs;
        }

        {
            VkPipelineDepthStencilStateCreateInfo od_pds = pds;
            od_pds.depthTestEnable = VK_FALSE;
            od_pds.depthWriteEnable = VK_FALSE;
            VkPipelineColorBlendAttachmentState od_cbas[4]{};
            od_cbas[0] = cbas[0];
            od_cbas[0].blendEnable = VK_TRUE;
            od_cbas[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cbas[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cbas[0].colorBlendOp = VK_BLEND_OP_ADD;
            od_cbas[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cbas[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cbas[0].alphaBlendOp = VK_BLEND_OP_ADD;
            od_cbas[1] = od_cbas[0];
            od_cbas[2] = od_cbas[0];
            od_cbas[3] = od_cbas[0];
            VkPipelineColorBlendStateCreateInfo od_pcb = pcb;
            od_pcb.pAttachments = od_cbas;
            gpci.pDepthStencilState = &od_pds;
            gpci.pColorBlendState = &od_pcb;
            if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &draw_nextgen_overdraw_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                shutdown();
                return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer nextgen overdraw pipeline failed"));
            }
        }
    }

    // 4. Depth-only shadow foliage pipeline (wind-animated, single shadow + CSM)
    {
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = shadow_vert_mod;
        stage.pName = "main";

        VkPipelineRasterizationStateCreateInfo sprs = prs;
        sprs.depthBiasEnable = VK_TRUE;

        const VkDynamicState sdyn[3] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_DEPTH_BIAS
        };
        VkPipelineDynamicStateCreateInfo spdyn{};
        spdyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        spdyn.dynamicStateCount = 3u;
        spdyn.pDynamicStates = sdyn;

        VkPipelineColorBlendStateCreateInfo spcb{};
        spcb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        spcb.attachmentCount = 0u;

        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 0u;
        prci.depthAttachmentFormat = info.depth_format;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 1u;
        gpci.pStages = &stage;
        gpci.pVertexInputState = &pvi;
        gpci.pInputAssemblyState = &pia;
        gpci.pViewportState = &pvs;
        gpci.pRasterizationState = &sprs;
        gpci.pMultisampleState = &pms;
        gpci.pDepthStencilState = &pds;
        gpci.pColorBlendState = &spcb;
        gpci.pDynamicState = &spdyn;
        gpci.layout = shadow_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &shadow_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer shadow pipeline failed"));
        }
    }

    cleanup_mods();

    // Allocate descriptor sets and small count buffers for both frames in flight
    constexpr VkMemoryPropertyFlags kHostCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
        SlotBuffers& sb = slots_[s];
        const VkDescriptorSetLayout dsls[3] = {cull_set_layout_, draw_set_layout_, draw_set_layout_};
        VkDescriptorSet sets[3]{};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 3u;
        dsai.pSetLayouts = dsls;
        if (vk.allocate_descriptor_sets(dev, &dsai, sets) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "FoliageRenderer allocate descriptor sets failed"));
        }
        sb.cull_set = sets[0];
        sb.draw_set = sets[1];
        sb.shadow_draw_set = sets[2];

        auto cb = ctx_->create_buffer(
            16u,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!cb) {
            shutdown();
            return std::unexpected(cb.error());
        }
        sb.count_buf = *cb;

        auto rb = ctx_->create_buffer(
            16u,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            kHostCoherent);
        if (!rb) {
            shutdown();
            return std::unexpected(rb.error());
        }
        sb.count_readback_buf = *rb;
        if (sb.count_readback_buf.alloc.mapped) {
            std::memset(sb.count_readback_buf.alloc.mapped, 0, 16u);
        }
    }

    initialized_ = true;
    return {};
}

void FoliageRenderer::destroy_slot(SlotBuffers& sb) noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        ctx_->destroy_buffer(sb.instance_buf);
        ctx_->destroy_buffer(sb.layer_buf);
        ctx_->destroy_buffer(sb.main_indirect_buf);
        ctx_->destroy_buffer(sb.main_visible_buf);
        ctx_->destroy_buffer(sb.shadow_indirect_buf);
        ctx_->destroy_buffer(sb.shadow_visible_buf);
        ctx_->destroy_buffer(sb.count_buf);
        ctx_->destroy_buffer(sb.count_readback_buf);
    }
    sb = SlotBuffers{};
}

void FoliageRenderer::reset_foliage() noexcept {
    if (ctx_ && ctx_->is_initialized() && ctx_->vk().device_wait_idle) {
        ctx_->vk().device_wait_idle(ctx_->device());
    }
    for (SlotBuffers& sb : slots_) {
        sb.submitted_instances = 0u;
        sb.submitted_layers = 0u;
        sb.uploaded_hash = 0u;
        sb.has_submitted = false;
        if (sb.count_readback_buf.alloc.mapped) {
            std::memset(sb.count_readback_buf.alloc.mapped, 0, 16u);
        }
    }
    terrain::detail::TerrainVector<GpuFoliageInstance>().swap(cpu_instances_);
    terrain::detail::TerrainVector<GpuFoliageLayer>().swap(cpu_layers_);
    terrain::detail::TerrainVector<terrain::FoliageBendInteract>().swap(bend_stamps_);
    cpu_version_hash_ = 0u;
    prev_shader_time_sec_ = 0.0f;
    has_prev_time_ = false;
    gpu_stats_ = FoliageGpuStats{};
}

void FoliageRenderer::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized() && ctx_->vk().device_wait_idle) {
        ctx_->vk().device_wait_idle(ctx_->device());
    }
    for (SlotBuffers& sb : slots_) {
        destroy_slot(sb);
    }
    terrain::detail::TerrainVector<GpuFoliageInstance>().swap(cpu_instances_);
    terrain::detail::TerrainVector<GpuFoliageLayer>().swap(cpu_layers_);
    terrain::detail::TerrainVector<terrain::FoliageBendInteract>().swap(bend_stamps_);

    if (ctx_ && ctx_->is_initialized()) {
        const auto& vk = ctx_->vk();
        VkDevice dev = ctx_->device();
        if (shadow_pipeline_)                 { vk.destroy_pipeline(dev, shadow_pipeline_, nullptr);                 shadow_pipeline_ = VK_NULL_HANDLE; }
        if (draw_nextgen_overdraw_pipeline_)  { vk.destroy_pipeline(dev, draw_nextgen_overdraw_pipeline_, nullptr);  draw_nextgen_overdraw_pipeline_ = VK_NULL_HANDLE; }
        if (draw_nextgen_wireframe_pipeline_) { vk.destroy_pipeline(dev, draw_nextgen_wireframe_pipeline_, nullptr); draw_nextgen_wireframe_pipeline_ = VK_NULL_HANDLE; }
        if (draw_nextgen_pipeline_)           { vk.destroy_pipeline(dev, draw_nextgen_pipeline_, nullptr);           draw_nextgen_pipeline_ = VK_NULL_HANDLE; }
        if (draw_base_overdraw_pipeline_)     { vk.destroy_pipeline(dev, draw_base_overdraw_pipeline_, nullptr);     draw_base_overdraw_pipeline_ = VK_NULL_HANDLE; }
        if (draw_base_wireframe_pipeline_)    { vk.destroy_pipeline(dev, draw_base_wireframe_pipeline_, nullptr);    draw_base_wireframe_pipeline_ = VK_NULL_HANDLE; }
        if (draw_base_pipeline_)              { vk.destroy_pipeline(dev, draw_base_pipeline_, nullptr);              draw_base_pipeline_ = VK_NULL_HANDLE; }
        if (cull_pipeline_)                   { vk.destroy_pipeline(dev, cull_pipeline_, nullptr);                   cull_pipeline_ = VK_NULL_HANDLE; }
        if (shadow_pipe_layout_)    { vk.destroy_pipeline_layout(dev, shadow_pipe_layout_, nullptr); shadow_pipe_layout_ = VK_NULL_HANDLE; }
        if (draw_pipe_layout_)      { vk.destroy_pipeline_layout(dev, draw_pipe_layout_, nullptr);   draw_pipe_layout_ = VK_NULL_HANDLE; }
        if (cull_pipe_layout_)      { vk.destroy_pipeline_layout(dev, cull_pipe_layout_, nullptr);   cull_pipe_layout_ = VK_NULL_HANDLE; }
        if (draw_set_layout_)       { vk.destroy_descriptor_set_layout(dev, draw_set_layout_, nullptr); draw_set_layout_ = VK_NULL_HANDLE; }
        if (cull_set_layout_)       { vk.destroy_descriptor_set_layout(dev, cull_set_layout_, nullptr); cull_set_layout_ = VK_NULL_HANDLE; }
        if (desc_pool_)             { vk.destroy_descriptor_pool(dev, desc_pool_, nullptr);      desc_pool_ = VK_NULL_HANDLE; }
    }
    ctx_ = nullptr;
    cpu_version_hash_ = 0u;
    prev_shader_time_sec_ = 0.0f;
    has_prev_time_ = false;
    gpu_stats_ = FoliageGpuStats{};
    initialized_ = false;
}

void FoliageRenderer::set_bend_stamps(std::span<const terrain::FoliageBendInteract> stamps) {
    const size_t count = std::min<size_t>(stamps.size(), terrain::kMaxFoliageBendStamps);
    bend_stamps_.assign(stamps.begin(), stamps.begin() + static_cast<std::ptrdiff_t>(count));
}

Status FoliageRenderer::ensure_slot_capacity(uint32_t slot,
                                             uint32_t need_instances,
                                             uint32_t need_layers) {
    SlotBuffers& sb = slots_[slot];
    constexpr VkMemoryPropertyFlags kHostCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    bool descriptors_dirty = false;

    if (need_instances > sb.instance_capacity) {
        const uint32_t new_cap = std::max(need_instances, sb.instance_capacity * 2u + 256u);
        ctx_->destroy_buffer(sb.instance_buf);
        ctx_->destroy_buffer(sb.main_indirect_buf);
        ctx_->destroy_buffer(sb.main_visible_buf);
        ctx_->destroy_buffer(sb.shadow_indirect_buf);
        ctx_->destroy_buffer(sb.shadow_visible_buf);

        auto ib = ctx_->create_buffer(static_cast<VkDeviceSize>(new_cap) * sizeof(GpuFoliageInstance),
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostCoherent);
        if (!ib) { sb.instance_capacity = 0u; return std::unexpected(ib.error()); }
        sb.instance_buf = *ib;

        auto mind = ctx_->create_buffer(static_cast<VkDeviceSize>(new_cap) * sizeof(VkDrawIndexedIndirectCommand),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!mind) { sb.instance_capacity = 0u; return std::unexpected(mind.error()); }
        sb.main_indirect_buf = *mind;

        auto mvis = ctx_->create_buffer(static_cast<VkDeviceSize>(new_cap) * sizeof(uint32_t),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!mvis) { sb.instance_capacity = 0u; return std::unexpected(mvis.error()); }
        sb.main_visible_buf = *mvis;

        auto sind = ctx_->create_buffer(static_cast<VkDeviceSize>(new_cap) * sizeof(VkDrawIndexedIndirectCommand),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!sind) { sb.instance_capacity = 0u; return std::unexpected(sind.error()); }
        sb.shadow_indirect_buf = *sind;

        auto svis = ctx_->create_buffer(static_cast<VkDeviceSize>(new_cap) * sizeof(uint32_t),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!svis) { sb.instance_capacity = 0u; return std::unexpected(svis.error()); }
        sb.shadow_visible_buf = *svis;

        sb.instance_capacity = new_cap;
        sb.uploaded_hash = 0u;
        descriptors_dirty = true;
    }

    if (need_layers > sb.layer_capacity) {
        const uint32_t new_cap = std::max(need_layers, sb.layer_capacity * 2u + 16u);
        ctx_->destroy_buffer(sb.layer_buf);
        auto lb = ctx_->create_buffer(static_cast<VkDeviceSize>(new_cap) * sizeof(GpuFoliageLayer),
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostCoherent);
        if (!lb) { sb.layer_capacity = 0u; return std::unexpected(lb.error()); }
        sb.layer_buf = *lb;
        sb.layer_capacity = new_cap;
        sb.uploaded_hash = 0u;
        descriptors_dirty = true;
    }

    if (descriptors_dirty && sb.instance_buf.buffer && sb.layer_buf.buffer) {
        write_slot_descriptors(slot);
    }
    return {};
}

void FoliageRenderer::write_slot_descriptors(uint32_t slot) {
    SlotBuffers& sb = slots_[slot];
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    const VkDescriptorBufferInfo ubo_info{scene_ubo_buffers_[slot], 0u, scene_ubo_size_};
    const VkDescriptorBufferInfo inst_info{sb.instance_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo layer_info{sb.layer_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mind_info{sb.main_indirect_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mvis_info{sb.main_visible_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo sind_info{sb.shadow_indirect_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo svis_info{sb.shadow_visible_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo cnt_info{sb.count_buf.buffer, 0u, 16u};

    VkWriteDescriptorSet writes[14]{};
    auto set_buf = [&](uint32_t idx, VkDescriptorSet ds, uint32_t binding,
                       VkDescriptorType type, const VkDescriptorBufferInfo* bi) {
        writes[idx].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[idx].dstSet = ds;
        writes[idx].dstBinding = binding;
        writes[idx].descriptorCount = 1u;
        writes[idx].descriptorType = type;
        writes[idx].pBufferInfo = bi;
    };

    // Cull set
    set_buf(0u, sb.cull_set, 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_info);
    set_buf(1u, sb.cull_set, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_info);
    set_buf(2u, sb.cull_set, 2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &layer_info);
    set_buf(3u, sb.cull_set, 3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mind_info);
    set_buf(4u, sb.cull_set, 4u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mvis_info);
    set_buf(5u, sb.cull_set, 5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &sind_info);
    set_buf(6u, sb.cull_set, 6u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &svis_info);
    set_buf(7u, sb.cull_set, 7u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &cnt_info);

    // Main draw set
    set_buf(8u,  sb.draw_set, 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_info);
    set_buf(9u,  sb.draw_set, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &layer_info);
    set_buf(10u, sb.draw_set, 2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mvis_info);

    // Shadow draw set
    set_buf(11u, sb.shadow_draw_set, 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_info);
    set_buf(12u, sb.shadow_draw_set, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &layer_info);
    set_buf(13u, sb.shadow_draw_set, 2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &svis_info);

    vk.update_descriptor_sets(dev, 14u, writes, 0u, nullptr);
}

Status FoliageRenderer::prepare_frame(
    const ecs::World& world,
    uint32_t frame_slot,
    float shader_time_sec,
    const std::unordered_map<uint64_t, uint32_t>& asset_to_gpu_mesh,
    std::span<const GpuMeshDesc> gpu_mesh_descs,
    const std::unordered_map<uint64_t, uint32_t>& asset_to_bindless_slot,
    bool camera_relative,
    WorldCoord3 cam_world_m,
    WorldCoord3 world_origin_m) {
    if (!initialized_) return {};
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    SlotBuffers& sb = slots_[slot];

    const float cur_t = std::isfinite(shader_time_sec) ? shader_time_sec : 0.0f;
    const float prev_t = has_prev_time_ ? prev_shader_time_sec_ : cur_t;
    prev_shader_time_sec_ = cur_t;
    has_prev_time_ = true;
    sb.submitted_time_sec = cur_t;
    sb.submitted_prev_time_sec = prev_t;

    if (!world.has_any<ecs::FoliageComponent>()) {
        sb.submitted_instances = 0u;
        sb.submitted_layers = 0u;
        sb.has_submitted = false;
        gpu_stats_.entity_count = 0u;
        gpu_stats_.layer_count = 0u;
        gpu_stats_.total_instances = 0u;
        gpu_stats_.visible_instances = 0u;
        gpu_stats_.shadow_visible_instances = 0u;
        return {};
    }

    // Hash all active FoliageComponents + revisions + mesh/texture slots to avoid steady-state rebuilds
    uint64_t vh = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) noexcept {
        vh ^= v;
        vh *= 1099511628211ULL;
    };
    auto mix_f32 = [&](float f) noexcept {
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        mix_u64(bits);
    };
    auto mix_f64 = [&](double d) noexcept {
        uint64_t bits = 0u;
        std::memcpy(&bits, &d, sizeof(bits));
        mix_u64(bits);
    };

    mix_u64(camera_relative ? 1u : 0u);
    if (camera_relative) {
        mix_f64(cam_world_m.x);
        mix_f64(cam_world_m.y);
        mix_f64(cam_world_m.z);
        mix_f64(world_origin_m.x);
        mix_f64(world_origin_m.y);
        mix_f64(world_origin_m.z);
    }
    if (!bend_stamps_.empty()) {
        mix_u64(0x42454E44ULL);
        mix_u64(static_cast<uint64_t>(bend_stamps_.size()));
        for (const terrain::FoliageBendInteract& bs : bend_stamps_) {
            mix_f32(bs.pos.x);
            mix_f32(bs.pos.y);
            mix_f32(bs.pos.z);
            mix_f32(bs.dir.x);
            mix_f32(bs.dir.y);
            mix_f32(bs.dir.z);
            mix_f32(bs.radius);
            mix_f32(bs.strength);
        }
    }

    uint32_t active_entities = 0u;
    uint32_t active_layers = 0u;
    uint32_t active_instances = 0u;

    world.each<ecs::FoliageComponent>([&](ecs::Entity e, const ecs::FoliageComponent& fc) {
        if (!fc.visible) return;
        auto fd = terrain::foliage_data_from_component(fc);
        if (!fd || fd->layer_count() == 0u) return;

        ++active_entities;
        mix_u64(e.packed());
        mix_u64(reinterpret_cast<uintptr_t>(fd.get()));
        mix_u64(fd->revision());
        mix_u64(fc.cast_shadows ? 1u : 0u);
        mix_f32(fc.global_wind_strength);
        mix_f32(fc.global_cull_scale);
        if (camera_relative) {
            if (const auto* wc = world.get<ecs::WorldCoordComponent>(e)) {
                mix_u64(0x5743u);
                mix_f64(wc->position.x);
                mix_f64(wc->position.y);
                mix_f64(wc->position.z);
            }
        }

        for (const auto& layer : fd->layers()) {
            if (!layer.desc.visible || layer.instances.empty()) continue;
            auto mit = asset_to_gpu_mesh.find(layer.desc.mesh_asset_id);
            if (mit == asset_to_gpu_mesh.end() || mit->second >= gpu_mesh_descs.size()) continue;
            const GpuMeshDesc& md = gpu_mesh_descs[mit->second];
            if (md.index_count == 0u) continue;

            uint32_t tex_slot = 0u;
            if (layer.desc.albedo_tex_id != 0u) {
                if (auto tit = asset_to_bindless_slot.find(layer.desc.albedo_tex_id);
                    tit != asset_to_bindless_slot.end()) {
                    tex_slot = tit->second;
                }
            }

            mix_u64(mit->second);
            mix_u64(md.index_offset);
            mix_u64(md.index_count);
            mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(md.vertex_offset)));
            mix_u64(tex_slot);
            mix_u64(static_cast<uint64_t>(layer.instances.size()));
            mix_f32(layer.desc.albedo.x);
            mix_f32(layer.desc.albedo.y);
            mix_f32(layer.desc.albedo.z);
            mix_f32(layer.desc.albedo.w);
            mix_f32(layer.desc.roughness);
            mix_f32(layer.desc.metallic);
            mix_f32(layer.desc.alpha_cutoff);
            mix_f32(layer.desc.wind_strength);
            mix_f32(layer.desc.wind_frequency);
            mix_f32(layer.desc.cull_distance_m);
            mix_u64((layer.desc.cast_shadows ? 1u : 0u) | (layer.desc.double_sided ? 2u : 0u));
            ++active_layers;
            active_instances += static_cast<uint32_t>(layer.instances.size());
        }
    });

    if (active_instances == 0u || active_layers == 0u) {
        sb.submitted_instances = 0u;
        sb.submitted_layers = 0u;
        sb.has_submitted = false;
        gpu_stats_.entity_count = active_entities;
        gpu_stats_.layer_count = 0u;
        gpu_stats_.total_instances = 0u;
        gpu_stats_.visible_instances = 0u;
        gpu_stats_.shadow_visible_instances = 0u;
        return {};
    }

    if (vh == 0u) vh = 1u;
    if (vh != cpu_version_hash_) {
        cpu_layers_.clear();
        cpu_instances_.clear();
        cpu_layers_.reserve(active_layers);
        cpu_instances_.reserve(active_instances);

        // When camera-relative rendering is active, convert bend stamp centers into the same
        // camera-relative frame as foliage instances (handles WorldCoordComponent offsets at 50+ km).
        std::vector<terrain::FoliageBendInteract> frame_bends;
        if (camera_relative && !bend_stamps_.empty()) {
            frame_bends.reserve(bend_stamps_.size());
            for (const terrain::FoliageBendInteract& st : bend_stamps_) {
                terrain::FoliageBendInteract converted = st;
                const WorldCoord3 st_world = local_to_world(Vec3(st.pos), world_origin_m);
                converted.pos = world_to_local(st_world, cam_world_m).to_float3();
                frame_bends.push_back(converted);
            }
        }
        const std::span<const terrain::FoliageBendInteract> active_bends =
            camera_relative ? std::span<const terrain::FoliageBendInteract>(frame_bends)
                            : std::span<const terrain::FoliageBendInteract>(bend_stamps_);
        const terrain::FoliageBendArea bend_area = terrain::foliage_bend_area(active_bends);

        world.each<ecs::FoliageComponent>([&](ecs::Entity e, const ecs::FoliageComponent& fc) {
            if (!fc.visible) return;
            auto fd = terrain::foliage_data_from_component(fc);
            if (!fd) return;

            WorldCoord3 entity_world_delta = WorldCoord3::zero();
            if (camera_relative) {
                if (const auto* wc = world.get<ecs::WorldCoordComponent>(e)) {
                    const auto* tf = world.get<ecs::TransformComponent>(e);
                    const Vec3 local_tf = tf ? Vec3(tf->position) : Vec3::zero();
                    entity_world_delta = wc->position - local_to_world(local_tf, world_origin_m);
                }
            }

            const float wind_scale = sanitize_clamped(fc.global_wind_strength, 0.0f, 100.0f, 1.0f);
            const float cull_scale = sanitize_clamped(fc.global_cull_scale, 0.01f, 100.0f, 1.0f);

            for (const auto& layer : fd->layers()) {
                if (!layer.desc.visible || layer.instances.empty()) continue;
                auto mit = asset_to_gpu_mesh.find(layer.desc.mesh_asset_id);
                if (mit == asset_to_gpu_mesh.end() || mit->second >= gpu_mesh_descs.size()) continue;
                const GpuMeshDesc& md = gpu_mesh_descs[mit->second];
                if (md.index_count == 0u) continue;

                uint32_t tex_slot = 0u;
                if (layer.desc.albedo_tex_id != 0u) {
                    if (auto tit = asset_to_bindless_slot.find(layer.desc.albedo_tex_id);
                        tit != asset_to_bindless_slot.end()) {
                        tex_slot = tit->second;
                    }
                }

                const uint32_t gpu_layer_idx = static_cast<uint32_t>(cpu_layers_.size());
                const float eff_wind = sanitize_clamped(
                    sanitize_clamped(layer.desc.wind_strength, 0.0f, 50.0f, 0.0f) * wind_scale,
                    0.0f, 50.0f, 0.0f);
                const float eff_freq = sanitize_clamped(layer.desc.wind_frequency, 0.0f, 100.0f, 0.0f);
                const float eff_cull = sanitize_clamped(
                    sanitize_clamped(layer.desc.cull_distance_m, 0.1f, 100000.0f, 90.0f) * cull_scale,
                    0.1f, 100000.0f, 90.0f);

                GpuFoliageLayer gl{};
                gl.albedo = Float4{
                    sanitize_clamped(layer.desc.albedo.x, 0.0f, 4.0f, 1.0f),
                    sanitize_clamped(layer.desc.albedo.y, 0.0f, 4.0f, 1.0f),
                    sanitize_clamped(layer.desc.albedo.z, 0.0f, 4.0f, 1.0f),
                    sanitize_clamped(layer.desc.albedo.w, 0.0f, 1.0f, 1.0f)
                };
                gl.pbr_wind = Float4{
                    sanitize_clamped(layer.desc.roughness, 0.05f, 1.0f, 0.78f),
                    sanitize_clamped(layer.desc.metallic, 0.0f, 1.0f, 0.0f),
                    eff_wind,
                    eff_freq
                };
                gl.cull_params = Float4{
                    eff_cull * eff_cull,
                    sanitize_clamped(layer.desc.alpha_cutoff, 0.0f, 1.0f, 0.5f),
                    layer.desc.double_sided ? 1.0f : 0.0f,
                    (fc.cast_shadows && layer.desc.cast_shadows) ? 1.0f : 0.0f
                };
                gl.local_sphere = Float4{
                    sanitize_clamped(md.sphere[0], -10000.0f, 10000.0f, 0.0f),
                    sanitize_clamped(md.sphere[1], -10000.0f, 10000.0f, 0.0f),
                    sanitize_clamped(md.sphere[2], -10000.0f, 10000.0f, 0.0f),
                    sanitize_clamped(md.sphere[3], 0.1f, 10000.0f, 1.0f)
                };
                gl.index_offset = md.index_offset;
                gl.index_count = md.index_count;
                gl.vertex_offset = md.vertex_offset;
                gl.tex_slot = tex_slot;
                cpu_layers_.push_back(gl);

                const float wind_pad = eff_wind * 2.5f;
                for (const terrain::FoliageInstance& inst : layer.instances) {
                    if (!is_finite_f3(inst.position)) continue;
                    if (!std::isfinite(inst.scale) || inst.scale <= 0.0f) continue;

                    terrain::FoliageInstance safe_inst = inst;
                    safe_inst.scale = std::clamp(inst.scale, 1e-4f, 1000.0f);
                    safe_inst.rotation = is_valid_quat(inst.rotation) ? normalize(inst.rotation) : Quat::identity();
                    if (camera_relative) {
                        const WorldCoord3 inst_world =
                            local_to_world(Vec3(inst.position), world_origin_m) + entity_world_delta;
                        safe_inst.position = world_to_local(inst_world, cam_world_m).to_float3();
                    }
                    const bool was_bent = bend_area.contains(safe_inst.position) &&
                        terrain::apply_foliage_bend_to_instance(safe_inst, active_bends);

                    GpuFoliageInstance gi{};
                    safe_inst.write_rows3x4(gi.model_rows);
                    bool rows_finite = true;
                    for (float rv : gi.model_rows) {
                        if (!std::isfinite(rv)) {
                            rows_finite = false;
                            break;
                        }
                    }
                    if (!rows_finite) continue;

                    gi.layer_idx = gpu_layer_idx;
                    gi.color_rgba8 = inst.color_rgba8;
                    gi.wind_phase = std::isfinite(inst.wind_phase) ? inst.wind_phase : 0.0f;
                    const float bend_pad = was_bent ? (0.5f * safe_inst.scale) : 0.0f;
                    gi.cull_radius = sanitize_clamped(
                        gl.local_sphere.w * safe_inst.scale + wind_pad + bend_pad, 0.1f, 100000.0f, 1.0f);
                    cpu_instances_.push_back(gi);
                }
            }
        });
        cpu_version_hash_ = vh;
    }

    const uint32_t inst_cnt = static_cast<uint32_t>(cpu_instances_.size());
    const uint32_t layer_cnt = static_cast<uint32_t>(cpu_layers_.size());
    if (inst_cnt == 0u || layer_cnt == 0u) {
        sb.submitted_instances = 0u;
        sb.submitted_layers = 0u;
        sb.has_submitted = false;
        gpu_stats_.entity_count = active_entities;
        gpu_stats_.layer_count = 0u;
        gpu_stats_.total_instances = 0u;
        gpu_stats_.visible_instances = 0u;
        gpu_stats_.shadow_visible_instances = 0u;
        return {};
    }
    if (auto st = ensure_slot_capacity(slot, inst_cnt, layer_cnt); !st) {
        return st;
    }

    if (sb.uploaded_hash != cpu_version_hash_) {
        if (sb.instance_buf.alloc.mapped && inst_cnt > 0u) {
            std::memcpy(sb.instance_buf.alloc.mapped,
                        cpu_instances_.data(),
                        static_cast<size_t>(inst_cnt) * sizeof(GpuFoliageInstance));
        }
        if (sb.layer_buf.alloc.mapped && layer_cnt > 0u) {
            std::memcpy(sb.layer_buf.alloc.mapped,
                        cpu_layers_.data(),
                        static_cast<size_t>(layer_cnt) * sizeof(GpuFoliageLayer));
        }
        sb.uploaded_hash = cpu_version_hash_;
        ++gpu_stats_.upload_count;
    }

    sb.submitted_instances = inst_cnt;
    sb.submitted_layers = layer_cnt;
    sb.has_submitted = true;

    gpu_stats_.entity_count = active_entities;
    gpu_stats_.layer_count = layer_cnt;
    gpu_stats_.total_instances = inst_cnt;
    return {};
}

void FoliageRenderer::record_cull(VkCommandBuffer cmd,
                                  uint32_t frame_slot,
                                  bool csm_active,
                                  bool sun_cast_shadows) {
    if (!initialized_ || cull_pipeline_ == VK_NULL_HANDLE) return;
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const SlotBuffers& sb = slots_[slot];
    if (sb.submitted_instances == 0u || sb.submitted_layers == 0u) return;

    const auto& vk = ctx_->vk();

    // 1. Clear main & shadow indirect draw counts
    vk.cmd_fill_buffer(cmd, sb.count_buf.buffer, 0u, 8u, 0u);

    {
        VkBufferMemoryBarrier2 bmb{};
        bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        bmb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bmb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bmb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.buffer = sb.count_buf.buffer;
        bmb.offset = 0u;
        bmb.size = 8u;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &bmb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 2. Dispatch GPU frustum + distance cull compute shader
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                cull_pipe_layout_, 0u, 1u, &sb.cull_set, 0u, nullptr);
    const FoliageCullPush pc{
        sb.submitted_instances,
        sb.submitted_layers,
        csm_active ? 1u : 0u,
        sun_cast_shadows ? 1u : 0u
    };
    vk.cmd_push_constants(cmd, cull_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    const uint32_t groups = (sb.submitted_instances + 63u) / 64u;
    vk.cmd_dispatch(cmd, groups, 1u, 1u);

    // 3. Barrier: compute writes -> indirect command reads + vertex shader storage reads
    {
        VkBufferMemoryBarrier2 bmbs[5]{};
        auto fill_b = [&](uint32_t i, VkBuffer buf, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_acc) {
            bmbs[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            bmbs[i].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bmbs[i].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bmbs[i].dstStageMask = dst_stage;
            bmbs[i].dstAccessMask = dst_acc;
            bmbs[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmbs[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmbs[i].buffer = buf;
            bmbs[i].offset = 0u;
            bmbs[i].size = VK_WHOLE_SIZE;
        };
        fill_b(0u, sb.count_buf.buffer, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        fill_b(1u, sb.main_indirect_buf.buffer, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        fill_b(2u, sb.main_visible_buf.buffer, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        fill_b(3u, sb.shadow_indirect_buf.buffer, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        fill_b(4u, sb.shadow_visible_buf.buffer, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 5u;
        dep.pBufferMemoryBarriers = bmbs;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }
}

void FoliageRenderer::record_shadow_draws(VkCommandBuffer cmd,
                                          uint32_t frame_slot,
                                          VkBuffer vertex_buf,
                                          VkBuffer index_buf,
                                          const Mat4& light_vp,
                                          uint32_t target_width,
                                          uint32_t target_height) {
    if (!initialized_ || shadow_pipeline_ == VK_NULL_HANDLE ||
        vertex_buf == VK_NULL_HANDLE || index_buf == VK_NULL_HANDLE) {
        return;
    }
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const SlotBuffers& sb = slots_[slot];
    if (sb.submitted_instances == 0u || sb.shadow_draw_set == VK_NULL_HANDLE) return;

    const auto& vk = ctx_->vk();
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline_);
    VkViewport vp{0.0f, 0.0f, static_cast<float>(target_width), static_cast<float>(target_height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {target_width, target_height}};
    vk.cmd_set_viewport(cmd, 0u, 1u, &vp);
    vk.cmd_set_scissor(cmd, 0u, 1u, &sc);
    vk.cmd_set_depth_bias(cmd, 1.25f, 0.0f, 1.75f);

    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                shadow_pipe_layout_, 0u, 1u, &sb.shadow_draw_set, 0u, nullptr);
    const FoliageShadowPush pc{light_vp, sb.submitted_time_sec, 0.0f, 0.0f, 0.0f};
    vk.cmd_push_constants(cmd, shadow_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(pc), &pc);

    const VkDeviceSize zero_off = 0u;
    vk.cmd_bind_vertex_buffers(cmd, 0u, 1u, &vertex_buf, &zero_off);
    vk.cmd_bind_index_buffer(cmd, index_buf, 0u, VK_INDEX_TYPE_UINT32);
    vk.cmd_draw_indexed_indirect_count(
        cmd,
        sb.shadow_indirect_buf.buffer, 0u,
        sb.count_buf.buffer, 4u,
        sb.submitted_instances,
        sizeof(VkDrawIndexedIndirectCommand));
}

void FoliageRenderer::record_pbr_draws(VkCommandBuffer cmd,
                                       uint32_t frame_slot,
                                       VkBuffer vertex_buf,
                                       VkBuffer index_buf,
                                       VkDescriptorSet pbr_nextgen_set,
                                       VkDescriptorSet bindless_tex_set,
                                       bool nextgen_pbr,
                                       uint32_t target_width,
                                       uint32_t target_height,
                                       rhi::DebugViewMode debug_mode) {
    if (!initialized_ || vertex_buf == VK_NULL_HANDLE || index_buf == VK_NULL_HANDLE) return;
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const SlotBuffers& sb = slots_[slot];
    if (sb.submitted_instances == 0u || sb.draw_set == VK_NULL_HANDLE) return;

    VkPipeline pipe = nextgen_pbr ? draw_nextgen_pipeline_ : draw_base_pipeline_;
    if (debug_mode == rhi::DebugViewMode::Overdraw) {
        VkPipeline od = nextgen_pbr ? draw_nextgen_overdraw_pipeline_ : draw_base_overdraw_pipeline_;
        if (od != VK_NULL_HANDLE) pipe = od;
    } else if (debug_mode == rhi::DebugViewMode::Wireframe) {
        VkPipeline wf = nextgen_pbr ? draw_nextgen_wireframe_pipeline_ : draw_base_wireframe_pipeline_;
        if (wf != VK_NULL_HANDLE) pipe = wf;
    }
    if (pipe == VK_NULL_HANDLE) return;

    const auto& vk = ctx_->vk();
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkViewport vp{0.0f, 0.0f, static_cast<float>(target_width), static_cast<float>(target_height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {target_width, target_height}};
    vk.cmd_set_viewport(cmd, 0u, 1u, &vp);
    vk.cmd_set_scissor(cmd, 0u, 1u, &sc);

    const VkDescriptorSet sets[3] = {pbr_nextgen_set, bindless_tex_set, sb.draw_set};
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                draw_pipe_layout_, 0u, 3u, sets, 0u, nullptr);
    const FoliageDrawPush pc{sb.submitted_time_sec, sb.submitted_prev_time_sec, 0.0f, 0.0f};
    vk.cmd_push_constants(cmd, draw_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(pc), &pc);

    const VkDeviceSize zero_off = 0u;
    vk.cmd_bind_vertex_buffers(cmd, 0u, 1u, &vertex_buf, &zero_off);
    vk.cmd_bind_index_buffer(cmd, index_buf, 0u, VK_INDEX_TYPE_UINT32);
    vk.cmd_draw_indexed_indirect_count(
        cmd,
        sb.main_indirect_buf.buffer, 0u,
        sb.count_buf.buffer, 0u,
        sb.submitted_instances,
        sizeof(VkDrawIndexedIndirectCommand));
}

void FoliageRenderer::record_count_readback(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_) return;
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const SlotBuffers& sb = slots_[slot];
    if (sb.submitted_instances == 0u || sb.count_buf.buffer == VK_NULL_HANDLE ||
        sb.count_readback_buf.buffer == VK_NULL_HANDLE) {
        return;
    }

    const auto& vk = ctx_->vk();
    VkBufferMemoryBarrier2 bmb{};
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    bmb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    bmb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bmb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    bmb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = sb.count_buf.buffer;
    bmb.offset = 0u;
    bmb.size = 8u;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.bufferMemoryBarrierCount = 1u;
    dep.pBufferMemoryBarriers = &bmb;
    vk.cmd_pipeline_barrier2(cmd, &dep);

    VkBufferCopy cpy{0u, 0u, 8u};
    vk.cmd_copy_buffer(cmd, sb.count_buf.buffer, sb.count_readback_buf.buffer, 1u, &cpy);
}

void FoliageRenderer::readback_slot_stats(uint32_t frame_slot) noexcept {
    if (!initialized_) return;
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const SlotBuffers& sb = slots_[slot];
    if (!sb.has_submitted) {
        if (gpu_stats_.total_instances == 0u) {
            gpu_stats_.visible_instances = 0u;
            gpu_stats_.shadow_visible_instances = 0u;
        }
        return;
    }
    if (sb.count_readback_buf.alloc.mapped) {
        const uint32_t* counts = static_cast<const uint32_t*>(sb.count_readback_buf.alloc.mapped);
        gpu_stats_.visible_instances = counts[0];
        gpu_stats_.shadow_visible_instances = counts[1];
    }
}

} // namespace stratum::render
