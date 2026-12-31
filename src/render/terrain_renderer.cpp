#include "stratum/render/terrain_renderer.hpp"

#include "stratum/ecs/components.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stratum::render {

namespace {

struct TerrainShadowPush {
    Mat4 mvp{Mat4::identity()};
};
static_assert(sizeof(TerrainShadowPush) == 64);

VkShaderModule make_terrain_shader_mod(const rhi::VkContext& ctx,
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

uint64_t hash_chunk_selection(uint64_t data_rev,
                              const std::vector<terrain::TerrainChunkDesc>& chunks) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(data_rev);
    mix(chunks.size());
    for (const auto& c : chunks) {
        mix((static_cast<uint64_t>(c.x0) << 32u) | c.z0);
        mix((static_cast<uint64_t>(c.size_x) << 32u) | c.size_z);
        mix((static_cast<uint64_t>(c.lod_level) << 8u) | c.stitch_mask);
    }
    return h;
}

} // namespace

Status TerrainRenderer::init(const TerrainRendererInit& info) {
    shutdown();
    if (!info.ctx || !info.ctx->is_initialized() ||
        info.pbr_nextgen_set_layout == VK_NULL_HANDLE ||
        info.bindless_set_layout == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "TerrainRenderer::init missing Vulkan handles"));
    }

    ctx_ = info.ctx;
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    // Expandable descriptor pools (256 UBO sets per chunk + recycled free list)
    if (auto pst = allocate_descriptor_pool_chunk(); !pst) {
        shutdown();
        return pst;
    }

    // Set 2 layout: TerrainUBO (binding 0, vertex + fragment)
    {
        const VkDescriptorSetLayoutBinding b{
            0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr
        };
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 1u;
        dslci.pBindings = &b;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &terrain_ubo_set_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer set layout failed"));
        }
    }

    // Main PBR terrain pipeline layout: Set 0 (pbr_nextgen), Set 1 (bindless), Set 2 (TerrainUBO)
    {
        const VkDescriptorSetLayout dsls[3] = {
            info.pbr_nextgen_set_layout,
            info.bindless_set_layout,
            terrain_ubo_set_layout_
        };
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 3u;
        plci.pSetLayouts = dsls;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &terrain_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer pipeline layout failed"));
        }
    }

    // Shadow terrain pipeline layout: single Mat4 push constant
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(TerrainShadowPush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &shadow_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer shadow pipeline layout failed"));
        }
    }

    // Shader modules
    VkShaderModule vert_mod = make_terrain_shader_mod(*ctx_, shaders::terrain_vert_spv, shaders::terrain_vert_spv_size);
    VkShaderModule shadow_vert_mod = make_terrain_shader_mod(
        *ctx_, shaders::terrain_shadow_vert_spv, shaders::terrain_shadow_vert_spv_size);
    VkShaderModule ng_frag_mod = ctx_->has_bindless_textures()
        ? make_terrain_shader_mod(*ctx_, shaders::terrain_frag_spv, shaders::terrain_frag_spv_size)
        : make_terrain_shader_mod(*ctx_, shaders::terrain_fallback_frag_spv, shaders::terrain_fallback_frag_spv_size);
    VkShaderModule base_frag_mod = ctx_->has_bindless_textures()
        ? make_terrain_shader_mod(*ctx_, shaders::terrain_base_frag_spv, shaders::terrain_base_frag_spv_size)
        : make_terrain_shader_mod(*ctx_, shaders::terrain_base_fallback_frag_spv, shaders::terrain_base_fallback_frag_spv_size);

    auto cleanup_mods = [&]() noexcept {
        if (vert_mod) vk.destroy_shader_module(dev, vert_mod, nullptr);
        if (shadow_vert_mod) vk.destroy_shader_module(dev, shadow_vert_mod, nullptr);
        if (ng_frag_mod) vk.destroy_shader_module(dev, ng_frag_mod, nullptr);
        if (base_frag_mod) vk.destroy_shader_module(dev, base_frag_mod, nullptr);
    };

    if (!vert_mod || !shadow_vert_mod || !ng_frag_mod || !base_frag_mod) {
        cleanup_mods();
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer shader module creation failed"));
    }

    // Vertex input: TerrainVertex (48 bytes)
    VkVertexInputBindingDescription vbind{};
    vbind.binding = 0u;
    vbind.stride = sizeof(terrain::TerrainVertex);
    vbind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    const VkVertexInputAttributeDescription vattrs[4] = {
        {0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(terrain::TerrainVertex, position))},
        {1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(terrain::TerrainVertex, normal))},
        {2u, 0u, VK_FORMAT_R32G32_SFLOAT,    static_cast<uint32_t>(offsetof(terrain::TerrainVertex, uv))},
        {3u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(terrain::TerrainVertex, splat))},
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
    prs.cullMode = VK_CULL_MODE_BACK_BIT;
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

    // 1. Baseline 1-attachment PBR terrain pipeline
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
        gpci.layout = terrain_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &terrain_base_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer base pipeline failed"));
        }

        if (ctx_->has_fill_mode_non_solid()) {
            VkPipelineRasterizationStateCreateInfo wf_prs = prs;
            wf_prs.polygonMode = VK_POLYGON_MODE_LINE;
            wf_prs.cullMode = VK_CULL_MODE_NONE;
            gpci.pRasterizationState = &wf_prs;
            if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &terrain_base_wireframe_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                shutdown();
                return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer base wireframe pipeline failed"));
            }
            gpci.pRasterizationState = &prs;
        }

        {
            VkPipelineRasterizationStateCreateInfo od_prs = prs;
            od_prs.cullMode = VK_CULL_MODE_NONE;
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
            gpci.pRasterizationState = &od_prs;
            gpci.pDepthStencilState = &od_pds;
            gpci.pColorBlendState = &od_pcb;
            if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &terrain_base_overdraw_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                shutdown();
                return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer base overdraw pipeline failed"));
            }
        }
    }

    // 2. NextGen 3-attachment PBR terrain pipeline (HDR + Velocity + Normal/Roughness)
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
        gpci.layout = terrain_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &terrain_nextgen_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer nextgen pipeline failed"));
        }

        if (ctx_->has_fill_mode_non_solid()) {
            VkPipelineRasterizationStateCreateInfo wf_prs = prs;
            wf_prs.polygonMode = VK_POLYGON_MODE_LINE;
            wf_prs.cullMode = VK_CULL_MODE_NONE;
            gpci.pRasterizationState = &wf_prs;
            if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &terrain_nextgen_wireframe_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                shutdown();
                return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer nextgen wireframe pipeline failed"));
            }
            gpci.pRasterizationState = &prs;
        }

        {
            VkPipelineRasterizationStateCreateInfo od_prs = prs;
            od_prs.cullMode = VK_CULL_MODE_NONE;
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
            gpci.pRasterizationState = &od_prs;
            gpci.pDepthStencilState = &od_pds;
            gpci.pColorBlendState = &od_pcb;
            if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &terrain_nextgen_overdraw_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                shutdown();
                return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer nextgen overdraw pipeline failed"));
            }
        }
    }

    // 3. Depth-only shadow pipeline (for both single Shadow and 4-cascade CSM passes)
    {
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = shadow_vert_mod;
        stage.pName = "main";

        VkVertexInputAttributeDescription pos_attr{
            0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(terrain::TerrainVertex, position))
        };
        VkPipelineVertexInputStateCreateInfo spvi{};
        spvi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        spvi.vertexBindingDescriptionCount = 1u;
        spvi.pVertexBindingDescriptions = &vbind;
        spvi.vertexAttributeDescriptionCount = 1u;
        spvi.pVertexAttributeDescriptions = &pos_attr;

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
        gpci.pVertexInputState = &spvi;
        gpci.pInputAssemblyState = &pia;
        gpci.pViewportState = &pvs;
        gpci.pRasterizationState = &sprs;
        gpci.pMultisampleState = &pms;
        gpci.pDepthStencilState = &pds;
        gpci.pColorBlendState = &spcb;
        gpci.pDynamicState = &spdyn;
        gpci.layout = shadow_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &terrain_shadow_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer shadow pipeline failed"));
        }
    }

    cleanup_mods();
    initialized_ = true;
    return {};
}

Status TerrainRenderer::allocate_descriptor_pool_chunk() {
    if (!ctx_ || !ctx_->is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "TerrainRenderer context not initialized"));
    }
    const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256u};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 256u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (ctx_->vk().create_descriptor_pool(ctx_->device(), &dpci, nullptr, &pool) != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer vkCreateDescriptorPool failed"));
    }
    desc_pools_.push_back(pool);
    return {};
}

void TerrainRenderer::destroy_slot_buffers(SlotMeshBuffers& sb) noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        ctx_->destroy_buffer(sb.vtx_buf);
        ctx_->destroy_buffer(sb.idx_buf);
        ctx_->destroy_buffer(sb.ubo_buf);
        if (sb.ubo_set != VK_NULL_HANDLE) {
            free_ubo_sets_.push_back(sb.ubo_set);
            sb.ubo_set = VK_NULL_HANDLE;
        }
    }
    sb.vtx_capacity = 0u;
    sb.idx_capacity = 0u;
    sb.index_count = 0u;
    sb.uploaded_hash = 0u;
}

void TerrainRenderer::destroy_terrain_entry(TerrainEntityGpu& entry) noexcept {
    for (SlotMeshBuffers& sb : entry.slots) {
        destroy_slot_buffers(sb);
    }
    entry.quadtree.clear();
    terrain::detail::TerrainVector<terrain::TerrainVertex>().swap(entry.merged_verts);
    terrain::detail::TerrainVector<uint32_t>().swap(entry.merged_indices);
}

void TerrainRenderer::flush_deferred_destroys(bool force_all) noexcept {
    if (deferred_destroys_.empty()) return;
    std::vector<DeferredTerrainDestroy> keep;
    keep.reserve(deferred_destroys_.size());
    for (DeferredTerrainDestroy& dd : deferred_destroys_) {
        if (force_all || frame_counter_ >= dd.retire_at_frame) {
            for (SlotMeshBuffers& sb : dd.slots) {
                destroy_slot_buffers(sb);
            }
        } else {
            keep.push_back(std::move(dd));
        }
    }
    deferred_destroys_ = std::move(keep);
}

void TerrainRenderer::reset_terrains() noexcept {
    if (ctx_ && ctx_->is_initialized() && ctx_->vk().device_wait_idle) {
        ctx_->vk().device_wait_idle(ctx_->device());
    }
    flush_deferred_destroys(true);
    for (auto& [_, entry] : terrains_) {
        destroy_terrain_entry(entry);
    }
    terrains_.clear();
    // Keep free_ubo_sets_ intact so previously allocated sets are recycled without exhausting desc_pools_.
    chunk_scratch_.clear();
    gpu_stats_ = TerrainGpuStats{};
}

void TerrainRenderer::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized() && ctx_->vk().device_wait_idle) {
        ctx_->vk().device_wait_idle(ctx_->device());
    }
    flush_deferred_destroys(true);
    for (auto& [_, entry] : terrains_) {
        destroy_terrain_entry(entry);
    }
    terrains_.clear();
    deferred_destroys_.clear();
    free_ubo_sets_.clear();
    chunk_scratch_.clear();

    if (ctx_ && ctx_->is_initialized()) {
        const auto& vk = ctx_->vk();
        VkDevice dev = ctx_->device();
        auto destroy_p = [&](VkPipeline& p) {
            if (p) {
                vk.destroy_pipeline(dev, p, nullptr);
                p = VK_NULL_HANDLE;
            }
        };
        destroy_p(terrain_shadow_pipeline_);
        destroy_p(terrain_nextgen_overdraw_pipeline_);
        destroy_p(terrain_nextgen_wireframe_pipeline_);
        destroy_p(terrain_nextgen_pipeline_);
        destroy_p(terrain_base_overdraw_pipeline_);
        destroy_p(terrain_base_wireframe_pipeline_);
        destroy_p(terrain_base_pipeline_);
        if (shadow_pipe_layout_) {
            vk.destroy_pipeline_layout(dev, shadow_pipe_layout_, nullptr);
            shadow_pipe_layout_ = VK_NULL_HANDLE;
        }
        if (terrain_pipe_layout_) {
            vk.destroy_pipeline_layout(dev, terrain_pipe_layout_, nullptr);
            terrain_pipe_layout_ = VK_NULL_HANDLE;
        }
        if (terrain_ubo_set_layout_) {
            vk.destroy_descriptor_set_layout(dev, terrain_ubo_set_layout_, nullptr);
            terrain_ubo_set_layout_ = VK_NULL_HANDLE;
        }
        for (VkDescriptorPool pool : desc_pools_) {
            if (pool != VK_NULL_HANDLE) {
                vk.destroy_descriptor_pool(dev, pool, nullptr);
            }
        }
        desc_pools_.clear();
    }
    ctx_ = nullptr;
    gpu_stats_ = TerrainGpuStats{};
    frame_counter_ = 0ULL;
    initialized_ = false;
}

Status TerrainRenderer::ensure_slot_buffers(SlotMeshBuffers& sb,
                                            uint32_t need_verts,
                                            uint32_t need_indices) {
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    constexpr VkMemoryPropertyFlags kHostCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    if (sb.ubo_buf.buffer == VK_NULL_HANDLE) {
        auto ubo = ctx_->create_buffer(sizeof(GpuTerrainUbo),
                                       VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                       kHostCoherent);
        if (!ubo) return std::unexpected(ubo.error());
        sb.ubo_buf = *ubo;
    }

    if (sb.ubo_set == VK_NULL_HANDLE) {
        if (!free_ubo_sets_.empty()) {
            sb.ubo_set = free_ubo_sets_.back();
            free_ubo_sets_.pop_back();
        } else {
            if (desc_pools_.empty()) {
                if (auto pst = allocate_descriptor_pool_chunk(); !pst) {
                    return pst;
                }
            }
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = desc_pools_.back();
            dsai.descriptorSetCount = 1u;
            dsai.pSetLayouts = &terrain_ubo_set_layout_;
            VkResult ares = vk.allocate_descriptor_sets(dev, &dsai, &sb.ubo_set);
            if (ares == VK_ERROR_OUT_OF_POOL_MEMORY || ares == VK_ERROR_FRAGMENTED_POOL) {
                if (auto pst = allocate_descriptor_pool_chunk(); !pst) {
                    return pst;
                }
                dsai.descriptorPool = desc_pools_.back();
                ares = vk.allocate_descriptor_sets(dev, &dsai, &sb.ubo_set);
            }
            if (ares != VK_SUCCESS) {
                return std::unexpected(make_error(ErrorCode::VulkanError, "TerrainRenderer allocate descriptor set failed"));
            }
        }

        VkDescriptorBufferInfo bi{sb.ubo_buf.buffer, 0u, sizeof(GpuTerrainUbo)};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = sb.ubo_set;
        w.dstBinding = 0u;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &bi;
        vk.update_descriptor_sets(dev, 1u, &w, 0u, nullptr);
    }

    if (need_verts > sb.vtx_capacity) {
        const uint32_t new_cap = std::max(need_verts, sb.vtx_capacity * 2u + 1024u);
        ctx_->destroy_buffer(sb.vtx_buf);
        auto vb = ctx_->create_buffer(static_cast<VkDeviceSize>(new_cap) * sizeof(terrain::TerrainVertex),
                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                      kHostCoherent);
        if (!vb) {
            sb.vtx_capacity = 0u;
            return std::unexpected(vb.error());
        }
        sb.vtx_buf = *vb;
        sb.vtx_capacity = new_cap;
        sb.uploaded_hash = 0u;
    }

    if (need_indices > sb.idx_capacity) {
        const uint32_t new_cap = std::max(need_indices, sb.idx_capacity * 2u + 2048u);
        ctx_->destroy_buffer(sb.idx_buf);
        auto ib = ctx_->create_buffer(static_cast<VkDeviceSize>(new_cap) * sizeof(uint32_t),
                                      VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                      kHostCoherent);
        if (!ib) {
            sb.idx_capacity = 0u;
            return std::unexpected(ib.error());
        }
        sb.idx_buf = *ib;
        sb.idx_capacity = new_cap;
        sb.uploaded_hash = 0u;
    }

    return {};
}

Status TerrainRenderer::prepare_frame(
    const ecs::World& world,
    uint32_t frame_slot,
    Vec3 camera_pos,
    const std::unordered_map<uint64_t, uint32_t>& asset_to_bindless_slot,
    bool camera_relative,
    WorldCoord3 cam_world_m,
    WorldCoord3 world_origin_m) {
    if (!initialized_) return {};
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    ++frame_counter_;
    flush_deferred_destroys(false);

    if (terrains_.empty() && !world.has_any<ecs::TerrainComponent>()) {
        gpu_stats_ = TerrainGpuStats{};
        return {};
    }

    for (auto& [_, entry] : terrains_) {
        entry.alive_this_frame = false;
    }

    uint32_t active_terrains = 0u;
    uint32_t active_chunks = 0u;
    uint32_t active_lod_mask = 0u;
    uint32_t total_tris = 0u;

    Status first_err{};
    world.each<ecs::TransformComponent, ecs::TerrainComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::TerrainComponent& tc) {
            if (!first_err) return;
            auto td = terrain::terrain_data_from_component(tc);
            if (!td || !td->is_valid()) return;

            const uint64_t key = e.packed();
            TerrainEntityGpu& entry = terrains_[key];
            entry.entity = e;
            entry.alive_this_frame = true;
            entry.visible = tc.visible;
            entry.cast_shadows = tc.cast_shadows;
            if (camera_relative) {
                WorldCoord3 ent_w = local_to_world(Vec3(tf.position), world_origin_m);
                if (const auto* wc = world.get<ecs::WorldCoordComponent>(e)) {
                    ent_w = wc->position;
                }
                entry.world_origin = world_to_local(ent_w, cam_world_m);
            } else {
                entry.world_origin = Vec3(tf.position);
            }

            if (!tc.visible) {
                entry.slots[slot].index_count = 0u;
                return;
            }

            const bool cfg_changed =
                entry.cached_lod_max_depth != tc.lod_max_depth ||
                entry.cached_leaf_cells != tc.leaf_grid_cells ||
                entry.cached_lod_dist_scale != tc.lod_distance_scale ||
                entry.cached_geom_err_thresh != tc.geometric_error_threshold ||
                entry.cached_skirt_depth != tc.skirt_depth;

            const bool data_changed =
                entry.last_data_ptr != td.get() ||
                entry.last_data_revision != td->revision() ||
                !entry.quadtree.is_built() ||
                cfg_changed;

            if (data_changed) {
                terrain::TerrainLodConfig lcfg{};
                lcfg.max_lod_levels = tc.lod_max_depth;
                lcfg.leaf_grid_cells = tc.leaf_grid_cells;
                lcfg.lod_distance_scale = tc.lod_distance_scale;
                lcfg.geometric_error_threshold = tc.geometric_error_threshold;
                lcfg.skirt_depth = tc.skirt_depth;
                lcfg.enable_frustum_culling = false;
                entry.quadtree.build(*td, lcfg);
                entry.last_data_ptr = td.get();
                entry.last_data_revision = td->revision();
                entry.cached_lod_max_depth = tc.lod_max_depth;
                entry.cached_leaf_cells = tc.leaf_grid_cells;
                entry.cached_lod_dist_scale = tc.lod_distance_scale;
                entry.cached_geom_err_thresh = tc.geometric_error_threshold;
                entry.cached_skirt_depth = tc.skirt_depth;
                entry.last_cam_local = Vec3(1e9f, 1e9f, 1e9f);
            }

            const Vec3 cam_local = camera_pos - entry.world_origin;
            const float cam_move_sq = length_sq(cam_local - entry.last_cam_local);
            if (data_changed || cam_move_sq > 0.25f) {
                std::vector<terrain::TerrainChunkDesc> next_chunks;
                const auto lstats = entry.quadtree.select_chunks(cam_local, next_chunks, nullptr);
                uint64_t next_hash = hash_chunk_selection(td->revision(), next_chunks);
                if (next_hash == 0u) next_hash = 1u;
                entry.last_cam_local = cam_local;
                entry.cached_lod_stats = lstats;

                if (data_changed || next_hash != entry.mesh_version_hash) {
                    entry.cached_chunks = std::move(next_chunks);
                    entry.merged_verts.clear();
                    entry.merged_indices.clear();

                    for (const auto& cd : entry.cached_chunks) {
                        terrain::TerrainQuadtree::build_chunk_mesh(*td, cd, tc.skirt_depth, chunk_scratch_);
                        if (chunk_scratch_.vertices.empty() || chunk_scratch_.indices.empty()) continue;
                        const uint32_t vbase = static_cast<uint32_t>(entry.merged_verts.size());
                        entry.merged_verts.insert(entry.merged_verts.end(),
                                                  chunk_scratch_.vertices.begin(),
                                                  chunk_scratch_.vertices.end());
                        entry.merged_indices.reserve(entry.merged_indices.size() + chunk_scratch_.indices.size());
                        for (uint32_t idx : chunk_scratch_.indices) {
                            entry.merged_indices.push_back(vbase + idx);
                        }
                    }
                    entry.mesh_version_hash = next_hash;
                }
            }

            const uint32_t vcount = static_cast<uint32_t>(entry.merged_verts.size());
            const uint32_t icount = static_cast<uint32_t>(entry.merged_indices.size());
            if (vcount == 0u || icount == 0u) {
                entry.slots[slot].index_count = 0u;
                return;
            }

            SlotMeshBuffers& sb = entry.slots[slot];
            if (auto st = ensure_slot_buffers(sb, vcount, icount); !st) {
                first_err = st;
                return;
            }

            if (sb.uploaded_hash != entry.mesh_version_hash) {
                if (sb.vtx_buf.alloc.mapped) {
                    std::memcpy(sb.vtx_buf.alloc.mapped,
                                entry.merged_verts.data(),
                                static_cast<size_t>(vcount) * sizeof(terrain::TerrainVertex));
                }
                if (sb.idx_buf.alloc.mapped) {
                    std::memcpy(sb.idx_buf.alloc.mapped,
                                entry.merged_indices.data(),
                                static_cast<size_t>(icount) * sizeof(uint32_t));
                }
                sb.uploaded_hash = entry.mesh_version_hash;
                ++gpu_stats_.upload_count;
            }
            sb.index_count = icount;

            // Update per-frame TerrainUBO (transform + 4-layer splat PBR params + bindless slots)
            GpuTerrainUbo ubo{};
            ubo.model = Mat4::identity();
            ubo.model.cols[3] = Vec4(entry.world_origin, 1.0f);
            for (uint32_t i = 0u; i < 4u; ++i) {
                ubo.layer_albedo[i] = Float4{
                    tc.layer_albedo[i].x, tc.layer_albedo[i].y, tc.layer_albedo[i].z, 1.0f
                };
                uint32_t tex_slot = 0u;
                if (tc.layer_albedo_tex_id[i] != 0u) {
                    if (auto it = asset_to_bindless_slot.find(tc.layer_albedo_tex_id[i]);
                        it != asset_to_bindless_slot.end()) {
                        tex_slot = it->second;
                    }
                }
                ubo.layer_pbr[i] = Float4{
                    tc.layer_roughness[i],
                    tc.layer_metallic[i],
                    tc.layer_tiling[i],
                    static_cast<float>(tex_slot)
                };
            }
            if (sb.ubo_buf.alloc.mapped) {
                std::memcpy(sb.ubo_buf.alloc.mapped, &ubo, sizeof(GpuTerrainUbo));
            }

            ++active_terrains;
            active_chunks += static_cast<uint32_t>(entry.cached_chunks.size());
            for (const auto& cd : entry.cached_chunks) {
                if (cd.lod_level < 32u) active_lod_mask |= (1u << cd.lod_level);
            }
            total_tris += icount / 3u;
        });

    if (!first_err) return first_err;

    // Fence-deferred destruction of removed terrain entities across kMaxFramesInFlight
    // (eliminates mid-frame vkDeviceWaitIdle stalls during terrain cell streaming!)
    for (auto it = terrains_.begin(); it != terrains_.end();) {
        if (!it->second.alive_this_frame) {
            DeferredTerrainDestroy dd{};
            dd.slots = it->second.slots;
            dd.retire_at_frame = frame_counter_ + static_cast<uint64_t>(kMaxFramesInFlight);
            for (SlotMeshBuffers& sb : it->second.slots) {
                sb = SlotMeshBuffers{};
            }
            it->second.quadtree.clear();
            terrain::detail::TerrainVector<terrain::TerrainVertex>().swap(it->second.merged_verts);
            terrain::detail::TerrainVector<uint32_t>().swap(it->second.merged_indices);
            deferred_destroys_.push_back(std::move(dd));
            it = terrains_.erase(it);
        } else {
            ++it;
        }
    }

    uint32_t distinct_lods = 0u;
    for (uint32_t b = 0u; b < 32u; ++b) {
        if ((active_lod_mask & (1u << b)) != 0u) ++distinct_lods;
    }
    gpu_stats_.terrain_count = active_terrains;
    gpu_stats_.active_chunks = active_chunks;
    gpu_stats_.active_lod_levels = distinct_lods;
    gpu_stats_.total_triangles = total_tris;
    return {};
}

void TerrainRenderer::record_shadow_draws(VkCommandBuffer cmd,
                                          uint32_t frame_slot,
                                          const Mat4& light_vp,
                                          uint32_t target_width,
                                          uint32_t target_height) {
    if (!initialized_ || terrains_.empty() || terrain_shadow_pipeline_ == VK_NULL_HANDLE) return;
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const auto& vk = ctx_->vk();

    bool bound = false;
    for (const auto& [_, entry] : terrains_) {
        if (!entry.alive_this_frame || !entry.visible || !entry.cast_shadows) continue;
        const SlotMeshBuffers& sb = entry.slots[slot];
        if (sb.index_count == 0u || sb.vtx_buf.buffer == VK_NULL_HANDLE || sb.idx_buf.buffer == VK_NULL_HANDLE) {
            continue;
        }
        if (!bound) {
            vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, terrain_shadow_pipeline_);
            VkViewport vp{0.0f, 0.0f, static_cast<float>(target_width), static_cast<float>(target_height), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {target_width, target_height}};
            vk.cmd_set_viewport(cmd, 0u, 1u, &vp);
            vk.cmd_set_scissor(cmd, 0u, 1u, &sc);
            vk.cmd_set_depth_bias(cmd, 1.25f, 0.0f, 1.75f);
            bound = true;
        }

        TerrainShadowPush pc{};
        Mat4 model = Mat4::identity();
        model.cols[3] = Vec4(entry.world_origin, 1.0f);
        pc.mvp = light_vp * model;
        vk.cmd_push_constants(cmd, shadow_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(pc), &pc);
        const VkDeviceSize zero = 0u;
        vk.cmd_bind_vertex_buffers(cmd, 0u, 1u, &sb.vtx_buf.buffer, &zero);
        vk.cmd_bind_index_buffer(cmd, sb.idx_buf.buffer, 0u, VK_INDEX_TYPE_UINT32);
        vk.cmd_draw_indexed(cmd, sb.index_count, 1u, 0u, 0, 0u);
    }
}

void TerrainRenderer::record_pbr_draws(VkCommandBuffer cmd,
                                       uint32_t frame_slot,
                                       VkDescriptorSet pbr_nextgen_set,
                                       VkDescriptorSet bindless_tex_set,
                                       bool nextgen_pbr,
                                       uint32_t target_width,
                                       uint32_t target_height,
                                       rhi::DebugViewMode debug_mode) {
    if (!initialized_ || terrains_.empty()) return;
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const auto& vk = ctx_->vk();

    VkPipeline pipe = nextgen_pbr ? terrain_nextgen_pipeline_ : terrain_base_pipeline_;
    if (debug_mode == rhi::DebugViewMode::Overdraw) {
        VkPipeline od = nextgen_pbr ? terrain_nextgen_overdraw_pipeline_ : terrain_base_overdraw_pipeline_;
        if (od != VK_NULL_HANDLE) pipe = od;
    } else if (debug_mode == rhi::DebugViewMode::Wireframe) {
        VkPipeline wf = nextgen_pbr ? terrain_nextgen_wireframe_pipeline_ : terrain_base_wireframe_pipeline_;
        if (wf != VK_NULL_HANDLE) pipe = wf;
    }
    if (pipe == VK_NULL_HANDLE) return;

    bool bound = false;
    for (const auto& [_, entry] : terrains_) {
        if (!entry.alive_this_frame || !entry.visible) continue;
        const SlotMeshBuffers& sb = entry.slots[slot];
        if (sb.index_count == 0u || sb.ubo_set == VK_NULL_HANDLE ||
            sb.vtx_buf.buffer == VK_NULL_HANDLE || sb.idx_buf.buffer == VK_NULL_HANDLE) {
            continue;
        }
        if (!bound) {
            vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkViewport vp{0.0f, 0.0f, static_cast<float>(target_width), static_cast<float>(target_height), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {target_width, target_height}};
            vk.cmd_set_viewport(cmd, 0u, 1u, &vp);
            vk.cmd_set_scissor(cmd, 0u, 1u, &sc);
            bound = true;
        }

        const VkDescriptorSet sets[3] = {pbr_nextgen_set, bindless_tex_set, sb.ubo_set};
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, terrain_pipe_layout_,
                                    0u, 3u, sets, 0u, nullptr);
        const VkDeviceSize zero = 0u;
        vk.cmd_bind_vertex_buffers(cmd, 0u, 1u, &sb.vtx_buf.buffer, &zero);
        vk.cmd_bind_index_buffer(cmd, sb.idx_buf.buffer, 0u, VK_INDEX_TYPE_UINT32);
        vk.cmd_draw_indexed(cmd, sb.index_count, 1u, 0u, 0, 0u);
    }
}

} // namespace stratum::render
