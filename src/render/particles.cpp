#include "stratum/render/particles.hpp"

#include "stratum/ecs/components.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/rhi/vk_barriers.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace stratum::render {

namespace {

struct ParticleSimPush {
    uint32_t param_index = 0u;
};

struct alignas(16) ParticleDrawPush {
    Mat4 emitter_model{Mat4::identity()};
    uint32_t mode = 0u;
    uint32_t base_slot = 0u;
    uint32_t tex_slot = 0u;
    uint32_t blend_mode = 0u;
    float soft_fade_dist = 0.4f;
    uint32_t local_space = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(ParticleDrawPush) == 96);

VkShaderModule make_shader_mod(const rhi::VkContext& ctx, const uint32_t* code, size_t size_bytes) {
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

} // namespace

Status ParticleRenderer::init(const ParticleRendererInit& info) {
    shutdown();
    if (!info.ctx || !info.ctx->is_initialized() ||
        info.bindless_set_layout == VK_NULL_HANDLE ||
        info.bindless_tex_set == VK_NULL_HANDLE ||
        info.depth_sampler == VK_NULL_HANDLE ||
        info.depth_view == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "ParticleRenderer::init missing Vulkan handles"));
    }

    ctx_ = info.ctx;
    bindless_set_layout_ = info.bindless_set_layout;
    bindless_tex_set_ = info.bindless_tex_set;
    depth_sampler_ = info.depth_sampler;
    depth_view_ = info.depth_view;
    scene_ubo_buffers_ = info.scene_ubo_buffers;
    scene_ubo_size_ = info.scene_ubo_size;

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    // Descriptor pool: 2 sim sets + 2 draw sets + 2 mesh particle sets
    const VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 24u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8u},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 12u;
    dpci.poolSizeCount = 3u;
    dpci.pPoolSizes = pool_sizes;
    if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer vkCreateDescriptorPool failed"));
    }

    // Compute descriptor set layout (bindings 0..2: pool, params, stats)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 3u;
        dslci.pBindings = b;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &sim_set_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer sim layout failed"));
        }
    }

    // Graphics descriptor set 0 layout (bindings 0..3: SceneUBO, particle pool, ribbon verts, depth_map)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 4u;
        dslci.pBindings = b;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &draw_set_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer draw layout failed"));
        }
    }

    // Mesh particle descriptor set layout (bindings 0..2: SceneUBO, MeshInstanceBuffer, depth_map)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 3u;
        dslci.pBindings = b;
        if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &mesh_set_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer mesh layout failed"));
        }
    }

    // Pipeline layouts
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ParticleSimPush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &sim_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &sim_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer sim pipeline layout failed"));
        }
    }
    {
        const VkDescriptorSetLayout set_layouts[2] = {draw_set_layout_, bindless_set_layout_};
        const VkPushConstantRange pcr{
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(ParticleDrawPush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 2u;
        plci.pSetLayouts = set_layouts;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &draw_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer draw pipeline layout failed"));
        }
    }
    {
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &mesh_set_layout_;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &mesh_pipe_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer mesh pipeline layout failed"));
        }
    }

    // Shader modules & pipelines
    VkShaderModule sim_mod = make_shader_mod(*ctx_, shaders::particles_comp_spv, shaders::particles_comp_spv_size);
    VkShaderModule vert_mod = make_shader_mod(*ctx_, shaders::particle_billboard_vert_spv, shaders::particle_billboard_vert_spv_size);
    VkShaderModule frag_mod = ctx_->has_bindless_textures()
        ? make_shader_mod(*ctx_, shaders::particle_billboard_frag_spv, shaders::particle_billboard_frag_spv_size)
        : make_shader_mod(*ctx_, shaders::particle_billboard_fallback_frag_spv, shaders::particle_billboard_fallback_frag_spv_size);

    auto cleanup_mods = [&]() noexcept {
        if (sim_mod) vk.destroy_shader_module(dev, sim_mod, nullptr);
        if (vert_mod) vk.destroy_shader_module(dev, vert_mod, nullptr);
        if (frag_mod) vk.destroy_shader_module(dev, frag_mod, nullptr);
    };

    if (!sim_mod || !vert_mod || !frag_mod) {
        cleanup_mods();
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer shader module creation failed"));
    }

    // Compute pipeline
    {
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sim_mod;
        cpci.stage.pName = "main";
        cpci.layout = sim_pipe_layout_;
        if (vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &sim_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer compute pipeline failed"));
        }
    }

    // Graphics pipelines (Additive + AlphaBlend, programmable SSBO vertex pulling, soft depth-fade in frag)
    auto make_gfx_pipe = [&](bool additive, VkPipeline& out_pipe) -> Status {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vert_mod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = frag_mod;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1u;
        vp.scissorCount = 1u;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState cbas[3]{};
        cbas[0].blendEnable = VK_TRUE;
        cbas[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cbas[0].dstColorBlendFactor = additive ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbas[0].colorBlendOp = VK_BLEND_OP_ADD;
        cbas[0].srcAlphaBlendFactor = additive ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_ONE;
        cbas[0].dstAlphaBlendFactor = additive ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbas[0].alphaBlendOp = VK_BLEND_OP_ADD;
        cbas[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        for (int ci = 1; ci < 3; ++ci) {
            if (ctx_->has_independent_blend()) {
                cbas[ci].blendEnable = VK_TRUE;
                cbas[ci].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[ci].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[ci].colorBlendOp = VK_BLEND_OP_MAX;
                cbas[ci].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[ci].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[ci].alphaBlendOp = VK_BLEND_OP_MAX;
                cbas[ci].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
            } else {
                cbas[ci] = cbas[0];
            }
        }

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 3u;
        cb.pAttachments = cbas;

        const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        ds.dynamicStateCount = 2u;
        ds.pDynamicStates = dyn_states;

        const VkFormat color_fmts[3] = {
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R8_UNORM,
            VK_FORMAT_R8_UNORM
        };
        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 3u;
        prci.pColorAttachmentFormats = color_fmts;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 2u;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &ds;
        gpci.layout = draw_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &out_pipe) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer graphics pipeline failed"));
        }
        return {};
    };

    if (auto st = make_gfx_pipe(true, additive_pipeline_); !st) { cleanup_mods(); shutdown(); return st; }
    if (auto st = make_gfx_pipe(false, alpha_pipeline_); !st) { cleanup_mods(); shutdown(); return st; }
    cleanup_mods();

    // Mesh particle instanced faceted crystal shard pipeline + static GPU geometry
    {
        VkShaderModule mv = make_shader_mod(*ctx_, shaders::particle_mesh_vert_spv, shaders::particle_mesh_vert_spv_size);
        VkShaderModule mf = make_shader_mod(*ctx_, shaders::particle_mesh_frag_spv, shaders::particle_mesh_frag_spv_size);
        if (!mv || !mf) {
            if (mv) vk.destroy_shader_module(dev, mv, nullptr);
            if (mf) vk.destroy_shader_module(dev, mf, nullptr);
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer mesh shader module failed"));
        }
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = mv;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = mf;
        stages[1].pName = "main";

        const VkVertexInputBindingDescription bind{0u, sizeof(float) * 6u, VK_VERTEX_INPUT_RATE_VERTEX};
        const VkVertexInputAttributeDescription attrs[2] = {
            {0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, 0u},
            {1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, sizeof(float) * 3u},
        };
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = 1u;
        vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 2u;
        vi.pVertexAttributeDescriptions = attrs;

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1u;
        vp.scissorCount = 1u;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_BACK_BIT;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState cbas[3]{};
        cbas[0].blendEnable = VK_TRUE;
        cbas[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cbas[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbas[0].colorBlendOp = VK_BLEND_OP_ADD;
        cbas[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbas[0].alphaBlendOp = VK_BLEND_OP_ADD;
        cbas[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        for (int ci = 1; ci < 3; ++ci) {
            if (ctx_->has_independent_blend()) {
                cbas[ci].blendEnable = VK_TRUE;
                cbas[ci].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[ci].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[ci].colorBlendOp = VK_BLEND_OP_MAX;
                cbas[ci].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[ci].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[ci].alphaBlendOp = VK_BLEND_OP_MAX;
                cbas[ci].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
            } else {
                cbas[ci] = cbas[0];
            }
        }
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 3u;
        cb.pAttachments = cbas;

        const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        ds.dynamicStateCount = 2u;
        ds.pDynamicStates = dyn_states;

        const VkFormat color_fmts[3] = {
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R8_UNORM,
            VK_FORMAT_R8_UNORM
        };
        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 3u;
        prci.pColorAttachmentFormats = color_fmts;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 2u;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &ds;
        gpci.layout = mesh_pipe_layout_;

        const VkResult r = vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &mesh_pipeline_);
        vk.destroy_shader_module(dev, mv, nullptr);
        vk.destroy_shader_module(dev, mf, nullptr);
        if (r != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer mesh pipeline failed"));
        }

        // Convex 8-face faceted crystal/shard mesh (CCW outward normals)
        struct ShardVert { float px, py, pz, nx, ny, nz; };
        const Vec3 pts[6] = {
            Vec3(0.0f, 1.0f, 0.0f),   // 0 top
            Vec3(0.0f, -1.0f, 0.0f),  // 1 bottom
            Vec3(0.55f, 0.0f, 0.0f),  // 2 +X
            Vec3(0.0f, 0.0f, -0.45f), // 3 -Z
            Vec3(-0.55f, 0.0f, 0.0f), // 4 -X
            Vec3(0.0f, 0.0f, 0.45f),  // 5 +Z
        };
        const uint32_t tris[8][3] = {
            {0u, 5u, 2u}, {0u, 2u, 3u}, {0u, 3u, 4u}, {0u, 4u, 5u},
            {1u, 2u, 5u}, {1u, 3u, 2u}, {1u, 4u, 3u}, {1u, 5u, 4u},
        };
        std::vector<ShardVert> verts;
        std::vector<uint32_t> idxs;
        verts.reserve(24u);
        idxs.reserve(24u);
        for (const auto& t : tris) {
            const Vec3 a = pts[t[0]], b = pts[t[1]], c = pts[t[2]];
            const Vec3 n = normalize(cross(b - a, c - a));
            const uint32_t base = static_cast<uint32_t>(verts.size());
            verts.push_back(ShardVert{a.x, a.y, a.z, n.x, n.y, n.z});
            verts.push_back(ShardVert{b.x, b.y, b.z, n.x, n.y, n.z});
            verts.push_back(ShardVert{c.x, c.y, c.z, n.x, n.y, n.z});
            idxs.push_back(base + 0u);
            idxs.push_back(base + 1u);
            idxs.push_back(base + 2u);
        }
        shard_index_count_ = static_cast<uint32_t>(idxs.size());
        auto vb = ctx_->create_buffer(
            verts.size() * sizeof(ShardVert),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        auto ib = ctx_->create_buffer(
            idxs.size() * sizeof(uint32_t),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!vb || !ib) {
            if (vb) ctx_->destroy_buffer(*vb);
            if (ib) ctx_->destroy_buffer(*ib);
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer shard buffer failed"));
        }
        std::memcpy(vb->alloc.mapped, verts.data(), verts.size() * sizeof(ShardVert));
        std::memcpy(ib->alloc.mapped, idxs.data(), idxs.size() * sizeof(uint32_t));
        shard_vtx_buf_ = *vb;
        shard_idx_buf_ = *ib;
    }

    // Persistent GPU particle pool (initial 16,384 slots = 1 MiB) + GPU stats buffer
    bool ignored_resize = false;
    if (auto st = ensure_pool_capacity(16384u, ignored_resize); !st) {
        shutdown();
        return st;
    }

    {
        auto sbuf = ctx_->create_buffer(
            16u,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!sbuf) {
            shutdown();
            return std::unexpected(sbuf.error());
        }
        stats_buf_ = *sbuf;
    }

    // Allocate per-frame descriptor sets & initial staging buffers
    const VkDescriptorSetLayout layouts[6] = {
        sim_set_layout_, sim_set_layout_,
        draw_set_layout_, draw_set_layout_,
        mesh_set_layout_, mesh_set_layout_
    };
    VkDescriptorSet sets[6]{};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 6u;
    dsai.pSetLayouts = layouts;
    if (vk.allocate_descriptor_sets(dev, &dsai, sets) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "ParticleRenderer allocate descriptor sets failed"));
    }

    for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
        FrameData& fd = frames_[i];
        fd.sim_set = sets[i];
        fd.draw_set = sets[2u + i];
        fd.mesh_set = sets[4u + i];

        auto rb = ctx_->create_buffer(
            16u,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!rb) {
            shutdown();
            return std::unexpected(rb.error());
        }
        fd.stats_readback_buf = *rb;
        std::memset(fd.stats_readback_buf.alloc.mapped, 0, 16u);

        if (auto st = ensure_frame_buffers(fd, 64u, 2048u, 6144u, 0u, 256u); !st) {
            shutdown();
            return st;
        }
        write_descriptors(i);
    }

    initialized_ = true;
    return {};
}

void ParticleRenderer::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        const auto& vk = ctx_->vk();
        VkDevice dev = ctx_->device();
        if (vk.device_wait_idle) {
            vk.device_wait_idle(dev);
        }

        for (FrameData& fd : frames_) {
            ctx_->destroy_buffer(fd.sim_params_buf);
            ctx_->destroy_buffer(fd.ribbon_vtx_buf);
            ctx_->destroy_buffer(fd.ribbon_idx_buf);
            ctx_->destroy_buffer(fd.cpu_upload_buf);
            ctx_->destroy_buffer(fd.mesh_inst_buf);
            ctx_->destroy_buffer(fd.stats_readback_buf);
            fd.sim_params_cap = 0u;
            fd.ribbon_vtx_cap = 0u;
            fd.ribbon_idx_cap = 0u;
            fd.cpu_upload_cap = 0u;
            fd.mesh_inst_cap = 0u;
            fd.mesh_inst_count = 0u;
            fd.vfx_billboard_count = 0u;
            fd.stats_submitted = false;
            fd.gpu_stats_copied = false;
            fd.sim_set = VK_NULL_HANDLE;
            fd.draw_set = VK_NULL_HANDLE;
            fd.mesh_set = VK_NULL_HANDLE;
            fd.cpu_sim_params.clear();
            fd.dispatches.clear();
            fd.clear_ranges.clear();
            fd.upload_copies.clear();
            fd.alpha_billboards.clear();
            fd.additive_billboards.clear();
            fd.cpu_uploaded_alive = 0u;
            fd.cpu_uploaded_sub_emits = 0u;
        }

        ctx_->destroy_buffer(particle_pool_buf_);
        ctx_->destroy_buffer(stats_buf_);
        ctx_->destroy_buffer(shard_vtx_buf_);
        ctx_->destroy_buffer(shard_idx_buf_);
        shard_index_count_ = 0u;
        particle_pool_capacity_ = 0u;

        if (sim_pipeline_ != VK_NULL_HANDLE) { vk.destroy_pipeline(dev, sim_pipeline_, nullptr); sim_pipeline_ = VK_NULL_HANDLE; }
        if (additive_pipeline_ != VK_NULL_HANDLE) { vk.destroy_pipeline(dev, additive_pipeline_, nullptr); additive_pipeline_ = VK_NULL_HANDLE; }
        if (alpha_pipeline_ != VK_NULL_HANDLE) { vk.destroy_pipeline(dev, alpha_pipeline_, nullptr); alpha_pipeline_ = VK_NULL_HANDLE; }
        if (mesh_pipeline_ != VK_NULL_HANDLE) { vk.destroy_pipeline(dev, mesh_pipeline_, nullptr); mesh_pipeline_ = VK_NULL_HANDLE; }
        if (sim_pipe_layout_ != VK_NULL_HANDLE) { vk.destroy_pipeline_layout(dev, sim_pipe_layout_, nullptr); sim_pipe_layout_ = VK_NULL_HANDLE; }
        if (draw_pipe_layout_ != VK_NULL_HANDLE) { vk.destroy_pipeline_layout(dev, draw_pipe_layout_, nullptr); draw_pipe_layout_ = VK_NULL_HANDLE; }
        if (mesh_pipe_layout_ != VK_NULL_HANDLE) { vk.destroy_pipeline_layout(dev, mesh_pipe_layout_, nullptr); mesh_pipe_layout_ = VK_NULL_HANDLE; }
        if (sim_set_layout_ != VK_NULL_HANDLE) { vk.destroy_descriptor_set_layout(dev, sim_set_layout_, nullptr); sim_set_layout_ = VK_NULL_HANDLE; }
        if (draw_set_layout_ != VK_NULL_HANDLE) { vk.destroy_descriptor_set_layout(dev, draw_set_layout_, nullptr); draw_set_layout_ = VK_NULL_HANDLE; }
        if (mesh_set_layout_ != VK_NULL_HANDLE) { vk.destroy_descriptor_set_layout(dev, mesh_set_layout_, nullptr); mesh_set_layout_ = VK_NULL_HANDLE; }
        if (desc_pool_ != VK_NULL_HANDLE) { vk.destroy_descriptor_pool(dev, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
    }

    reset_emitters();
    add_rib_verts_.clear();
    add_rib_indices_.clear();
    alpha_rib_verts_.clear();
    alpha_rib_indices_.clear();
    vfx_mesh_staging_.clear();
    vfx_bb_staging_.clear();
    gpu_stats_ = ParticleGpuStats{};
    ctx_ = nullptr;
    bindless_set_layout_ = VK_NULL_HANDLE;
    bindless_tex_set_ = VK_NULL_HANDLE;
    depth_sampler_ = VK_NULL_HANDLE;
    depth_view_ = VK_NULL_HANDLE;
    initialized_ = false;
}

void ParticleRenderer::reset_emitters() noexcept {
    for (GpuEmitterState& em : emitters_) {
        em.standalone_ribbon.clear();
    }
    emitters_.clear();
    queued_bursts_.clear();
    standalone_cpu_sim_.clear();
    gpu_stats_ = ParticleGpuStats{};
}

void ParticleRenderer::trigger_burst(ecs::Entity entity, uint32_t count, uint32_t substep_index) {
    if (count == 0u || !entity.is_valid()) return;
    for (QueuedBurst& qb : queued_bursts_) {
        if (qb.entity == entity && qb.substep_index == substep_index) {
            qb.count = particles::ParticleSystemCpu::sat_add_u32(qb.count, count);
            return;
        }
    }
    queued_bursts_.push_back(QueuedBurst{entity, count, substep_index});
}

void ParticleRenderer::update_depth_view(VkImageView depth_view) {
    depth_view_ = depth_view;
    if (!initialized_ || !ctx_) return;
    for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
        write_descriptors(i);
    }
}

Status ParticleRenderer::ensure_pool_capacity(uint32_t required_slots, bool& out_resized) {
    out_resized = false;
    const uint32_t req = std::max<uint32_t>(required_slots, 1024u);
    if (req <= particle_pool_capacity_ && particle_pool_buf_.buffer != VK_NULL_HANDLE) {
        return {};
    }
    if (particle_pool_buf_.buffer != VK_NULL_HANDLE) {
        ctx_->vk().device_wait_idle(ctx_->device());
        ctx_->destroy_buffer(particle_pool_buf_);
    }
    const uint32_t new_cap = std::max<uint32_t>(req, particle_pool_capacity_ * 2u);
    auto res = ctx_->create_buffer(
        static_cast<VkDeviceSize>(new_cap) * sizeof(particles::GpuParticle),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!res) return std::unexpected(res.error());
    particle_pool_buf_ = *res;
    particle_pool_capacity_ = new_cap;
    out_resized = true;

    // Zero-initialize full newly created pool so all slots start dead
    Status clr_st = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        ctx_->vk().cmd_fill_buffer(cmd, particle_pool_buf_.buffer, 0, particle_pool_buf_.size, 0u);
    });
    if (!clr_st) return clr_st;

    for (GpuEmitterState& em : emitters_) {
        em.needs_clear = true;
    }
    if (initialized_) {
        for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
            write_descriptors(i);
        }
    }
    return {};
}

Status ParticleRenderer::ensure_frame_buffers(FrameData& fd,
                                              uint32_t req_params,
                                              uint32_t req_ribbon_verts,
                                              uint32_t req_ribbon_indices,
                                              uint32_t req_cpu_upload_particles,
                                              uint32_t req_mesh_instances) {
    const uint32_t min_p = std::max<uint32_t>(req_params, 64u);
    const uint32_t min_v = std::max<uint32_t>(req_ribbon_verts, 256u);
    const uint32_t min_i = std::max<uint32_t>(req_ribbon_indices, 512u);
    const uint32_t min_m = std::max<uint32_t>(req_mesh_instances, 64u);

    if (min_p > fd.sim_params_cap) {
        ctx_->destroy_buffer(fd.sim_params_buf);
        const uint32_t cap = std::max<uint32_t>(min_p, fd.sim_params_cap * 2u);
        auto res = ctx_->create_buffer(
            static_cast<VkDeviceSize>(cap) * sizeof(particles::GpuEmitterSimParams),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res) return std::unexpected(res.error());
        fd.sim_params_buf = *res;
        fd.sim_params_cap = cap;
    }

    if (min_v > fd.ribbon_vtx_cap) {
        ctx_->destroy_buffer(fd.ribbon_vtx_buf);
        const uint32_t cap = std::max<uint32_t>(min_v, fd.ribbon_vtx_cap * 2u);
        auto res = ctx_->create_buffer(
            static_cast<VkDeviceSize>(cap) * sizeof(particles::RibbonVertex),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res) return std::unexpected(res.error());
        fd.ribbon_vtx_buf = *res;
        fd.ribbon_vtx_cap = cap;
    }

    if (min_i > fd.ribbon_idx_cap) {
        ctx_->destroy_buffer(fd.ribbon_idx_buf);
        const uint32_t cap = std::max<uint32_t>(min_i, fd.ribbon_idx_cap * 2u);
        auto res = ctx_->create_buffer(
            static_cast<VkDeviceSize>(cap) * sizeof(uint32_t),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res) return std::unexpected(res.error());
        fd.ribbon_idx_buf = *res;
        fd.ribbon_idx_cap = cap;
    }

    if (req_cpu_upload_particles > fd.cpu_upload_cap) {
        ctx_->destroy_buffer(fd.cpu_upload_buf);
        const uint32_t cap = std::max<uint32_t>(req_cpu_upload_particles, fd.cpu_upload_cap * 2u);
        auto res = ctx_->create_buffer(
            static_cast<VkDeviceSize>(cap) * sizeof(particles::GpuParticle),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res) return std::unexpected(res.error());
        fd.cpu_upload_buf = *res;
        fd.cpu_upload_cap = cap;
    }

    if (min_m > fd.mesh_inst_cap) {
        ctx_->destroy_buffer(fd.mesh_inst_buf);
        const uint32_t cap = std::max<uint32_t>(min_m, fd.mesh_inst_cap * 2u);
        auto res = ctx_->create_buffer(
            static_cast<VkDeviceSize>(cap) * sizeof(particles::GpuMeshParticleInstance),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res) return std::unexpected(res.error());
        fd.mesh_inst_buf = *res;
        fd.mesh_inst_cap = cap;
    }

    return {};
}

void ParticleRenderer::write_descriptors(uint32_t slot) {
    if (!ctx_ || slot >= kMaxFramesInFlight) return;
    FrameData& fd = frames_[slot];
    if (fd.sim_set == VK_NULL_HANDLE || fd.draw_set == VK_NULL_HANDLE) return;

    const VkDescriptorBufferInfo pool_info{particle_pool_buf_.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo params_info{fd.sim_params_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo stats_info{stats_buf_.buffer, 0, 16u};
    const VkDescriptorBufferInfo ubo_info{scene_ubo_buffers_[slot], 0, scene_ubo_size_};
    const VkDescriptorBufferInfo rvb_info{fd.ribbon_vtx_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mesh_info{fd.mesh_inst_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorImageInfo depth_info{depth_sampler_, depth_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    VkWriteDescriptorSet writes[10]{};
    // Sim set (0..2)
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = fd.sim_set;
    writes[0].dstBinding = 0u;
    writes[0].descriptorCount = 1u;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &pool_info;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = fd.sim_set;
    writes[1].dstBinding = 1u;
    writes[1].descriptorCount = 1u;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &params_info;

    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = fd.sim_set;
    writes[2].dstBinding = 2u;
    writes[2].descriptorCount = 1u;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].pBufferInfo = &stats_info;

    // Draw set (0..3)
    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = fd.draw_set;
    writes[3].dstBinding = 0u;
    writes[3].descriptorCount = 1u;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[3].pBufferInfo = &ubo_info;

    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = fd.draw_set;
    writes[4].dstBinding = 1u;
    writes[4].descriptorCount = 1u;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[4].pBufferInfo = &pool_info;

    writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[5].dstSet = fd.draw_set;
    writes[5].dstBinding = 2u;
    writes[5].descriptorCount = 1u;
    writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[5].pBufferInfo = &rvb_info;

    writes[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[6].dstSet = fd.draw_set;
    writes[6].dstBinding = 3u;
    writes[6].descriptorCount = 1u;
    writes[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[6].pImageInfo = &depth_info;

    uint32_t write_count = 7u;
    if (fd.mesh_set != VK_NULL_HANDLE && fd.mesh_inst_buf.buffer != VK_NULL_HANDLE) {
        writes[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[7].dstSet = fd.mesh_set;
        writes[7].dstBinding = 0u;
        writes[7].descriptorCount = 1u;
        writes[7].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[7].pBufferInfo = &ubo_info;

        writes[8].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[8].dstSet = fd.mesh_set;
        writes[8].dstBinding = 1u;
        writes[8].descriptorCount = 1u;
        writes[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[8].pBufferInfo = &mesh_info;

        writes[9].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[9].dstSet = fd.mesh_set;
        writes[9].dstBinding = 2u;
        writes[9].descriptorCount = 1u;
        writes[9].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[9].pImageInfo = &depth_info;
        write_count = 10u;
    }

    ctx_->vk().update_descriptor_sets(ctx_->device(), write_count, writes, 0u, nullptr);
}

void ParticleRenderer::readback_slot_stats(uint32_t frame_slot) noexcept {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) return;
    FrameData& fd = frames_[frame_slot];
    if (!fd.stats_submitted) return;

    uint32_t gpu_alive = 0u;
    uint32_t gpu_sub = 0u;
    if (fd.gpu_stats_copied && fd.stats_readback_buf.alloc.mapped) {
        const auto* raw = static_cast<const uint32_t*>(fd.stats_readback_buf.alloc.mapped);
        gpu_alive = raw[0];
        gpu_sub = raw[1];
    }
    gpu_stats_.gpu_particles_alive = gpu_alive + fd.cpu_uploaded_alive;
    const uint32_t cpu_sub_clamped =
        static_cast<uint32_t>(std::min<uint64_t>(fd.cpu_uploaded_sub_emits, UINT32_MAX));
    gpu_stats_.gpu_sub_emits_last_frame =
        particles::ParticleSystemCpu::sat_add_u32(gpu_sub, cpu_sub_clamped);
    gpu_stats_.gpu_sub_emits_total += static_cast<uint64_t>(gpu_sub) + fd.cpu_uploaded_sub_emits;
    gpu_stats_.ribbon_verts = fd.ribbon_verts_this_frame;
    gpu_stats_.active_emitters = fd.active_emitters_this_frame;
    gpu_stats_.vfx_mesh_particles = fd.mesh_inst_count;
    gpu_stats_.vfx_billboards_uploaded = fd.vfx_billboard_count;
    fd.stats_submitted = false;
    fd.gpu_stats_copied = false;
}

Status ParticleRenderer::prepare_frame(
    const ecs::World& world,
    uint32_t frame_slot,
    uint32_t fixed_steps,
    float fixed_dt,
    Vec3 world_gravity,
    Vec3 camera_pos,
    bool particles_enabled,
    const particles::ParticleSystemCpu* external_cpu_particles,
    const std::unordered_map<uint64_t, uint32_t>& asset_to_bindless_slot,
    bool& out_pool_resized,
    bool camera_relative,
    WorldCoord3 cam_world_m,
    WorldCoord3 world_origin_m) {
    out_pool_resized = false;
    if (!initialized_) return {};

    // In LWC camera-relative mode, gpu camera_pos is Vec3::zero(); derive true local-origin
    // camera position for ribbon facing/alpha sorting, and convert all rendered positions via
    // exact double-precision world_to_local(local_to_world(p, world_origin_m), cam_world_m).
    const Vec3 true_cam_local = camera_relative
        ? world_to_local(cam_world_m, world_origin_m)
        : camera_pos;
    auto to_render_pos = [&](Vec3 p) noexcept -> Vec3 {
        return camera_relative
            ? world_to_local(local_to_world(p, world_origin_m), cam_world_m)
            : p;
    };

    FrameData& fd = frames_[frame_slot % kMaxFramesInFlight];
    fd.cpu_sim_params.clear();
    fd.dispatches.clear();
    fd.clear_ranges.clear();
    fd.upload_copies.clear();
    fd.alpha_billboards.clear();
    fd.additive_billboards.clear();
    fd.alpha_ribbon_first_index = 0u;
    fd.alpha_ribbon_index_count = 0u;
    fd.additive_ribbon_first_index = 0u;
    fd.additive_ribbon_index_count = 0u;
    fd.ribbon_verts_this_frame = 0u;
    fd.active_emitters_this_frame = 0u;
    fd.cpu_uploaded_alive = 0u;
    fd.cpu_uploaded_sub_emits = 0u;
    fd.mesh_inst_count = 0u;
    fd.vfx_billboard_count = 0u;
    fd.gpu_stats_copied = false;
    fd.has_any_draws = false;

    if (!particles_enabled) {
        return {};
    }

    if (emitters_.empty() && external_cpu_particles == nullptr &&
        !world.has_any<ecs::ParticleEmitterComponent>()) {
        if (!queued_bursts_.empty()) {
            queued_bursts_.clear();
        }
        return {};
    }

    const Vec3 safe_gravity = particles::ParticleSystemCpu::sanitize_gravity(world_gravity);
    const float safe_dt = (fixed_dt > 0.0f && std::isfinite(fixed_dt)) ? fixed_dt : (1.0f / 60.0f);

    struct EcsEmitterItem {
        ecs::Entity entity = ecs::Entity::null();
        std::string name;
        particles::ParticleEmitterDesc desc{};
        Mat4 world_mat{Mat4::identity()};
        Vec3 world_pos{0.0f, 0.0f, 0.0f};
        Quat world_rot{Quat::identity()};
    };
    std::vector<EcsEmitterItem> found;
    world.each<ecs::TransformComponent, ecs::ParticleEmitterComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::ParticleEmitterComponent& pec) {
            EcsEmitterItem it{};
            it.entity = e;
            if (const auto* nc = world.get<ecs::NameComponent>(e)) {
                it.name = std::string(nc->view());
            }
            it.desc = particles::ParticleEmitterDesc::from_component(pec);
            particles::ParticleSystemCpu::extract_world_transform(
                world, e, tf, it.world_mat, it.world_pos, it.world_rot);
            found.push_back(std::move(it));
        });

    std::sort(found.begin(), found.end(), [](const EcsEmitterItem& a, const EcsEmitterItem& b) {
        if (a.name != b.name) return a.name < b.name;
        return a.entity.packed() < b.entity.packed();
    });

    // Identify emitters that must be CPU-simulated and uploaded to the GPU pool:
    //  1) use_gpu_compute == false
    //  2) cross-emitter sub_emitter_target sources
    //  3) emitters referenced as a sub_emitter_target by any emitter in the world
    std::unordered_set<std::string> cross_target_names;
    for (const EcsEmitterItem& fe : found) {
        if (fe.desc.sub_emitter.trigger != particles::SubEmitterTrigger::None &&
            !fe.desc.sub_emitter.target_emitter_name.empty()) {
            cross_target_names.insert(fe.desc.sub_emitter.target_emitter_name);
        }
    }
    std::unordered_set<uint64_t> cpu_driven_entities;
    for (const EcsEmitterItem& fe : found) {
        const bool is_cross_source =
            fe.desc.sub_emitter.trigger != particles::SubEmitterTrigger::None &&
            !fe.desc.sub_emitter.target_emitter_name.empty();
        const bool is_cross_target = !fe.name.empty() && cross_target_names.contains(fe.name);
        if (!fe.desc.use_gpu_compute || is_cross_source || is_cross_target) {
            cpu_driven_entities.insert(fe.entity.packed());
        }
    }

    // Remove dead emitters
    bool layout_changed = false;
    for (size_t i = emitters_.size(); i > 0u; --i) {
        const ecs::Entity ent = emitters_[i - 1u].entity;
        const bool exists = std::any_of(found.begin(), found.end(), [&](const EcsEmitterItem& f) {
            return f.entity == ent;
        });
        if (!exists) {
            emitters_.erase(emitters_.begin() + static_cast<std::ptrdiff_t>(i - 1u));
            layout_changed = true;
        }
    }

    // Prune queued bursts targeting destroyed entities
    queued_bursts_.erase(
        std::remove_if(queued_bursts_.begin(), queued_bursts_.end(),
                       [&](const QueuedBurst& qb) { return !world.is_alive(qb.entity); }),
        queued_bursts_.end());

    // Sync existing & add new emitters
    for (const EcsEmitterItem& fe : found) {
        GpuEmitterState* existing = nullptr;
        for (GpuEmitterState& em : emitters_) {
            if (em.entity == fe.entity) {
                existing = &em;
                break;
            }
        }
        const uint32_t want_parents = std::clamp(fe.desc.max_particles, 1u, particles::kMaxParticlesPerEmitter);
        const uint32_t want_sub =
            (fe.desc.sub_emitter.trigger != particles::SubEmitterTrigger::None &&
             fe.desc.sub_emitter.target_emitter_name.empty())
                ? std::clamp(fe.desc.sub_emitter.emit_count, 1u, particles::kMaxSubSlotsPerParent)
                : 0u;
        const uint32_t want_total = want_parents * (1u + want_sub);

        if (!existing) {
            GpuEmitterState st{};
            st.entity = fe.entity;
            st.name = fe.name;
            st.desc = fe.desc;
            st.parent_cap = want_parents;
            st.sub_slots = want_sub;
            st.total_slots = want_total;
            st.needs_clear = true;
            emitters_.push_back(std::move(st));
            layout_changed = true;
        } else {
            existing->name = fe.name;
            existing->desc = fe.desc;
            if (existing->parent_cap != want_parents || existing->sub_slots != want_sub) {
                existing->parent_cap = want_parents;
                existing->sub_slots = want_sub;
                existing->total_slots = want_total;
                existing->ring_cursor = 0u;
                existing->needs_clear = true;
                layout_changed = true;
            }
        }
    }

    std::sort(emitters_.begin(), emitters_.end(), [](const GpuEmitterState& a, const GpuEmitterState& b) {
        if (a.name != b.name) return a.name < b.name;
        return a.entity.packed() < b.entity.packed();
    });

    // Assign contiguous GPU slot ranges
    uint32_t cursor = 0u;
    for (GpuEmitterState& em : emitters_) {
        if (em.base_slot != cursor) {
            em.base_slot = cursor;
            em.needs_clear = true;
        }
        cursor += em.total_slots;
    }
    (void)layout_changed;

    // Collect optional Rank 18 .stvfx multi-stage graph billboards (alpha sorted back-to-front),
    // ribbons (facing true camera), & mesh instances in a SINGLE pass per graph!
    vfx_bb_staging_.clear();
    vfx_mesh_staging_.clear();
    add_rib_verts_.clear();
    add_rib_indices_.clear();
    alpha_rib_verts_.clear();
    alpha_rib_indices_.clear();

    struct VfxStageDrawSpan {
        uint32_t offset = 0u;
        uint32_t count = 0u;
        uint32_t blend_mode = 0u;
        float soft_fade_dist = 0.45f;
    };
    std::vector<VfxStageDrawSpan> vfx_spans;
    uint32_t vfx_pool_base = cursor;
    if (external_cpu_particles != nullptr && !external_cpu_particles->vfx_graphs().empty()) {
        struct AlphaSortEntry {
            particles::GpuParticle p;
            float dist_sq = 0.0f;
        };
        std::vector<AlphaSortEntry> stage_alpha;

        for (const auto& binding : external_cpu_particles->vfx_graphs()) {
            if (!binding.graph || !binding.graph->is_initialized()) continue;
            const auto& g = *binding.graph;
            for (const auto& rt : g.stages()) {
                if (!rt.stage.enabled) continue;
                const float sf = rt.live_override.soft_fade_dist.value_or(rt.stage.soft_fade_dist);
                const bool is_local = (rt.stage.space == particles::ParticleSpace::Local);

                if (rt.stage.render_mode == particles::VfxRenderMode::SoftBillboard) {
                    const uint32_t span_off = static_cast<uint32_t>(vfx_bb_staging_.size());
                    const bool is_alpha = (rt.stage.blend_mode == particles::ParticleBlendMode::AlphaBlend);
                    if (is_alpha) stage_alpha.clear();

                    for (const particles::GpuParticle& raw : rt.particles) {
                        if (!raw.is_alive() || raw.size_rot_ang_flags.x <= 0.0f || raw.color.w <= 0.001f) {
                            continue;
                        }
                        particles::GpuParticle gp = raw;
                        Vec3 wp(gp.pos_age.x, gp.pos_age.y, gp.pos_age.z);
                        if (is_local) {
                            wp = g.origin_pos() + g.origin_rot().rotate(wp);
                        }
                        const Vec3 rp = to_render_pos(wp);
                        gp.pos_age.x = rp.x;
                        gp.pos_age.y = rp.y;
                        gp.pos_age.z = rp.z;
                        if (is_alpha) {
                            stage_alpha.push_back(AlphaSortEntry{gp, length_sq(wp - true_cam_local)});
                        } else {
                            vfx_bb_staging_.push_back(gp);
                        }
                    }
                    if (is_alpha && !stage_alpha.empty()) {
                        std::stable_sort(stage_alpha.begin(), stage_alpha.end(),
                                         [](const AlphaSortEntry& a, const AlphaSortEntry& b) {
                                             return a.dist_sq > b.dist_sq;
                                         });
                        for (const AlphaSortEntry& ae : stage_alpha) {
                            vfx_bb_staging_.push_back(ae.p);
                        }
                    }
                    const uint32_t span_cnt = static_cast<uint32_t>(vfx_bb_staging_.size()) - span_off;
                    if (span_cnt > 0u) {
                        vfx_spans.push_back(VfxStageDrawSpan{
                            span_off, span_cnt, is_alpha ? 1u : 0u, sf
                        });
                        ++fd.active_emitters_this_frame;
                    }
                } else if (rt.stage.render_mode == particles::VfxRenderMode::Ribbon) {
                    particles::RibbonTrailConfig rcfg{};
                    rcfg.enabled = true;
                    rcfg.max_points = rt.stage.ribbon.max_points;
                    rcfg.lifetime_sec = rt.stage.ribbon.lifetime_sec;
                    rcfg.min_vertex_distance = rt.stage.ribbon.min_vertex_distance;
                    rcfg.width_start = rt.stage.ribbon.width_start;
                    rcfg.width_end = rt.stage.ribbon.width_end;
                    rcfg.color_start = rt.stage.color_over_life.evaluate(0.0f);
                    rcfg.color_end = rt.stage.color_over_life.evaluate(1.0f);
                    rcfg.blend_mode = rt.stage.blend_mode;
                    rcfg.soft_fade_dist = sf;

                    auto& dst_v = (rt.stage.blend_mode == particles::ParticleBlendMode::AlphaBlend)
                        ? alpha_rib_verts_ : add_rib_verts_;
                    auto& dst_i = (rt.stage.blend_mode == particles::ParticleBlendMode::AlphaBlend)
                        ? alpha_rib_indices_ : add_rib_indices_;
                    const size_t prev_v = dst_v.size();
                    rt.ribbon.build_mesh(true_cam_local, rcfg, dst_v, dst_i);
                    for (size_t vi = prev_v; vi < dst_v.size(); ++vi) {
                        dst_v[vi].u += rt.uv_scroll_offset;
                        if (camera_relative) {
                            const Vec3 rp = to_render_pos(Vec3(dst_v[vi].position));
                            dst_v[vi].position = rp.to_float3();
                        }
                    }
                } else if (rt.stage.render_mode == particles::VfxRenderMode::Mesh) {
                    for (size_t slot_i = 0u; slot_i < rt.particles.size() && slot_i < rt.mesh_states.size(); ++slot_i) {
                        const particles::GpuParticle& raw = rt.particles[slot_i];
                        if (!raw.is_alive() || raw.size_rot_ang_flags.x <= 0.0f) continue;
                        Vec3 wp(raw.pos_age.x, raw.pos_age.y, raw.pos_age.z);
                        Quat wr = rt.mesh_states[slot_i].rotation;
                        if (is_local) {
                            wp = g.origin_pos() + g.origin_rot().rotate(wp);
                            wr = g.origin_rot() * wr;
                        }
                        const Vec3 rp = to_render_pos(wp);
                        particles::VfxMeshParticleInstance mi{};
                        mi.gpu.pos_scale = Float4{rp.x, rp.y, rp.z, raw.size_rot_ang_flags.x};
                        mi.gpu.rot_quat = Float4{wr.x, wr.y, wr.z, wr.w};
                        mi.gpu.color = Float4{
                            raw.color.x * rt.stage.mesh.tint.x,
                            raw.color.y * rt.stage.mesh.tint.y,
                            raw.color.z * rt.stage.mesh.tint.z,
                            raw.color.w * rt.stage.mesh.tint.w
                        };
                        mi.mesh_asset_id = rt.mesh_asset_id;
                        vfx_mesh_staging_.push_back(mi);
                    }
                }
            }
        }
    }
    const uint32_t vfx_bb_count = static_cast<uint32_t>(vfx_bb_staging_.size());
    const uint32_t total_required_pool = cursor + vfx_bb_count;
    fd.vfx_billboard_count = vfx_bb_count;

    if (total_required_pool > 0u) {
        if (auto st = ensure_pool_capacity(total_required_pool, out_pool_resized); !st) {
            return st;
        }
    }

    // Forward CPU-driven queued bursts to standalone CPU simulator (GPU-driven bursts drain per-substep below)
    if (fixed_steps > 0u) {
        queued_bursts_.erase(
            std::remove_if(queued_bursts_.begin(), queued_bursts_.end(),
                           [&](const QueuedBurst& qb) {
                               if (cpu_driven_entities.contains(qb.entity.packed())) {
                                   if (external_cpu_particles == nullptr) {
                                       (void)standalone_cpu_sim_.trigger_burst(qb.entity, qb.count);
                                   }
                                   return true;
                               }
                               return false;
                           }),
            queued_bursts_.end());
    }

    // Step standalone CPU simulator if needed for CPU-driven / cross-emitter target entities
    const particles::ParticleSystemCpu* cpu_source = external_cpu_particles;
    if (!cpu_driven_entities.empty() && cpu_source == nullptr) {
        if (fixed_steps == 0u) {
            standalone_cpu_sim_.sync_from_ecs(world);
        } else {
            for (uint32_t s = 0u; s < fixed_steps; ++s) {
                standalone_cpu_sim_.step(world, safe_dt, safe_gravity);
            }
        }
        cpu_source = &standalone_cpu_sim_;
    }

    // Build lookup from entity packed -> EcsEmitterItem for world transforms
    std::unordered_map<uint64_t, size_t> found_lookup;
    found_lookup.reserve(found.size());
    for (size_t i = 0u; i < found.size(); ++i) {
        found_lookup.emplace(found[i].entity.packed(), i);
    }

    // Prepare CPU->GPU particle uploads for CPU-driven emitters (eliminating overlapping ClearRanges)
    uint32_t total_cpu_upload_particles = 0u;
    struct PendingCpuUpload {
        const particles::EmitterRuntime* rt = nullptr;
        uint32_t dst_base_slot = 0u;
        uint32_t copy_count = 0u;
    };
    std::vector<PendingCpuUpload> pending_uploads;
    if (!cpu_driven_entities.empty() && cpu_source != nullptr) {
        for (GpuEmitterState& em : emitters_) {
            if (!cpu_driven_entities.contains(em.entity.packed())) continue;
            const particles::EmitterRuntime* rt = cpu_source->find_emitter(em.entity);
            if (!rt || rt->particles.empty() || em.total_slots == 0u) continue;
            const uint32_t copy_n = std::min<uint32_t>(static_cast<uint32_t>(rt->particles.size()), em.total_slots);
            pending_uploads.push_back(PendingCpuUpload{rt, em.base_slot, copy_n});
            total_cpu_upload_particles += copy_n;
            if (copy_n == em.total_slots) {
                em.needs_clear = false; // Overwritten completely by cmd_copy_buffer (avoid WAW transfer hazard)
            }
            fd.cpu_uploaded_alive += rt->alive_count;
            const uint64_t sub_delta = (rt->sub_emits >= em.last_cpu_sub_emits)
                ? (rt->sub_emits - em.last_cpu_sub_emits)
                : rt->sub_emits;
            em.last_cpu_sub_emits = rt->sub_emits;
            fd.cpu_uploaded_sub_emits += sub_delta;
        }
    }

    // Record clear ranges for any remaining newly allocated/reallocated emitters
    for (GpuEmitterState& em : emitters_) {
        if (em.needs_clear && em.total_slots > 0u) {
            fd.clear_ranges.push_back(ClearRange{
                static_cast<VkDeviceSize>(em.base_slot) * sizeof(particles::GpuParticle),
                static_cast<VkDeviceSize>(em.total_slots) * sizeof(particles::GpuParticle)
            });
            em.needs_clear = false;
        }
    }

    // Build GPU compute simulation params for each fixed tick (`0 .. fixed_steps - 1`)
    for (uint32_t s = 0u; s < fixed_steps; ++s) {
        const bool is_last_step = (s + 1u == fixed_steps);
        for (GpuEmitterState& em : emitters_) {
            const EcsEmitterItem& fe = found[found_lookup.at(em.entity.packed())];
            const particles::ParticleEmitterDesc& d = em.desc;

            // Update standalone ribbon when Renderer is used without external EngineRuntime CPU simulator
            if (external_cpu_particles == nullptr) {
                if (d.enabled && d.ribbon.enabled) {
                    em.standalone_ribbon.step(fe.world_pos, safe_dt, d.ribbon);
                } else {
                    em.standalone_ribbon.update_age_only(safe_dt);
                }
            }

            if (cpu_driven_entities.contains(em.entity.packed())) {
                em.pending_burst_count = 0u;
                continue; // Driven by CPU simulation + buffer upload above
            }

            uint32_t spawns = 0u;
            if (d.enabled) {
                if (d.spawn_rate > 0.0f) {
                    const double accum = static_cast<double>(em.spawn_accum) +
                                         static_cast<double>(d.spawn_rate) * static_cast<double>(safe_dt);
                    const double whole_d = std::floor(accum);
                    const double clamped_whole = std::min(whole_d, static_cast<double>(em.parent_cap));
                    const uint32_t whole = static_cast<uint32_t>(clamped_whole);
                    em.spawn_accum = static_cast<float>(std::clamp(accum - whole_d, 0.0, 1.0));
                    spawns = std::min(em.parent_cap, particles::ParticleSystemCpu::sat_add_u32(spawns, whole));
                }
                if (d.burst_count > 0u) {
                    if (!em.initial_burst_done) {
                        spawns = std::min(em.parent_cap,
                                          particles::ParticleSystemCpu::sat_add_u32(spawns, std::min(d.burst_count, em.parent_cap)));
                        em.initial_burst_done = true;
                        em.burst_timer = 0.0f;
                    } else if (d.looping && d.burst_interval > 1e-5f) {
                        const double next_t = static_cast<double>(em.burst_timer) + static_cast<double>(safe_dt);
                        const double interval = static_cast<double>(d.burst_interval);
                        if (next_t >= interval) {
                            const double cycles = std::floor(next_t / interval);
                            const double add_d = std::min(cycles * static_cast<double>(d.burst_count),
                                                          static_cast<double>(em.parent_cap));
                            spawns = std::min(em.parent_cap,
                                              particles::ParticleSystemCpu::sat_add_u32(spawns, static_cast<uint32_t>(add_d)));
                            em.burst_timer = static_cast<float>(std::fmod(next_t, interval));
                        } else {
                            em.burst_timer = static_cast<float>(next_t);
                        }
                    }
                }
                // Drain queued manual bursts scheduled for this exact fixed substep `s`
                for (auto bit = queued_bursts_.begin(); bit != queued_bursts_.end(); ) {
                    if (bit->entity == em.entity) {
                        const uint32_t target_s = std::min(bit->substep_index, fixed_steps - 1u);
                        if (target_s == s) {
                            em.pending_burst_count =
                                particles::ParticleSystemCpu::sat_add_u32(em.pending_burst_count, bit->count);
                            bit = queued_bursts_.erase(bit);
                            continue;
                        }
                    }
                    ++bit;
                }
                if (em.pending_burst_count > 0u) {
                    spawns = std::min(em.parent_cap,
                                      particles::ParticleSystemCpu::sat_add_u32(spawns, std::min(em.pending_burst_count, em.parent_cap)));
                    em.pending_burst_count = 0u;
                }
            } else {
                // Disabled emitters discard pending bursts for exact CPU/GPU parity
                em.pending_burst_count = 0u;
            }
            const uint32_t capped_spawns = std::min(spawns, em.parent_cap);

            const Mat4 rot_m = Mat4::trs(Vec3::zero(), fe.world_rot, Vec3(1.0f));
            particles::GpuEmitterSimParams ep{};
            ep.emitter_pos_dt = Float4{fe.world_pos.x, fe.world_pos.y, fe.world_pos.z, safe_dt};
            ep.gravity_scale = Float4{safe_gravity.x, safe_gravity.y, safe_gravity.z, d.gravity_scale};
            ep.emit_dir_drag = Float4{d.emit_direction.x, d.emit_direction.y, d.emit_direction.z, d.drag};
            ep.box_extents_radius = Float4{d.box_extents.x, d.box_extents.y, d.box_extents.z, d.shape_radius};
            ep.speed_life = Float4{d.speed_min, d.speed_max, d.lifetime_min, d.lifetime_max};
            ep.cone_spread_ang = Float4{
                radians(d.cone_angle_deg), radians(d.spread_deg), d.angular_vel_min, d.angular_vel_max
            };
            for (uint32_t k = 0u; k < particles::kMaxCurveKeys; ++k) {
                ep.color_keys[k] = d.color_curve.values[k];
            }
            ep.color_times = Float4{
                d.color_curve.times[0], d.color_curve.times[1],
                d.color_curve.times[2], d.color_curve.times[3]
            };
            ep.size_keys = Float4{
                d.size_curve.values[0], d.size_curve.values[1],
                d.size_curve.values[2], d.size_curve.values[3]
            };
            ep.size_times = Float4{
                d.size_curve.times[0], d.size_curve.times[1],
                d.size_curve.times[2], d.size_curve.times[3]
            };
            ep.sub_color_start = d.sub_emitter.color_start;
            ep.sub_color_end = d.sub_emitter.color_end;
            ep.sub_speed_life = Float4{
                d.sub_emitter.speed_min, d.sub_emitter.speed_max,
                d.sub_emitter.lifetime_min, d.sub_emitter.lifetime_max
            };
            ep.sub_size_grav_drag = Float4{
                d.sub_emitter.size_start, d.sub_emitter.size_end,
                d.sub_emitter.gravity_scale, d.sub_emitter.drag
            };
            ep.rot_col0 = Float4{rot_m.cols[0].x, rot_m.cols[0].y, rot_m.cols[0].z, 0.0f};
            ep.rot_col1 = Float4{rot_m.cols[1].x, rot_m.cols[1].y, rot_m.cols[1].z, 0.0f};
            ep.rot_col2 = Float4{rot_m.cols[2].x, rot_m.cols[2].y, rot_m.cols[2].z, 0.0f};
            ep.base_slot = em.base_slot;
            ep.parent_cap = em.parent_cap;
            ep.sub_slots = em.sub_slots;
            ep.ring_cursor = em.ring_cursor;
            ep.spawn_count = capped_spawns;
            ep.base_seed = d.seed;
            ep.total_spawned_lo = static_cast<uint32_t>(em.total_spawned);
            ep.tick_index = em.tick_index;
            ep.shape = static_cast<uint32_t>(d.shape);
            ep.space_local = (d.space == particles::ParticleSpace::Local) ? 1u : 0u;
            ep.color_key_count = std::clamp(d.color_curve.count, 1u, particles::kMaxCurveKeys);
            ep.size_key_count = std::clamp(d.size_curve.count, 1u, particles::kMaxCurveKeys);
            ep.sub_trigger = (em.sub_slots > 0u) ? static_cast<uint32_t>(d.sub_emitter.trigger) : 0u;
            ep.pad0 = is_last_step ? 1u : 0u; // count_alive_this_tick

            const uint32_t p_idx = static_cast<uint32_t>(fd.cpu_sim_params.size());
            fd.cpu_sim_params.push_back(ep);
            fd.dispatches.push_back(ComputeDispatchItem{p_idx, (em.parent_cap + 63u) / 64u, s});

            em.ring_cursor = (em.ring_cursor + capped_spawns) % em.parent_cap;
            em.total_spawned += capped_spawns;
            ++em.tick_index;
        }
    }
    if (fixed_steps > 0u) {
        // Discard any remaining bursts targeting disabled emitters or alive non-emitter entities
        queued_bursts_.clear();
    }

    // Build billboard draw list (alpha first, additive second) + Rank 18 .stvfx billboard spans
    for (const VfxStageDrawSpan& sp : vfx_spans) {
        BillboardDrawItem item{};
        item.emitter_model = Mat4::identity();
        item.base_slot = vfx_pool_base + sp.offset;
        item.slot_count = sp.count;
        item.tex_slot = 0u;
        item.blend_mode = sp.blend_mode;
        item.soft_fade_dist = sp.soft_fade_dist;
        item.local_space = 0u;
        if (sp.blend_mode == 1u) {
            fd.alpha_billboards.push_back(item);
        } else {
            fd.additive_billboards.push_back(item);
        }
    }
    for (const GpuEmitterState& em : emitters_) {
        if (!em.desc.enabled || em.total_slots == 0u) continue;
        ++fd.active_emitters_this_frame;
        const EcsEmitterItem& fe = found[found_lookup.at(em.entity.packed())];

        uint32_t tex_slot = 0u;
        if (em.desc.texture_asset_id != 0u) {
            if (auto tit = asset_to_bindless_slot.find(em.desc.texture_asset_id);
                tit != asset_to_bindless_slot.end()) {
                tex_slot = tit->second;
            }
        }

        BillboardDrawItem item{};
        item.emitter_model = fe.world_mat;
        item.base_slot = em.base_slot;
        item.slot_count = em.total_slots;
        item.tex_slot = tex_slot;
        item.blend_mode = (em.desc.blend_mode == particles::ParticleBlendMode::AlphaBlend) ? 1u : 0u;
        item.soft_fade_dist = em.desc.soft_fade_dist;
        item.local_space = (em.desc.space == particles::ParticleSpace::Local) ? 1u : 0u;

        if (item.blend_mode == 1u) {
            fd.alpha_billboards.push_back(item);
        } else {
            fd.additive_billboards.push_back(item);
        }
    }

    // Build ribbon trail meshes (from external EngineRuntime CPU simulator or standalone ribbons),
    // appending onto any VFX graph ribbons already collected above in the single pass.
    if (external_cpu_particles != nullptr) {
        particles::ParticleVec<particles::RibbonVertex> ext_add_v, ext_alpha_v;
        particles::ParticleVec<uint32_t> ext_add_i, ext_alpha_i;
        external_cpu_particles->build_ribbon_meshes(
            true_cam_local, ext_add_v, ext_add_i, ext_alpha_v, ext_alpha_i);
        const uint32_t add_base = static_cast<uint32_t>(add_rib_verts_.size());
        for (auto rv : ext_add_v) {
            if (camera_relative) rv.position = to_render_pos(Vec3(rv.position)).to_float3();
            add_rib_verts_.push_back(rv);
        }
        for (uint32_t idx : ext_add_i) add_rib_indices_.push_back(idx + add_base);
        const uint32_t alpha_base = static_cast<uint32_t>(alpha_rib_verts_.size());
        for (auto rv : ext_alpha_v) {
            if (camera_relative) rv.position = to_render_pos(Vec3(rv.position)).to_float3();
            alpha_rib_verts_.push_back(rv);
        }
        for (uint32_t idx : ext_alpha_i) alpha_rib_indices_.push_back(idx + alpha_base);
    } else {
        for (const GpuEmitterState& em : emitters_) {
            if (!em.desc.enabled || !em.desc.ribbon.enabled) continue;
            auto& dst_v = (em.desc.ribbon.blend_mode == particles::ParticleBlendMode::AlphaBlend)
                ? alpha_rib_verts_ : add_rib_verts_;
            auto& dst_i = (em.desc.ribbon.blend_mode == particles::ParticleBlendMode::AlphaBlend)
                ? alpha_rib_indices_ : add_rib_indices_;
            const size_t prev_v = dst_v.size();
            em.standalone_ribbon.build_mesh(true_cam_local, em.desc.ribbon, dst_v, dst_i);
            if (camera_relative) {
                for (size_t vi = prev_v; vi < dst_v.size(); ++vi) {
                    dst_v[vi].position = to_render_pos(Vec3(dst_v[vi].position)).to_float3();
                }
            }
        }
    }

    // Merge alpha + additive ribbon buffers into per-frame vertex/index upload buffers
    const uint32_t alpha_v_cnt = static_cast<uint32_t>(alpha_rib_verts_.size());
    const uint32_t add_v_cnt = static_cast<uint32_t>(add_rib_verts_.size());
    const uint32_t total_v_cnt = alpha_v_cnt + add_v_cnt;
    const uint32_t alpha_i_cnt = static_cast<uint32_t>(alpha_rib_indices_.size());
    const uint32_t add_i_cnt = static_cast<uint32_t>(add_rib_indices_.size());
    const uint32_t total_i_cnt = alpha_i_cnt + add_i_cnt;

    const uint32_t prev_p_cap = fd.sim_params_cap;
    const uint32_t prev_v_cap = fd.ribbon_vtx_cap;
    const uint32_t prev_m_cap = fd.mesh_inst_cap;
    const uint32_t req_upload_total = total_cpu_upload_particles + vfx_bb_count;
    const uint32_t vfx_mesh_count = static_cast<uint32_t>(vfx_mesh_staging_.size());
    if (auto st = ensure_frame_buffers(
            fd,
            static_cast<uint32_t>(fd.cpu_sim_params.size()),
            total_v_cnt,
            total_i_cnt,
            req_upload_total,
            vfx_mesh_count); !st) {
        return st;
    }
    if (fd.sim_params_cap != prev_p_cap || fd.ribbon_vtx_cap != prev_v_cap ||
        fd.mesh_inst_cap != prev_m_cap) {
        write_descriptors(frame_slot % kMaxFramesInFlight);
    }

    if (req_upload_total > 0u && fd.cpu_upload_buf.alloc.mapped) {
        auto* dst_up = static_cast<particles::GpuParticle*>(fd.cpu_upload_buf.alloc.mapped);
        uint32_t src_slot = 0u;
        for (const PendingCpuUpload& up : pending_uploads) {
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(up.copy_count) * sizeof(particles::GpuParticle);
            std::memcpy(dst_up + src_slot, up.rt->particles.data(), static_cast<size_t>(bytes));
            fd.upload_copies.push_back(UploadCopy{
                static_cast<VkDeviceSize>(src_slot) * sizeof(particles::GpuParticle),
                static_cast<VkDeviceSize>(up.dst_base_slot) * sizeof(particles::GpuParticle),
                bytes
            });
            src_slot += up.copy_count;
        }
        if (vfx_bb_count > 0u) {
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(vfx_bb_count) * sizeof(particles::GpuParticle);
            std::memcpy(dst_up + src_slot, vfx_bb_staging_.data(), static_cast<size_t>(bytes));
            fd.upload_copies.push_back(UploadCopy{
                static_cast<VkDeviceSize>(src_slot) * sizeof(particles::GpuParticle),
                static_cast<VkDeviceSize>(vfx_pool_base) * sizeof(particles::GpuParticle),
                bytes
            });
            fd.cpu_uploaded_alive += vfx_bb_count;
        }
    }

    if (vfx_mesh_count > 0u && fd.mesh_inst_buf.alloc.mapped) {
        auto* dst_m = static_cast<particles::GpuMeshParticleInstance*>(fd.mesh_inst_buf.alloc.mapped);
        for (uint32_t mi = 0u; mi < vfx_mesh_count; ++mi) {
            dst_m[mi] = vfx_mesh_staging_[mi].gpu;
        }
        fd.mesh_inst_count = vfx_mesh_count;
    }

    if (!fd.cpu_sim_params.empty()) {
        std::memcpy(fd.sim_params_buf.alloc.mapped,
                    fd.cpu_sim_params.data(),
                    fd.cpu_sim_params.size() * sizeof(particles::GpuEmitterSimParams));
    }

    if (total_v_cnt > 0u && total_i_cnt > 0u) {
        auto* dst_v = static_cast<particles::RibbonVertex*>(fd.ribbon_vtx_buf.alloc.mapped);
        auto* dst_i = static_cast<uint32_t*>(fd.ribbon_idx_buf.alloc.mapped);
        if (alpha_v_cnt > 0u) {
            std::memcpy(dst_v, alpha_rib_verts_.data(), alpha_v_cnt * sizeof(particles::RibbonVertex));
            std::memcpy(dst_i, alpha_rib_indices_.data(), alpha_i_cnt * sizeof(uint32_t));
        }
        if (add_v_cnt > 0u) {
            std::memcpy(dst_v + alpha_v_cnt, add_rib_verts_.data(), add_v_cnt * sizeof(particles::RibbonVertex));
            for (uint32_t k = 0u; k < add_i_cnt; ++k) {
                dst_i[alpha_i_cnt + k] = add_rib_indices_[k] + alpha_v_cnt;
            }
        }
        fd.alpha_ribbon_first_index = 0u;
        fd.alpha_ribbon_index_count = alpha_i_cnt;
        fd.additive_ribbon_first_index = alpha_i_cnt;
        fd.additive_ribbon_index_count = add_i_cnt;
        fd.ribbon_verts_this_frame = total_v_cnt;
    }

    fd.has_any_draws =
        !fd.alpha_billboards.empty() || !fd.additive_billboards.empty() ||
        fd.alpha_ribbon_index_count > 0u || fd.additive_ribbon_index_count > 0u ||
        fd.mesh_inst_count > 0u;

    return {};
}

void ParticleRenderer::record_compute(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_ || !ctx_) return;
    FrameData& fd = frames_[frame_slot % kMaxFramesInFlight];
    const auto& vk = ctx_->vk();

    if (fd.clear_ranges.empty() && fd.upload_copies.empty() && fd.dispatches.empty()) {
        if (fd.mesh_inst_count > 0u || fd.ribbon_verts_this_frame > 0u) {
            fd.gpu_stats_copied = false;
            fd.stats_submitted = true;
        }
        return;
    }

    // Barrier before clearing/uploading particle pool slots or resetting GPU stats
    {
        VkBufferMemoryBarrier2 bmbs[2]{};
        bmbs[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmbs[0].srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bmbs[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmbs[0].dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bmbs[0].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmbs[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmbs[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmbs[0].buffer = particle_pool_buf_.buffer;
        bmbs[0].offset = 0;
        bmbs[0].size = VK_WHOLE_SIZE;

        bmbs[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmbs[1].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bmbs[1].srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmbs[1].dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        bmbs[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bmbs[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmbs[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmbs[1].buffer = stats_buf_.buffer;
        bmbs[1].offset = 0;
        bmbs[1].size = 16u;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 2u;
        dep.pBufferMemoryBarriers = bmbs;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    for (const ClearRange& cr : fd.clear_ranges) {
        vk.cmd_fill_buffer(cmd, particle_pool_buf_.buffer, cr.byte_offset, cr.byte_size, 0u);
    }
    if (!fd.upload_copies.empty() && fd.cpu_upload_buf.buffer != VK_NULL_HANDLE) {
        for (const UploadCopy& uc : fd.upload_copies) {
            VkBufferCopy cpy{uc.src_offset, uc.dst_offset, uc.byte_size};
            vk.cmd_copy_buffer(cmd, fd.cpu_upload_buf.buffer, particle_pool_buf_.buffer, 1u, &cpy);
        }
    }
    vk.cmd_fill_buffer(cmd, stats_buf_.buffer, 0, 16u, 0u);

    // Transfer -> Compute & Vertex barrier (ensuring CPU uploads are visible even if dispatches is empty)
    {
        VkBufferMemoryBarrier2 bmbs[2]{};
        bmbs[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmbs[0].srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        bmbs[0].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bmbs[0].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
        bmbs[0].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmbs[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmbs[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmbs[0].buffer = particle_pool_buf_.buffer;
        bmbs[0].offset = 0;
        bmbs[0].size = VK_WHOLE_SIZE;

        bmbs[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmbs[1].srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        bmbs[1].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bmbs[1].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bmbs[1].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmbs[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmbs[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmbs[1].buffer = stats_buf_.buffer;
        bmbs[1].offset = 0;
        bmbs[1].size = 16u;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 2u;
        dep.pBufferMemoryBarriers = bmbs;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    if (!fd.dispatches.empty()) {
        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim_pipeline_);
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    sim_pipe_layout_, 0u, 1u, &fd.sim_set, 0u, nullptr);

        uint32_t cur_step = fd.dispatches[0].step_index;
        bool step_has_dispatch = false;
        for (const ComputeDispatchItem& d : fd.dispatches) {
            if (d.step_index != cur_step) {
                VkBufferMemoryBarrier2 step_bar{};
                step_bar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                step_bar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                step_bar.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                step_bar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                step_bar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                step_bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                step_bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                step_bar.buffer = particle_pool_buf_.buffer;
                step_bar.offset = 0;
                step_bar.size = VK_WHOLE_SIZE;

                VkDependencyInfo dep{};
                dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep.bufferMemoryBarrierCount = 1u;
                dep.pBufferMemoryBarriers = &step_bar;
                vk.cmd_pipeline_barrier2(cmd, &dep);
                cur_step = d.step_index;
                step_has_dispatch = false;
            }
            const ParticleSimPush pc{d.param_index};
            vk.cmd_push_constants(cmd, sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            // Every emitter owns its own range of the pool, so dispatches of one step need no barrier between them.
            if (step_has_dispatch) {
                rhi::declare_disjoint_compute_writes(vk, cmd, particle_pool_buf_.buffer);
            }
            step_has_dispatch = true;
            vk.cmd_dispatch(cmd, d.group_count, 1u, 1u);
        }

        // Copy GPU stats to host-visible readback buffer
        VkBufferMemoryBarrier2 sb{};
        sb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        sb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        sb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        sb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        sb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        sb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sb.buffer = stats_buf_.buffer;
        sb.offset = 0;
        sb.size = 16u;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &sb;
        vk.cmd_pipeline_barrier2(cmd, &dep);

        VkBufferCopy cpy{0, 0, 16u};
        vk.cmd_copy_buffer(cmd, stats_buf_.buffer, fd.stats_readback_buf.buffer, 1u, &cpy);
        fd.gpu_stats_copied = true;
        fd.stats_submitted = true;
    } else if (!fd.upload_copies.empty()) {
        fd.gpu_stats_copied = false;
        fd.stats_submitted = true;
    }
}

void ParticleRenderer::record_graphics(VkCommandBuffer cmd,
                                       uint32_t frame_slot,
                                       VkImageView hdr_view,
                                       VkImageView reactive_view,
                                       VkImageView transparency_view,
                                       uint32_t width,
                                       uint32_t height) {
    if (!initialized_ || !ctx_) return;
    const FrameData& fd = frames_[frame_slot % kMaxFramesInFlight];
    if (!fd.has_any_draws || width == 0u || height == 0u ||
        hdr_view == VK_NULL_HANDLE || reactive_view == VK_NULL_HANDLE || transparency_view == VK_NULL_HANDLE) {
        return;
    }

    const auto& vk = ctx_->vk();

    VkRenderingAttachmentInfo color_atts[3]{};
    const VkImageView views[3] = {hdr_view, reactive_view, transparency_view};
    for (int i = 0; i < 3; ++i) {
        color_atts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color_atts[i].imageView = views[i];
        color_atts[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        color_atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }

    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = VkRect2D{{0, 0}, {width, height}};
    ri.layerCount = 1u;
    ri.colorAttachmentCount = 3u;
    ri.pColorAttachments = color_atts;

    vk.cmd_begin_rendering(cmd, &ri);

    const VkViewport vp{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f};
    const VkRect2D sc{{0, 0}, {width, height}};
    vk.cmd_set_viewport(cmd, 0u, 1u, &vp);
    vk.cmd_set_scissor(cmd, 0u, 1u, &sc);

    const VkDescriptorSet sets[2] = {fd.draw_set, bindless_tex_set_};
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                draw_pipe_layout_, 0u, 2u, sets, 0u, nullptr);

    // 1. AlphaBlend pass (smoke/mist billboards + alpha ribbons)
    if (!fd.alpha_billboards.empty() || fd.alpha_ribbon_index_count > 0u) {
        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, alpha_pipeline_);
        for (const BillboardDrawItem& item : fd.alpha_billboards) {
            ParticleDrawPush pc{};
            pc.emitter_model = item.emitter_model;
            pc.mode = 0u;
            pc.base_slot = item.base_slot;
            pc.tex_slot = item.tex_slot;
            pc.blend_mode = 1u;
            pc.soft_fade_dist = item.soft_fade_dist;
            pc.local_space = item.local_space;
            vk.cmd_push_constants(cmd, draw_pipe_layout_,
                                  VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                  0u, sizeof(pc), &pc);
            vk.cmd_draw(cmd, 6u, item.slot_count, 0u, 0u);
        }
        if (fd.alpha_ribbon_index_count > 0u) {
            ParticleDrawPush pc{};
            pc.mode = 1u;
            pc.blend_mode = 1u;
            vk.cmd_push_constants(cmd, draw_pipe_layout_,
                                  VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                  0u, sizeof(pc), &pc);
            vk.cmd_bind_index_buffer(cmd, fd.ribbon_idx_buf.buffer, 0, VK_INDEX_TYPE_UINT32);
            vk.cmd_draw_indexed(cmd, fd.alpha_ribbon_index_count, 1u, fd.alpha_ribbon_first_index, 0, 0u);
        }
    }

    // 2. Additive pass (fire/embers/sparks/arcane bursts + glowing energy ribbons)
    if (!fd.additive_billboards.empty() || fd.additive_ribbon_index_count > 0u) {
        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, additive_pipeline_);
        for (const BillboardDrawItem& item : fd.additive_billboards) {
            ParticleDrawPush pc{};
            pc.emitter_model = item.emitter_model;
            pc.mode = 0u;
            pc.base_slot = item.base_slot;
            pc.tex_slot = item.tex_slot;
            pc.blend_mode = 0u;
            pc.soft_fade_dist = item.soft_fade_dist;
            pc.local_space = item.local_space;
            vk.cmd_push_constants(cmd, draw_pipe_layout_,
                                  VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                  0u, sizeof(pc), &pc);
            vk.cmd_draw(cmd, 6u, item.slot_count, 0u, 0u);
        }
        if (fd.additive_ribbon_index_count > 0u) {
            ParticleDrawPush pc{};
            pc.mode = 1u;
            pc.blend_mode = 0u;
            vk.cmd_push_constants(cmd, draw_pipe_layout_,
                                  VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                  0u, sizeof(pc), &pc);
            vk.cmd_bind_index_buffer(cmd, fd.ribbon_idx_buf.buffer, 0, VK_INDEX_TYPE_UINT32);
            vk.cmd_draw_indexed(cmd, fd.additive_ribbon_index_count, 1u, fd.additive_ribbon_first_index, 0, 0u);
        }
    }

    // 3. Instanced 3D mesh particle shards (.stvfx render_mode = "mesh")
    if (fd.mesh_inst_count > 0u && mesh_pipeline_ != VK_NULL_HANDLE &&
        shard_vtx_buf_.buffer != VK_NULL_HANDLE && shard_idx_buf_.buffer != VK_NULL_HANDLE) {
        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh_pipeline_);
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    mesh_pipe_layout_, 0u, 1u, &fd.mesh_set, 0u, nullptr);
        const VkDeviceSize voff = 0;
        vk.cmd_bind_vertex_buffers(cmd, 0u, 1u, &shard_vtx_buf_.buffer, &voff);
        vk.cmd_bind_index_buffer(cmd, shard_idx_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);
        vk.cmd_draw_indexed(cmd, shard_index_count_, fd.mesh_inst_count, 0u, 0, 0u);
    }

    vk.cmd_end_rendering(cmd);
}

} // namespace stratum::render
