#include "stratum/render/cloth_hair_renderer.hpp"
#include "stratum/render/renderer.hpp"

#include "stratum_shaders.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>

namespace stratum::render {

namespace {

inline Mat4 resolve_entity_wm(const ecs::World& world, ecs::Entity e) noexcept {
    if (!e.is_valid() || !world.is_alive(e)) {
        return Mat4::identity();
    }
    if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
        return tf->dirty
            ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
            : tf->world_matrix;
    }
    return Mat4::identity();
}

inline ecs::Entity find_entity_named(const ecs::World& world, std::string_view name) noexcept {
    if (name.empty()) {
        return ecs::Entity::null();
    }
    ecs::Entity found = ecs::Entity::null();
    world.each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
        if (!found.is_valid() && nc.view() == name) {
            found = e;
        }
    });
    return found;
}

inline uint32_t pack_half2x16_cpu(Float2 uv) noexcept {
    const uint32_t hx = static_cast<uint32_t>(assets::float_to_f16(uv.x));
    const uint32_t hy = static_cast<uint32_t>(assets::float_to_f16(uv.y));
    return hx | (hy << 16u);
}

inline void emit_compute_rw_barrier(const rhi::VkDispatchTable& vk,
                                    VkCommandBuffer cmd,
                                    VkBuffer buf) noexcept {
    VkBufferMemoryBarrier2 bmb{};
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    bmb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bmb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bmb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bmb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = buf;
    bmb.offset = 0u;
    bmb.size = VK_WHOLE_SIZE;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.bufferMemoryBarrierCount = 1u;
    dep.pBufferMemoryBarriers = &bmb;
    vk.cmd_pipeline_barrier2(cmd, &dep);
}

[[nodiscard]] Status upload_device_local_buffer(rhi::VkContext& ctx,
                                                const void* src_data,
                                                VkDeviceSize byte_size,
                                                VkBufferUsageFlags usage,
                                                rhi::GpuBuffer& out_buf) {
    const VkDeviceSize alloc_bytes = std::max<VkDeviceSize>(byte_size, 16u);
    auto dst_res = ctx.create_buffer(
        alloc_bytes,
        usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dst_res) {
        return std::unexpected(dst_res.error());
    }

    auto stg_res = ctx.create_buffer(
        alloc_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stg_res) {
        ctx.destroy_buffer(*dst_res);
        return std::unexpected(stg_res.error());
    }

    if (src_data != nullptr && byte_size > 0u) {
        std::memcpy(stg_res->alloc.mapped, src_data, byte_size);
    } else {
        std::memset(stg_res->alloc.mapped, 0, alloc_bytes);
    }

    Status st = ctx.immediate_submit([&](VkCommandBuffer cmd) {
        VkBufferCopy cpy{0u, 0u, alloc_bytes};
        ctx.vk().cmd_copy_buffer(cmd, stg_res->buffer, dst_res->buffer, 1u, &cpy);
    });
    ctx.destroy_buffer(*stg_res);
    if (!st) {
        ctx.destroy_buffer(*dst_res);
        return st;
    }

    ctx.destroy_buffer(out_buf);
    out_buf = *dst_res;
    return {};
}

} // namespace

VkShaderModule ClothHairRenderer::create_shader_module(const uint32_t* words, size_t byte_size) {
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = byte_size;
    ci.pCode = words;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx_->vk().create_shader_module(ctx_->device(), &ci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

Status ClothHairRenderer::init(const ClothHairRendererInit& info) {
    shutdown();
    if (!info.ctx || !info.ctx->is_initialized() || info.pbr_nextgen_set_layout == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid ClothHairRendererInit"));
    }

    ctx_ = info.ctx;
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    // 1. Descriptor Pool (freeable sets for dynamic cloth & hair entities)
    VkDescriptorPoolSize pool_sizes[2]{};
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    pool_sizes[0].descriptorCount = 512u;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_sizes[1].descriptorCount = 4096u;

    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 512u;
    dpci.poolSizeCount = 2u;
    dpci.pPoolSizes = pool_sizes;
    if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: create_descriptor_pool failed"));
    }

    // 2. Descriptor Set Layouts
    // Cloth compute (bindings 0..9)
    {
        VkDescriptorSetLayoutBinding b[10]{};
        b[0] = {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (uint32_t i = 1u; i < 10u; ++i) {
            b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 10u;
        ci.pBindings = b;
        if (vk.create_descriptor_set_layout(dev, &ci, nullptr, &cloth_sim_set_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: cloth_sim_set_layout failed"));
        }
    }

    // Hair compute (bindings 0..3)
    {
        VkDescriptorSetLayoutBinding b[4]{};
        b[0] = {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 4u;
        ci.pBindings = b;
        if (vk.create_descriptor_set_layout(dev, &ci, nullptr, &hair_sim_set_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair_sim_set_layout failed"));
        }
    }

    // Hair draw & shadow Set layout (binding 0 = HairRibbonBuffer, binding 1 = HairMaterialBuffer)
    {
        VkDescriptorSetLayoutBinding b[2]{};
        b[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
        b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 2u;
        ci.pBindings = b;
        if (vk.create_descriptor_set_layout(dev, &ci, nullptr, &hair_draw_set_layout_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair_draw_set_layout failed"));
        }
    }

    if (auto st = create_pipelines(info); !st) {
        shutdown();
        return st;
    }

    // 3. Allocate per-slot hair draw descriptor sets & tiny baseline buffers
    for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 1u;
        dsai.pSetLayouts = &hair_draw_set_layout_;
        if (vk.allocate_descriptor_sets(dev, &dsai, &slots_[s].hair_draw_set) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: alloc hair_draw_set failed"));
        }
        if (auto st = ensure_slot_hair_buffers(s, 64u, 4u); !st) {
            shutdown();
            return st;
        }
    }

    initialized_ = true;
    return {};
}

Status ClothHairRenderer::create_pipelines(const ClothHairRendererInit& info) {
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    // 1. cloth_sim.comp compute pipeline
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ClothPushConstants)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &cloth_sim_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &cloth_sim_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: cloth_sim_pipe_layout failed"));
        }

        VkShaderModule mod = create_shader_module(shaders::cloth_sim_comp_spv, sizeof(shaders::cloth_sim_comp_spv));
        if (mod == VK_NULL_HANDLE) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: cloth_sim.comp module failed"));
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = cloth_sim_pipe_layout_;
        const VkResult r = vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &cloth_sim_pipeline_);
        vk.destroy_shader_module(dev, mod, nullptr);
        if (r != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: cloth_sim pipeline failed"));
        }
    }

    // 2. hair_sim.comp compute pipeline
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(HairPushConstants)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &hair_sim_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &hair_sim_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair_sim_pipe_layout failed"));
        }

        VkShaderModule mod = create_shader_module(shaders::hair_sim_comp_spv, sizeof(shaders::hair_sim_comp_spv));
        if (mod == VK_NULL_HANDLE) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair_sim.comp module failed"));
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = hair_sim_pipe_layout_;
        const VkResult r = vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &cpci, nullptr, &hair_sim_pipeline_);
        vk.destroy_shader_module(dev, mod, nullptr);
        if (r != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair_sim pipeline failed"));
        }
    }

    // 3. Hair strand ribbon PBR pipelines (Base 1-attachment & NextGen 3-attachment)
    {
        const VkDescriptorSetLayout draw_layouts[2] = {info.pbr_nextgen_set_layout, hair_draw_set_layout_};
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(HairDrawPushConstants)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 2u;
        plci.pSetLayouts = draw_layouts;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &hair_draw_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair_draw_pipe_layout failed"));
        }

        VkShaderModule vs = create_shader_module(shaders::hair_strand_vert_spv, sizeof(shaders::hair_strand_vert_spv));
        VkShaderModule fs_ng = create_shader_module(shaders::hair_strand_frag_spv, sizeof(shaders::hair_strand_frag_spv));
        VkShaderModule fs_base = create_shader_module(shaders::hair_strand_base_frag_spv, sizeof(shaders::hair_strand_base_frag_spv));
        if (vs == VK_NULL_HANDLE || fs_ng == VK_NULL_HANDLE || fs_base == VK_NULL_HANDLE) {
            if (vs != VK_NULL_HANDLE) vk.destroy_shader_module(dev, vs, nullptr);
            if (fs_ng != VK_NULL_HANDLE) vk.destroy_shader_module(dev, fs_ng, nullptr);
            if (fs_base != VK_NULL_HANDLE) vk.destroy_shader_module(dev, fs_base, nullptr);
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair_strand shader modules failed"));
        }

        auto build_hair_gfx_pipe = [&](VkShaderModule fs_mod, bool nextgen_mrt, VkPipeline& out_pipe) -> Status {
            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vs;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fs_mod;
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

            VkPipelineDepthStencilStateCreateInfo ds{};
            ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
            ds.depthTestEnable = VK_TRUE;
            ds.depthWriteEnable = VK_TRUE;
            ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

            VkPipelineColorBlendAttachmentState blends[4]{};
            for (auto& bl : blends) {
                bl.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                    VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            }
            VkPipelineColorBlendStateCreateInfo cb{};
            cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            cb.attachmentCount = nextgen_mrt ? 4u : 1u;
            cb.pAttachments = blends;

            const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dyn_ci{};
            dyn_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            dyn_ci.dynamicStateCount = 2u;
            dyn_ci.pDynamicStates = dyn;

            const VkFormat fmts[4] = {
                info.hdr_format,
                info.velocity_format,
                info.normal_roughness_format,
                VK_FORMAT_R8_UNORM
            };
            VkPipelineRenderingCreateInfo rci{};
            rci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            rci.colorAttachmentCount = nextgen_mrt ? 4u : 1u;
            rci.pColorAttachmentFormats = fmts;
            rci.depthAttachmentFormat = info.depth_format;

            VkGraphicsPipelineCreateInfo gpci{};
            gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            gpci.pNext = &rci;
            gpci.stageCount = 2u;
            gpci.pStages = stages;
            gpci.pVertexInputState = &vi;
            gpci.pInputAssemblyState = &ia;
            gpci.pViewportState = &vp;
            gpci.pRasterizationState = &rs;
            gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds;
            gpci.pColorBlendState = &cb;
            gpci.pDynamicState = &dyn_ci;
            gpci.layout = hair_draw_pipe_layout_;

            if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &out_pipe) != VK_SUCCESS) {
                return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair graphics pipeline failed"));
            }
            return {};
        };

        Status st_b = build_hair_gfx_pipe(fs_base, false, hair_draw_base_pipeline_);
        Status st_n = st_b ? build_hair_gfx_pipe(fs_ng, true, hair_draw_nextgen_pipeline_) : st_b;
        vk.destroy_shader_module(dev, vs, nullptr);
        vk.destroy_shader_module(dev, fs_ng, nullptr);
        vk.destroy_shader_module(dev, fs_base, nullptr);
        if (!st_n) return st_n;
    }

    // 4. Hair strand shadow pipeline (depth-only)
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(HairShadowPushConstants)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &hair_draw_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &hair_shadow_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair_shadow_pipe_layout failed"));
        }

        VkShaderModule vs = create_shader_module(shaders::hair_shadow_vert_spv, sizeof(shaders::hair_shadow_vert_spv));
        if (vs == VK_NULL_HANDLE) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair_shadow.vert module failed"));
        }

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = vs;
        stage.pName = "main";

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
        rs.depthBiasEnable = VK_TRUE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;

        const VkDynamicState dyn[3] = {
            VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS
        };
        VkPipelineDynamicStateCreateInfo dyn_ci{};
        dyn_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn_ci.dynamicStateCount = 3u;
        dyn_ci.pDynamicStates = dyn;

        VkPipelineRenderingCreateInfo rci{};
        rci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rci.depthAttachmentFormat = info.depth_format;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &rci;
        gpci.stageCount = 1u;
        gpci.pStages = &stage;
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &dyn_ci;
        gpci.layout = hair_shadow_pipe_layout_;

        const VkResult r = vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &hair_shadow_pipeline_);
        vk.destroy_shader_module(dev, vs, nullptr);
        if (r != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair_shadow pipeline failed"));
        }
    }

    return {};
}

Status ClothHairRenderer::ensure_slot_hair_buffers(uint32_t slot, uint32_t need_ribbon_verts, uint32_t need_mats) {
    SlotResources& sb = slots_[slot];
    bool changed = false;

    if (need_ribbon_verts > sb.hair_ribbon_cap) {
        const uint32_t new_cap = std::max(need_ribbon_verts, std::max(sb.hair_ribbon_cap * 2u, 256u));
        auto res = ctx_->create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(physics::HairRibbonVertex),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!res) return std::unexpected(res.error());
        ctx_->destroy_buffer(sb.hair_ribbon_buf);
        sb.hair_ribbon_buf = *res;
        sb.hair_ribbon_cap = new_cap;
        changed = true;
    }

    if (need_mats > sb.hair_mat_cap) {
        const uint32_t new_cap = std::max(need_mats, std::max(sb.hair_mat_cap * 2u, 8u));
        auto res = ctx_->create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(GpuHairMaterial),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res) return std::unexpected(res.error());
        ctx_->destroy_buffer(sb.hair_mat_buf);
        sb.hair_mat_buf = *res;
        sb.hair_mat_cap = new_cap;
        changed = true;
    }

    if (changed) {
        write_slot_hair_draw_descriptor(slot);
    }
    return {};
}

Status ClothHairRenderer::ensure_slot_cpu_cloth_staging(uint32_t slot, uint32_t need_verts) {
    SlotResources& sb = slots_[slot];
    if (need_verts <= sb.cpu_cloth_staging_cap) {
        return {};
    }
    const uint32_t new_cap = std::max(need_verts, std::max(sb.cpu_cloth_staging_cap * 2u, 1024u));
    auto res = ctx_->create_buffer(
        static_cast<VkDeviceSize>(new_cap) * sizeof(assets::PackedVertex),
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!res) return std::unexpected(res.error());
    ctx_->destroy_buffer(sb.cpu_cloth_staging_buf);
    sb.cpu_cloth_staging_buf = *res;
    sb.cpu_cloth_staging_cap = new_cap;
    return {};
}

Status ClothHairRenderer::ensure_slot_cpu_hair_staging(uint32_t slot, uint32_t need_verts) {
    SlotResources& sb = slots_[slot];
    if (need_verts <= sb.cpu_hair_staging_cap) {
        return {};
    }
    const uint32_t new_cap = std::max(need_verts, std::max(sb.cpu_hair_staging_cap * 2u, 1024u));
    auto res = ctx_->create_buffer(
        static_cast<VkDeviceSize>(new_cap) * sizeof(physics::HairRibbonVertex),
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!res) return std::unexpected(res.error());
    ctx_->destroy_buffer(sb.cpu_hair_staging_buf);
    sb.cpu_hair_staging_buf = *res;
    sb.cpu_hair_staging_cap = new_cap;
    return {};
}

void ClothHairRenderer::write_slot_hair_draw_descriptor(uint32_t slot) {
    SlotResources& sb = slots_[slot];
    if (sb.hair_draw_set == VK_NULL_HANDLE || sb.hair_ribbon_buf.buffer == VK_NULL_HANDLE ||
        sb.hair_mat_buf.buffer == VK_NULL_HANDLE) {
        return;
    }
    const VkDescriptorBufferInfo bi0{sb.hair_ribbon_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo bi1{sb.hair_mat_buf.buffer, 0u, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[2]{};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = sb.hair_draw_set;
    w[0].dstBinding = 0u;
    w[0].descriptorCount = 1u;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[0].pBufferInfo = &bi0;

    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = sb.hair_draw_set;
    w[1].dstBinding = 1u;
    w[1].descriptorCount = 1u;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &bi1;

    ctx_->vk().update_descriptor_sets(ctx_->device(), 2u, w, 0u, nullptr);
}

Status ClothHairRenderer::sync_cloth_entity(uint64_t entity_packed,
                                            const ecs::ClothComponent& comp,
                                            const physics::ClothSim& sim,
                                            const Mat4& entity_world_matrix,
                                            GpuClothEntity*& out_gpu,
                                            bool& out_just_synced) {
    out_just_synced = false;
    auto it = cloth_entities_.find(entity_packed);
    const bool needs_rebuild =
        (it == cloth_entities_.end()) ||
        (it->second.vertex_count != sim.vertex_count()) ||
        (it->second.triangle_count != sim.triangle_count()) ||
        (it->second.stretch_count != static_cast<uint32_t>(sim.stretch_constraints().size())) ||
        (it->second.bend_count != static_cast<uint32_t>(sim.bend_constraints().size())) ||
        (it->second.config_revision != comp.config_revision) ||
        (it->second.gpu_state_revision != comp.gpu_state_revision);

    if (!needs_rebuild) {
        out_gpu = &it->second;
        return {};
    }
    out_just_synced = true;

    if (it != cloth_entities_.end()) {
        ctx_->vk().device_wait_idle(ctx_->device());
        destroy_cloth_entity(it->second);
        cloth_entities_.erase(it);
    }

    GpuClothEntity g{};
    const uint32_t n = sim.vertex_count();
    const uint32_t tcount = sim.triangle_count();
    const auto stretches = sim.stretch_constraints();
    const auto bends = sim.bend_constraints();
    const auto tethers = sim.tether_constraints();
    const auto bone_pins = sim.bone_pins();
    const auto tri_offs = sim.vertex_tri_offsets();
    const auto tri_idxs = sim.vertex_tri_indices();

    // Map bone pin per vertex (or entity-transform bone 0 for non-skeleton fixed pins)
    std::vector<uint32_t> pin_bone(n, UINT32_MAX);
    std::vector<Float3> pin_local(n, Float3{0.0f, 0.0f, 0.0f});
    if (!bone_pins.empty()) {
        for (const auto& bp : bone_pins) {
            if (bp.vertex_index < n) {
                pin_bone[bp.vertex_index] = bp.bone_index;
                pin_local[bp.vertex_index] = bp.local_offset;
            }
        }
    } else {
        const Mat4 inv_wm = entity_world_matrix.inverse();
        const auto im_span = sim.inv_masses();
        const auto pos_span = sim.positions();
        for (uint32_t i = 0u; i < n; ++i) {
            if (im_span[i] <= 0.0f) {
                pin_bone[i] = 0u;
                pin_local[i] = inv_wm.transform_point(Vec3(pos_span[i])).to_float3();
            }
        }
    }

    // Map tether per vertex
    std::vector<uint32_t> tether_anchor(n, UINT32_MAX);
    std::vector<float> tether_max(n, 0.0f);
    for (const auto& tc : tethers) {
        if (tc.vertex_index < n) {
            tether_anchor[tc.vertex_index] = tc.anchor_index;
            tether_max[tc.vertex_index] = tc.max_distance;
        }
    }

    std::vector<GpuClothParticle> gpu_particles(n);
    std::vector<GpuClothVertexMeta> gpu_meta(n);
    const auto pos = sim.positions();
    const auto prev = sim.prev_positions();
    const auto vel = sim.velocities();
    const auto im = sim.inv_masses();
    const auto uvs = sim.uvs();

    for (uint32_t i = 0u; i < n; ++i) {
        gpu_particles[i].pos_inv_mass = Float4{pos[i].x, pos[i].y, pos[i].z, im[i]};
        gpu_particles[i].prev_pos_pad = Float4{prev[i].x, prev[i].y, prev[i].z, 0.0f};
        gpu_particles[i].vel_pad = Float4{vel[i].x, vel[i].y, vel[i].z, 0.0f};
        gpu_particles[i].pin_target_bone = Float4{
            pos[i].x, pos[i].y, pos[i].z, std::bit_cast<float>(pin_bone[i])
        };

        const uint32_t uv_pk = pack_half2x16_cpu(uvs[i]);
        gpu_meta[i].local_pin_uv = Float4{
            pin_local[i].x, pin_local[i].y, pin_local[i].z, std::bit_cast<float>(uv_pk)
        };
        gpu_meta[i].tri_offset = tri_offs[i];
        gpu_meta[i].tri_count = tri_offs[i + 1u] - tri_offs[i];
        gpu_meta[i].tether_anchor = tether_anchor[i];
        gpu_meta[i].tether_max_dist_bits = std::bit_cast<uint32_t>(tether_max[i]);
    }

    std::vector<GpuClothStretch> gpu_stretches(std::max<size_t>(stretches.size(), 1u));
    for (size_t i = 0u; i < stretches.size(); ++i) {
        gpu_stretches[i].i0 = stretches[i].i0;
        gpu_stretches[i].i1 = stretches[i].i1;
        gpu_stretches[i].active_flag = stretches[i].active;
        gpu_stretches[i].rest_length = stretches[i].rest_length;
        gpu_stretches[i].compliance = stretches[i].compliance;
        gpu_stretches[i].lambda = 0.0f;
    }

    std::vector<GpuClothBend> gpu_bends(std::max<size_t>(bends.size(), 1u));
    for (size_t i = 0u; i < bends.size(); ++i) {
        gpu_bends[i].i0 = bends[i].i0;
        gpu_bends[i].i1 = bends[i].i1;
        gpu_bends[i].i2 = bends[i].i2;
        gpu_bends[i].i3 = bends[i].i3;
        gpu_bends[i].rest_angle = bends[i].rest_angle;
        gpu_bends[i].compliance = bends[i].compliance;
        gpu_bends[i].lambda = 0.0f;
        gpu_bends[i].active_flag = (bends[i].active != 0u) ? 1.0f : 0.0f;
    }

    std::vector<GpuClothTriangle> gpu_tris(std::max<size_t>(tcount, 1u));
    const auto tris = sim.triangles();
    for (size_t i = 0u; i < tris.size(); ++i) {
        gpu_tris[i] = GpuClothTriangle{tris[i].i0, tris[i].i1, tris[i].i2, tris[i].torn};
    }

    std::vector<uint32_t> gpu_vtx_tris(tri_idxs.begin(), tri_idxs.end());
    if (gpu_vtx_tris.empty()) gpu_vtx_tris.push_back(0u);

    auto fail_cleanup = [&](const Error& err) -> Status {
        destroy_cloth_entity(g);
        return std::unexpected(err);
    };

    if (auto st = upload_device_local_buffer(*ctx_, gpu_particles.data(),
            gpu_particles.size() * sizeof(GpuClothParticle),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, g.particle_buf); !st) {
        return fail_cleanup(st.error());
    }
    if (auto st = upload_device_local_buffer(*ctx_, gpu_meta.data(),
            gpu_meta.size() * sizeof(GpuClothVertexMeta),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g.vtx_meta_buf); !st) {
        return fail_cleanup(st.error());
    }
    if (auto st = upload_device_local_buffer(*ctx_, gpu_stretches.data(),
            gpu_stretches.size() * sizeof(GpuClothStretch),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g.stretch_buf); !st) {
        return fail_cleanup(st.error());
    }
    if (auto st = upload_device_local_buffer(*ctx_, gpu_bends.data(),
            gpu_bends.size() * sizeof(GpuClothBend),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g.bend_buf); !st) {
        return fail_cleanup(st.error());
    }
    if (auto st = upload_device_local_buffer(*ctx_, gpu_tris.data(),
            gpu_tris.size() * sizeof(GpuClothTriangle),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g.triangle_buf); !st) {
        return fail_cleanup(st.error());
    }
    if (auto st = upload_device_local_buffer(*ctx_, gpu_vtx_tris.data(),
            gpu_vtx_tris.size() * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g.vtx_tri_idx_buf); !st) {
        return fail_cleanup(st.error());
    }

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();
    for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
        auto ures = ctx_->create_buffer(
            sizeof(GpuClothSimUBO),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ures) return fail_cleanup(ures.error());
        g.ubo_bufs[s] = *ures;

        auto cres = ctx_->create_buffer(
            static_cast<VkDeviceSize>(kMaxCollidersPerEntity) * sizeof(GpuClothCollider),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!cres) return fail_cleanup(cres.error());
        g.collider_bufs[s] = *cres;

        auto bres = ctx_->create_buffer(
            sizeof(Mat4) * 64u,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!bres) return fail_cleanup(bres.error());
        g.bone_bufs[s] = *bres;
        g.bone_caps[s] = 64u;
    }

    if (!free_cloth_sim_sets_.empty()) {
        g.sim_sets = free_cloth_sim_sets_.back();
        free_cloth_sim_sets_.pop_back();
    } else {
        for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = desc_pool_;
            dsai.descriptorSetCount = 1u;
            dsai.pSetLayouts = &cloth_sim_set_layout_;
            if (vk.allocate_descriptor_sets(dev, &dsai, &g.sim_sets[s]) != VK_SUCCESS) {
                return fail_cleanup(make_error(ErrorCode::VulkanError, "ClothHairRenderer: cloth sim_set alloc failed"));
            }
        }
    }

    g.stretch_batches.assign(sim.stretch_color_batches().begin(), sim.stretch_color_batches().end());
    g.bend_batches.assign(sim.bend_color_batches().begin(), sim.bend_color_batches().end());
    g.vertex_count = n;
    g.triangle_count = tcount;
    g.stretch_count = static_cast<uint32_t>(stretches.size());
    g.bend_count = static_cast<uint32_t>(bends.size());
    g.config_revision = comp.config_revision;
    g.gpu_state_revision = comp.gpu_state_revision;
    g.gpu_sim_time = sim.sim_time();

    auto [ins_it, _] = cloth_entities_.emplace(entity_packed, std::move(g));
    out_gpu = &ins_it->second;
    return {};
}

Status ClothHairRenderer::sync_hair_entity(uint64_t entity_packed,
                                           const ecs::HairComponent& comp,
                                           const physics::HairSim& sim,
                                           GpuHairEntity*& out_gpu,
                                           bool& out_just_synced) {
    out_just_synced = false;
    auto it = hair_entities_.find(entity_packed);
    const bool needs_rebuild =
        (it == hair_entities_.end()) ||
        (it->second.guide_count != sim.guide_strand_count()) ||
        (it->second.points_per_strand != sim.points_per_strand()) ||
        (it->second.children_per_guide != std::max(comp.child_strands_per_guide, 1u)) ||
        (it->second.spline_subdivisions != std::max(comp.spline_subdivisions, 1u)) ||
        (it->second.config_revision != comp.config_revision) ||
        (it->second.gpu_state_revision != comp.gpu_state_revision);

    if (!needs_rebuild) {
        out_gpu = &it->second;
        return {};
    }
    out_just_synced = true;

    if (it != hair_entities_.end()) {
        ctx_->vk().device_wait_idle(ctx_->device());
        destroy_hair_entity(it->second);
        hair_entities_.erase(it);
    }

    GpuHairEntity g{};
    const uint32_t total_pts = sim.total_guide_points();
    std::vector<GpuHairGuidePoint> gpu_guides(std::max(total_pts, 1u));
    const auto pos = sim.positions();
    const auto prev = sim.prev_positions();
    const auto prev_f = sim.prev_frame_positions();
    const auto vel = sim.velocities();
    const auto rest_l = sim.rest_local_positions();
    const auto seg_l = sim.rest_segment_lengths();
    const auto bend_l = sim.rest_bend_lengths();
    const uint32_t P = sim.points_per_strand();

    for (uint32_t s = 0u; s < sim.guide_strand_count(); ++s) {
        float arc = 0.0f;
        const uint32_t base = s * P;
        for (uint32_t k = 0u; k < P; ++k) {
            const uint32_t idx = base + k;
            arc += seg_l[idx];
            gpu_guides[idx].pos_seg = Float4{pos[idx].x, pos[idx].y, pos[idx].z, seg_l[idx]};
            gpu_guides[idx].prev_bend = Float4{prev[idx].x, prev[idx].y, prev[idx].z, bend_l[idx]};
            gpu_guides[idx].prev_frame_arc = Float4{prev_f[idx].x, prev_f[idx].y, prev_f[idx].z, arc};
            gpu_guides[idx].vel_pad = Float4{vel[idx].x, vel[idx].y, vel[idx].z, 0.0f};
            gpu_guides[idx].rest_local_pad = Float4{rest_l[idx].x, rest_l[idx].y, rest_l[idx].z, 0.0f};
        }
    }

    auto fail_cleanup = [&](const Error& err) -> Status {
        destroy_hair_entity(g);
        return std::unexpected(err);
    };

    if (auto st = upload_device_local_buffer(*ctx_, gpu_guides.data(),
            gpu_guides.size() * sizeof(GpuHairGuidePoint),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, g.guide_buf); !st) {
        return fail_cleanup(st.error());
    }

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();
    for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
        auto ures = ctx_->create_buffer(
            sizeof(GpuHairSimUBO),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ures) return fail_cleanup(ures.error());
        g.ubo_bufs[s] = *ures;

        auto cres = ctx_->create_buffer(
            static_cast<VkDeviceSize>(kMaxCollidersPerEntity) * sizeof(GpuClothCollider),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!cres) return fail_cleanup(cres.error());
        g.collider_bufs[s] = *cres;
    }

    if (!free_hair_sim_sets_.empty()) {
        g.sim_sets = free_hair_sim_sets_.back();
        free_hair_sim_sets_.pop_back();
    } else {
        for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = desc_pool_;
            dsai.descriptorSetCount = 1u;
            dsai.pSetLayouts = &hair_sim_set_layout_;
            if (vk.allocate_descriptor_sets(dev, &dsai, &g.sim_sets[s]) != VK_SUCCESS) {
                return fail_cleanup(make_error(ErrorCode::VulkanError, "ClothHairRenderer: hair sim_set alloc failed"));
            }
        }
    }

    g.guide_count = sim.guide_strand_count();
    g.points_per_strand = P;
    g.children_per_guide = std::max(comp.child_strands_per_guide, 1u);
    g.spline_subdivisions = std::max(comp.spline_subdivisions, 1u);
    g.config_revision = comp.config_revision;
    g.gpu_state_revision = comp.gpu_state_revision;
    g.gpu_sim_time = sim.sim_time();

    auto [ins_it, _] = hair_entities_.emplace(entity_packed, std::move(g));
    out_gpu = &ins_it->second;
    return {};
}

void ClothHairRenderer::update_cloth_sim_descriptor(GpuClothEntity& g, uint32_t slot, VkBuffer out_vtx_buf) {
    if (g.bound_out_vtx_buf[slot] == out_vtx_buf && out_vtx_buf != VK_NULL_HANDLE) {
        return;
    }
    const VkDescriptorBufferInfo bis[10] = {
        {g.ubo_bufs[slot].buffer, 0u, sizeof(GpuClothSimUBO)},
        {g.particle_buf.buffer, 0u, VK_WHOLE_SIZE},
        {g.vtx_meta_buf.buffer, 0u, VK_WHOLE_SIZE},
        {g.stretch_buf.buffer, 0u, VK_WHOLE_SIZE},
        {g.bend_buf.buffer, 0u, VK_WHOLE_SIZE},
        {g.triangle_buf.buffer, 0u, VK_WHOLE_SIZE},
        {g.vtx_tri_idx_buf.buffer, 0u, VK_WHOLE_SIZE},
        {g.collider_bufs[slot].buffer, 0u, VK_WHOLE_SIZE},
        {g.bone_bufs[slot].buffer, 0u, VK_WHOLE_SIZE},
        {out_vtx_buf, 0u, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet w[10]{};
    for (uint32_t i = 0u; i < 10u; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = g.sim_sets[slot];
        w[i].dstBinding = i;
        w[i].descriptorCount = 1u;
        w[i].descriptorType = (i == 0u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bis[i];
    }
    ctx_->vk().update_descriptor_sets(ctx_->device(), 10u, w, 0u, nullptr);
    g.bound_out_vtx_buf[slot] = out_vtx_buf;
}

void ClothHairRenderer::update_hair_sim_descriptor(GpuHairEntity& g, uint32_t slot, VkBuffer out_ribbon_buf) {
    if (g.bound_ribbon_buf[slot] == out_ribbon_buf && out_ribbon_buf != VK_NULL_HANDLE) {
        return;
    }
    const VkDescriptorBufferInfo bis[4] = {
        {g.ubo_bufs[slot].buffer, 0u, sizeof(GpuHairSimUBO)},
        {g.guide_buf.buffer, 0u, VK_WHOLE_SIZE},
        {g.collider_bufs[slot].buffer, 0u, VK_WHOLE_SIZE},
        {out_ribbon_buf, 0u, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet w[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = g.sim_sets[slot];
        w[i].dstBinding = i;
        w[i].descriptorCount = 1u;
        w[i].descriptorType = (i == 0u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bis[i];
    }
    ctx_->vk().update_descriptor_sets(ctx_->device(), 4u, w, 0u, nullptr);
    g.bound_ribbon_buf[slot] = out_ribbon_buf;
}

Status ClothHairRenderer::prepare_frame(const ecs::World& world,
                                        uint32_t frame_slot,
                                        VkBuffer renderer_vertex_buf,
                                        const ClothHairStepParams& step_params,
                                        const DynamicMeshSliceAllocFn& alloc_cloth_slice) {
    if (!initialized_) {
        return {};
    }

    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    SlotResources& sb = slots_[slot];
    sb.cloth_cpu_copies.clear();
    sb.hair_cpu_copies.clear();
    sb.cloth_gpu_tasks.clear();
    sb.hair_gpu_tasks.clear();
    sb.hair_draws.clear();
    scratch_hair_mats_.clear();

    ++prepare_epoch_;
    gpu_stats_ = ClothHairGpuStats{};

    const float fixed_dt = std::clamp(step_params.fixed_dt, 1e-4f, 0.05f);
    const uint32_t fixed_steps = step_params.fixed_steps;

    // --- 1. Prepare Active Cloth Entities ---
    uint32_t cpu_cloth_staging_verts = 0u;
    struct PendingCpuCloth {
        ecs::Entity entity = ecs::Entity::null();
        const ecs::ClothComponent* comp = nullptr;
        const physics::ClothSim* sim = nullptr;
        SkinnedTargetSlice slice{};
        Mat4 inv_wm{Mat4::identity()};
        uint32_t staging_offset = 0u;
    };
    std::vector<PendingCpuCloth> pending_cpu_cloth;

    world.each<ecs::ClothComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::ClothComponent& cc, const ecs::MeshRendererComponent& mr) {
            if (!cc.enabled || !cc.visible || !mr.visible || mr.mesh_asset_id == 0u) {
                return;
            }
            const physics::ClothSim* sim = physics::get_cloth_sim(cc);
            if (!sim || !sim->is_initialized() || sim->vertex_count() == 0u) {
                return;
            }

            const Mat4 wm = resolve_entity_wm(world, e);
            const Mat4 inv_wm = wm.inverse();
            const uint32_t render_vtx_cnt = sim->render_vertex_count();
            const float max_dim = std::max({cc.width, cc.bottom_width, cc.height, 1.0f});
            const Float4 generous_sphere{0.0f, -cc.height * 0.5f, 0.0f, max_dim * 2.4f};

            auto slice_res = alloc_cloth_slice(e.packed(), mr.mesh_asset_id, render_vtx_cnt, &generous_sphere);
            if (!slice_res) {
                return;
            }

            ++gpu_stats_.active_cloth_entities;
            gpu_stats_.active_cloth_vertices += sim->vertex_count();
            gpu_stats_.active_cloth_triangles += sim->triangle_count();

            if (!cc.use_gpu_compute) {
                pending_cpu_cloth.push_back(PendingCpuCloth{
                    e, &cc, sim, *slice_res, inv_wm, cpu_cloth_staging_verts
                });
                cpu_cloth_staging_verts += render_vtx_cnt;
                return;
            }

            // GPU Compute XPBD path
            GpuClothEntity* gpu_e = nullptr;
            bool just_synced = false;
            if (auto st = sync_cloth_entity(e.packed(), cc, *sim, wm, gpu_e, just_synced); !st || !gpu_e) {
                return;
            }
            gpu_e->last_seen_frame = prepare_epoch_;
            ++gpu_stats_.gpu_cloth_entities;

            // Gather live colliders
            physics::collect_cloth_colliders_for_entity(world, e, cc, step_params.physics_world, scratch_colliders_);
            const uint32_t col_cnt = static_cast<uint32_t>(std::min<size_t>(scratch_colliders_.size(), kMaxCollidersPerEntity));
            scratch_gpu_colliders_.resize(col_cnt);
            for (uint32_t ci = 0u; ci < col_cnt; ++ci) {
                const auto& sc = scratch_colliders_[ci];
                scratch_gpu_colliders_[ci].center_a_radius = Float4{sc.center_a.x, sc.center_a.y, sc.center_a.z, sc.radius};
                scratch_gpu_colliders_[ci].center_b_margin = Float4{sc.center_b.x, sc.center_b.y, sc.center_b.z, sc.margin};
                scratch_gpu_colliders_[ci].normal_offset = Float4{sc.normal.x, sc.normal.y, sc.normal.z, sc.plane_offset};
                scratch_gpu_colliders_[ci].type_friction = Float4{static_cast<float>(sc.type), sc.friction, 0.0f, 0.0f};
            }
            if (col_cnt > 0u) {
                std::memcpy(gpu_e->collider_bufs[slot].alloc.mapped,
                            scratch_gpu_colliders_.data(),
                            col_cnt * sizeof(GpuClothCollider));
            }

            // Gather live skinned bone matrices (or entity transform at slot 0 for non-bone pins)
            scratch_bones_.clear();
            ecs::Entity skel_ent = ecs::Entity::null();
            if (!cc.skeleton_entity_name.empty()) {
                skel_ent = find_entity_named(world, cc.skeleton_entity_name);
            } else if (world.has<ecs::SkinnedMeshComponent>(e)) {
                skel_ent = e;
            } else if (const auto* hc = world.get<ecs::HierarchyComponent>(e);
                       hc && hc->parent.is_valid() && world.has<ecs::SkinnedMeshComponent>(hc->parent)) {
                skel_ent = hc->parent;
            }
            if (!sim->bone_pins().empty() && skel_ent.is_valid() && step_params.bone_lookup) {
                (void)step_params.bone_lookup(skel_ent, scratch_bones_);
            }
            if (scratch_bones_.empty()) {
                scratch_bones_.push_back(wm);
            }
            const uint32_t bone_cnt = static_cast<uint32_t>(std::min<size_t>(scratch_bones_.size(), 256u));
            if (bone_cnt > gpu_e->bone_caps[slot]) {
                ctx_->vk().device_wait_idle(ctx_->device());
                const uint32_t new_cap = std::max(bone_cnt, gpu_e->bone_caps[slot] * 2u);
                if (auto bres = ctx_->create_buffer(
                        static_cast<VkDeviceSize>(new_cap) * sizeof(Mat4),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                    ctx_->destroy_buffer(gpu_e->bone_bufs[slot]);
                    gpu_e->bone_bufs[slot] = *bres;
                    gpu_e->bone_caps[slot] = new_cap;
                    gpu_e->bound_out_vtx_buf[slot] = VK_NULL_HANDLE;
                }
            }
            if (bone_cnt > 0u && bone_cnt <= gpu_e->bone_caps[slot]) {
                std::memcpy(gpu_e->bone_bufs[slot].alloc.mapped,
                            scratch_bones_.data(),
                            bone_cnt * sizeof(Mat4));
            }

            const uint32_t substeps_per_tick = std::clamp(cc.substeps, 1u, 16u);
            // Avoid double-stepping on initial upload if CPU ClothSim already advanced this tick
            const uint32_t effective_steps = (just_synced && sim->step_count() > 0u) ? 0u : fixed_steps;
            const uint32_t total_substeps = effective_steps * substeps_per_tick;
            const float h = fixed_dt / static_cast<float>(substeps_per_tick);
            const float damp = std::exp(-std::max(cc.damping, 0.0f) * h * 60.0f);
            const Vec3 grav = step_params.world_gravity * cc.gravity_scale;

            GpuClothSimUBO ubo{};
            ubo.inv_entity_world = inv_wm;
            ubo.gravity_dt = Float4{grav.x, grav.y, grav.z, h};
            ubo.wind_turb = Float4{cc.wind_velocity.x, cc.wind_velocity.y, cc.wind_velocity.z, cc.wind_turbulence};
            ubo.aero_params = Float4{cc.drag_coeff, cc.lift_coeff, damp, gpu_e->gpu_sim_time};
            ubo.cloth_params = Float4{cc.friction, cc.half_thickness, cc.self_collision_thickness, cc.tear_strain_threshold};
            ubo.counts0[0] = gpu_e->vertex_count;
            ubo.counts0[1] = gpu_e->triangle_count;
            ubo.counts0[2] = col_cnt;
            ubo.counts0[3] = gpu_e->stretch_count;
            ubo.counts1[0] = slice_res->vertex_offset;
            ubo.counts1[1] = gpu_e->bend_count;
            ubo.counts1[2] = bone_cnt;
            ubo.counts1[3] = (cc.enable_tearing ? 1u : 0u) | (cc.enable_self_collision ? 2u : 0u);
            std::memcpy(gpu_e->ubo_bufs[slot].alloc.mapped, &ubo, sizeof(ubo));

            update_cloth_sim_descriptor(*gpu_e, slot, renderer_vertex_buf);

            ClothDispatchTask task{};
            task.entity_packed = e.packed();
            task.total_substeps = total_substeps;
            task.solver_iterations = std::clamp(cc.solver_iterations, 1u, 16u);
            task.substep_dt = h;
            task.sim_time_start = gpu_e->gpu_sim_time;
            task.enable_self_collision = cc.enable_self_collision;
            task.enable_tearing = cc.enable_tearing;
            gpu_e->gpu_sim_time += static_cast<float>(total_substeps) * h;
            sb.cloth_gpu_tasks.push_back(task);
        });

    if (cpu_cloth_staging_verts > 0u) {
        if (auto st = ensure_slot_cpu_cloth_staging(slot, cpu_cloth_staging_verts); !st) {
            return st;
        }
        auto* dst_base = static_cast<assets::PackedVertex*>(sb.cpu_cloth_staging_buf.alloc.mapped);
        for (const PendingCpuCloth& item : pending_cpu_cloth) {
            const uint32_t rv = item.sim->render_vertex_count();
            item.sim->pack_render_vertices(
                std::span<assets::PackedVertex>(dst_base + item.staging_offset, rv),
                item.inv_wm);
            sb.cloth_cpu_copies.push_back(BufferCopyTask{
                sb.cpu_cloth_staging_buf.buffer,
                renderer_vertex_buf,
                static_cast<VkDeviceSize>(item.staging_offset) * sizeof(assets::PackedVertex),
                item.slice.byte_offset,
                static_cast<VkDeviceSize>(rv) * sizeof(assets::PackedVertex)
            });
        }
    }

    // --- 2. Prepare Active Hair Entities ---
    uint32_t total_ribbon_verts = 0u;
    uint32_t total_cpu_hair_verts = 0u;
    struct PendingHairEntity {
        ecs::Entity entity = ecs::Entity::null();
        const ecs::HairComponent* comp = nullptr;
        const physics::HairSim* sim = nullptr;
        uint32_t ribbon_offset = 0u;
        uint32_t cpu_staging_offset = 0u;
        uint32_t mat_idx = 0u;
    };
    std::vector<PendingHairEntity> pending_hair;

    world.each<ecs::HairComponent>(
        [&](ecs::Entity e, const ecs::HairComponent& hc) {
            if (!hc.enabled || !hc.visible) {
                return;
            }
            const physics::HairSim* sim = physics::get_hair_sim(hc);
            if (!sim || !sim->is_initialized() || sim->total_ribbon_vertices() == 0u) {
                return;
            }

            const uint32_t mat_idx = static_cast<uint32_t>(scratch_hair_mats_.size());
            GpuHairMaterial gmat{};
            gmat.root_color_roughness = Float4{hc.root_color.x, hc.root_color.y, hc.root_color.z, hc.roughness};
            gmat.tip_color_az_roughness = Float4{hc.tip_color.x, hc.tip_color.y, hc.tip_color.z, hc.azimuthal_roughness};
            gmat.spec_params = Float4{
                hc.shift_deg * (std::numbers::pi_v<float> / 180.0f),
                hc.specular_intensity,
                hc.secondary_specular_intensity,
                hc.transmission_intensity
            };
            gmat.ao_params = Float4{hc.root_ao, 0.0f, 0.0f, 0.0f};
            scratch_hair_mats_.push_back(gmat);

            const uint32_t rverts = sim->total_ribbon_vertices();
            PendingHairEntity pe{};
            pe.entity = e;
            pe.comp = &hc;
            pe.sim = sim;
            pe.ribbon_offset = total_ribbon_verts;
            pe.mat_idx = mat_idx;
            if (!hc.use_gpu_compute) {
                pe.cpu_staging_offset = total_cpu_hair_verts;
                total_cpu_hair_verts += rverts;
            }
            pending_hair.push_back(pe);
            total_ribbon_verts += rverts;

            ++gpu_stats_.active_hair_entities;
            gpu_stats_.active_hair_guide_strands += sim->guide_strand_count();
            gpu_stats_.active_hair_child_strands += sim->total_child_strands();
            gpu_stats_.active_hair_ribbon_vertices += rverts;
        });

    if (!pending_hair.empty()) {
        if (auto st = ensure_slot_hair_buffers(slot, total_ribbon_verts,
                                               static_cast<uint32_t>(scratch_hair_mats_.size())); !st) {
            return st;
        }
        std::memcpy(sb.hair_mat_buf.alloc.mapped,
                    scratch_hair_mats_.data(),
                    scratch_hair_mats_.size() * sizeof(GpuHairMaterial));

        if (total_cpu_hair_verts > 0u) {
            if (auto st = ensure_slot_cpu_hair_staging(slot, total_cpu_hair_verts); !st) {
                return st;
            }
        }

        for (const PendingHairEntity& pe : pending_hair) {
            const ecs::HairComponent& hc = *pe.comp;
            const physics::HairSim& sim = *pe.sim;

            sb.hair_draws.push_back(HairDrawBatch{
                pe.ribbon_offset,
                sim.interpolated_points_per_strand(),
                pe.mat_idx,
                sim.total_child_strands(),
                hc.cast_shadows
            });

            if (!hc.use_gpu_compute) {
                auto* dst_base = static_cast<physics::HairRibbonVertex*>(sb.cpu_hair_staging_buf.alloc.mapped);
                const uint32_t rv = sim.total_ribbon_vertices();
                sim.interpolate_child_strands(
                    std::span<physics::HairRibbonVertex>(dst_base + pe.cpu_staging_offset, rv));
                sb.hair_cpu_copies.push_back(BufferCopyTask{
                    sb.cpu_hair_staging_buf.buffer,
                    sb.hair_ribbon_buf.buffer,
                    static_cast<VkDeviceSize>(pe.cpu_staging_offset) * sizeof(physics::HairRibbonVertex),
                    static_cast<VkDeviceSize>(pe.ribbon_offset) * sizeof(physics::HairRibbonVertex),
                    static_cast<VkDeviceSize>(rv) * sizeof(physics::HairRibbonVertex)
                });
                continue;
            }

            GpuHairEntity* gpu_h = nullptr;
            bool just_synced_h = false;
            if (auto st = sync_hair_entity(pe.entity.packed(), hc, sim, gpu_h, just_synced_h); !st || !gpu_h) {
                continue;
            }
            gpu_h->last_seen_frame = prepare_epoch_;
            ++gpu_stats_.gpu_hair_entities;

            const Mat4 scalp_wm = physics::resolve_hair_scalp_matrix(
                world, pe.entity, hc, step_params.bone_lookup, step_params.bone_index_lookup);
            physics::collect_hair_colliders_for_entity(world, pe.entity, hc, scalp_wm, scratch_colliders_);
            const uint32_t col_cnt = static_cast<uint32_t>(std::min<size_t>(scratch_colliders_.size(), kMaxCollidersPerEntity));
            scratch_gpu_colliders_.resize(col_cnt);
            for (uint32_t ci = 0u; ci < col_cnt; ++ci) {
                const auto& sc = scratch_colliders_[ci];
                scratch_gpu_colliders_[ci].center_a_radius = Float4{sc.center_a.x, sc.center_a.y, sc.center_a.z, sc.radius};
                scratch_gpu_colliders_[ci].center_b_margin = Float4{sc.center_b.x, sc.center_b.y, sc.center_b.z, sc.margin};
                scratch_gpu_colliders_[ci].normal_offset = Float4{sc.normal.x, sc.normal.y, sc.normal.z, sc.plane_offset};
                scratch_gpu_colliders_[ci].type_friction = Float4{static_cast<float>(sc.type), sc.friction, 0.0f, 0.0f};
            }
            if (col_cnt > 0u) {
                std::memcpy(gpu_h->collider_bufs[slot].alloc.mapped,
                            scratch_gpu_colliders_.data(),
                            col_cnt * sizeof(GpuClothCollider));
            }

            const uint32_t substeps_per_tick = std::clamp(hc.substeps, 1u, 16u);
            const uint32_t effective_steps = (just_synced_h && sim.step_count() > 0u) ? 0u : fixed_steps;
            const uint32_t total_substeps = effective_steps * substeps_per_tick;
            const float h = fixed_dt / static_cast<float>(substeps_per_tick);
            const float damp = std::exp(-std::max(hc.damping, 0.0f) * h * 60.0f);
            const Vec3 grav = step_params.world_gravity * hc.gravity_scale;

            GpuHairSimUBO ubo{};
            ubo.scalp_world_matrix = scalp_wm;
            ubo.gravity_dt = Float4{grav.x, grav.y, grav.z, h};
            ubo.wind_turb = Float4{hc.wind_velocity.x, hc.wind_velocity.y, hc.wind_velocity.z, hc.wind_turbulence};
            ubo.xpbd_params = Float4{hc.stretch_compliance, hc.bend_compliance, hc.lra_max_stretch, damp};
            ubo.strand_params = Float4{hc.friction, hc.root_width, hc.tip_width, gpu_h->gpu_sim_time};
            ubo.child_params = Float4{hc.clump_radius, hc.frizz_amplitude, 0.0f, 0.0f};
            ubo.counts0[0] = gpu_h->guide_count;
            ubo.counts0[1] = gpu_h->points_per_strand;
            ubo.counts0[2] = gpu_h->children_per_guide;
            ubo.counts0[3] = gpu_h->spline_subdivisions;
            ubo.counts1[0] = col_cnt;
            ubo.counts1[1] = hc.seed;
            ubo.counts1[2] = pe.ribbon_offset;
            ubo.counts1[3] = total_substeps;
            std::memcpy(gpu_h->ubo_bufs[slot].alloc.mapped, &ubo, sizeof(ubo));

            update_hair_sim_descriptor(*gpu_h, slot, sb.hair_ribbon_buf.buffer);

            HairDispatchTask htask{};
            htask.entity_packed = pe.entity.packed();
            htask.total_substeps = total_substeps;
            htask.solver_iterations = std::clamp(hc.solver_iterations, 1u, 16u);
            gpu_h->gpu_sim_time += static_cast<float>(total_substeps) * h;
            sb.hair_gpu_tasks.push_back(htask);
        }
    }

    // Prune destroyed or disabled GPU cloth/hair entities once all in-flight frames referencing them
    // have retired (strictly fence-safe without requiring vkDeviceWaitIdle; returns sim_sets to freelist).
    for (auto it = cloth_entities_.begin(); it != cloth_entities_.end(); ) {
        if (it->second.last_seen_frame + kMaxFramesInFlight < prepare_epoch_) {
            destroy_cloth_entity(it->second);
            it = cloth_entities_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = hair_entities_.begin(); it != hair_entities_.end(); ) {
        if (it->second.last_seen_frame + kMaxFramesInFlight < prepare_epoch_) {
            destroy_hair_entity(it->second);
            it = hair_entities_.erase(it);
        } else {
            ++it;
        }
    }

    gpu_stats_.cached_cloth_entities = static_cast<uint32_t>(cloth_entities_.size());
    gpu_stats_.cached_hair_entities = static_cast<uint32_t>(hair_entities_.size());
    return {};
}

bool ClothHairRenderer::record_compute(VkCommandBuffer cmd,
                                       uint32_t frame_slot,
                                       VkBuffer renderer_vertex_buf,
                                       VkQueryPool timestamp_pool,
                                       uint32_t ts_begin,
                                       uint32_t ts_end,
                                       bool had_prior_skinning_writes,
                                       bool* out_wrote_timestamps) {
    if (out_wrote_timestamps) *out_wrote_timestamps = false;
    if (!initialized_) {
        return false;
    }

    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const SlotResources& sb = slots_[slot];
    const bool has_work = !sb.cloth_cpu_copies.empty() || !sb.cloth_gpu_tasks.empty() ||
                          !sb.hair_cpu_copies.empty() || !sb.hair_gpu_tasks.empty();
    if (!has_work) {
        return false;
    }

    const auto& vk = ctx_->vk();
    if (timestamp_pool != VK_NULL_HANDLE) {
        vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamp_pool, ts_begin);
    }

    // If skinning_cb_ already wrote to renderer_vertex_buf in this command buffer, insert a WAW barrier
    // before cloth writes to renderer_vertex_buf (prevents Vulkan Sync Validation WAW hazard).
    const bool will_write_vtx = !sb.cloth_cpu_copies.empty() || !sb.cloth_gpu_tasks.empty();
    if (had_prior_skinning_writes && will_write_vtx && renderer_vertex_buf != VK_NULL_HANDLE) {
        VkBufferMemoryBarrier2 bmb{};
        bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bmb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bmb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.buffer = renderer_vertex_buf;
        bmb.offset = 0u;
        bmb.size = VK_WHOLE_SIZE;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &bmb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 1. Record CPU-fallback staging copies first (cloth -> vertex_buf_, hair -> hair_ribbon_buf)
    for (const BufferCopyTask& cpy : sb.cloth_cpu_copies) {
        VkBufferCopy region{cpy.src_offset, cpy.dst_offset, cpy.size};
        vk.cmd_copy_buffer(cmd, cpy.src, cpy.dst, 1u, &region);
    }
    for (const BufferCopyTask& cpy : sb.hair_cpu_copies) {
        VkBufferCopy region{cpy.src_offset, cpy.dst_offset, cpy.size};
        vk.cmd_copy_buffer(cmd, cpy.src, cpy.dst, 1u, &region);
    }

    // If both CPU cloth copies and GPU cloth dispatches write to renderer_vertex_buf, separate COPY -> COMPUTE
    if (!sb.cloth_cpu_copies.empty() && !sb.cloth_gpu_tasks.empty() && renderer_vertex_buf != VK_NULL_HANDLE) {
        VkBufferMemoryBarrier2 bmb{};
        bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        bmb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bmb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bmb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.buffer = renderer_vertex_buf;
        bmb.offset = 0u;
        bmb.size = VK_WHOLE_SIZE;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &bmb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }
    if (!sb.hair_cpu_copies.empty() && !sb.hair_gpu_tasks.empty() && sb.hair_ribbon_buf.buffer != VK_NULL_HANDLE) {
        VkBufferMemoryBarrier2 bmb{};
        bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        bmb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bmb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bmb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.buffer = sb.hair_ribbon_buf.buffer;
        bmb.offset = 0u;
        bmb.size = VK_WHOLE_SIZE;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &bmb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    // 2. Record GPU Compute XPBD Cloth Dispatches (lockstep batched across all active cloths
    //    so disjoint entities execute concurrently and share one compute barrier per color/phase)
    if (!sb.cloth_gpu_tasks.empty()) {
        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cloth_sim_pipeline_);

        struct ActiveClothRun {
            const ClothDispatchTask* task = nullptr;
            const GpuClothEntity* gpu = nullptr;
            uint32_t vtx_groups = 0u;
            uint32_t c_groups = 0u;
            float cur_t = 0.0f;
        };
        std::vector<ActiveClothRun> runs;
        runs.reserve(sb.cloth_gpu_tasks.size());
        uint32_t max_substeps = 0u;
        for (const ClothDispatchTask& task : sb.cloth_gpu_tasks) {
            auto it = cloth_entities_.find(task.entity_packed);
            if (it == cloth_entities_.end()) continue;
            const GpuClothEntity& g = it->second;
            const uint32_t vg = (g.vertex_count + 63u) / 64u;
            const uint32_t cg = (std::max(g.stretch_count, g.bend_count) + 63u) / 64u;
            runs.push_back(ActiveClothRun{&task, &g, vg, cg, task.sim_time_start});
            max_substeps = std::max(max_substeps, task.total_substeps);
        }

        auto emit_global_compute_barrier = [&]() {
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers = &mb;
            vk.cmd_pipeline_barrier2(cmd, &dep);
        };

        if (!runs.empty()) {
            // Cross-frame cache visibility barrier on all persistent cloth buffers
            emit_global_compute_barrier();

            for (uint32_t sub = 0u; sub < max_substeps; ++sub) {
                uint32_t max_iters = 0u;
                bool any_sub = false;
                for (ActiveClothRun& r : runs) {
                    if (sub >= r.task->total_substeps) continue;
                    any_sub = true;
                    r.cur_t += r.task->substep_dt;
                    max_iters = std::max(max_iters, r.task->solver_iterations);

                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                cloth_sim_pipe_layout_, 0u, 1u, &r.gpu->sim_sets[slot], 0u, nullptr);
                    ClothPushConstants pc0{0u, 0u, 0u, r.cur_t};
                    vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc0), &pc0);
                    vk.cmd_dispatch(cmd, r.vtx_groups, 1u, 1u);

                    if (r.c_groups > 0u) {
                        ClothPushConstants pc1{1u, 0u, 0u, r.cur_t};
                        vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc1), &pc1);
                        vk.cmd_dispatch(cmd, r.c_groups, 1u, 1u);
                    }
                }
                if (!any_sub) continue;
                emit_global_compute_barrier();

                for (uint32_t iter = 0u; iter < max_iters; ++iter) {
                    size_t max_sb = 0u;
                    size_t max_bb = 0u;
                    for (const ActiveClothRun& r : runs) {
                        if (sub < r.task->total_substeps && iter < r.task->solver_iterations) {
                            max_sb = std::max(max_sb, r.gpu->stretch_batches.size());
                            max_bb = std::max(max_bb, r.gpu->bend_batches.size());
                        }
                    }
                    for (size_t bi = 0u; bi < max_sb; ++bi) {
                        bool dispatched = false;
                        for (const ActiveClothRun& r : runs) {
                            if (sub >= r.task->total_substeps || iter >= r.task->solver_iterations) continue;
                            if (bi >= r.gpu->stretch_batches.size()) continue;
                            const auto& batch = r.gpu->stretch_batches[bi];
                            if (batch.count == 0u) continue;
                            vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                        cloth_sim_pipe_layout_, 0u, 1u, &r.gpu->sim_sets[slot], 0u, nullptr);
                            ClothPushConstants pc2{2u, batch.offset, batch.count, r.cur_t};
                            vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc2), &pc2);
                            vk.cmd_dispatch(cmd, (batch.count + 63u) / 64u, 1u, 1u);
                            dispatched = true;
                        }
                        if (dispatched) emit_global_compute_barrier();
                    }
                    for (size_t bi = 0u; bi < max_bb; ++bi) {
                        bool dispatched = false;
                        for (const ActiveClothRun& r : runs) {
                            if (sub >= r.task->total_substeps || iter >= r.task->solver_iterations) continue;
                            if (bi >= r.gpu->bend_batches.size()) continue;
                            const auto& batch = r.gpu->bend_batches[bi];
                            if (batch.count == 0u) continue;
                            vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                        cloth_sim_pipe_layout_, 0u, 1u, &r.gpu->sim_sets[slot], 0u, nullptr);
                            ClothPushConstants pc3{3u, batch.offset, batch.count, r.cur_t};
                            vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc3), &pc3);
                            vk.cmd_dispatch(cmd, (batch.count + 63u) / 64u, 1u, 1u);
                            dispatched = true;
                        }
                        if (dispatched) emit_global_compute_barrier();
                    }
                    bool disp4 = false;
                    for (const ActiveClothRun& r : runs) {
                        if (sub >= r.task->total_substeps || iter >= r.task->solver_iterations) continue;
                        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                    cloth_sim_pipe_layout_, 0u, 1u, &r.gpu->sim_sets[slot], 0u, nullptr);
                        ClothPushConstants pc4{4u, 0u, 0u, r.cur_t};
                        vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc4), &pc4);
                        vk.cmd_dispatch(cmd, r.vtx_groups, 1u, 1u);
                        disp4 = true;
                    }
                    if (disp4) emit_global_compute_barrier();
                }

                // Phase 7 + Phase 8: GPU Shared-Memory Tiled Self-Collision + Collider/Pin Re-projection
                bool disp_sc = false;
                for (const ActiveClothRun& r : runs) {
                    if (sub >= r.task->total_substeps || !r.task->enable_self_collision) continue;
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                cloth_sim_pipe_layout_, 0u, 1u, &r.gpu->sim_sets[slot], 0u, nullptr);
                    ClothPushConstants pc7{7u, 0u, 0u, r.cur_t};
                    vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc7), &pc7);
                    vk.cmd_dispatch(cmd, r.vtx_groups, 1u, 1u);
                    disp_sc = true;
                }
                if (disp_sc) {
                    emit_global_compute_barrier();
                    for (const ActiveClothRun& r : runs) {
                        if (sub >= r.task->total_substeps || !r.task->enable_self_collision) continue;
                        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                    cloth_sim_pipe_layout_, 0u, 1u, &r.gpu->sim_sets[slot], 0u, nullptr);
                        ClothPushConstants pc8{8u, 0u, 0u, r.cur_t};
                        vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc8), &pc8);
                        vk.cmd_dispatch(cmd, r.vtx_groups, 1u, 1u);
                    }
                    emit_global_compute_barrier();
                }

                // Phase 9 + Phase 10: Optional Stress-Based Tearing Evaluation
                bool disp_tear = false;
                for (const ActiveClothRun& r : runs) {
                    if (sub >= r.task->total_substeps || !r.task->enable_tearing || r.gpu->stretch_count == 0u) continue;
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                cloth_sim_pipe_layout_, 0u, 1u, &r.gpu->sim_sets[slot], 0u, nullptr);
                    ClothPushConstants pc9{9u, 0u, 0u, r.cur_t};
                    vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc9), &pc9);
                    vk.cmd_dispatch(cmd, (r.gpu->stretch_count + 63u) / 64u, 1u, 1u);
                    disp_tear = true;
                }
                if (disp_tear) {
                    emit_global_compute_barrier();
                    bool disp_tb = false;
                    for (const ActiveClothRun& r : runs) {
                        if (sub >= r.task->total_substeps || !r.task->enable_tearing || r.gpu->bend_count == 0u) continue;
                        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                    cloth_sim_pipe_layout_, 0u, 1u, &r.gpu->sim_sets[slot], 0u, nullptr);
                        ClothPushConstants pc10{10u, 0u, 0u, r.cur_t};
                        vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc10), &pc10);
                        vk.cmd_dispatch(cmd, (r.gpu->bend_count + 63u) / 64u, 1u, 1u);
                        disp_tb = true;
                    }
                    if (disp_tb) emit_global_compute_barrier();
                }

                // Phase 5: Velocity Update
                for (const ActiveClothRun& r : runs) {
                    if (sub >= r.task->total_substeps) continue;
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                cloth_sim_pipe_layout_, 0u, 1u, &r.gpu->sim_sets[slot], 0u, nullptr);
                    ClothPushConstants pc5{5u, 0u, 0u, r.cur_t};
                    vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc5), &pc5);
                    vk.cmd_dispatch(cmd, r.vtx_groups, 1u, 1u);
                }
                emit_global_compute_barrier();
            }

            // Phase 6 (shared 2N verts) or Phase 11 (per-triangle 6T verts for live tearing)
            for (const ActiveClothRun& r : runs) {
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            cloth_sim_pipe_layout_, 0u, 1u, &r.gpu->sim_sets[slot], 0u, nullptr);
                if (r.task->enable_tearing) {
                    ClothPushConstants pc11{11u, 0u, 0u, r.cur_t};
                    vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc11), &pc11);
                    vk.cmd_dispatch(cmd, (r.gpu->triangle_count + 63u) / 64u, 1u, 1u);
                } else {
                    ClothPushConstants pc6{6u, 0u, 0u, r.cur_t};
                    vk.cmd_push_constants(cmd, cloth_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc6), &pc6);
                    vk.cmd_dispatch(cmd, r.vtx_groups, 1u, 1u);
                }
            }
        }
    }

    // 3. Record GPU Compute XPBD Hair Guide Simulation + Catmull-Rom Child Interpolation
    if (!sb.hair_gpu_tasks.empty()) {
        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hair_sim_pipeline_);
        for (const HairDispatchTask& htask : sb.hair_gpu_tasks) {
            auto it = hair_entities_.find(htask.entity_packed);
            if (it == hair_entities_.end()) continue;
            const GpuHairEntity& g = it->second;

            vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        hair_sim_pipe_layout_, 0u, 1u, &g.sim_sets[slot], 0u, nullptr);

            // Cross-frame cache visibility barrier on persistent guide buffer
            emit_compute_rw_barrier(vk, cmd, g.guide_buf.buffer);

            // Phase 0: Guide-strand XPBD simulation (also updates prev_frame_arc even if substeps == 0)
            HairPushConstants hpc0{0u, htask.total_substeps, htask.solver_iterations, 0u};
            vk.cmd_push_constants(cmd, hair_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(hpc0), &hpc0);
            vk.cmd_dispatch(cmd, (g.guide_count + 63u) / 64u, 1u, 1u);

            emit_compute_rw_barrier(vk, cmd, g.guide_buf.buffer);

            // Phase 1: Catmull-Rom child-strand spline interpolation into slots_[slot].hair_ribbon_buf
            const uint32_t total_children = g.guide_count * g.children_per_guide;
            HairPushConstants hpc1{1u, 0u, 0u, 0u};
            vk.cmd_push_constants(cmd, hair_sim_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(hpc1), &hpc1);
            vk.cmd_dispatch(cmd, (total_children + 63u) / 64u, 1u, 1u);
        }
    }

    // 4. Barrier on slots_[slot].hair_ribbon_buf so hair_shadow.vert & hair_strand.vert read safely
    if ((!sb.hair_cpu_copies.empty() || !sb.hair_gpu_tasks.empty()) && sb.hair_ribbon_buf.buffer != VK_NULL_HANDLE) {
        VkBufferMemoryBarrier2 hb{};
        hb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        hb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
        hb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        hb.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
        hb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        hb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hb.buffer = sb.hair_ribbon_buf.buffer;
        hb.offset = 0u;
        hb.size = VK_WHOLE_SIZE;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &hb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    if (timestamp_pool != VK_NULL_HANDLE) {
        vk.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                               timestamp_pool, ts_end);
        if (out_wrote_timestamps) *out_wrote_timestamps = true;
    }
    return will_write_vtx;
}

void ClothHairRenderer::record_hair_draws(VkCommandBuffer cmd,
                                          uint32_t frame_slot,
                                          VkDescriptorSet pbr_nextgen_set,
                                          bool nextgen_pbr,
                                          uint32_t target_width,
                                          uint32_t target_height) {
    if (!initialized_) return;
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const SlotResources& sb = slots_[slot];
    if (sb.hair_draws.empty() || sb.hair_draw_set == VK_NULL_HANDLE) return;

    VkPipeline pipe = nextgen_pbr ? hair_draw_nextgen_pipeline_ : hair_draw_base_pipeline_;
    if (pipe == VK_NULL_HANDLE) return;

    const auto& vk = ctx_->vk();
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkViewport vp{0.0f, 0.0f, static_cast<float>(target_width), static_cast<float>(target_height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {target_width, target_height}};
    vk.cmd_set_viewport(cmd, 0u, 1u, &vp);
    vk.cmd_set_scissor(cmd, 0u, 1u, &sc);

    const VkDescriptorSet sets[2] = {pbr_nextgen_set, sb.hair_draw_set};
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                hair_draw_pipe_layout_, 0u, 2u, sets, 0u, nullptr);

    for (const HairDrawBatch& b : sb.hair_draws) {
        if (b.strand_count == 0u || b.points_per_strand < 2u) continue;
        const HairDrawPushConstants pc{b.base_vertex_offset, b.points_per_strand, b.material_idx, b.strand_count};
        vk.cmd_push_constants(cmd, hair_draw_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(pc), &pc);
        const uint32_t vtx_count = b.strand_count * (b.points_per_strand - 1u) * 6u;
        vk.cmd_draw(cmd, vtx_count, 1u, 0u, 0u);
    }
}

void ClothHairRenderer::record_hair_shadow_draws(VkCommandBuffer cmd,
                                                 uint32_t frame_slot,
                                                 const Mat4& light_vp,
                                                 uint32_t target_width,
                                                 uint32_t target_height,
                                                 int32_t viewport_x,
                                                 int32_t viewport_y) {
    if (!initialized_ || hair_shadow_pipeline_ == VK_NULL_HANDLE) return;
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const SlotResources& sb = slots_[slot];
    if (sb.hair_draws.empty() || sb.hair_draw_set == VK_NULL_HANDLE) return;

    bool any_cast = false;
    for (const HairDrawBatch& b : sb.hair_draws) {
        if (b.cast_shadows && b.strand_count > 0u && b.points_per_strand >= 2u) {
            any_cast = true;
            break;
        }
    }
    if (!any_cast) return;

    const auto& vk = ctx_->vk();
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, hair_shadow_pipeline_);
    VkViewport vp{static_cast<float>(viewport_x), static_cast<float>(viewport_y),
                  static_cast<float>(target_width), static_cast<float>(target_height), 0.0f, 1.0f};
    VkRect2D sc{{viewport_x, viewport_y}, {target_width, target_height}};
    vk.cmd_set_viewport(cmd, 0u, 1u, &vp);
    vk.cmd_set_scissor(cmd, 0u, 1u, &sc);
    vk.cmd_set_depth_bias(cmd, 1.25f, 0.0f, 1.75f);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                hair_shadow_pipe_layout_, 0u, 1u, &sb.hair_draw_set, 0u, nullptr);

    for (const HairDrawBatch& b : sb.hair_draws) {
        if (!b.cast_shadows || b.strand_count == 0u || b.points_per_strand < 2u) continue;
        const HairShadowPushConstants pc{light_vp, b.base_vertex_offset, b.points_per_strand, b.strand_count, 0u};
        vk.cmd_push_constants(cmd, hair_shadow_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(pc), &pc);
        const uint32_t vtx_count = b.strand_count * (b.points_per_strand - 1u) * 6u;
        vk.cmd_draw(cmd, vtx_count, 1u, 0u, 0u);
    }
}

Status ClothHairRenderer::readback_cloth_positions(ecs::Entity entity,
                                                   std::vector<Float3>& out_world_positions) {
    out_world_positions.clear();
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "ClothHairRenderer not initialized"));
    }
    auto it = cloth_entities_.find(entity.packed());
    if (it == cloth_entities_.end() || it->second.vertex_count == 0u) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Cloth entity not present on GPU"));
    }
    const GpuClothEntity& g = it->second;
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(g.vertex_count) * sizeof(GpuClothParticle);
    ctx_->vk().device_wait_idle(ctx_->device());

    auto stg = ctx_->create_buffer(
        bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stg) return std::unexpected(stg.error());

    Status st = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        VkBufferCopy cpy{0u, 0u, bytes};
        ctx_->vk().cmd_copy_buffer(cmd, g.particle_buf.buffer, stg->buffer, 1u, &cpy);
    });
    if (st) {
        const auto* pts = static_cast<const GpuClothParticle*>(stg->alloc.mapped);
        out_world_positions.resize(g.vertex_count);
        for (uint32_t i = 0u; i < g.vertex_count; ++i) {
            out_world_positions[i] = Float3{pts[i].pos_inv_mass.x, pts[i].pos_inv_mass.y, pts[i].pos_inv_mass.z};
        }
    }
    ctx_->destroy_buffer(*stg);
    return st;
}

Status ClothHairRenderer::readback_hair_guide_positions(ecs::Entity entity,
                                                        std::vector<Float3>& out_world_positions) {
    out_world_positions.clear();
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "ClothHairRenderer not initialized"));
    }
    auto it = hair_entities_.find(entity.packed());
    if (it == hair_entities_.end() || it->second.guide_count == 0u) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Hair entity not present on GPU"));
    }
    const GpuHairEntity& g = it->second;
    const uint32_t total = g.guide_count * g.points_per_strand;
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(total) * sizeof(GpuHairGuidePoint);
    ctx_->vk().device_wait_idle(ctx_->device());

    auto stg = ctx_->create_buffer(
        bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stg) return std::unexpected(stg.error());

    Status st = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        VkBufferCopy cpy{0u, 0u, bytes};
        ctx_->vk().cmd_copy_buffer(cmd, g.guide_buf.buffer, stg->buffer, 1u, &cpy);
    });
    if (st) {
        const auto* pts = static_cast<const GpuHairGuidePoint*>(stg->alloc.mapped);
        out_world_positions.resize(total);
        for (uint32_t i = 0u; i < total; ++i) {
            out_world_positions[i] = Float3{pts[i].pos_seg.x, pts[i].pos_seg.y, pts[i].pos_seg.z};
        }
    }
    ctx_->destroy_buffer(*stg);
    return st;
}

void ClothHairRenderer::destroy_cloth_entity(GpuClothEntity& g) noexcept {
    if (!ctx_) return;
    ctx_->destroy_buffer(g.particle_buf);
    ctx_->destroy_buffer(g.vtx_meta_buf);
    ctx_->destroy_buffer(g.stretch_buf);
    ctx_->destroy_buffer(g.bend_buf);
    ctx_->destroy_buffer(g.triangle_buf);
    ctx_->destroy_buffer(g.vtx_tri_idx_buf);
    bool all_valid = true;
    for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
        ctx_->destroy_buffer(g.ubo_bufs[s]);
        ctx_->destroy_buffer(g.collider_bufs[s]);
        ctx_->destroy_buffer(g.bone_bufs[s]);
        if (g.sim_sets[s] == VK_NULL_HANDLE) all_valid = false;
    }
    if (all_valid && desc_pool_ != VK_NULL_HANDLE) {
        free_cloth_sim_sets_.push_back(g.sim_sets);
    }
    g.sim_sets.fill(VK_NULL_HANDLE);
}

void ClothHairRenderer::destroy_hair_entity(GpuHairEntity& g) noexcept {
    if (!ctx_) return;
    ctx_->destroy_buffer(g.guide_buf);
    bool all_valid = true;
    for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
        ctx_->destroy_buffer(g.ubo_bufs[s]);
        ctx_->destroy_buffer(g.collider_bufs[s]);
        if (g.sim_sets[s] == VK_NULL_HANDLE) all_valid = false;
    }
    if (all_valid && desc_pool_ != VK_NULL_HANDLE) {
        free_hair_sim_sets_.push_back(g.sim_sets);
    }
    g.sim_sets.fill(VK_NULL_HANDLE);
}

void ClothHairRenderer::destroy_slot(SlotResources& s) noexcept {
    if (!ctx_) return;
    ctx_->destroy_buffer(s.hair_ribbon_buf);
    ctx_->destroy_buffer(s.hair_mat_buf);
    ctx_->destroy_buffer(s.cpu_cloth_staging_buf);
    ctx_->destroy_buffer(s.cpu_hair_staging_buf);
    s.hair_ribbon_cap = 0u;
    s.hair_mat_cap = 0u;
    s.cpu_cloth_staging_cap = 0u;
    s.cpu_hair_staging_cap = 0u;
    s.hair_draw_set = VK_NULL_HANDLE;
    s.cloth_cpu_copies.clear();
    s.hair_cpu_copies.clear();
    s.cloth_gpu_tasks.clear();
    s.hair_gpu_tasks.clear();
    s.hair_draws.clear();
}

void ClothHairRenderer::reset_simulations() noexcept {
    if (!initialized_ || !ctx_) return;
    if (ctx_->is_initialized() && ctx_->vk().device_wait_idle) {
        ctx_->vk().device_wait_idle(ctx_->device());
    }
    for (auto& [_, g] : cloth_entities_) {
        destroy_cloth_entity(g);
    }
    cloth_entities_.clear();
    for (auto& [_, g] : hair_entities_) {
        destroy_hair_entity(g);
    }
    hair_entities_.clear();
    for (SlotResources& s : slots_) {
        s.cloth_cpu_copies.clear();
        s.hair_cpu_copies.clear();
        s.cloth_gpu_tasks.clear();
        s.hair_gpu_tasks.clear();
        s.hair_draws.clear();
    }
    gpu_stats_ = ClothHairGpuStats{};
}

void ClothHairRenderer::shutdown() noexcept {
    if (!ctx_) {
        initialized_ = false;
        return;
    }
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();
    if (ctx_->is_initialized() && vk.device_wait_idle) {
        vk.device_wait_idle(dev);
    }

    for (auto& [_, g] : cloth_entities_) {
        destroy_cloth_entity(g);
    }
    cloth_entities_.clear();
    for (auto& [_, g] : hair_entities_) {
        destroy_hair_entity(g);
    }
    hair_entities_.clear();
    for (SlotResources& s : slots_) {
        destroy_slot(s);
    }

    auto destroy_pipe = [&](VkPipeline& p) {
        if (p != VK_NULL_HANDLE) { vk.destroy_pipeline(dev, p, nullptr); p = VK_NULL_HANDLE; }
    };
    auto destroy_pl = [&](VkPipelineLayout& pl) {
        if (pl != VK_NULL_HANDLE) { vk.destroy_pipeline_layout(dev, pl, nullptr); pl = VK_NULL_HANDLE; }
    };
    auto destroy_dsl = [&](VkDescriptorSetLayout& dsl) {
        if (dsl != VK_NULL_HANDLE) { vk.destroy_descriptor_set_layout(dev, dsl, nullptr); dsl = VK_NULL_HANDLE; }
    };

    destroy_pipe(cloth_sim_pipeline_);
    destroy_pipe(hair_sim_pipeline_);
    destroy_pipe(hair_draw_base_pipeline_);
    destroy_pipe(hair_draw_nextgen_pipeline_);
    destroy_pipe(hair_shadow_pipeline_);

    destroy_pl(cloth_sim_pipe_layout_);
    destroy_pl(hair_sim_pipe_layout_);
    destroy_pl(hair_draw_pipe_layout_);
    destroy_pl(hair_shadow_pipe_layout_);

    destroy_dsl(cloth_sim_set_layout_);
    destroy_dsl(hair_sim_set_layout_);
    destroy_dsl(hair_draw_set_layout_);

    if (desc_pool_ != VK_NULL_HANDLE) {
        vk.destroy_descriptor_pool(dev, desc_pool_, nullptr);
        desc_pool_ = VK_NULL_HANDLE;
    }
    free_cloth_sim_sets_.clear();
    free_hair_sim_sets_.clear();

    ctx_ = nullptr;
    gpu_stats_ = ClothHairGpuStats{};
    initialized_ = false;
}

} // namespace stratum::render
