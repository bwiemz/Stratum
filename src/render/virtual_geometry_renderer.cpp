#include "stratum/render/virtual_geometry_renderer.hpp"
#include "stratum/core/log.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace stratum::render {

namespace {

struct HizBuildPush {
    uint32_t src_width = 1u;
    uint32_t src_height = 1u;
    uint32_t dst_width = 1u;
    uint32_t dst_height = 1u;
    uint32_t is_mip0 = 0u;
};

struct VGeoPhasePush {
    uint32_t phase = 0u;
};

uint32_t calc_mip_count(uint32_t w, uint32_t h) noexcept {
    const uint32_t m = std::max(w, h);
    uint32_t levels = 1u;
    uint32_t cur = m;
    while (cur > 1u && levels < VirtualGeometryRenderer::kMaxHizMips) {
        cur = std::max(1u, cur >> 1u);
        ++levels;
    }
    return levels;
}

} // namespace

VkShaderModule VirtualGeometryRenderer::create_shader_module(const uint32_t* code, size_t size_bytes) {
    if (!ctx_ || !code || size_bytes == 0u) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = size_bytes;
    ci.pCode = code;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx_->vk().create_shader_module(ctx_->device(), &ci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

Status VirtualGeometryRenderer::init(const VirtualGeometryRendererInit& info) {
    shutdown();
    if (!info.ctx || !info.ctx->is_initialized() ||
        info.pbr_nextgen_set_layout == VK_NULL_HANDLE ||
        info.bindless_set_layout == VK_NULL_HANDLE ||
        info.depth_sampler == VK_NULL_HANDLE ||
        info.depth_view == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "VirtualGeometryRenderer::init missing required handles"));
    }

    ctx_ = info.ctx;
    pbr_nextgen_set_layout_ = info.pbr_nextgen_set_layout;
    bindless_set_layout_ = info.bindless_set_layout;
    depth_sampler_ = info.depth_sampler;
    scene_ubo_buffers_ = info.scene_ubo_buffers;
    scene_ubo_size_ = info.scene_ubo_size;
    prefer_mesh_shaders_ = info.prefer_mesh_shaders;
    error_threshold_px_ = std::max(0.0f, info.error_threshold_px);
    min_mesh_triangles_ = info.min_mesh_triangles;

    if (auto st = create_pipelines(); !st) {
        shutdown();
        return st;
    }

    if (auto st = create_hiz_resources(info.width, info.height, info.depth_view); !st) {
        shutdown();
        return st;
    }

    // Create minimal initial DAG GPU buffers (1 element) so descriptors are always valid.
    if (auto st = ensure_dag_gpu_capacity(64u, 16u, 64u, 128u, 384u); !st) {
        shutdown();
        return st;
    }

    // Create per-slot UBO, counter, readback, and working buffers
    for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
        SlotResources& sb = slots_[s];
        auto ubo_res = ctx_->create_buffer(
            sizeof(GpuVGeoUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ubo_res) {
            shutdown();
            return std::unexpected(ubo_res.error());
        }
        sb.vgeo_ubo_buf = *ubo_res;
        std::memset(sb.vgeo_ubo_buf.alloc.mapped, 0, sizeof(GpuVGeoUniforms));

        auto cnt_res = ctx_->create_buffer(
            sizeof(GpuVGeoCounters),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!cnt_res) {
            shutdown();
            return std::unexpected(cnt_res.error());
        }
        sb.counters_buf = *cnt_res;

        auto rb_res = ctx_->create_buffer(
            sizeof(GpuVGeoCounters),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!rb_res) {
            shutdown();
            return std::unexpected(rb_res.error());
        }
        sb.readback_buf = *rb_res;
        std::memset(sb.readback_buf.alloc.mapped, 0, sizeof(GpuVGeoCounters));

        if (auto st = ensure_slot_capacity(s, 32u, 2048u); !st) {
            shutdown();
            return st;
        }
    }

    initialized_ = true;
    gpu_stats_ = VGeoGpuStats{};
    gpu_stats_.hiz_mip_count = hiz_mip_count_;
    gpu_stats_.mesh_shader_supported = ctx_->has_mesh_shader();
    gpu_stats_.using_mesh_shaders = mesh_shader_active();
    gpu_stats_.active = true;

    core::log_info("VGeo", "Initialized VirtualGeometryRenderer ({}x{}, {} Hi-Z mips, mesh_shader={})",
                   hiz_width_, hiz_height_, hiz_mip_count_,
                   mesh_shader_active() ? "VK_EXT_mesh_shader" : "indirect_fallback");
    return {};
}

void VirtualGeometryRenderer::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        ctx_->vk().device_wait_idle(ctx_->device());
        for (SlotResources& sb : slots_) {
            ctx_->destroy_buffer(sb.vgeo_ubo_buf);
            ctx_->destroy_buffer(sb.vgeo_inst_buf);
            ctx_->destroy_buffer(sb.counters_buf);
            ctx_->destroy_buffer(sb.readback_buf);
            ctx_->destroy_buffer(sb.phase1_vis_buf);
            ctx_->destroy_buffer(sb.phase1_ind_buf);
            ctx_->destroy_buffer(sb.occluded_cand_buf);
            ctx_->destroy_buffer(sb.phase2_vis_buf);
            ctx_->destroy_buffer(sb.phase2_ind_buf);
            sb = SlotResources{};
        }
        ctx_->destroy_buffer(vgeo_vertex_buf_);
        ctx_->destroy_buffer(dag_cluster_buf_);
        ctx_->destroy_buffer(cluster_vertex_buf_);
        ctx_->destroy_buffer(cluster_tri_buf_);
        ctx_->destroy_buffer(flat_index_buf_);
        destroy_hiz_resources();
        destroy_pipelines();
    }

    mesh_entries_.clear();
    cpu_vertices_.clear();
    cpu_clusters_.clear();
    cpu_cluster_verts_.clear();
    cpu_cluster_tris_.clear();
    cpu_flat_indices_.clear();
    cpu_vgeo_instances_.clear();

    gpu_vertex_cap_ = gpu_cluster_cap_ = gpu_cvert_cap_ = gpu_ctri_cap_ = gpu_flat_idx_cap_ = 0u;
    uploaded_vertices_ = uploaded_clusters_ = uploaded_cverts_ = uploaded_ctris_ = uploaded_flat_indices_ = 0u;
    hiz_width_ = hiz_height_ = hiz_mip_count_ = 0u;
    bound_depth_view_ = VK_NULL_HANDLE;
    prev_hiz_valid_ = false;
    gpu_stats_ = VGeoGpuStats{};
    ctx_ = nullptr;
    initialized_ = false;
}

Status VirtualGeometryRenderer::create_pipelines() {
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    const VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 96u},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64u},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 32u;
    dpci.poolSizeCount = static_cast<uint32_t>(std::size(pool_sizes));
    dpci.pPoolSizes = pool_sizes;
    if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create_descriptor_pool failed"));
    }

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.minLod = 0.0f;
    sci.maxLod = static_cast<float>(kMaxHizMips);
    if (vk.create_sampler(dev, &sci, nullptr, &hiz_sampler_) != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create hiz sampler failed"));
    }

    auto make_layout = [&](const VkDescriptorSetLayoutBinding* bindings, uint32_t count,
                           VkDescriptorSetLayout& out) -> Status {
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = count;
        ci.pBindings = bindings;
        if (vk.create_descriptor_set_layout(dev, &ci, nullptr, &out) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create_descriptor_set_layout failed"));
        }
        return {};
    };

    // 1. Hi-Z Build Set Layout
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_layout(b, static_cast<uint32_t>(std::size(b)), hiz_set_layout_); !st) return st;
    }

    // 2. VGeo Cull Set Layout
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_layout(b, static_cast<uint32_t>(std::size(b)), cull_set_layout_); !st) return st;
    }

    // 3. VGeo Draw Set 2 Layout (shared by Task/Mesh and Indirect Fallback Vertex pipelines)
    {
        const VkShaderStageFlags draw_stages =
            VK_SHADER_STAGE_VERTEX_BIT |
            (ctx_->has_mesh_shader()
                ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT)
                : 0u);
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, draw_stages, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, draw_stages, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, draw_stages, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, draw_stages, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, draw_stages, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, draw_stages, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, draw_stages, nullptr},
        };
        if (auto st = make_layout(b, static_cast<uint32_t>(std::size(b)), draw_set_layout_); !st) return st;
    }

    // Allocate descriptor sets
    for (uint32_t m = 0u; m < kMaxHizMips; ++m) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = desc_pool_;
        ai.descriptorSetCount = 1u;
        ai.pSetLayouts = &hiz_set_layout_;
        if (vk.allocate_descriptor_sets(dev, &ai, &hiz_mip_sets_[m]) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo allocate hiz set failed"));
        }
    }
    for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = desc_pool_;
        ai.descriptorSetCount = 1u;
        ai.pSetLayouts = &cull_set_layout_;
        if (vk.allocate_descriptor_sets(dev, &ai, &slots_[s].cull_set) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo allocate cull set failed"));
        }
        const VkDescriptorSetLayout draw_layouts[2] = {draw_set_layout_, draw_set_layout_};
        VkDescriptorSet draw_sets[2]{};
        ai.descriptorSetCount = 2u;
        ai.pSetLayouts = draw_layouts;
        if (vk.allocate_descriptor_sets(dev, &ai, draw_sets) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo allocate draw sets failed"));
        }
        slots_[s].draw_set_phase1 = draw_sets[0];
        slots_[s].draw_set_phase2 = draw_sets[1];
    }

    // Pipeline Layouts
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(HizBuildPush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &hiz_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &hiz_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create hiz pipe layout failed"));
        }
    }
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(VGeoPhasePush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &cull_set_layout_;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &cull_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create cull pipe layout failed"));
        }
    }

    const VkDescriptorSetLayout gfx_sets[3] = {
        pbr_nextgen_set_layout_,
        bindless_set_layout_,
        draw_set_layout_,
    };
    {
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 3u;
        plci.pSetLayouts = gfx_sets;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &indirect_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create indirect pipe layout failed"));
        }
    }
    if (ctx_->has_mesh_shader()) {
        const VkPushConstantRange pcr{
            VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT, 0u, sizeof(VGeoPhasePush)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 3u;
        plci.pSetLayouts = gfx_sets;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        if (vk.create_pipeline_layout(dev, &plci, nullptr, &mesh_pipe_layout_) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create mesh pipe layout failed"));
        }
    }

    // Create shader modules
    VkShaderModule hiz_mod = create_shader_module(shaders::hiz_build_comp_spv, shaders::hiz_build_comp_spv_size);
    VkShaderModule cull_mod = create_shader_module(shaders::vgeo_cull_comp_spv, shaders::vgeo_cull_comp_spv_size);
    VkShaderModule ind_vert_mod = create_shader_module(
        shaders::vgeo_indirect_vert_spv, shaders::vgeo_indirect_vert_spv_size);
    const uint32_t* frag_spv = ctx_->has_bindless_textures()
        ? shaders::pbr_nextgen_frag_spv
        : shaders::pbr_nextgen_fallback_frag_spv;
    const size_t frag_sz = ctx_->has_bindless_textures()
        ? shaders::pbr_nextgen_frag_spv_size
        : shaders::pbr_nextgen_fallback_frag_spv_size;
    VkShaderModule frag_mod = create_shader_module(frag_spv, frag_sz);
    VkShaderModule task_mod = ctx_->has_mesh_shader()
        ? create_shader_module(shaders::vgeo_task_spv, shaders::vgeo_task_spv_size)
        : VK_NULL_HANDLE;
    VkShaderModule mesh_mod = ctx_->has_mesh_shader()
        ? create_shader_module(shaders::vgeo_mesh_spv, shaders::vgeo_mesh_spv_size)
        : VK_NULL_HANDLE;

    auto cleanup_mods = [&]() {
        if (hiz_mod) vk.destroy_shader_module(dev, hiz_mod, nullptr);
        if (cull_mod) vk.destroy_shader_module(dev, cull_mod, nullptr);
        if (ind_vert_mod) vk.destroy_shader_module(dev, ind_vert_mod, nullptr);
        if (frag_mod) vk.destroy_shader_module(dev, frag_mod, nullptr);
        if (task_mod) vk.destroy_shader_module(dev, task_mod, nullptr);
        if (mesh_mod) vk.destroy_shader_module(dev, mesh_mod, nullptr);
    };

    if (!hiz_mod || !cull_mod || !ind_vert_mod || !frag_mod ||
        (ctx_->has_mesh_shader() && (!task_mod || !mesh_mod))) {
        cleanup_mods();
        return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create_shader_module failed"));
    }

    auto make_compute = [&](VkShaderModule mod, VkPipelineLayout layout, VkPipeline& out) -> Status {
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = layout;
        if (vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1u, &ci, nullptr, &out) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create_compute_pipelines failed"));
        }
        return {};
    };

    if (auto st = make_compute(hiz_mod, hiz_pipe_layout_, hiz_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute(cull_mod, cull_pipe_layout_, cull_pipeline_); !st) { cleanup_mods(); return st; }

    // Shared 3-MRT NextGen graphics state (matches Renderer::pbr_nextgen_pipeline_ bit-for-bit)
    VkPipelineViewportStateCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vsci.viewportCount = 1u;
    vsci.scissorCount = 1u;

    VkPipelineRasterizationStateCreateInfo rsci{};
    rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rsci.polygonMode = VK_POLYGON_MODE_FILL;
    rsci.cullMode = VK_CULL_MODE_BACK_BIT;
    rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rsci.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo msci{};
    msci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo dssci{};
    dssci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    dssci.depthTestEnable = VK_TRUE;
    dssci.depthWriteEnable = VK_TRUE;
    dssci.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState cbas[4]{};
    for (int i = 0; i < 4; ++i) {
        cbas[i].blendEnable = VK_FALSE;
        cbas[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo cbsci{};
    cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbsci.attachmentCount = 4u;
    cbsci.pAttachments = cbas;

    const VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsci{};
    dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsci.dynamicStateCount = 2u;
    dsci.pDynamicStates = dyn_states;

    const VkFormat color_fmts[4] = {
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R16G16_SFLOAT,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R8_UNORM,
    };
    VkPipelineRenderingCreateInfo prci{};
    prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount = 4u;
    prci.pColorAttachmentFormats = color_fmts;
    prci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

    // Universal Indirect Fallback Graphics Pipeline
    {
        const VkVertexInputBindingDescription vbind{0u, sizeof(assets::PackedVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        const VkVertexInputAttributeDescription vattrs[4] = {
            {0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(assets::PackedVertex, pos)},
            {1u, 0u, VK_FORMAT_R32_UINT, offsetof(assets::PackedVertex, normal_oct)},
            {2u, 0u, VK_FORMAT_R32_UINT, offsetof(assets::PackedVertex, tangent_oct)},
            {3u, 0u, VK_FORMAT_R32_UINT, offsetof(assets::PackedVertex, uv)},
        };
        VkPipelineVertexInputStateCreateInfo visci{};
        visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        visci.vertexBindingDescriptionCount = 1u;
        visci.pVertexBindingDescriptions = &vbind;
        visci.vertexAttributeDescriptionCount = 4u;
        visci.pVertexAttributeDescriptions = vattrs;

        VkPipelineInputAssemblyStateCreateInfo iasci{};
        iasci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        iasci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        const VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, ind_vert_mod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag_mod, "main", nullptr},
        };
        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 2u;
        gpci.pStages = stages;
        gpci.pVertexInputState = &visci;
        gpci.pInputAssemblyState = &iasci;
        gpci.pViewportState = &vsci;
        gpci.pRasterizationState = &rsci;
        gpci.pMultisampleState = &msci;
        gpci.pDepthStencilState = &dssci;
        gpci.pColorBlendState = &cbsci;
        gpci.pDynamicState = &dsci;
        gpci.layout = indirect_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &indirect_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create indirect graphics pipeline failed"));
        }
    }

    // Native VK_EXT_mesh_shader Graphics Pipeline (Task + Mesh + Fragment, null vertex/input-assembly state)
    if (ctx_->has_mesh_shader()) {
        const VkPipelineShaderStageCreateInfo stages[3] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_TASK_BIT_EXT, task_mod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MESH_BIT_EXT, mesh_mod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag_mod, "main", nullptr},
        };
        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 3u;
        gpci.pStages = stages;
        gpci.pVertexInputState = nullptr;
        gpci.pInputAssemblyState = nullptr;
        gpci.pViewportState = &vsci;
        gpci.pRasterizationState = &rsci;
        gpci.pMultisampleState = &msci;
        gpci.pDepthStencilState = &dssci;
        gpci.pColorBlendState = &cbsci;
        gpci.pDynamicState = &dsci;
        gpci.layout = mesh_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1u, &gpci, nullptr, &mesh_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create mesh-shader graphics pipeline failed"));
        }
    }

    cleanup_mods();
    return {};
}

void VirtualGeometryRenderer::destroy_pipelines() noexcept {
    if (!ctx_ || !ctx_->is_initialized()) return;
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();
    auto kill_pipe = [&](VkPipeline& p) {
        if (p != VK_NULL_HANDLE) { vk.destroy_pipeline(dev, p, nullptr); p = VK_NULL_HANDLE; }
    };
    auto kill_layout = [&](VkPipelineLayout& l) {
        if (l != VK_NULL_HANDLE) { vk.destroy_pipeline_layout(dev, l, nullptr); l = VK_NULL_HANDLE; }
    };
    auto kill_dsl = [&](VkDescriptorSetLayout& l) {
        if (l != VK_NULL_HANDLE) { vk.destroy_descriptor_set_layout(dev, l, nullptr); l = VK_NULL_HANDLE; }
    };
    kill_pipe(hiz_pipeline_);
    kill_pipe(cull_pipeline_);
    kill_pipe(mesh_pipeline_);
    kill_pipe(indirect_pipeline_);
    kill_layout(hiz_pipe_layout_);
    kill_layout(cull_pipe_layout_);
    kill_layout(mesh_pipe_layout_);
    kill_layout(indirect_pipe_layout_);
    kill_dsl(hiz_set_layout_);
    kill_dsl(cull_set_layout_);
    kill_dsl(draw_set_layout_);
    if (desc_pool_ != VK_NULL_HANDLE) {
        vk.destroy_descriptor_pool(dev, desc_pool_, nullptr);
        desc_pool_ = VK_NULL_HANDLE;
    }
    if (hiz_sampler_ != VK_NULL_HANDLE) {
        vk.destroy_sampler(dev, hiz_sampler_, nullptr);
        hiz_sampler_ = VK_NULL_HANDLE;
    }
    hiz_mip_sets_.fill(VK_NULL_HANDLE);
}

Status VirtualGeometryRenderer::create_hiz_resources(uint32_t width, uint32_t height, VkImageView depth_view) {
    destroy_hiz_resources();
    width = std::max(width, 1u);
    height = std::max(height, 1u);

    hiz_width_ = width;
    hiz_height_ = height;
    hiz_mip_count_ = calc_mip_count(width, height);
    bound_depth_view_ = depth_view;

    auto img_res = ctx_->create_image_ex(
        hiz_width_, hiz_height_, 1u, hiz_mip_count_,
        VK_FORMAT_R32_SFLOAT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_VIEW_TYPE_2D);
    if (!img_res) {
        return std::unexpected(img_res.error());
    }
    hiz_img_ = *img_res;

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();
    for (uint32_t m = 0u; m < hiz_mip_count_; ++m) {
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = hiz_img_.image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_R32_SFLOAT;
        ivci.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, 0u, 1u};
        if (vk.create_image_view(dev, &ivci, nullptr, &hiz_mip_views_[m]) != VK_SUCCESS) {
            destroy_hiz_resources();
            return std::unexpected(make_error(ErrorCode::VulkanError, "VGeo create Hi-Z mip view failed"));
        }
    }

    // Clear all mips to far depth (1.0f) and transition to SHADER_READ_ONLY_OPTIMAL
    Status cst = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const VkImageSubresourceRange all_mips{VK_IMAGE_ASPECT_COLOR_BIT, 0u, hiz_mip_count_, 0u, 1u};
        VkImageMemoryBarrier2 to_dst{};
        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        to_dst.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        to_dst.srcAccessMask = VK_ACCESS_2_NONE;
        to_dst.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        to_dst.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = hiz_img_.image;
        to_dst.subresourceRange = all_mips;
        VkDependencyInfo dep0{};
        dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep0.imageMemoryBarrierCount = 1u;
        dep0.pImageMemoryBarriers = &to_dst;
        vk.cmd_pipeline_barrier2(cmd, &dep0);

        VkClearColorValue far_depth{};
        far_depth.float32[0] = 1.0f;
        far_depth.float32[1] = 1.0f;
        far_depth.float32[2] = 1.0f;
        far_depth.float32[3] = 1.0f;
        vk.cmd_clear_color_image(cmd, hiz_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &far_depth, 1u, &all_mips);

        VkImageMemoryBarrier2 to_ro{};
        to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        to_ro.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        to_ro.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        to_ro.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        to_ro.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_ro.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_ro.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_ro.image = hiz_img_.image;
        to_ro.subresourceRange = all_mips;
        VkDependencyInfo dep1{};
        dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep1.imageMemoryBarrierCount = 1u;
        dep1.pImageMemoryBarriers = &to_ro;
        vk.cmd_pipeline_barrier2(cmd, &dep1);
    });
    if (!cst) {
        destroy_hiz_resources();
        return cst;
    }
    hiz_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    prev_hiz_valid_ = false;

    // Bind per-mip Hi-Z descriptor sets (depth is transitioned to SHADER_READ_ONLY_OPTIMAL by RenderGraph)
    for (uint32_t m = 0u; m < hiz_mip_count_; ++m) {
        const VkDescriptorImageInfo depth_info{
            depth_sampler_, bound_depth_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkImageView src_view = (m > 0u)
            ? hiz_mip_views_[m - 1u]
            : ((hiz_mip_count_ > 1u) ? hiz_mip_views_[1] : hiz_mip_views_[0]);
        const VkDescriptorImageInfo src_img_info{
            VK_NULL_HANDLE, src_view, VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorImageInfo dst_img_info{
            VK_NULL_HANDLE, hiz_mip_views_[m], VK_IMAGE_LAYOUT_GENERAL};

        VkWriteDescriptorSet writes[3]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = hiz_mip_sets_[m];
        writes[0].dstBinding = 0u;
        writes[0].descriptorCount = 1u;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = &depth_info;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = hiz_mip_sets_[m];
        writes[1].dstBinding = 1u;
        writes[1].descriptorCount = 1u;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[1].pImageInfo = &src_img_info;

        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = hiz_mip_sets_[m];
        writes[2].dstBinding = 2u;
        writes[2].descriptorCount = 1u;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[2].pImageInfo = &dst_img_info;

        vk.update_descriptor_sets(dev, 3u, writes, 0u, nullptr);
    }

    gpu_stats_.hiz_mip_count = hiz_mip_count_;
    return {};
}

void VirtualGeometryRenderer::destroy_hiz_resources() noexcept {
    if (!ctx_ || !ctx_->is_initialized()) return;
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();
    for (VkImageView& v : hiz_mip_views_) {
        if (v != VK_NULL_HANDLE) {
            vk.destroy_image_view(dev, v, nullptr);
            v = VK_NULL_HANDLE;
        }
    }
    ctx_->destroy_image(hiz_img_);
    hiz_mip_count_ = 0u;
    prev_hiz_valid_ = false;
}

Status VirtualGeometryRenderer::resize(uint32_t width, uint32_t height, VkImageView depth_view) {
    if (!initialized_) return {};
    ctx_->vk().device_wait_idle(ctx_->device());
    if (auto st = create_hiz_resources(width, height, depth_view); !st) {
        return st;
    }
    for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
        write_slot_descriptors(s);
    }
    return {};
}

void VirtualGeometryRenderer::set_options(bool prefer_mesh_shaders,
                                          float error_threshold_px,
                                          uint32_t min_mesh_triangles) noexcept {
    prefer_mesh_shaders_ = prefer_mesh_shaders;
    error_threshold_px_ = std::max(0.0f, error_threshold_px);
    min_mesh_triangles_ = min_mesh_triangles;
    gpu_stats_.using_mesh_shaders = mesh_shader_active();
}

Status VirtualGeometryRenderer::ensure_dag_gpu_capacity(size_t need_verts,
                                                        size_t need_clusters,
                                                        size_t need_cverts,
                                                        size_t need_ctris,
                                                        size_t need_flat_indices) {
    bool resized = false;
    auto grow_buf = [&](rhi::GpuBuffer& buf, size_t& cap, size_t need, size_t elem_size,
                        VkBufferUsageFlags usage) -> Status {
        if (need <= cap && buf.is_valid()) return {};
        const size_t new_cap = std::max(need, std::max<size_t>(cap * 2u, 64u));
        if (buf.is_valid()) {
            ctx_->vk().device_wait_idle(ctx_->device());
            ctx_->destroy_buffer(buf);
        }
        auto res = ctx_->create_buffer(
            static_cast<VkDeviceSize>(new_cap) * elem_size,
            usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!res) return std::unexpected(res.error());
        buf = *res;
        cap = new_cap;
        resized = true;
        return {};
    };

    if (auto st = grow_buf(vgeo_vertex_buf_, gpu_vertex_cap_, need_verts, sizeof(assets::PackedVertex),
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT); !st) return st;
    if (auto st = grow_buf(dag_cluster_buf_, gpu_cluster_cap_, need_clusters, sizeof(assets::DagCluster),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT); !st) return st;
    if (auto st = grow_buf(cluster_vertex_buf_, gpu_cvert_cap_, need_cverts, sizeof(uint32_t),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT); !st) return st;
    if (auto st = grow_buf(cluster_tri_buf_, gpu_ctri_cap_, need_ctris, sizeof(uint32_t),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT); !st) return st;
    if (auto st = grow_buf(flat_index_buf_, gpu_flat_idx_cap_, need_flat_indices, sizeof(uint32_t),
                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT); !st) return st;

    if (resized) {
        uploaded_vertices_ = 0u;
        uploaded_clusters_ = 0u;
        uploaded_cverts_ = 0u;
        uploaded_ctris_ = 0u;
        uploaded_flat_indices_ = 0u;
        for (uint32_t s = 0u; s < kMaxFramesInFlight; ++s) {
            write_slot_descriptors(s);
        }
    }
    return {};
}

Status VirtualGeometryRenderer::upload_pending_dag_data() {
    const size_t new_v = cpu_vertices_.size() - uploaded_vertices_;
    const size_t new_c = cpu_clusters_.size() - uploaded_clusters_;
    const size_t new_cv = cpu_cluster_verts_.size() - uploaded_cverts_;
    const size_t new_ct = cpu_cluster_tris_.size() - uploaded_ctris_;
    const size_t new_fi = cpu_flat_indices_.size() - uploaded_flat_indices_;
    if (new_v == 0u && new_c == 0u && new_cv == 0u && new_ct == 0u && new_fi == 0u) {
        return {};
    }

    const VkDeviceSize b_v = static_cast<VkDeviceSize>(new_v) * sizeof(assets::PackedVertex);
    const VkDeviceSize b_c = static_cast<VkDeviceSize>(new_c) * sizeof(assets::DagCluster);
    const VkDeviceSize b_cv = static_cast<VkDeviceSize>(new_cv) * sizeof(uint32_t);
    const VkDeviceSize b_ct = static_cast<VkDeviceSize>(new_ct) * sizeof(uint32_t);
    const VkDeviceSize b_fi = static_cast<VkDeviceSize>(new_fi) * sizeof(uint32_t);
    const VkDeviceSize total_bytes = b_v + b_c + b_cv + b_ct + b_fi;

    auto stg_res = ctx_->create_buffer(
        total_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stg_res) return std::unexpected(stg_res.error());
    rhi::GpuBuffer stg = *stg_res;

    auto* dst = static_cast<uint8_t*>(stg.alloc.mapped);
    VkDeviceSize off_v = 0u;
    if (b_v > 0u) std::memcpy(dst + off_v, cpu_vertices_.data() + uploaded_vertices_, static_cast<size_t>(b_v));
    VkDeviceSize off_c = off_v + b_v;
    if (b_c > 0u) std::memcpy(dst + off_c, cpu_clusters_.data() + uploaded_clusters_, static_cast<size_t>(b_c));
    VkDeviceSize off_cv = off_c + b_c;
    if (b_cv > 0u) std::memcpy(dst + off_cv, cpu_cluster_verts_.data() + uploaded_cverts_, static_cast<size_t>(b_cv));
    VkDeviceSize off_ct = off_cv + b_cv;
    if (b_ct > 0u) std::memcpy(dst + off_ct, cpu_cluster_tris_.data() + uploaded_ctris_, static_cast<size_t>(b_ct));
    VkDeviceSize off_fi = off_ct + b_ct;
    if (b_fi > 0u) std::memcpy(dst + off_fi, cpu_flat_indices_.data() + uploaded_flat_indices_, static_cast<size_t>(b_fi));

    Status up_st = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_->vk();
        if (b_v > 0u) {
            VkBufferCopy c{off_v, static_cast<VkDeviceSize>(uploaded_vertices_) * sizeof(assets::PackedVertex), b_v};
            vk.cmd_copy_buffer(cmd, stg.buffer, vgeo_vertex_buf_.buffer, 1u, &c);
        }
        if (b_c > 0u) {
            VkBufferCopy c{off_c, static_cast<VkDeviceSize>(uploaded_clusters_) * sizeof(assets::DagCluster), b_c};
            vk.cmd_copy_buffer(cmd, stg.buffer, dag_cluster_buf_.buffer, 1u, &c);
        }
        if (b_cv > 0u) {
            VkBufferCopy c{off_cv, static_cast<VkDeviceSize>(uploaded_cverts_) * sizeof(uint32_t), b_cv};
            vk.cmd_copy_buffer(cmd, stg.buffer, cluster_vertex_buf_.buffer, 1u, &c);
        }
        if (b_ct > 0u) {
            VkBufferCopy c{off_ct, static_cast<VkDeviceSize>(uploaded_ctris_) * sizeof(uint32_t), b_ct};
            vk.cmd_copy_buffer(cmd, stg.buffer, cluster_tri_buf_.buffer, 1u, &c);
        }
        if (b_fi > 0u) {
            VkBufferCopy c{off_fi, static_cast<VkDeviceSize>(uploaded_flat_indices_) * sizeof(uint32_t), b_fi};
            vk.cmd_copy_buffer(cmd, stg.buffer, flat_index_buf_.buffer, 1u, &c);
        }
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                          VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                          (ctx_->has_mesh_shader()
                              ? (VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT)
                              : 0ULL);
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                           VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                           VK_ACCESS_2_INDEX_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    });
    ctx_->destroy_buffer(stg);
    if (!up_st) return up_st;

    uploaded_vertices_ = cpu_vertices_.size();
    uploaded_clusters_ = cpu_clusters_.size();
    uploaded_cverts_ = cpu_cluster_verts_.size();
    uploaded_ctris_ = cpu_cluster_tris_.size();
    uploaded_flat_indices_ = cpu_flat_indices_.size();
    return {};
}

Status VirtualGeometryRenderer::register_prebuilt_dag(uint64_t mesh_asset_id, const assets::ClusterDag& dag) {
    if (!initialized_ || dag.empty()) return {};
    if (mesh_entries_.contains(mesh_asset_id)) return {};

    const uint32_t base_v = static_cast<uint32_t>(cpu_vertices_.size());
    const uint32_t base_cl = static_cast<uint32_t>(cpu_clusters_.size());
    const uint32_t base_cv = static_cast<uint32_t>(cpu_cluster_verts_.size());
    const uint32_t base_ct = static_cast<uint32_t>(cpu_cluster_tris_.size());
    const uint32_t base_fi = static_cast<uint32_t>(cpu_flat_indices_.size());

    cpu_vertices_.insert(cpu_vertices_.end(), dag.vertices.begin(), dag.vertices.end());

    cpu_cluster_verts_.reserve(cpu_cluster_verts_.size() + dag.cluster_vertices.size());
    for (uint32_t vi : dag.cluster_vertices) {
        cpu_cluster_verts_.push_back(vi + base_v);
    }

    cpu_cluster_tris_.insert(cpu_cluster_tris_.end(), dag.cluster_triangles.begin(), dag.cluster_triangles.end());

    cpu_flat_indices_.reserve(cpu_flat_indices_.size() + dag.flat_indices.size());
    for (uint32_t vi : dag.flat_indices) {
        cpu_flat_indices_.push_back(vi + base_v);
    }

    cpu_clusters_.reserve(cpu_clusters_.size() + dag.clusters.size());
    for (assets::DagCluster cl : dag.clusters) {
        cl.vertex_offset += base_cv;
        cl.triangle_offset += base_ct;
        cl.index_offset += base_fi;
        cpu_clusters_.push_back(cl);
    }

    if (auto st = ensure_dag_gpu_capacity(
            cpu_vertices_.size(), cpu_clusters_.size(),
            cpu_cluster_verts_.size(), cpu_cluster_tris_.size(),
            cpu_flat_indices_.size()); !st) {
        return st;
    }
    if (auto st = upload_pending_dag_data(); !st) {
        return st;
    }

    MeshDagEntry entry{};
    entry.cluster_offset = base_cl;
    entry.cluster_count = static_cast<uint32_t>(dag.clusters.size());
    entry.lod_count = dag.lod_count;
    entry.leaf_cluster_count = dag.leaf_cluster_count;
    entry.root_cluster_count = dag.root_cluster_count;
    mesh_entries_.emplace(mesh_asset_id, entry);

    gpu_stats_.registered_meshes = static_cast<uint32_t>(mesh_entries_.size());
    gpu_stats_.total_dag_clusters = static_cast<uint32_t>(cpu_clusters_.size());
    return {};
}

Status VirtualGeometryRenderer::sync_mesh_dag(uint64_t mesh_asset_id,
                                              const assets::MeshData& mesh,
                                              bool force_register) {
    if (!initialized_ || mesh_entries_.contains(mesh_asset_id)) {
        return {};
    }
    const size_t tri_count = mesh.indices.size() / 3u;
    if (!force_register && tri_count < min_mesh_triangles_) {
        return {};
    }
    if (tri_count == 0u || mesh.vertices.empty()) {
        return {};
    }
    const assets::ClusterDag dag = assets::build_cluster_dag(mesh);
    return register_prebuilt_dag(mesh_asset_id, dag);
}

bool VirtualGeometryRenderer::invalidate_mesh(uint64_t mesh_asset_id) noexcept {
    auto it = mesh_entries_.find(mesh_asset_id);
    if (it == mesh_entries_.end()) return false;
    mesh_entries_.erase(it);
    gpu_stats_.registered_meshes = static_cast<uint32_t>(mesh_entries_.size());
    return true;
}

Status VirtualGeometryRenderer::ensure_slot_capacity(uint32_t slot, uint32_t need_insts, uint32_t need_visible) {
    SlotResources& sb = slots_[slot];
    bool changed = false;

    if (need_insts > sb.inst_capacity || !sb.vgeo_inst_buf.is_valid()) {
        const uint32_t cap = std::max(need_insts, std::max(sb.inst_capacity * 2u, 32u));
        if (sb.vgeo_inst_buf.is_valid()) {
            ctx_->vk().device_wait_idle(ctx_->device());
            ctx_->destroy_buffer(sb.vgeo_inst_buf);
        }
        auto res = ctx_->create_buffer(
            static_cast<VkDeviceSize>(cap) * sizeof(GpuVGeoInstance),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res) return std::unexpected(res.error());
        sb.vgeo_inst_buf = *res;
        sb.inst_capacity = cap;
        changed = true;
    }

    if (need_visible > sb.visible_capacity || !sb.phase1_vis_buf.is_valid()) {
        const uint32_t cap = std::max(need_visible, std::max(sb.visible_capacity * 2u, 2048u));
        if (sb.phase1_vis_buf.is_valid()) {
            ctx_->vk().device_wait_idle(ctx_->device());
            ctx_->destroy_buffer(sb.phase1_vis_buf);
            ctx_->destroy_buffer(sb.phase1_ind_buf);
            ctx_->destroy_buffer(sb.occluded_cand_buf);
            ctx_->destroy_buffer(sb.phase2_vis_buf);
            ctx_->destroy_buffer(sb.phase2_ind_buf);
        }
        const VkDeviceSize vis_bytes = static_cast<VkDeviceSize>(cap) * sizeof(uint32_t) * 2u;
        const VkDeviceSize ind_bytes = static_cast<VkDeviceSize>(cap) * sizeof(VkDrawIndexedIndirectCommand);

        auto mk = [&](VkDeviceSize sz, VkBufferUsageFlags u, rhi::GpuBuffer& dst) -> Status {
            auto r = ctx_->create_buffer(sz, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!r) return std::unexpected(r.error());
            dst = *r;
            return {};
        };

        if (auto st = mk(vis_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, sb.phase1_vis_buf); !st) return st;
        if (auto st = mk(ind_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                         sb.phase1_ind_buf); !st) return st;
        if (auto st = mk(vis_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, sb.occluded_cand_buf); !st) return st;
        if (auto st = mk(vis_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, sb.phase2_vis_buf); !st) return st;
        if (auto st = mk(ind_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                         sb.phase2_ind_buf); !st) return st;
        sb.visible_capacity = cap;
        changed = true;
    }

    if (changed) {
        write_slot_descriptors(slot);
    }
    return {};
}

void VirtualGeometryRenderer::update_scene_buffers(uint32_t slot,
                                                   VkBuffer instance_buf,
                                                   VkBuffer prev_instance_buf) {
    if (!initialized_ || slot >= kMaxFramesInFlight) return;
    SlotResources& sb = slots_[slot];
    if (sb.bound_instance_buf == instance_buf && sb.bound_prev_instance_buf == prev_instance_buf) {
        return;
    }
    sb.bound_instance_buf = instance_buf;
    sb.bound_prev_instance_buf = prev_instance_buf;
    write_slot_descriptors(slot);
}

void VirtualGeometryRenderer::write_slot_descriptors(uint32_t slot) {
    if (!ctx_ || slot >= kMaxFramesInFlight) return;
    SlotResources& sb = slots_[slot];
    if (sb.cull_set == VK_NULL_HANDLE || sb.draw_set_phase1 == VK_NULL_HANDLE) return;
    if (!vgeo_vertex_buf_.is_valid() || !sb.vgeo_ubo_buf.is_valid() ||
        !sb.vgeo_inst_buf.is_valid() || !sb.phase1_vis_buf.is_valid() || !hiz_img_.is_valid()) {
        return;
    }

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    // Draw Set 2 (Phase 1 & Phase 2)
    const VkDescriptorBufferInfo ubo_info{sb.vgeo_ubo_buf.buffer, 0u, sizeof(GpuVGeoUniforms)};
    const VkDescriptorBufferInfo vtx_info{vgeo_vertex_buf_.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo cl_info{dag_cluster_buf_.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo cv_info{cluster_vertex_buf_.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo ct_info{cluster_tri_buf_.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo vis1_info{sb.phase1_vis_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo vis2_info{sb.phase2_vis_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo cnt_info{sb.counters_buf.buffer, 0u, sizeof(GpuVGeoCounters)};

    auto write_draw_set = [&](VkDescriptorSet ds, const VkDescriptorBufferInfo* vis_info) {
        VkWriteDescriptorSet w[7]{};
        const VkDescriptorBufferInfo* infos[7] = {
            &ubo_info, &vtx_info, &cl_info, &cv_info, &ct_info, vis_info, &cnt_info};
        for (uint32_t i = 0u; i < 7u; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = ds;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1u;
            w[i].descriptorType = (i == 0u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = infos[i];
        }
        vk.update_descriptor_sets(dev, 7u, w, 0u, nullptr);
    };
    write_draw_set(sb.draw_set_phase1, &vis1_info);
    write_draw_set(sb.draw_set_phase2, &vis2_info);

    // Cull Set 0 (only when scene instance buffers are bound)
    if (sb.bound_instance_buf == VK_NULL_HANDLE || sb.bound_prev_instance_buf == VK_NULL_HANDLE) {
        return;
    }
    const VkDescriptorBufferInfo scene_ubo_info{scene_ubo_buffers_[slot], 0u, scene_ubo_size_};
    const VkDescriptorBufferInfo inst_info{sb.bound_instance_buf, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo prev_inst_info{sb.bound_prev_instance_buf, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo vgeo_inst_info{sb.vgeo_inst_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorImageInfo hiz_info{
        (hiz_sampler_ != VK_NULL_HANDLE) ? hiz_sampler_ : depth_sampler_,
        hiz_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorBufferInfo ind1_info{sb.phase1_ind_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo occ_info{sb.occluded_cand_buf.buffer, 0u, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo ind2_info{sb.phase2_ind_buf.buffer, 0u, VK_WHOLE_SIZE};

    VkWriteDescriptorSet cw[13]{};
    auto set_buf = [&](uint32_t binding, VkDescriptorType type, const VkDescriptorBufferInfo* bi) {
        cw[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        cw[binding].dstSet = sb.cull_set;
        cw[binding].dstBinding = binding;
        cw[binding].descriptorCount = 1u;
        cw[binding].descriptorType = type;
        cw[binding].pBufferInfo = bi;
    };
    set_buf(0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &scene_ubo_info);
    set_buf(1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_info);
    set_buf(2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &prev_inst_info);
    set_buf(3u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_info);
    set_buf(4u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &vgeo_inst_info);
    set_buf(5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &cl_info);

    cw[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    cw[6].dstSet = sb.cull_set;
    cw[6].dstBinding = 6u;
    cw[6].descriptorCount = 1u;
    cw[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    cw[6].pImageInfo = &hiz_info;

    set_buf(7u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &cnt_info);
    set_buf(8u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &vis1_info);
    set_buf(9u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ind1_info);
    set_buf(10u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &occ_info);
    set_buf(11u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &vis2_info);
    set_buf(12u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ind2_info);

    vk.update_descriptor_sets(dev, 13u, cw, 0u, nullptr);
}

Status VirtualGeometryRenderer::prepare_frame(uint32_t frame_slot,
                                              std::span<const VGeoSubmittedInstance> submitted_instances,
                                              float proj_scale_px,
                                              float near_z) {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) return {};

    cpu_vgeo_instances_.clear();
    cpu_vgeo_instances_.reserve(submitted_instances.size());

    uint32_t total_candidates = 0u;
    for (const VGeoSubmittedInstance& item : submitted_instances) {
        auto it = mesh_entries_.find(item.mesh_asset_id);
        if (it == mesh_entries_.end() || it->second.cluster_count == 0u) continue;
        total_candidates += it->second.cluster_count;
        GpuVGeoInstance vi{};
        vi.scene_inst_idx = item.scene_inst_idx;
        vi.cluster_offset = it->second.cluster_offset;
        vi.cluster_count = it->second.cluster_count;
        vi.candidate_prefix_end = total_candidates;
        cpu_vgeo_instances_.push_back(vi);
    }

    const uint32_t active_insts = static_cast<uint32_t>(cpu_vgeo_instances_.size());
    if (auto st = ensure_slot_capacity(frame_slot, std::max(active_insts, 1u), std::max(total_candidates, 64u)); !st) {
        return st;
    }

    SlotResources& sb = slots_[frame_slot];
    if (active_insts > 0u && sb.vgeo_inst_buf.alloc.mapped) {
        std::memcpy(sb.vgeo_inst_buf.alloc.mapped,
                    cpu_vgeo_instances_.data(),
                    static_cast<size_t>(active_insts) * sizeof(GpuVGeoInstance));
    }

    GpuVGeoUniforms u{};
    u.vgeo_instance_count = active_insts;
    u.total_candidate_clusters = total_candidates;
    u.hiz_width = hiz_width_;
    u.hiz_height = hiz_height_;
    u.hiz_mip_count = hiz_mip_count_;
    u.prev_hiz_valid = prev_hiz_valid_ ? 1u : 0u;
    u.max_visible_clusters = sb.visible_capacity;
    u.flags = 1u | 2u; // bit 0: Hi-Z occlusion, bit 1: backface cone cull
    u.error_threshold_px = error_threshold_px_;
    u.proj_scale_px = std::max(proj_scale_px, 1.0f);
    u.near_z = std::max(near_z, 0.01f);

    if (sb.vgeo_ubo_buf.alloc.mapped) {
        std::memcpy(sb.vgeo_ubo_buf.alloc.mapped, &u, sizeof(u));
    }

    sb.submitted_instances = active_insts;
    sb.submitted_candidates = total_candidates;
    sb.has_submitted_readback = (total_candidates > 0u);
    if (total_candidates == 0u) {
        if (sb.readback_buf.alloc.mapped) {
            std::memset(sb.readback_buf.alloc.mapped, 0, sizeof(GpuVGeoCounters));
        }
        gpu_stats_.cut_selected_clusters = 0u;
        gpu_stats_.frustum_culled_clusters = 0u;
        gpu_stats_.cone_culled_clusters = 0u;
        gpu_stats_.hiz_occluded_clusters = 0u;
        gpu_stats_.phase1_visible_clusters = 0u;
        gpu_stats_.phase2_visible_clusters = 0u;
        gpu_stats_.drawn_clusters = 0u;
        gpu_stats_.drawn_triangles = 0u;
    }

    gpu_stats_.submitted_instances = active_insts;
    gpu_stats_.candidate_clusters = total_candidates;
    gpu_stats_.using_mesh_shaders = mesh_shader_active();
    gpu_stats_.active = true;
    return {};
}

void VirtualGeometryRenderer::record_cull_phase1(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) return;
    const SlotResources& sb = slots_[frame_slot];
    const auto& vk = ctx_->vk();

    const VkPipelineStageFlags2 gfx_read_stages =
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
        (ctx_->has_mesh_shader()
            ? (VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT)
            : 0ULL);

    // Sync any prior GPU uses of this slot's counter buffer before vkCmdFillBuffer
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | gfx_read_stages;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                           VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    vk.cmd_fill_buffer(cmd, sb.counters_buf.buffer, 0u, sizeof(GpuVGeoCounters), 0u);

    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                           VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);
    }

    if (sb.submitted_candidates == 0u) {
        return;
    }

    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipeline_);
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                cull_pipe_layout_, 0u, 1u, &sb.cull_set, 0u, nullptr);
    const VGeoPhasePush pc{0u};
    vk.cmd_push_constants(cmd, cull_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    const uint32_t groups = (sb.submitted_candidates + 63u) / 64u;
    vk.cmd_dispatch(cmd, groups, 1u, 1u);

    // Make Phase 1 indirect draw commands, visible clusters, and Phase 2 occluded candidates visible
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = gfx_read_stages | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &mb;
    vk.cmd_pipeline_barrier2(cmd, &dep);
}

void VirtualGeometryRenderer::record_cull_phase2(VkCommandBuffer cmd, uint32_t frame_slot) {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) return;
    const SlotResources& sb = slots_[frame_slot];
    const auto& vk = ctx_->vk();

    if (sb.submitted_candidates > 0u) {
        const VkPipelineStageFlags2 gfx_read_stages =
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
            (ctx_->has_mesh_shader()
                ? (VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT)
                : 0ULL);

        // The phase 1 draw reads the counters and cluster list that this shader can write. The Hi-Z build in
        // between already waits for that draw's depth, so this ordering adds no stall.
        VkMemoryBarrier2 after_draw{};
        after_draw.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        after_draw.srcStageMask = gfx_read_stages;
        after_draw.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        VkDependencyInfo after_draw_dep{};
        after_draw_dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        after_draw_dep.memoryBarrierCount = 1u;
        after_draw_dep.pMemoryBarriers = &after_draw;
        vk.cmd_pipeline_barrier2(cmd, &after_draw_dep);

        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipeline_);
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    cull_pipe_layout_, 0u, 1u, &sb.cull_set, 0u, nullptr);
        const VGeoPhasePush pc{1u};
        vk.cmd_push_constants(cmd, cull_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        // Offset 32 in GpuVGeoCounters holds VkDispatchIndirectCommand (phase2_cull_x/y/z)
        vk.cmd_dispatch_indirect(cmd, sb.counters_buf.buffer, 32u);

        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = gfx_read_stages | VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                           VK_ACCESS_2_TRANSFER_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vk.cmd_pipeline_barrier2(cmd, &dep);

        // Copy final telemetry counters to host-visible readback buffer (non-stalling)
        const VkBufferCopy cpy{0u, 0u, sizeof(GpuVGeoCounters)};
        vk.cmd_copy_buffer(cmd, sb.counters_buf.buffer, sb.readback_buf.buffer, 1u, &cpy);
    }
}

void VirtualGeometryRenderer::record_draw_phase(VkCommandBuffer cmd,
                                                uint32_t frame_slot,
                                                uint32_t phase,
                                                VkDescriptorSet pbr_nextgen_set,
                                                VkDescriptorSet bindless_tex_set,
                                                VkImageView hdr_view,
                                                VkImageView velocity_view,
                                                VkImageView normal_roughness_view,
                                                VkImageView reactive_view,
                                                VkImageView depth_view,
                                                uint32_t width,
                                                uint32_t height) {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) return;
    const SlotResources& sb = slots_[frame_slot];
    if (sb.submitted_candidates == 0u) return;

    const auto& vk = ctx_->vk();

    VkRenderingAttachmentInfo color_atts[4]{};
    const VkImageView views[4] = {hdr_view, velocity_view, normal_roughness_view, reactive_view};
    for (int i = 0; i < 4; ++i) {
        color_atts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color_atts[i].imageView = views[i];
        color_atts[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        color_atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    VkRenderingAttachmentInfo depth_att{};
    depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depth_att.imageView = depth_view;
    depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = VkRect2D{{0, 0}, {width, height}};
    ri.layerCount = 1u;
    ri.colorAttachmentCount = 4u;
    ri.pColorAttachments = color_atts;
    ri.pDepthAttachment = &depth_att;

    vk.cmd_begin_rendering(cmd, &ri);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {width, height}};
    vk.cmd_set_viewport(cmd, 0u, 1u, &vp);
    vk.cmd_set_scissor(cmd, 0u, 1u, &sc);

    const VkDescriptorSet sets[3] = {
        pbr_nextgen_set,
        bindless_tex_set,
        (phase == 0u) ? sb.draw_set_phase1 : sb.draw_set_phase2,
    };

    if (mesh_shader_active()) {
        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh_pipeline_);
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    mesh_pipe_layout_, 0u, 3u, sets, 0u, nullptr);
        const VGeoPhasePush pc{phase};
        vk.cmd_push_constants(cmd, mesh_pipe_layout_,
                              VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT,
                              0u, sizeof(pc), &pc);
        const VkDeviceSize task_cmd_off = (phase == 0u) ? 0u : 16u;
        vk.cmd_draw_mesh_tasks_indirect_ext(cmd, sb.counters_buf.buffer, task_cmd_off, 1u, 16u);
    } else {
        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, indirect_pipeline_);
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    indirect_pipe_layout_, 0u, 3u, sets, 0u, nullptr);
        const VkDeviceSize zero_off = 0u;
        vk.cmd_bind_vertex_buffers(cmd, 0u, 1u, &vgeo_vertex_buf_.buffer, &zero_off);
        vk.cmd_bind_index_buffer(cmd, flat_index_buf_.buffer, 0u, VK_INDEX_TYPE_UINT32);
        const VkBuffer ind_buf = (phase == 0u) ? sb.phase1_ind_buf.buffer : sb.phase2_ind_buf.buffer;
        const VkDeviceSize count_off = (phase == 0u) ? 12u : 28u;
        vk.cmd_draw_indexed_indirect_count(
            cmd, ind_buf, 0u, sb.counters_buf.buffer, count_off,
            sb.visible_capacity, sizeof(VkDrawIndexedIndirectCommand));
    }

    vk.cmd_end_rendering(cmd);
}

void VirtualGeometryRenderer::record_hiz_build(VkCommandBuffer cmd, bool mark_history_valid) {
    if (!initialized_ || hiz_mip_count_ == 0u) return;
    const auto& vk = ctx_->vk();

    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hiz_pipeline_);

    uint32_t src_w = hiz_width_;
    uint32_t src_h = hiz_height_;
    for (uint32_t m = 0u; m < hiz_mip_count_; ++m) {
        const uint32_t dst_w = (m == 0u) ? hiz_width_ : std::max(1u, src_w >> 1u);
        const uint32_t dst_h = (m == 0u) ? hiz_height_ : std::max(1u, src_h >> 1u);

        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    hiz_pipe_layout_, 0u, 1u, &hiz_mip_sets_[m], 0u, nullptr);
        const HizBuildPush pc{src_w, src_h, dst_w, dst_h, (m == 0u) ? 1u : 0u};
        vk.cmd_push_constants(cmd, hiz_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vk.cmd_dispatch(cmd, (dst_w + 7u) / 8u, (dst_h + 7u) / 8u, 1u);

        if (m + 1u < hiz_mip_count_) {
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

        src_w = dst_w;
        src_h = dst_h;
    }

    if (mark_history_valid) {
        prev_hiz_valid_ = true;
    }
}

void VirtualGeometryRenderer::readback_slot_stats(uint32_t frame_slot) noexcept {
    if (!initialized_ || frame_slot >= kMaxFramesInFlight) return;
    SlotResources& sb = slots_[frame_slot];
    if (!sb.has_submitted_readback || !sb.readback_buf.alloc.mapped) {
        return;
    }
    GpuVGeoCounters c{};
    std::memcpy(&c, sb.readback_buf.alloc.mapped, sizeof(c));

    gpu_stats_.cut_selected_clusters = c.cut_selected;
    gpu_stats_.frustum_culled_clusters = c.frustum_culled;
    gpu_stats_.cone_culled_clusters = c.cone_culled;
    gpu_stats_.hiz_occluded_clusters = c.hiz_occluded_final;
    gpu_stats_.phase1_visible_clusters = std::min(c.phase1_visible, sb.visible_capacity);
    gpu_stats_.phase2_visible_clusters = std::min(c.phase2_visible, sb.visible_capacity);
    gpu_stats_.drawn_clusters = gpu_stats_.phase1_visible_clusters + gpu_stats_.phase2_visible_clusters;
    gpu_stats_.drawn_triangles = c.phase1_drawn_tris + c.phase2_drawn_tris;
    gpu_stats_.using_mesh_shaders = mesh_shader_active();
}

} // namespace stratum::render
