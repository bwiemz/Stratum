#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_barriers.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/rhi/shader_inspector.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#if defined(STRATUM_ENABLE_OPENGL)
#include "stratum/rhi/gl_rhi_backend.hpp"
#endif
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/rhi/vk_rhi_backend.hpp"
#include "stratum/rhi/wgpu_rhi_backend.hpp"
#include "stratum_shaders.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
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

struct TonemapPush {
    Float4 dof_params{10.0f, 0.0f, 50.0f, 0.0f}; // x=focus_dist, y=aperture, z=focal_length, w=letterbox_aspect
    Float4 fade_rgba{0.0f, 0.0f, 0.0f, 0.0f};    // rgb=color, a=opacity
    Float4 cine_misc{0.0f, -1.0f, 0.1f, 500.0f}; // x=exposure_override, y=bloom_override, z=near_z, w=far_z
};
static_assert(sizeof(TonemapPush) == 48);

struct IblPush {
    uint32_t mode = 0;
    uint32_t face = 0;
    uint32_t size = 0;
    float roughness = 0.0f;
    float sun_dir_intensity[4]{-0.4f, -1.0f, -0.3f, 3.0f};
    float sky_ambient[4]{0.12f, 0.14f, 0.18f, 1.0f};
};
static_assert(sizeof(IblPush) == 48);

struct ShadowMatrixPush {
    Mat4 light_vp{};
};
static_assert(sizeof(ShadowMatrixPush) == 64);

Float4 transform_local_sphere(const float rows[12], const float local_s[4]) noexcept {
    const float cx = rows[0] * local_s[0] + rows[1] * local_s[1] + rows[2] * local_s[2] + rows[3];
    const float cy = rows[4] * local_s[0] + rows[5] * local_s[1] + rows[6] * local_s[2] + rows[7];
    const float cz = rows[8] * local_s[0] + rows[9] * local_s[1] + rows[10] * local_s[2] + rows[11];
    const float sx = std::sqrt(rows[0] * rows[0] + rows[4] * rows[4] + rows[8] * rows[8]);
    const float sy = std::sqrt(rows[1] * rows[1] + rows[5] * rows[5] + rows[9] * rows[9]);
    const float sz = std::sqrt(rows[2] * rows[2] + rows[6] * rows[6] + rows[10] * rows[10]);
    const float max_s = std::max({sx, sy, sz, 1e-4f});
    return Float4{cx, cy, cz, local_s[3] * max_s};
}

// Worker-owned Vulkan pipeline + isolated per-job VkPipelineCache payload.
// Destroys both handles safely if a job is cancelled, superseded, or abandoned at shutdown.
struct VulkanPrewarmPayload {
    const rhi::VkDispatchTable* vk = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineCache local_cache = VK_NULL_HANDLE;
    uint64_t spv_hash = 0ULL;
    uint64_t content_hash = 0ULL;
    rhi::ShaderComplexityStats complexity{};
    std::vector<CustomMaterialParamSlot> parameter_slots;

    ~VulkanPrewarmPayload() noexcept {
        if (vk != nullptr && device != VK_NULL_HANDLE) {
            if (pipeline != VK_NULL_HANDLE && vk->destroy_pipeline) {
                vk->destroy_pipeline(device, pipeline, nullptr);
                pipeline = VK_NULL_HANDLE;
            }
            if (local_cache != VK_NULL_HANDLE && vk->destroy_pipeline_cache) {
                vk->destroy_pipeline_cache(device, local_cache, nullptr);
                local_cache = VK_NULL_HANDLE;
            }
        }
    }
};

// Pure thread-safe Vulkan custom material PSO compiler executed on background prewarm workers.
// Uses an isolated worker-local VkPipelineCache (zero contention with main thread's VkPipelineCache).
[[nodiscard]] Status compile_custom_material_vk_pipeline(
    const rhi::VkDispatchTable& vk,
    VkDevice dev,
    VkPipelineLayout pipe_layout,
    bool has_independent_blend,
    std::span<const uint32_t> vert_spv,
    std::span<const uint32_t> frag_spv,
    bool alpha_blend,
    std::span<const uint8_t> seed_pso_blob,
    VkPipeline& out_pipe,
    VkPipelineCache& out_local_cache,
    std::vector<uint8_t>& out_pso_blob,
    bool& out_seed_rejected) {
    out_pipe = VK_NULL_HANDLE;
    out_local_cache = VK_NULL_HANDLE;
    out_pso_blob.clear();
    out_seed_rejected = false;

    if (dev == VK_NULL_HANDLE || pipe_layout == VK_NULL_HANDLE ||
        vert_spv.size() < 5u || frag_spv.size() < 5u ||
        frag_spv[0] != 0x07230203u || !vk.create_shader_module || !vk.create_graphics_pipelines) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid inputs for custom material PSO compile"));
    }

    if (vk.create_pipeline_cache) {
        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        pcci.initialDataSize = seed_pso_blob.size();
        pcci.pInitialData = seed_pso_blob.empty() ? nullptr : seed_pso_blob.data();
        VkResult pcr = vk.create_pipeline_cache(dev, &pcci, nullptr, &out_local_cache);
        if (pcr != VK_SUCCESS && !seed_pso_blob.empty()) {
            out_seed_rejected = true;
            pcci.initialDataSize = 0u;
            pcci.pInitialData = nullptr;
            pcr = vk.create_pipeline_cache(dev, &pcci, nullptr, &out_local_cache);
        }
        if (pcr != VK_SUCCESS) {
            out_local_cache = VK_NULL_HANDLE;
        }
    }

    auto destroy_local_cache = [&]() noexcept {
        if (out_local_cache != VK_NULL_HANDLE && vk.destroy_pipeline_cache) {
            vk.destroy_pipeline_cache(dev, out_local_cache, nullptr);
            out_local_cache = VK_NULL_HANDLE;
        }
    };

    VkShaderModuleCreateInfo vsmci{};
    vsmci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsmci.codeSize = vert_spv.size() * sizeof(uint32_t);
    vsmci.pCode = vert_spv.data();
    VkShaderModule vert_mod = VK_NULL_HANDLE;
    if (vk.create_shader_module(dev, &vsmci, nullptr, &vert_mod) != VK_SUCCESS || vert_mod == VK_NULL_HANDLE) {
        destroy_local_cache();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Worker failed to create vertex shader module"));
    }

    VkShaderModuleCreateInfo fsmci{};
    fsmci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    fsmci.codeSize = frag_spv.size() * sizeof(uint32_t);
    fsmci.pCode = frag_spv.data();
    VkShaderModule frag_mod = VK_NULL_HANDLE;
    if (vk.create_shader_module(dev, &fsmci, nullptr, &frag_mod) != VK_SUCCESS || frag_mod == VK_NULL_HANDLE) {
        vk.destroy_shader_module(dev, vert_mod, nullptr);
        destroy_local_cache();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Worker failed to create fragment shader module"));
    }

    const VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag_mod, "main", nullptr},
    };
    const VkVertexInputBindingDescription vbind{0, sizeof(assets::PackedVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription pbr_attrs[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32_UINT, 12},
        {2, 0, VK_FORMAT_R32_UINT, 16},
        {3, 0, VK_FORMAT_R32_UINT, 20},
    };
    VkPipelineVertexInputStateCreateInfo visci{};
    visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    visci.vertexBindingDescriptionCount = 1;
    visci.pVertexBindingDescriptions = &vbind;
    visci.vertexAttributeDescriptionCount = 4;
    visci.pVertexAttributeDescriptions = pbr_attrs;

    VkPipelineInputAssemblyStateCreateInfo iasci{};
    iasci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    iasci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vsci.viewportCount = 1;
    vsci.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rsci{};
    rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rsci.polygonMode = VK_POLYGON_MODE_FILL;
    rsci.cullMode = alpha_blend ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
    rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rsci.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo msci{};
    msci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo dssci{};
    dssci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    dssci.depthTestEnable = VK_TRUE;
    dssci.depthWriteEnable = alpha_blend ? VK_FALSE : VK_TRUE;
    dssci.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState cbas[4]{};
    if (alpha_blend) {
        cbas[0].blendEnable = VK_TRUE;
        cbas[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cbas[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbas[0].colorBlendOp = VK_BLEND_OP_ADD;
        cbas[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbas[0].alphaBlendOp = VK_BLEND_OP_ADD;
        cbas[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        for (int i = 1; i < 3; ++i) {
            if (has_independent_blend) {
                cbas[i].blendEnable = VK_TRUE;
                cbas[i].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[i].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[i].colorBlendOp = VK_BLEND_OP_MAX;
                cbas[i].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[i].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[i].alphaBlendOp = VK_BLEND_OP_MAX;
                cbas[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
            } else {
                cbas[i] = cbas[0];
            }
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            cbas[i].blendEnable = VK_FALSE;
            cbas[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                     VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        }
    }

    VkPipelineColorBlendStateCreateInfo cbsci{};
    cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbsci.attachmentCount = alpha_blend ? 3u : 4u;
    cbsci.pAttachments = cbas;

    const VkDynamicState dyn_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };
    VkPipelineDynamicStateCreateInfo dsci{};
    dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsci.dynamicStateCount = 2;
    dsci.pDynamicStates = dyn_states;

    const VkFormat opaque_color_fmts[4] = {
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R16G16_SFLOAT,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R8_UNORM,
    };
    const VkFormat blend_color_fmts[3] = {
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R8_UNORM,
        VK_FORMAT_R8_UNORM,
    };
    VkPipelineRenderingCreateInfo prci{};
    prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount = alpha_blend ? 3u : 4u;
    prci.pColorAttachmentFormats = alpha_blend ? blend_color_fmts : opaque_color_fmts;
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
    gpci.layout = pipe_layout;

    const VkResult res = vk.create_graphics_pipelines(dev, out_local_cache, 1, &gpci, nullptr, &out_pipe);
    vk.destroy_shader_module(dev, frag_mod, nullptr);
    vk.destroy_shader_module(dev, vert_mod, nullptr);
    if (res != VK_SUCCESS || out_pipe == VK_NULL_HANDLE) {
        destroy_local_cache();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Worker failed to create custom material VkPipeline"));
    }

    if (out_local_cache != VK_NULL_HANDLE && vk.get_pipeline_cache_data) {
        for (int attempt = 0; attempt < 3; ++attempt) {
            size_t sz = 0u;
            VkResult cr = vk.get_pipeline_cache_data(dev, out_local_cache, &sz, nullptr);
            if ((cr != VK_SUCCESS && cr != VK_INCOMPLETE) || sz == 0u ||
                sz > rhi::kMaxPrewarmCachePayloadBytes / 2u) {
                break;
            }
            out_pso_blob.resize(sz);
            size_t actual_sz = sz;
            cr = vk.get_pipeline_cache_data(dev, out_local_cache, &actual_sz, out_pso_blob.data());
            if (cr == VK_SUCCESS) {
                out_pso_blob.resize(actual_sz);
                break;
            }
            out_pso_blob.clear();
            if (cr != VK_INCOMPLETE) {
                break;
            }
        }
    }

    return {};
}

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

VkShaderModule Renderer::create_shader_module_named(std::string_view spv_filename,
                                                    const uint32_t* embedded_code,
                                                    size_t embedded_size_bytes) {
    if (!resolved_shader_dir_.empty() && !spv_filename.empty()) {
        const std::filesystem::path candidate = resolved_shader_dir_ / spv_filename;
        std::error_code ec;
        if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
            if (auto loaded = rhi::load_spirv_binary(candidate); loaded.has_value()) {
                VkShaderModule mod = create_shader_module(
                    loaded->data(), loaded->size() * sizeof(uint32_t));
                if (mod != VK_NULL_HANDLE) {
                    ++external_shaders_loaded_;
                    return mod;
                }
            }
        }
    }
    return create_shader_module(embedded_code, embedded_size_bytes);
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

    rhi::register_gpu_rhi_backends();

    config_ = config;
    config_.shadow_map_size = std::max<uint32_t>(config_.shadow_map_size, 256u);
    config_.csm_shadow_map_size = std::max<uint32_t>(config_.csm_shadow_map_size, 256u);

    auto init_alt_backend = [&](rhi::RhiBackendKind target_kind) -> Status {
        rhi::RhiDeviceConfig dcfg{};
        dcfg.preferred_backend = target_kind;
        dcfg.headless = config_.headless;
        dcfg.width = config_.width;
        dcfg.height = config_.height;
        dcfg.shadow_map_size = (target_kind == rhi::RhiBackendKind::Software)
            ? std::min<uint32_t>(config_.shadow_map_size, 512u)
            : config_.shadow_map_size;
        dcfg.exposure = config_.exposure;
        dcfg.shadow_ortho_half_extent = config_.shadow_ortho_half_extent;
        dcfg.shadow_bias = config_.shadow_bias;
        dcfg.ambient_color = config_.ambient_color;
        dcfg.enable_validation = config_.enable_validation;
        dcfg.enable_bloom = config_.enable_bloom;
        dcfg.bloom_intensity = config_.enable_bloom ? 0.35f : 0.0f;
        dcfg.enable_atmosphere = config_.enable_atmosphere;
        dcfg.enable_pbr_maps = config_.enable_pbr_maps;
        dcfg.window = config_.window;

        std::unique_ptr<rhi::IRhiDevice> dev;
        if (target_kind == rhi::RhiBackendKind::OpenGL) {
#if defined(STRATUM_ENABLE_OPENGL)
            dev = std::make_unique<rhi::GlRhiBackend>();
#else
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "OpenGL backend disabled at build time (-DSTRATUM_ENABLE_OPENGL=OFF)"));
#endif
        } else if (target_kind == rhi::RhiBackendKind::Software) {
            dev = std::make_unique<rhi::SoftwareRhiBackend>();
        } else {
            auto created = rhi::create_rhi_device(target_kind);
            if (!created) return std::unexpected(created.error());
            dev = std::move(*created);
        }
        if (auto st = dev->init(dcfg); !st) {
            return st;
        }
        alt_backend_ = std::move(dev);
        alt_backend_->set_debug_view_mode(debug_view_mode_);
        active_backend_ = alt_backend_->backend_kind();
        render_width_ = config_.width;
        render_height_ = config_.height;
        frame_index_ = 0u;
        last_stats_ = FrameStats{};
        hitch_tracker_.set_hitch_threshold_ms(config_.hitch_threshold_ms);
        hitch_tracker_.reset();
        core_cache_hits_ = 0ULL;
        core_cache_misses_ = 0ULL;
        core_cache_invalidations_ = 0ULL;
        core_cache_quarantined_ = 0ULL;
        fallback_draws_while_compiling_ = 0ULL;
        promoted_pipelines_ = 0ULL;
        deferred_pipelines_destroyed_ = 0ULL;
        initialized_ = true;
        return {};
    };

    if (config_.backend != rhi::RhiBackendKind::Auto &&
        config_.backend != rhi::RhiBackendKind::Vulkan) {
        if (auto st = init_alt_backend(config_.backend); !st) {
            shutdown();
            return st;
        }
        return {};
    }

    rhi::VkContextConfig vcfg{};
    vcfg.app_name = "Stratum";
    vcfg.enable_validation = config_.enable_validation;
    vcfg.require_validation = config_.require_validation;
    vcfg.enable_sync_validation = config_.enable_sync_validation;
    vcfg.enable_best_practices = config_.enable_best_practices;
    vcfg.enable_gpu_assisted = config_.enable_gpu_assisted;
    vcfg.allowed_vuids = config_.allowed_validation_vuids;
    vcfg.enable_surface = !config_.headless;
    vcfg.enable_hdr_swapchain = config_.enable_hdr_swapchain;
    vcfg.device_selection = config_.device_selection;
    vcfg.initial_slab_bytes = 4ULL * 1024ULL * 1024ULL;
    vcfg.slab_bytes = 16ULL * 1024ULL * 1024ULL;
    vcfg.pipeline_cache_dir = config_.pipeline_cache_dir;
    vcfg.enable_pipeline_cache = config_.enable_pipeline_cache;

    if (!config_.headless && config_.window) {
        vcfg.instance_extensions = config_.window->get_vulkan_instance_extensions();
    }

    auto env_flag_set = [](const char* name) noexcept -> bool {
        const char* v = std::getenv(name);
        if (!v || v[0] == '\0') return false;
        const std::string_view sv(v);
        return sv == "1" || sv == "true" || sv == "TRUE" ||
               sv == "on" || sv == "ON" || sv == "yes" || sv == "YES";
    };

    auto allow_auto_fallback = [&](const Error& err) -> bool {
        if (config_.backend != rhi::RhiBackendKind::Auto) return false;
        if (!config_.device_selection.is_empty()) return false;
        const auto env_sel = rhi::parse_vk_device_selection_from_env();
        if (!env_sel.has_value() || !env_sel->is_empty()) return false;
        if (err.code == ErrorCode::ValidationError ||
            err.code == ErrorCode::InvalidArgument ||
            err.code == ErrorCode::NotFound) {
            return false;
        }
        if (config_.require_validation || config_.enable_sync_validation) return false;
        if (env_flag_set("STRATUM_REQUIRE_VK_VALIDATION") ||
            env_flag_set("STRATUM_VK_SYNC_VALIDATION")) {
            return false;
        }
        return true;
    };

    if (auto st = ctx_.init_instance(vcfg); !st) {
        if (allow_auto_fallback(st.error())) {
            const RendererConfig saved = config_;
            shutdown();
            config_ = saved;
            if (auto gl_st = init_alt_backend(rhi::RhiBackendKind::OpenGL); gl_st) {
                return {};
            }
            if (auto sw_st = init_alt_backend(rhi::RhiBackendKind::Software); sw_st) {
                return {};
            }
        }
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
        if (allow_auto_fallback(st.error())) {
            const RendererConfig saved = config_;
            shutdown();
            config_ = saved;
            if (auto gl_st = init_alt_backend(rhi::RhiBackendKind::OpenGL); gl_st) {
                return {};
            }
            if (auto sw_st = init_alt_backend(rhi::RhiBackendKind::Software); sw_st) {
                return {};
            }
        }
        shutdown();
        return st;
    }
    active_backend_ = rhi::RhiBackendKind::Vulkan;

    {
        const rhi::ShaderDirResolution shader_res = rhi::resolve_shader_directory();
        resolved_shader_dir_ = shader_res.directory;
        resolved_shader_source_ = shader_res.source;
        external_shaders_loaded_ = 0u;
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

        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.minLod = 0.0f;
        sci.maxLod = static_cast<float>(kIblPrefilterMips);
        if (ctx_.vk().create_sampler(ctx_.device(), &sci, nullptr, &ibl_sampler_) != VK_SUCCESS) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create IBL sampler"));
        }
    }

    if (auto st = create_default_textures(); !st) {
        shutdown();
        return st;
    }

    update_internal_resolution();
    if (auto st = create_render_targets(render_width_, render_height_, config_.width, config_.height); !st) {
        shutdown();
        return st;
    }

    if (uses_nextgen_pbr() || config_.enable_bloom) {
        if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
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

    {
        ParticleRendererInit pinit{};
        pinit.ctx = &ctx_;
        pinit.bindless_set_layout = bindless_set_layout_;
        pinit.bindless_tex_set = bindless_tex_set_;
        pinit.depth_sampler = depth_sampler_;
        pinit.depth_view = depth_img_.view;
        pinit.scene_ubo_buffers = {frames_[0].ubo_buf.buffer, frames_[1].ubo_buf.buffer};
        pinit.scene_ubo_size = sizeof(GpuSceneUniforms);
        if (auto st = particle_renderer_.init(pinit); !st) {
            shutdown();
            return st;
        }
    }

    const VkFormat nextgen_vel_fmt = (velocity_img_.format != VK_FORMAT_UNDEFINED)
        ? velocity_img_.format : VK_FORMAT_R16G16_SFLOAT;
    const VkFormat nextgen_nr_fmt = (normal_roughness_img_.format != VK_FORMAT_UNDEFINED)
        ? normal_roughness_img_.format : VK_FORMAT_R16G16B16A16_SFLOAT;

    {
        TerrainRendererInit tinit{};
        tinit.ctx = &ctx_;
        tinit.pbr_nextgen_set_layout = pbr_nextgen_set_layout_;
        tinit.bindless_set_layout = bindless_set_layout_;
        tinit.hdr_format = hdr_img_.format;
        tinit.velocity_format = nextgen_vel_fmt;
        tinit.normal_roughness_format = nextgen_nr_fmt;
        tinit.depth_format = depth_img_.format;
        if (auto st = terrain_renderer_.init(tinit); !st) {
            shutdown();
            return st;
        }
    }

    {
        FoliageRendererInit finit{};
        finit.ctx = &ctx_;
        finit.pbr_nextgen_set_layout = pbr_nextgen_set_layout_;
        finit.bindless_set_layout = bindless_set_layout_;
        finit.scene_ubo_buffers = {frames_[0].ubo_buf.buffer, frames_[1].ubo_buf.buffer};
        finit.scene_ubo_size = sizeof(GpuSceneUniforms);
        finit.hdr_format = hdr_img_.format;
        finit.velocity_format = nextgen_vel_fmt;
        finit.normal_roughness_format = nextgen_nr_fmt;
        finit.depth_format = depth_img_.format;
        if (auto st = foliage_renderer_.init(finit); !st) {
            shutdown();
            return st;
        }
    }

    if (config_.enable_ddgi) {
        if (auto st = sync_ddgi_renderer_state(); !st) {
            shutdown();
            return st;
        }
    }

    if (config_.enable_virtual_geometry) {
        if (auto st = sync_vgeo_renderer_state(); !st) {
            shutdown();
            return st;
        }
    }

    if (config_.enable_virtual_texturing) {
        if (auto st = sync_vt_renderer_state(); !st) {
            shutdown();
            return st;
        }
    }

    if (config_.enable_ray_tracing) {
        if (auto st = sync_rt_renderer_state(); !st) {
            shutdown();
            return st;
        }
    }

    if (config_.enable_upscaling) {
        if (auto st = sync_upscaler_state(); !st) {
            shutdown();
            return st;
        }
    }

    if (config_.enable_cloth_hair) {
        if (auto st = sync_cloth_hair_state(); !st) {
            shutdown();
            return st;
        }
    }

    if (config_.enable_atmosphere || config_.enable_volumetric_clouds) {
        if (auto st = sync_atmosphere_state(); !st) {
            shutdown();
            return st;
        }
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
    ctx_.refresh_pipeline_cache_live_bytes();
    init_prewarm_subsystem();
    last_stats_ = FrameStats{};
    {
        const rhi::PipelineCacheStats& pcs = ctx_.pipeline_cache_stats();
        const rhi::ShaderCacheStats scs = rhi::global_shader_cache().stats();
        last_stats_.pipeline_cache_warm = pcs.warm_loaded;
        last_stats_.pipeline_cache_bytes = std::max(pcs.loaded_bytes, pcs.live_bytes);
        last_stats_.shader_cache_hits = scs.hits;
        last_stats_.shader_cache_misses = scs.misses;
    }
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

    // 1x1 typed fallback views (3D, 2DArray, Cube) cleared to deterministic black/white so Set 0
    // descriptors remain valid with initialized VRAM even on baseline PBR renders.
    auto r3d = ctx_.create_image_ex(
        1u, 1u, 1u, 1u, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_3D);
    if (!r3d) return std::unexpected(r3d.error());
    default_black_3d_img_ = *r3d;

    auto r2da = ctx_.create_image_ex(
        1u, 1u, 1u, 1u, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, kMaxCascades, 0u);
    if (!r2da) return std::unexpected(r2da.error());
    default_white_2d_array_img_ = *r2da;

    auto rcube = ctx_.create_image_ex(
        1u, 1u, 1u, 1u, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_CUBE,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 6u, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
    if (!rcube) return std::unexpected(rcube.error());
    default_black_cube_img_ = *rcube;

    auto rvtpt = ctx_.create_image_ex(
        1u, 1u, 1u, 1u, VK_FORMAT_R16G16_UINT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1u, 0u);
    if (!rvtpt) return std::unexpected(rvtpt.error());
    default_vt_page_table_img_ = *rvtpt;

    auto rvtfb = ctx_.create_image_ex(
        1u, 1u, 1u, 1u, VK_FORMAT_R32_UINT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D);
    if (!rvtfb) return std::unexpected(rvtfb.error());
    default_vt_feedback_img_ = *rvtfb;

    Status tst = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_.vk();
        const VkImageSubresourceRange rng3d{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        const VkImageSubresourceRange rng2da{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, kMaxCascades};
        const VkImageSubresourceRange rngcube{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 6u};
        const VkImageSubresourceRange rngvt{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

        VkImageMemoryBarrier2 to_dst[5]{};
        for (int i = 0; i < 5; ++i) {
            to_dst[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_dst[i].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            to_dst[i].srcAccessMask = VK_ACCESS_2_NONE;
            to_dst[i].dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            to_dst[i].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            to_dst[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            to_dst[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_dst[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_dst[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        }
        to_dst[0].image = default_black_3d_img_.image;
        to_dst[0].subresourceRange = rng3d;
        to_dst[1].image = default_white_2d_array_img_.image;
        to_dst[1].subresourceRange = rng2da;
        to_dst[2].image = default_black_cube_img_.image;
        to_dst[2].subresourceRange = rngcube;
        to_dst[3].image = default_vt_page_table_img_.image;
        to_dst[3].subresourceRange = rngvt;
        to_dst[4].image = default_vt_feedback_img_.image;
        to_dst[4].subresourceRange = rngvt;
        VkDependencyInfo dep0{};
        dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep0.imageMemoryBarrierCount = 5u;
        dep0.pImageMemoryBarriers = to_dst;
        vk.cmd_pipeline_barrier2(cmd, &dep0);

        VkClearColorValue clear_black{};
        clear_black.float32[0] = 0.0f;
        clear_black.float32[1] = 0.0f;
        clear_black.float32[2] = 0.0f;
        clear_black.float32[3] = 1.0f;
        VkClearColorValue clear_white{};
        clear_white.float32[0] = 1.0f;
        clear_white.float32[1] = 1.0f;
        clear_white.float32[2] = 1.0f;
        clear_white.float32[3] = 1.0f;
        VkClearColorValue clear_zero_u{};
        vk.cmd_clear_color_image(cmd, default_black_3d_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear_black, 1u, &rng3d);
        vk.cmd_clear_color_image(cmd, default_white_2d_array_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear_white, 1u, &rng2da);
        vk.cmd_clear_color_image(cmd, default_black_cube_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear_black, 1u, &rngcube);
        vk.cmd_clear_color_image(cmd, default_vt_page_table_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear_zero_u, 1u, &rngvt);
        vk.cmd_clear_color_image(cmd, default_vt_feedback_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear_zero_u, 1u, &rngvt);

        VkImageMemoryBarrier2 to_ro[5]{};
        for (int i = 0; i < 5; ++i) {
            to_ro[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_ro[i].srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            to_ro[i].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            to_ro[i].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            to_ro[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            to_ro[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_ro[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_ro[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_ro[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        }
        to_ro[0].image = default_black_3d_img_.image;
        to_ro[0].subresourceRange = rng3d;
        to_ro[1].image = default_white_2d_array_img_.image;
        to_ro[1].subresourceRange = rng2da;
        to_ro[2].image = default_black_cube_img_.image;
        to_ro[2].subresourceRange = rngcube;
        to_ro[3].image = default_vt_page_table_img_.image;
        to_ro[3].subresourceRange = rngvt;
        to_ro[4].image = default_vt_feedback_img_.image;
        to_ro[4].subresourceRange = rngvt;
        to_ro[4].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        to_ro[4].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkDependencyInfo dep1{};
        dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep1.imageMemoryBarrierCount = 5u;
        dep1.pImageMemoryBarriers = to_ro;
        vk.cmd_pipeline_barrier2(cmd, &dep1);
    });
    if (!tst) return tst;
    default_black_3d_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    default_white_2d_array_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    default_black_cube_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    default_vt_page_table_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    default_vt_feedback_img_.layout = VK_IMAGE_LAYOUT_GENERAL;
    return {};
}

void Renderer::destroy_textures() noexcept {
    for (DeferredTextureEviction& de : deferred_texture_evictions_) {
        if (de.image.is_valid()) {
            ctx_.destroy_image(de.image);
        }
    }
    deferred_texture_evictions_.clear();
    for (DeferredBufferEviction& db : deferred_buffer_evictions_) {
        if (db.buffer.is_valid()) {
            ctx_.destroy_buffer(db.buffer);
        }
    }
    deferred_buffer_evictions_.clear();
    deferred_mesh_evictions_.clear();
    uncompacted_dead_mesh_count_ = 0u;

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

    ctx_.destroy_image(default_vt_feedback_img_);
    ctx_.destroy_image(default_vt_page_table_img_);
    ctx_.destroy_image(default_black_cube_img_);
    ctx_.destroy_image(default_white_2d_array_img_);
    ctx_.destroy_image(default_black_3d_img_);
    ctx_.destroy_image(default_black_img_);
    ctx_.destroy_image(default_orm_img_);
    ctx_.destroy_image(default_normal_img_);
    ctx_.destroy_image(default_white_img_);
}

Status Renderer::create_render_targets(uint32_t render_w,
                                       uint32_t render_h,
                                       uint32_t display_w,
                                       uint32_t display_h) {
    destroy_render_targets();

    auto shadow_res = ctx_.create_image(
        config_.shadow_map_size, config_.shadow_map_size,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        core::GpuMemoryCategory::RenderGraph);
    if (!shadow_res) return std::unexpected(shadow_res.error());
    shadow_img_ = *shadow_res;

    auto hdr_res = ctx_.create_image(
        render_w, render_h,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        core::GpuMemoryCategory::RenderGraph);
    if (!hdr_res) return std::unexpected(hdr_res.error());
    hdr_img_ = *hdr_res;

    auto depth_res = ctx_.create_image(
        render_w, render_h,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        core::GpuMemoryCategory::RenderGraph);
    if (!depth_res) return std::unexpected(depth_res.error());
    depth_img_ = *depth_res;

    auto ldr_res = ctx_.create_image(
        display_w, display_h,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        core::GpuMemoryCategory::RenderGraph);
    if (!ldr_res) return std::unexpected(ldr_res.error());
    ldr_img_ = *ldr_res;

    auto react_res = ctx_.create_image(
        render_w, render_h,
        VK_FORMAT_R8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        core::GpuMemoryCategory::RenderGraph);
    if (!react_res) return std::unexpected(react_res.error());
    reactive_mask_img_ = *react_res;

    auto transp_res = ctx_.create_image(
        render_w, render_h,
        VK_FORMAT_R8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        core::GpuMemoryCategory::RenderGraph);
    if (!transp_res) return std::unexpected(transp_res.error());
    transparency_mask_img_ = *transp_res;

    auto exp_res = ctx_.create_image(
        1u, 1u,
        VK_FORMAT_R32_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        core::GpuMemoryCategory::RenderGraph);
    if (!exp_res) return std::unexpected(exp_res.error());
    exposure_img_ = *exp_res;

    shadow_state_ = RenderGraph::RGImageState{};
    hdr_state_ = RenderGraph::RGImageState{};
    depth_state_ = RenderGraph::RGImageState{};
    ldr_state_ = RenderGraph::RGImageState{};
    reactive_mask_state_ = RenderGraph::RGImageState{};
    transparency_mask_state_ = RenderGraph::RGImageState{};
    exposure_state_ = RenderGraph::RGImageState{};
    return {};
}

void Renderer::destroy_render_targets() noexcept {
    destroy_nextgen_targets();
    ctx_.destroy_image(exposure_img_);
    ctx_.destroy_image(transparency_mask_img_);
    ctx_.destroy_image(reactive_mask_img_);
    ctx_.destroy_image(ldr_img_);
    ctx_.destroy_image(depth_img_);
    ctx_.destroy_image(hdr_img_);
    ctx_.destroy_image(shadow_img_);
}

Status Renderer::ensure_nextgen_targets(uint32_t width, uint32_t height) {
    if (nextgen_targets_ready_ &&
        velocity_img_.width == width && velocity_img_.height == height &&
        csm_shadow_img_.width == config_.csm_shadow_map_size) {
        return {};
    }
    destroy_nextgen_targets();

    auto vel_res = ctx_.create_image(
        width, height,
        VK_FORMAT_R16G16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    if (!vel_res) return std::unexpected(vel_res.error());
    velocity_img_ = *vel_res;

    auto nr_res = ctx_.create_image(
        width, height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        core::GpuMemoryCategory::RenderGraph);
    if (!nr_res) {
        destroy_nextgen_targets();
        return std::unexpected(nr_res.error());
    }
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

    // Rank 11: 4-cascade CSM shadow map 2D array + per-cascade 2D layer views
    {
        auto csm_res = ctx_.create_image_ex(
            config_.csm_shadow_map_size, config_.csm_shadow_map_size, 1, 1,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            kMaxCascades, 0u);
        if (!csm_res) {
            destroy_nextgen_targets();
            return std::unexpected(csm_res.error());
        }
        csm_shadow_img_ = *csm_res;

        for (uint32_t c = 0; c < kMaxCascades; ++c) {
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = csm_shadow_img_.image;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = VK_FORMAT_D32_SFLOAT;
            ivci.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, c, 1};
            if (ctx_.vk().create_image_view(ctx_.device(), &ivci, nullptr, &csm_layer_views_[c]) != VK_SUCCESS) {
                destroy_nextgen_targets();
                return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create CSM layer view"));
            }
        }
    }

    // Rank 11: 2048x2048 4x4 local shadow atlas (spot + point shadows)
    {
        auto atlas_res = ctx_.create_image(
            kLocalShadowAtlasSize, kLocalShadowAtlasSize,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT);
        if (!atlas_res) {
            destroy_nextgen_targets();
            return std::unexpected(atlas_res.error());
        }
        local_shadow_atlas_img_ = *atlas_res;
    }

    // Rank 11: Split-sum IBL targets (BRDF LUT + Diffuse Irradiance Cube + GGX Prefilter Cube)
    {
        auto brdf_res = ctx_.create_image_ex(
            kIblBrdfLutSize, kIblBrdfLutSize, 1, 1,
            VK_FORMAT_R16G16B16A16_SFLOAT, // two channels used; shares ibl_prefilter.comp's output binding
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_2D);
        if (!brdf_res) {
            destroy_nextgen_targets();
            return std::unexpected(brdf_res.error());
        }
        ibl_brdf_lut_img_ = *brdf_res;

        auto irr_res = ctx_.create_image_ex(
            kIblIrradianceSize, kIblIrradianceSize, 1, 1,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_CUBE,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            6u, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
        if (!irr_res) {
            destroy_nextgen_targets();
            return std::unexpected(irr_res.error());
        }
        ibl_irradiance_img_ = *irr_res;

        auto pref_res = ctx_.create_image_ex(
            kIblPrefilterSize, kIblPrefilterSize, 1, kIblPrefilterMips,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_CUBE,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            6u, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
        if (!pref_res) {
            destroy_nextgen_targets();
            return std::unexpected(pref_res.error());
        }
        ibl_prefilter_img_ = *pref_res;
    }

    // Initialize GI, TAA, IBL images to SHADER_READ_ONLY_OPTIMAL and clear CSM & Local Shadow Atlas to 1.0
    Status st = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx_.vk();
        std::vector<VkImageMemoryBarrier2> bars;
        bars.reserve(kMaxFramesInFlight * 2 + 5);

        auto push_ro = [&](VkImage img, VkImageAspectFlags aspect, uint32_t mips, uint32_t layers) {
            VkImageMemoryBarrier2 b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            b.srcAccessMask = VK_ACCESS_2_NONE;
            b.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img;
            b.subresourceRange = VkImageSubresourceRange{aspect, 0, mips, 0, layers};
            bars.push_back(b);
        };

        auto push_clear_dst = [&](VkImage img) {
            VkImageMemoryBarrier2 b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            b.srcAccessMask = VK_ACCESS_2_NONE;
            b.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img;
            b.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            bars.push_back(b);
        };

        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            push_clear_dst(gi_probe_imgs_[i].image);
            push_clear_dst(taa_history_imgs_[i].image);
        }
        push_ro(ibl_brdf_lut_img_.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
        push_ro(ibl_irradiance_img_.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 6);
        push_ro(ibl_prefilter_img_.image, VK_IMAGE_ASPECT_COLOR_BIT, kIblPrefilterMips, 6);

        // Transition CSM & Local Shadow Atlas to DEPTH_ATTACHMENT_OPTIMAL to clear to 1.0
        auto push_depth_att = [&](VkImage img, uint32_t layers) {
            VkImageMemoryBarrier2 b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            b.srcAccessMask = VK_ACCESS_2_NONE;
            b.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            b.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img;
            b.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
            bars.push_back(b);
        };
        push_depth_att(csm_shadow_img_.image, kMaxCascades);
        push_depth_att(local_shadow_atlas_img_.image, 1);

        VkDependencyInfo dep0{};
        dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep0.imageMemoryBarrierCount = static_cast<uint32_t>(bars.size());
        dep0.pImageMemoryBarriers = bars.data();
        vk.cmd_pipeline_barrier2(cmd, &dep0);

        // Zero-initialize GI probe 3D volumes and TAA history targets so mid-run resizes never read stale VRAM
        const VkClearColorValue zero_col{{0.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange color_rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        std::vector<VkImageMemoryBarrier2> clear_to_ro;
        clear_to_ro.reserve(kMaxFramesInFlight * 2u);
        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            vk.cmd_clear_color_image(cmd, gi_probe_imgs_[i].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1u, &color_rng);
            vk.cmd_clear_color_image(cmd, taa_history_imgs_[i].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1u, &color_rng);
            auto push_post = [&](VkImage img) {
                VkImageMemoryBarrier2 b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
                b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                b.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = img;
                b.subresourceRange = color_rng;
                clear_to_ro.push_back(b);
            };
            push_post(gi_probe_imgs_[i].image);
            push_post(taa_history_imgs_[i].image);
        }
        VkDependencyInfo dep_clr{};
        dep_clr.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep_clr.imageMemoryBarrierCount = static_cast<uint32_t>(clear_to_ro.size());
        dep_clr.pImageMemoryBarriers = clear_to_ro.data();
        vk.cmd_pipeline_barrier2(cmd, &dep_clr);

        for (uint32_t c = 0; c < kMaxCascades; ++c) {
            VkRenderingAttachmentInfo datt{};
            datt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            datt.imageView = csm_layer_views_[c];
            datt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            datt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            datt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            datt.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};

            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = VkRect2D{{0, 0}, {csm_shadow_img_.width, csm_shadow_img_.height}};
            ri.layerCount = 1;
            ri.pDepthAttachment = &datt;
            vk.cmd_begin_rendering(cmd, &ri);
            vk.cmd_end_rendering(cmd);
        }
        {
            VkRenderingAttachmentInfo datt{};
            datt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            datt.imageView = local_shadow_atlas_img_.view;
            datt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            datt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            datt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            datt.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};

            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = VkRect2D{{0, 0}, {local_shadow_atlas_img_.width, local_shadow_atlas_img_.height}};
            ri.layerCount = 1;
            ri.pDepthAttachment = &datt;
            vk.cmd_begin_rendering(cmd, &ri);
            vk.cmd_end_rendering(cmd);
        }

        VkImageMemoryBarrier2 to_ro[2]{};
        for (int k = 0; k < 2; ++k) {
            to_ro[k].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_ro[k].srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            to_ro[k].srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            to_ro[k].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            to_ro[k].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            to_ro[k].oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            to_ro[k].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_ro[k].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_ro[k].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        }
        to_ro[0].image = csm_shadow_img_.image;
        to_ro[0].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, kMaxCascades};
        to_ro[1].image = local_shadow_atlas_img_.image;
        to_ro[1].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};

        VkDependencyInfo dep1{};
        dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep1.imageMemoryBarrierCount = 2;
        dep1.pImageMemoryBarriers = to_ro;
        vk.cmd_pipeline_barrier2(cmd, &dep1);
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
    csm_shadow_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    local_shadow_atlas_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ibl_brdf_lut_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ibl_irradiance_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ibl_prefilter_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    csm_shadow_state_ = init_ro;
    local_shadow_atlas_state_ = init_ro;
    ibl_generated_ = false;
    nextgen_targets_ready_ = true;
    return {};
}

void Renderer::destroy_nextgen_targets() noexcept {
    if (ctx_.is_initialized() && ctx_.vk().destroy_image_view) {
        for (VkImageView& v : csm_layer_views_) {
            if (v != VK_NULL_HANDLE) {
                ctx_.vk().destroy_image_view(ctx_.device(), v, nullptr);
                v = VK_NULL_HANDLE;
            }
        }
    } else {
        csm_layer_views_.fill(VK_NULL_HANDLE);
    }
    ctx_.destroy_image(ibl_prefilter_img_);
    ctx_.destroy_image(ibl_irradiance_img_);
    ctx_.destroy_image(ibl_brdf_lut_img_);
    ctx_.destroy_image(local_shadow_atlas_img_);
    ctx_.destroy_image(csm_shadow_img_);
    csm_shadow_state_ = RenderGraph::RGImageState{};
    local_shadow_atlas_state_ = RenderGraph::RGImageState{};
    ibl_generated_ = false;
    ibl_last_sun_dir_int_ = Float4{0.0f, 0.0f, 0.0f, -1.0f};
    ibl_last_ambient_ = Float3{-1.0f, -1.0f, -1.0f};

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

Status Renderer::generate_ibl_maps(Vec3 sun_dir, float sun_intensity, Float3 ambient_color) {
    if (!ctx_.is_initialized() ||
        !ibl_brdf_lut_img_.is_valid() ||
        !ibl_irradiance_img_.is_valid() ||
        !ibl_prefilter_img_.is_valid() ||
        ibl_prefilter_pipeline_ == VK_NULL_HANDLE) {
        return {};
    }

    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();

    constexpr uint32_t kTotalSets = 1u + 6u + kIblPrefilterMips * 6u; // 37
    const VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kTotalSets};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = kTotalSets;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &psz;
    VkDescriptorPool temp_pool = VK_NULL_HANDLE;
    if (vk.create_descriptor_pool(dev, &dpci, nullptr, &temp_pool) != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create temporary IBL descriptor pool"));
    }

    std::array<VkImageView, 6> irr_views{};
    std::array<VkImageView, kIblPrefilterMips * 6> pref_views{};

    auto cleanup_temp = [&]() noexcept {
        for (VkImageView& v : irr_views) {
            if (v != VK_NULL_HANDLE) {
                vk.destroy_image_view(dev, v, nullptr);
                v = VK_NULL_HANDLE;
            }
        }
        for (VkImageView& v : pref_views) {
            if (v != VK_NULL_HANDLE) {
                vk.destroy_image_view(dev, v, nullptr);
                v = VK_NULL_HANDLE;
            }
        }
        if (temp_pool != VK_NULL_HANDLE) {
            vk.destroy_descriptor_pool(dev, temp_pool, nullptr);
            temp_pool = VK_NULL_HANDLE;
        }
    };

    for (uint32_t f = 0; f < 6u; ++f) {
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = ibl_irradiance_img_.image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        ivci.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, f, 1};
        if (vk.create_image_view(dev, &ivci, nullptr, &irr_views[f]) != VK_SUCCESS) {
            cleanup_temp();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create IBL irradiance face view"));
        }
    }

    for (uint32_t m = 0; m < kIblPrefilterMips; ++m) {
        for (uint32_t f = 0; f < 6u; ++f) {
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = ibl_prefilter_img_.image;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            ivci.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, m, 1, f, 1};
            if (vk.create_image_view(dev, &ivci, nullptr, &pref_views[m * 6u + f]) != VK_SUCCESS) {
                cleanup_temp();
                return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create IBL prefilter mip-face view"));
            }
        }
    }

    std::array<VkDescriptorSetLayout, kTotalSets> layouts{};
    layouts.fill(ibl_prefilter_set_layout_);
    std::array<VkDescriptorSet, kTotalSets> sets{};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = temp_pool;
    dsai.descriptorSetCount = kTotalSets;
    dsai.pSetLayouts = layouts.data();
    if (vk.allocate_descriptor_sets(dev, &dsai, sets.data()) != VK_SUCCESS) {
        cleanup_temp();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to allocate temporary IBL descriptor sets"));
    }

    std::array<VkDescriptorImageInfo, kTotalSets> img_infos{};
    std::array<VkWriteDescriptorSet, kTotalSets> writes{};
    auto write_output = [&](uint32_t set_idx, VkImageView view) {
        img_infos[set_idx] = VkDescriptorImageInfo{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
        writes[set_idx].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[set_idx].dstSet = sets[set_idx];
        writes[set_idx].dstBinding = 0u;
        writes[set_idx].descriptorCount = 1;
        writes[set_idx].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[set_idx].pImageInfo = &img_infos[set_idx];
    };
    write_output(0u, ibl_brdf_lut_img_.view);
    for (uint32_t f = 0; f < 6u; ++f) {
        write_output(1u + f, irr_views[f]);
    }
    for (uint32_t m = 0; m < kIblPrefilterMips; ++m) {
        for (uint32_t f = 0; f < 6u; ++f) {
            write_output(7u + m * 6u + f, pref_views[m * 6u + f]);
        }
    }
    vk.update_descriptor_sets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    const Vec3 sd = (length_sq(sun_dir) > 1e-6f) ? normalize(sun_dir) : normalize(Vec3(-0.4f, -1.0f, -0.3f));

    Status st = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier2 to_gen[3]{};
        for (int i = 0; i < 3; ++i) {
            to_gen[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_gen[i].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            to_gen[i].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            to_gen[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            to_gen[i].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            to_gen[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            to_gen[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_gen[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        }
        to_gen[0].oldLayout = ibl_brdf_lut_img_.layout;
        to_gen[0].image = ibl_brdf_lut_img_.image;
        to_gen[0].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        to_gen[1].oldLayout = ibl_irradiance_img_.layout;
        to_gen[1].image = ibl_irradiance_img_.image;
        to_gen[1].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6};
        to_gen[2].oldLayout = ibl_prefilter_img_.layout;
        to_gen[2].image = ibl_prefilter_img_.image;
        to_gen[2].subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, kIblPrefilterMips, 0, 6};

        VkDependencyInfo dep0{};
        dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep0.imageMemoryBarrierCount = 3;
        dep0.pImageMemoryBarriers = to_gen;
        vk.cmd_pipeline_barrier2(cmd, &dep0);

        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ibl_prefilter_pipeline_);

        IblPush pc{};
        pc.sun_dir_intensity[0] = sd.x;
        pc.sun_dir_intensity[1] = sd.y;
        pc.sun_dir_intensity[2] = sd.z;
        pc.sun_dir_intensity[3] = std::max(0.0f, sun_intensity);
        pc.sky_ambient[0] = ambient_color.x;
        pc.sky_ambient[1] = ambient_color.y;
        pc.sky_ambient[2] = ambient_color.z;
        pc.sky_ambient[3] = 1.0f;

        // Mode 0: Split-sum BRDF LUT (256x256)
        pc.mode = 0u;
        pc.face = 0u;
        pc.size = kIblBrdfLutSize;
        pc.roughness = 0.0f;
        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    ibl_prefilter_pipe_layout_, 0, 1, &sets[0], 0, nullptr);
        vk.cmd_push_constants(cmd, ibl_prefilter_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vk.cmd_dispatch(cmd, (kIblBrdfLutSize + 7u) / 8u, (kIblBrdfLutSize + 7u) / 8u, 1u);

        // Mode 1: Diffuse Irradiance Cubemap (32x32x6)
        pc.mode = 1u;
        pc.size = kIblIrradianceSize;
        pc.roughness = 1.0f;
        for (uint32_t f = 0; f < 6u; ++f) {
            pc.face = f;
            vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        ibl_prefilter_pipe_layout_, 0, 1, &sets[1u + f], 0, nullptr);
            vk.cmd_push_constants(cmd, ibl_prefilter_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vk.cmd_dispatch(cmd, (kIblIrradianceSize + 7u) / 8u, (kIblIrradianceSize + 7u) / 8u, 1u);
        }

        // Mode 2: Specular GGX Prefilter Cubemap (128x128x6, 5 mips)
        pc.mode = 2u;
        for (uint32_t m = 0; m < kIblPrefilterMips; ++m) {
            const uint32_t mip_sz = std::max(1u, kIblPrefilterSize >> m);
            pc.size = mip_sz;
            pc.roughness = static_cast<float>(m) / static_cast<float>(kIblPrefilterMips - 1u);
            for (uint32_t f = 0; f < 6u; ++f) {
                pc.face = f;
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            ibl_prefilter_pipe_layout_, 0, 1, &sets[7u + m * 6u + f], 0, nullptr);
                vk.cmd_push_constants(cmd, ibl_prefilter_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vk.cmd_dispatch(cmd, (mip_sz + 7u) / 8u, (mip_sz + 7u) / 8u, 1u);
            }
        }

        VkImageMemoryBarrier2 to_ro[3]{};
        for (int i = 0; i < 3; ++i) {
            to_ro[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_ro[i].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            to_ro[i].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            to_ro[i].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            to_ro[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            to_ro[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            to_ro[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_ro[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_ro[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_ro[i].image = to_gen[i].image;
            to_ro[i].subresourceRange = to_gen[i].subresourceRange;
        }
        VkDependencyInfo dep1{};
        dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep1.imageMemoryBarrierCount = 3;
        dep1.pImageMemoryBarriers = to_ro;
        vk.cmd_pipeline_barrier2(cmd, &dep1);
    });

    cleanup_temp();
    if (!st) {
        return st;
    }

    ibl_brdf_lut_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ibl_irradiance_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ibl_prefilter_img_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ibl_generated_ = true;
    ibl_last_sun_dir_int_ = Float4{sd.x, sd.y, sd.z, std::max(0.0f, sun_intensity)};
    ibl_last_ambient_ = ambient_color;
    return {};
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

    bool has_hdr10 = false;
    bool has_scrgb = false;
    VkSurfaceFormatKHR hdr10_fmt{};
    VkSurfaceFormatKHR scrgb_fmt{};
    for (const VkSurfaceFormatKHR& sf : formats) {
        if (!has_hdr10 && sf.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT &&
            (sf.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
             sf.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ||
             sf.format == VK_FORMAT_R16G16B16A16_SFLOAT)) {
            has_hdr10 = true;
            hdr10_fmt = sf;
        }
        if (!has_scrgb && sf.colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT &&
            sf.format == VK_FORMAT_R16G16B16A16_SFLOAT) {
            has_scrgb = true;
            scrgb_fmt = sf;
        }
    }
    swapchain_hdr_supported_ = ctx_.has_swapchain_colorspace() && (has_hdr10 || has_scrgb);
    swapchain_hdr_active_ = false;
    swapchain_hdr_path_ = "sdr_srgb_nonlinear";

    VkSurfaceFormatKHR chosen = formats[0];
    if (config_.enable_hdr_swapchain && ctx_.has_swapchain_colorspace() && has_hdr10) {
        chosen = hdr10_fmt;
        swapchain_hdr_active_ = true;
        swapchain_hdr_path_ = "hdr10_st2084";
        hdr_status_reason_ = "HDR10 ST2084 swapchain active via VK_EXT_swapchain_colorspace";
    } else if (config_.enable_hdr_swapchain && ctx_.has_swapchain_colorspace() && has_scrgb) {
        chosen = scrgb_fmt;
        swapchain_hdr_active_ = true;
        swapchain_hdr_path_ = "scrgb_linear";
        hdr_status_reason_ = "scRGB extended linear HDR swapchain active via VK_EXT_swapchain_colorspace";
    } else {
        for (const VkSurfaceFormatKHR& sf : formats) {
            if ((sf.format == VK_FORMAT_B8G8R8A8_UNORM || sf.format == VK_FORMAT_R8G8B8A8_UNORM) &&
                sf.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosen = sf;
                break;
            }
        }
        if (config_.enable_hdr_swapchain) {
            hdr_status_reason_ = ctx_.has_swapchain_colorspace()
                ? "Surface reports no HDR10 ST2084 or scRGB formats; falling back to SDR sRGB swapchain"
                : "VK_EXT_swapchain_colorspace unavailable; falling back to SDR sRGB swapchain";
        } else {
            hdr_status_reason_ = swapchain_hdr_supported_
                ? "HDR swapchain supported by surface but not requested; using SDR sRGB"
                : "SDR sRGB swapchain active (surface does not expose HDR10/scRGB formats)";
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
    swapchain_color_space_ = chosen.colorSpace;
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
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 96},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ctx_.has_bindless_textures() ? 1600u : 576u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = ctx_.has_bindless_textures()
        ? static_cast<VkDescriptorPoolCreateFlags>(VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT)
        : 0u;
    dpci.maxSets = 96;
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

    // 5. Next-Gen PBR Set 0 Layout (bindings 0..19) & Bindless Set 1 Layout (binding 0)
    {
        const VkShaderStageFlags vgeo_geom_stages =
            VK_SHADER_STAGE_VERTEX_BIT |
            (ctx_.has_mesh_shader()
                ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT)
                : 0u);
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, vgeo_geom_stages | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, vgeo_geom_stages, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, vgeo_geom_stages, nullptr},
            {7, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {14, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {16, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {17, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {18, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {19, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {20, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {21, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {22, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {24, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {25, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 26, pbr_nextgen_set_layout_); !st) return st;

        VkDescriptorSetLayoutBinding bindless_b{};
        bindless_b.binding = 0;
        bindless_b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindless_b.descriptorCount = max_tex_slots_;
        bindless_b.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT |
            (ctx_.has_ray_tracing_pipeline()
                ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR)
                : 0u);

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

    // 11. Tonemap Set Layout (bindings 0..7: UBO, HDR, LDR, Bloom, SSAO, Depth, ReactiveMask, TransparencyMask)
    {
        const VkDescriptorSetLayoutBinding b[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b, 8, tonemap_set_layout_); !st) return st;
    }

    // 12. Rank 11 Light Cluster Set Layout (bindings 0..4) & IBL Prefilter Set Layout (binding 0)
    {
        const VkDescriptorSetLayoutBinding b_cl[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        if (auto st = make_set_layout(b_cl, 5, light_cluster_set_layout_); !st) return st;

        const VkDescriptorSetLayoutBinding b_ibl{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                                 VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        if (auto st = make_set_layout(&b_ibl, 1, ibl_prefilter_set_layout_); !st) return st;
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
    if (auto st = make_pipe_layout(&light_cluster_set_layout_, 1, nullptr, 0, light_cluster_pipe_layout_); !st) return st;
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(IblPush)};
        if (auto st = make_pipe_layout(&ibl_prefilter_set_layout_, 1, &pcr, 1, ibl_prefilter_pipe_layout_); !st) return st;
    }
    if (auto st = make_pipe_layout(&shadow_set_layout_, 1, nullptr, 0, shadow_pipe_layout_); !st) return st;
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(ShadowMatrixPush)};
        if (auto st = make_pipe_layout(&shadow_set_layout_, 1, &pcr, 1, shadow_matrix_pipe_layout_); !st) return st;
    }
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
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TonemapPush)};
        if (auto st = make_pipe_layout(&tonemap_set_layout_, 1, &pcr, 1, tonemap_pipe_layout_); !st) return st;
    }
    {
        const VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4)};
        if (auto st = make_pipe_layout(nullptr, 0, &pcr, 1, debug_line_pipe_layout_); !st) return st;
    }

    // Shader modules (prefer relocated runtime .spv directory, seamlessly fall back to embedded SPIR-V)
    VkShaderModule cull_mod = create_shader_module_named("cull.comp.spv", shaders::cull_comp_spv, shaders::cull_comp_spv_size);
    VkShaderModule meshlet_cull_mod = create_shader_module_named("meshlet_cull.comp.spv", shaders::meshlet_cull_comp_spv, shaders::meshlet_cull_comp_spv_size);
    VkShaderModule light_cluster_mod = create_shader_module_named("light_cluster.comp.spv", shaders::light_cluster_comp_spv, shaders::light_cluster_comp_spv_size);
    VkShaderModule ibl_prefilter_mod = create_shader_module_named("ibl_prefilter.comp.spv", shaders::ibl_prefilter_comp_spv, shaders::ibl_prefilter_comp_spv_size);
    VkShaderModule shadow_vert_mod = create_shader_module_named("shadow.vert.spv", shaders::shadow_vert_spv, shaders::shadow_vert_spv_size);
    VkShaderModule shadow_matrix_vert_mod = create_shader_module_named("shadow_matrix.vert.spv", shaders::shadow_matrix_vert_spv, shaders::shadow_matrix_vert_spv_size);
    VkShaderModule pbr_vert_mod = create_shader_module_named("pbr.vert.spv", shaders::pbr_vert_spv, shaders::pbr_vert_spv_size);
    VkShaderModule pbr_frag_mod = create_shader_module_named("pbr.frag.spv", shaders::pbr_frag_spv, shaders::pbr_frag_spv_size);
    VkShaderModule pbr_ng_vert_mod = create_shader_module_named("pbr_nextgen.vert.spv", shaders::pbr_nextgen_vert_spv, shaders::pbr_nextgen_vert_spv_size);
    VkShaderModule pbr_custom_vert_mod = create_shader_module_named("pbr_custom.vert.spv", shaders::pbr_custom_vert_spv, shaders::pbr_custom_vert_spv_size);
    VkShaderModule pbr_ng_frag_mod = ctx_.has_bindless_textures()
        ? create_shader_module_named("pbr_nextgen.frag.spv", shaders::pbr_nextgen_frag_spv, shaders::pbr_nextgen_frag_spv_size)
        : create_shader_module_named("pbr_nextgen_fallback.frag.spv", shaders::pbr_nextgen_fallback_frag_spv, shaders::pbr_nextgen_fallback_frag_spv_size);
    VkShaderModule pbr_tr_vert_mod = create_shader_module_named("pbr_transparent.vert.spv", shaders::pbr_transparent_vert_spv, shaders::pbr_transparent_vert_spv_size);
    VkShaderModule pbr_tr_frag_mod = ctx_.has_bindless_textures()
        ? create_shader_module_named("pbr_transparent.frag.spv", shaders::pbr_transparent_frag_spv, shaders::pbr_transparent_frag_spv_size)
        : create_shader_module_named("pbr_transparent_fallback.frag.spv", shaders::pbr_transparent_fallback_frag_spv, shaders::pbr_transparent_fallback_frag_spv_size);
    VkShaderModule gi_mod = create_shader_module_named("gi_probe.comp.spv", shaders::gi_probe_comp_spv, shaders::gi_probe_comp_spv_size);
    VkShaderModule ssr_mod = create_shader_module_named("ssr.comp.spv", shaders::ssr_comp_spv, shaders::ssr_comp_spv_size);
    VkShaderModule ssao_mod = create_shader_module_named("ssao.comp.spv", shaders::ssao_comp_spv, shaders::ssao_comp_spv_size);
    VkShaderModule ssao_blur_mod = create_shader_module_named("ssao_blur.comp.spv", shaders::ssao_blur_comp_spv, shaders::ssao_blur_comp_spv_size);
    VkShaderModule bloom_down_mod = create_shader_module_named("bloom_downsample.comp.spv", shaders::bloom_downsample_comp_spv, shaders::bloom_downsample_comp_spv_size);
    VkShaderModule bloom_up_mod = create_shader_module_named("bloom_upsample.comp.spv", shaders::bloom_upsample_comp_spv, shaders::bloom_upsample_comp_spv_size);
    VkShaderModule taa_mod = create_shader_module_named("taa.comp.spv", shaders::taa_comp_spv, shaders::taa_comp_spv_size);
    VkShaderModule tonemap_mod = create_shader_module_named("tonemap.comp.spv", shaders::tonemap_comp_spv, shaders::tonemap_comp_spv_size);

    auto cleanup_mods = [&]() {
        const VkShaderModule mods[] = {
            cull_mod, meshlet_cull_mod, light_cluster_mod, ibl_prefilter_mod,
            shadow_vert_mod, shadow_matrix_vert_mod, pbr_vert_mod, pbr_frag_mod,
            pbr_ng_vert_mod, pbr_custom_vert_mod, pbr_ng_frag_mod, pbr_tr_vert_mod, pbr_tr_frag_mod,
            gi_mod, ssr_mod, ssao_mod, ssao_blur_mod,
            bloom_down_mod, bloom_up_mod, taa_mod, tonemap_mod
        };
        for (VkShaderModule m : mods) {
            if (m) vk.destroy_shader_module(dev, m, nullptr);
        }
    };

    if (!cull_mod || !meshlet_cull_mod || !light_cluster_mod || !ibl_prefilter_mod ||
        !shadow_vert_mod || !shadow_matrix_vert_mod || !pbr_vert_mod || !pbr_frag_mod ||
        !pbr_ng_vert_mod || !pbr_custom_vert_mod || !pbr_ng_frag_mod || !pbr_tr_vert_mod || !pbr_tr_frag_mod ||
        !gi_mod || !ssr_mod || !ssao_mod || !ssao_blur_mod ||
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
        if (vk.create_compute_pipelines(dev, ctx_.pipeline_cache(), 1, &cpci, nullptr, &out_p) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create compute pipeline"));
        }
        return {};
    };

    if (auto st = make_compute_pipe(cull_mod, cull_pipe_layout_, cull_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(meshlet_cull_mod, meshlet_cull_pipe_layout_, meshlet_cull_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(light_cluster_mod, light_cluster_pipe_layout_, light_cluster_pipeline_); !st) { cleanup_mods(); return st; }
    if (auto st = make_compute_pipe(ibl_prefilter_mod, ibl_prefilter_pipe_layout_, ibl_prefilter_pipeline_); !st) { cleanup_mods(); return st; }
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

        if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &shadow_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create shadow graphics pipeline"));
        }

        // Shadow Matrix Graphics Pipeline (CSM cascades + local shadow atlas tiles)
        stage.module = shadow_matrix_vert_mod;
        gpci.layout = shadow_matrix_pipe_layout_;
        if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &shadow_matrix_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create shadow matrix graphics pipeline"));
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

        if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &pbr_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create PBR graphics pipeline"));
        }

        if (ctx_.has_fill_mode_non_solid()) {
            VkPipelineRasterizationStateCreateInfo wf_rsci = rsci;
            wf_rsci.polygonMode = VK_POLYGON_MODE_LINE;
            wf_rsci.cullMode = VK_CULL_MODE_NONE;
            gpci.pRasterizationState = &wf_rsci;
            if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &pbr_wireframe_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create PBR wireframe pipeline"));
            }
            gpci.pRasterizationState = &rsci;
        }

        {
            VkPipelineRasterizationStateCreateInfo od_rsci = rsci;
            od_rsci.cullMode = VK_CULL_MODE_NONE;
            VkPipelineDepthStencilStateCreateInfo od_ds = dssci;
            od_ds.depthTestEnable = VK_FALSE;
            od_ds.depthWriteEnable = VK_FALSE;
            VkPipelineColorBlendAttachmentState od_cba = cba;
            od_cba.blendEnable = VK_TRUE;
            od_cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cba.colorBlendOp = VK_BLEND_OP_ADD;
            od_cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            od_cba.alphaBlendOp = VK_BLEND_OP_ADD;
            VkPipelineColorBlendStateCreateInfo od_cb = cbsci;
            od_cb.pAttachments = &od_cba;
            gpci.pRasterizationState = &od_rsci;
            gpci.pDepthStencilState = &od_ds;
            gpci.pColorBlendState = &od_cb;
            if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &pbr_overdraw_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create PBR overdraw pipeline"));
            }
            gpci.pRasterizationState = &rsci;
            gpci.pDepthStencilState = &dssci;
            gpci.pColorBlendState = &cbsci;
        }
    }

    // Next-Gen PBR Graphics Pipeline (4 color attachments: HDR, Velocity, Normal/Roughness, ReactiveMask)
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

        VkPipelineColorBlendAttachmentState cbas[4]{};
        for (int i = 0; i < 4; ++i) {
            cbas[i].blendEnable = VK_FALSE;
            cbas[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                     VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        }

        VkPipelineColorBlendStateCreateInfo cbsci{};
        cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbsci.attachmentCount = 4;
        cbsci.pAttachments = cbas;

        const VkDynamicState dyn_states[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR
        };
        VkPipelineDynamicStateCreateInfo dsci{};
        dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dsci.dynamicStateCount = 2;
        dsci.pDynamicStates = dyn_states;

        const VkFormat color_fmts[4] = {
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R16G16_SFLOAT,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R8_UNORM,
        };
        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 4;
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

        if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &pbr_nextgen_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create Next-Gen PBR graphics pipeline"));
        }

        if (ctx_.has_fill_mode_non_solid()) {
            VkPipelineRasterizationStateCreateInfo wf_rsci = rsci;
            wf_rsci.polygonMode = VK_POLYGON_MODE_LINE;
            wf_rsci.cullMode = VK_CULL_MODE_NONE;
            gpci.pRasterizationState = &wf_rsci;
            if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &pbr_nextgen_wireframe_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create Next-Gen PBR wireframe pipeline"));
            }
            gpci.pRasterizationState = &rsci;
        }

        {
            VkPipelineRasterizationStateCreateInfo od_rsci = rsci;
            od_rsci.cullMode = VK_CULL_MODE_NONE;
            VkPipelineDepthStencilStateCreateInfo od_ds = dssci;
            od_ds.depthTestEnable = VK_FALSE;
            od_ds.depthWriteEnable = VK_FALSE;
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
            VkPipelineColorBlendStateCreateInfo od_cb = cbsci;
            od_cb.pAttachments = od_cbas;
            gpci.pRasterizationState = &od_rsci;
            gpci.pDepthStencilState = &od_ds;
            gpci.pColorBlendState = &od_cb;
            if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &pbr_nextgen_overdraw_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create Next-Gen PBR overdraw pipeline"));
            }
            gpci.pRasterizationState = &rsci;
            gpci.pDepthStencilState = &dssci;
            gpci.pColorBlendState = &cbsci;
        }

        // Direct-indexed custom-material debug view pipelines (pbr_custom.vert + pbr_nextgen.frag)
        // so custom-material draws render accurately in ShaderComplexity, Normals, Albedo, Overdraw, Wireframe, etc.
        {
            const VkPipelineShaderStageCreateInfo custom_dbg_stages[2] = {
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, pbr_custom_vert_mod, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, pbr_ng_frag_mod, "main", nullptr},
            };
            gpci.pStages = custom_dbg_stages;
            if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &pbr_custom_debug_pipeline_) != VK_SUCCESS) {
                cleanup_mods();
                return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create Custom PBR debug pipeline"));
            }
            if (ctx_.has_fill_mode_non_solid()) {
                VkPipelineRasterizationStateCreateInfo wf_rsci = rsci;
                wf_rsci.polygonMode = VK_POLYGON_MODE_LINE;
                wf_rsci.cullMode = VK_CULL_MODE_NONE;
                gpci.pRasterizationState = &wf_rsci;
                if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &pbr_custom_wireframe_pipeline_) != VK_SUCCESS) {
                    cleanup_mods();
                    return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create Custom PBR wireframe pipeline"));
                }
                gpci.pRasterizationState = &rsci;
            }
            {
                VkPipelineRasterizationStateCreateInfo od_rsci = rsci;
                od_rsci.cullMode = VK_CULL_MODE_NONE;
                VkPipelineDepthStencilStateCreateInfo od_ds = dssci;
                od_ds.depthTestEnable = VK_FALSE;
                od_ds.depthWriteEnable = VK_FALSE;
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
                VkPipelineColorBlendStateCreateInfo od_cb = cbsci;
                od_cb.pAttachments = od_cbas;
                gpci.pRasterizationState = &od_rsci;
                gpci.pDepthStencilState = &od_ds;
                gpci.pColorBlendState = &od_cb;
                if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &pbr_custom_overdraw_pipeline_) != VK_SUCCESS) {
                    cleanup_mods();
                    return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create Custom PBR overdraw pipeline"));
                }
                gpci.pRasterizationState = &rsci;
                gpci.pDepthStencilState = &dssci;
                gpci.pColorBlendState = &cbsci;
            }
            gpci.pStages = stages;
        }
    }

    // Rank 11 Sorted Back-to-Front Transparent PBR Graphics Pipeline (3 attachments: HDR + ReactiveMask + TransparencyMask)
    {
        const VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, pbr_tr_vert_mod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, pbr_tr_frag_mod, "main", nullptr},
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
        rsci.cullMode = VK_CULL_MODE_NONE;
        rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rsci.lineWidth = 1.0f;

        VkPipelineDepthStencilStateCreateInfo tr_ds = dssci;
        tr_ds.depthTestEnable = VK_TRUE;
        tr_ds.depthWriteEnable = VK_FALSE;
        tr_ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendAttachmentState tr_cbas[3]{};
        tr_cbas[0].blendEnable = VK_TRUE;
        tr_cbas[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        tr_cbas[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        tr_cbas[0].colorBlendOp = VK_BLEND_OP_ADD;
        tr_cbas[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        tr_cbas[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        tr_cbas[0].alphaBlendOp = VK_BLEND_OP_ADD;
        tr_cbas[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                    VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        for (int ci = 1; ci < 3; ++ci) {
            if (ctx_.has_independent_blend()) {
                tr_cbas[ci].blendEnable = VK_TRUE;
                tr_cbas[ci].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                tr_cbas[ci].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                tr_cbas[ci].colorBlendOp = VK_BLEND_OP_MAX;
                tr_cbas[ci].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                tr_cbas[ci].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                tr_cbas[ci].alphaBlendOp = VK_BLEND_OP_MAX;
                tr_cbas[ci].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
            } else {
                tr_cbas[ci] = tr_cbas[0];
            }
        }

        VkPipelineColorBlendStateCreateInfo cbsci{};
        cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbsci.attachmentCount = 3;
        cbsci.pAttachments = tr_cbas;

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
            VK_FORMAT_R8_UNORM,
            VK_FORMAT_R8_UNORM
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
        gpci.pDepthStencilState = &tr_ds;
        gpci.pColorBlendState = &cbsci;
        gpci.pDynamicState = &dsci;
        gpci.layout = pbr_nextgen_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &pbr_transparent_pipeline_) != VK_SUCCESS) {
            cleanup_mods();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create Transparent PBR graphics pipeline"));
        }

        if (ctx_.has_fill_mode_non_solid()) {
            VkPipelineRasterizationStateCreateInfo tr_wf_rsci = rsci;
            tr_wf_rsci.polygonMode = VK_POLYGON_MODE_LINE;
            VkGraphicsPipelineCreateInfo tr_wf_gpci = gpci;
            tr_wf_gpci.pRasterizationState = &tr_wf_rsci;
            if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &tr_wf_gpci, nullptr, &pbr_transparent_wireframe_pipeline_) != VK_SUCCESS) {
                pbr_transparent_wireframe_pipeline_ = VK_NULL_HANDLE;
            }
        }

        {
            VkPipelineColorBlendAttachmentState tr_od_cbas[3] = {tr_cbas[0], tr_cbas[1], tr_cbas[2]};
            tr_od_cbas[0].blendEnable = VK_TRUE;
            tr_od_cbas[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            tr_od_cbas[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            tr_od_cbas[0].colorBlendOp = VK_BLEND_OP_ADD;
            tr_od_cbas[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            tr_od_cbas[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            tr_od_cbas[0].alphaBlendOp = VK_BLEND_OP_ADD;
            if (!ctx_.has_independent_blend()) {
                tr_od_cbas[1] = tr_od_cbas[0];
                tr_od_cbas[2] = tr_od_cbas[0];
            }
            VkPipelineColorBlendStateCreateInfo tr_od_cbsci = cbsci;
            tr_od_cbsci.pAttachments = tr_od_cbas;
            VkGraphicsPipelineCreateInfo tr_od_gpci = gpci;
            tr_od_gpci.pColorBlendState = &tr_od_cbsci;
            if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &tr_od_gpci, nullptr, &pbr_transparent_overdraw_pipeline_) != VK_SUCCESS) {
                pbr_transparent_overdraw_pipeline_ = VK_NULL_HANDLE;
            }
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

    for (auto& [mid, entry] : custom_material_pipelines_) {
        (void)mid;
        if (is_owned_custom_pipeline(entry)) {
            destroy_pipe(entry.pipeline);
        } else {
            entry.pipeline = VK_NULL_HANDLE;
        }
    }
    custom_material_pipelines_.clear();
    for (DeferredPipelineEviction& dp : deferred_pipeline_evictions_) {
        if (dp.pipeline != VK_NULL_HANDLE) {
            destroy_pipe(dp.pipeline);
            ++deferred_pipelines_destroyed_;
        }
    }
    deferred_pipeline_evictions_.clear();
    destroy_pipe(custom_error_opaque_pipeline_);
    destroy_pipe(custom_error_blend_pipeline_);

    destroy_pipe(cull_pipeline_);
    destroy_pipe(meshlet_cull_pipeline_);
    destroy_pipe(light_cluster_pipeline_);
    destroy_pipe(ibl_prefilter_pipeline_);
    destroy_pipe(shadow_pipeline_);
    destroy_pipe(shadow_matrix_pipeline_);
    destroy_pipe(pbr_pipeline_);
    destroy_pipe(pbr_wireframe_pipeline_);
    destroy_pipe(pbr_overdraw_pipeline_);
    destroy_pipe(pbr_nextgen_pipeline_);
    destroy_pipe(pbr_nextgen_wireframe_pipeline_);
    destroy_pipe(pbr_nextgen_overdraw_pipeline_);
    destroy_pipe(pbr_custom_debug_pipeline_);
    destroy_pipe(pbr_custom_wireframe_pipeline_);
    destroy_pipe(pbr_custom_overdraw_pipeline_);
    destroy_pipe(pbr_transparent_pipeline_);
    destroy_pipe(pbr_transparent_wireframe_pipeline_);
    destroy_pipe(pbr_transparent_overdraw_pipeline_);
    destroy_pipe(debug_line_depth_pipeline_);
    destroy_pipe(debug_line_xray_pipeline_);
    debug_line_color_fmt_ = VK_FORMAT_UNDEFINED;
    debug_line_depth_fmt_ = VK_FORMAT_UNDEFINED;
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
    destroy_pl(light_cluster_pipe_layout_);
    destroy_pl(ibl_prefilter_pipe_layout_);
    destroy_pl(shadow_pipe_layout_);
    destroy_pl(shadow_matrix_pipe_layout_);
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
    destroy_pl(debug_line_pipe_layout_);

    destroy_dsl(cull_set_layout_);
    destroy_dsl(meshlet_cull_set_layout_);
    destroy_dsl(light_cluster_set_layout_);
    destroy_dsl(ibl_prefilter_set_layout_);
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

    {
        auto dummy_res = ctx_.create_buffer(
            sizeof(GpuDdgiUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!dummy_res) return std::unexpected(dummy_res.error());
        dummy_ddgi_ubo_buf_ = *dummy_res;
        const GpuDdgiUniforms disabled_ddgi{};
        std::memcpy(dummy_ddgi_ubo_buf_.alloc.mapped, &disabled_ddgi, sizeof(disabled_ddgi));
    }

    {
        auto dummy_vt_res = ctx_.create_buffer(
            sizeof(GpuVtUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!dummy_vt_res) return std::unexpected(dummy_vt_res.error());
        dummy_vt_ubo_buf_ = *dummy_vt_res;
        const GpuVtUniforms disabled_vt{};
        std::memcpy(dummy_vt_ubo_buf_.alloc.mapped, &disabled_vt, sizeof(disabled_vt));
    }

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

        fr.timestamp_pool = VK_NULL_HANDLE;
        if (ctx_.has_timestamps()) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = FrameResources::kMaxTimestampQueries;
            if (vk.create_query_pool(dev, &qpci, nullptr, &fr.timestamp_pool) != VK_SUCCESS) {
                return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateQueryPool failed"));
            }
        }

        auto ubo_res = ctx_.create_buffer(
            sizeof(GpuSceneUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!ubo_res) return std::unexpected(ubo_res.error());
        fr.ubo_buf = *ubo_res;

        auto lubo_res = ctx_.create_buffer(
            sizeof(GpuLightingUniforms),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!lubo_res) return std::unexpected(lubo_res.error());
        fr.lighting_ubo_buf = *lubo_res;
        {
            GpuLightingUniforms def_lgt{};
            def_lgt.csm_enabled = 0u;
            def_lgt.ibl_enabled = 0u;
            std::memcpy(fr.lighting_ubo_buf.alloc.mapped, &def_lgt, sizeof(def_lgt));
        }

        auto lbuf_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(kMaxLights) * sizeof(GpuLightData),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!lbuf_res) return std::unexpected(lbuf_res.error());
        fr.light_buf = *lbuf_res;

        auto ch_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(kTotalClusters) * sizeof(GpuClusterHeader),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!ch_res) return std::unexpected(ch_res.error());
        fr.cluster_header_buf = *ch_res;

        auto ci_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(kTotalClusters) * kMaxLightsPerCluster * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!ci_res) return std::unexpected(ci_res.error());
        fr.cluster_index_buf = *ci_res;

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

        const VkDescriptorSetLayout layouts[21] = {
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
            light_cluster_set_layout_,
        };
        VkDescriptorSet sets[21]{};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 21;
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
        fr.light_cluster_set = sets[20];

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

    ctx_.destroy_buffer(dummy_ddgi_ubo_buf_);
    ctx_.destroy_buffer(dummy_vt_ubo_buf_);

    for (FrameResources& fr : frames_) {
        fr.graph.reset(&ctx_);
        ctx_.destroy_buffer(fr.ubo_buf);
        ctx_.destroy_buffer(fr.lighting_ubo_buf);
        ctx_.destroy_buffer(fr.light_buf);
        ctx_.destroy_buffer(fr.cluster_header_buf);
        ctx_.destroy_buffer(fr.cluster_index_buf);
        ctx_.destroy_buffer(fr.instance_buf);
        ctx_.destroy_buffer(fr.prev_instance_buf);
        ctx_.destroy_buffer(fr.material_buf);
        ctx_.destroy_buffer(fr.material_param_buf);
        ctx_.destroy_buffer(fr.main_indirect_buf);
        ctx_.destroy_buffer(fr.main_visible_buf);
        ctx_.destroy_buffer(fr.shadow_indirect_buf);
        ctx_.destroy_buffer(fr.shadow_visible_buf);
        ctx_.destroy_buffer(fr.count_buf);
        ctx_.destroy_buffer(fr.count_readback_buf);
        ctx_.destroy_buffer(fr.skinned_desc_staging_buf);
        ctx_.destroy_buffer(fr.debug_line_vtx_buf);
        fr.debug_line_vtx_capacity = 0u;
        fr.submitted_debug_view_mode = rhi::DebugViewMode::Lit;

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
        fr.submitted_opaque_instances = 0;
        fr.submitted_nextgen_mask = 0;
        fr.submitted_sun_cast_shadows = true;
        fr.submitted_csm_active = false;
        fr.submitted_local_shadows.clear();
        fr.submitted_shadow_draws.clear();
        fr.submitted_transparent_draws.clear();
        fr.instance_capacity = 0;
        fr.prev_instance_capacity = 0;
        fr.material_capacity = 0;
        fr.material_param_capacity = 0;
        fr.draw_cmd_capacity = 0;
        fr.skinned_desc_capacity = 0;
        fr.graph_signature = 0;
        fr.cull_set = VK_NULL_HANDLE;
        fr.meshlet_cull_set = VK_NULL_HANDLE;
        fr.light_cluster_set = VK_NULL_HANDLE;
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
                                       uint32_t min_draw_cmds,
                                       uint32_t min_prev_instances,
                                       uint32_t min_material_param_slots) {
    const uint32_t req_inst = std::max<uint32_t>(min_instances, 64u);
    const uint32_t req_prev = std::max<uint32_t>(min_prev_instances, 64u);
    const uint32_t req_mat = std::max<uint32_t>(min_materials, 64u);
    const uint32_t req_mat_params = std::max<uint32_t>(min_material_param_slots, 64u);
    const uint32_t req_draws = std::max<uint32_t>(min_draw_cmds, req_inst);
    bool changed = false;

    if (req_inst > fr.instance_capacity) {
        const uint32_t new_cap = std::max<uint32_t>(req_inst, fr.instance_capacity * 2u);
        ctx_.destroy_buffer(fr.instance_buf);

        auto inst_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(GpuInstanceData),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!inst_res) return std::unexpected(inst_res.error());
        fr.instance_buf = *inst_res;
        fr.instance_capacity = new_cap;
        changed = true;
    }

    if (req_prev > fr.prev_instance_capacity) {
        const uint32_t new_cap = std::max<uint32_t>(req_prev, fr.prev_instance_capacity * 2u);
        ctx_.destroy_buffer(fr.prev_instance_buf);

        auto prev_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(new_cap) * sizeof(GpuPrevTransform),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!prev_res) return std::unexpected(prev_res.error());
        fr.prev_instance_buf = *prev_res;
        fr.prev_instance_capacity = new_cap;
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

    if (req_mat_params > fr.material_param_capacity) {
        const uint32_t new_cap = std::max<uint32_t>(req_mat_params, fr.material_param_capacity * 2u);
        ctx_.destroy_buffer(fr.material_param_buf);
        auto mparam_res = ctx_.create_buffer(
            static_cast<VkDeviceSize>(new_cap) * kRendererMaterialParamStride * sizeof(Float4),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!mparam_res) {
            return std::unexpected(mparam_res.error());
        }
        fr.material_param_buf = *mparam_res;
        fr.material_param_capacity = new_cap;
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
    const VkDescriptorBufferInfo lubo_info{fr.lighting_ubo_buf.buffer, 0, sizeof(GpuLightingUniforms)};
    const VkDescriptorBufferInfo lbuf_info{fr.light_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo ch_info{fr.cluster_header_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo ci_info{fr.cluster_index_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo inst_info{fr.instance_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo prev_inst_info{fr.prev_instance_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mesh_info{mesh_desc_buf_.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo lod_info{mesh_lod_buf_.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo meshlet_info{meshlet_buf_.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mat_info{fr.material_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mat_param_info{fr.material_param_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mind_info{fr.main_indirect_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mvis_info{fr.main_visible_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mcnt_info{fr.count_buf.buffer, 0, 4};
    const VkDescriptorBufferInfo allcnt_info{fr.count_buf.buffer, 0, 32};
    const VkDescriptorBufferInfo sind_info{fr.shadow_indirect_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo svis_info{fr.shadow_visible_buf.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo scnt_info{fr.count_buf.buffer, 0, 8};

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
        gi_probe_imgs_[slot].is_valid() ? gi_probe_imgs_[slot].view : default_black_3d_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo csm_img_info{
        shadow_sampler_,
        csm_shadow_img_.is_valid() ? csm_shadow_img_.view : default_white_2d_array_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo atlas_img_info{
        shadow_sampler_,
        local_shadow_atlas_img_.is_valid() ? local_shadow_atlas_img_.view : default_white_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ibl_irr_info{
        ibl_sampler_,
        ibl_irradiance_img_.is_valid() ? ibl_irradiance_img_.view : default_black_cube_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ibl_pref_info{
        ibl_sampler_,
        ibl_prefilter_img_.is_valid() ? ibl_prefilter_img_.view : default_black_cube_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ibl_brdf_info{
        linear_sampler_,
        ibl_brdf_lut_img_.is_valid() ? ibl_brdf_lut_img_.view : default_black_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const bool ddgi_bound = config_.enable_ddgi && ddgi_renderer_.is_initialized();
    const VkDescriptorBufferInfo ddgi_ubo_info{
        ddgi_bound ? ddgi_renderer_.ddgi_ubo_buffer(slot) : dummy_ddgi_ubo_buf_.buffer,
        0, sizeof(GpuDdgiUniforms)};
    const VkDescriptorImageInfo ddgi_irr_info{
        linear_sampler_,
        ddgi_bound ? ddgi_renderer_.irradiance_atlas().view : default_black_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ddgi_vis_info{
        linear_sampler_,
        ddgi_bound ? ddgi_renderer_.visibility_atlas().view : default_black_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ddgi_pd_info{
        depth_sampler_,
        ddgi_bound ? ddgi_renderer_.probe_data_image().view : default_black_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    const bool vt_bound = config_.enable_virtual_texturing && vt_renderer_.is_initialized();
    const VkDescriptorBufferInfo vt_ubo_info{
        vt_bound ? vt_renderer_.vt_ubo_buffer(slot) : dummy_vt_ubo_buf_.buffer,
        0, sizeof(GpuVtUniforms)};
    const VkDescriptorImageInfo vt_pt_info{
        vt_bound ? vt_renderer_.nearest_sampler() : depth_sampler_,
        vt_bound ? vt_renderer_.page_table_image().view : default_vt_page_table_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo vt_atlas_info{
        vt_bound ? vt_renderer_.atlas_sampler() : linear_sampler_,
        vt_bound ? vt_renderer_.physical_atlas_image().view : default_white_img_.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo vt_fb_info{
        VK_NULL_HANDLE,
        vt_bound ? vt_renderer_.feedback_image().view : default_vt_feedback_img_.view,
        VK_IMAGE_LAYOUT_GENERAL};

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
    writes.push_back(make_img_write(fr.pbr_nextgen_set, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &gi_samp_info));
    writes.push_back(make_buf_write(fr.pbr_nextgen_set, 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &prev_inst_info));
    writes.push_back(make_buf_write(fr.pbr_nextgen_set, 7, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &lubo_info));
    writes.push_back(make_buf_write(fr.pbr_nextgen_set, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &lbuf_info));
    writes.push_back(make_buf_write(fr.pbr_nextgen_set, 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ch_info));
    writes.push_back(make_buf_write(fr.pbr_nextgen_set, 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ci_info));
    writes.push_back(make_img_write(fr.pbr_nextgen_set, 11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &csm_img_info));
    writes.push_back(make_img_write(fr.pbr_nextgen_set, 12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &atlas_img_info));
    writes.push_back(make_img_write(fr.pbr_nextgen_set, 13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ibl_irr_info));
    writes.push_back(make_img_write(fr.pbr_nextgen_set, 14, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ibl_pref_info));
    writes.push_back(make_img_write(fr.pbr_nextgen_set, 15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ibl_brdf_info));
    if (ddgi_ubo_info.buffer != VK_NULL_HANDLE) {
        writes.push_back(make_buf_write(fr.pbr_nextgen_set, 16, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ddgi_ubo_info));
        writes.push_back(make_img_write(fr.pbr_nextgen_set, 17, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ddgi_irr_info));
        writes.push_back(make_img_write(fr.pbr_nextgen_set, 18, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ddgi_vis_info));
        writes.push_back(make_img_write(fr.pbr_nextgen_set, 19, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ddgi_pd_info));
    }
    if (vt_ubo_info.buffer != VK_NULL_HANDLE) {
        writes.push_back(make_buf_write(fr.pbr_nextgen_set, 20, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &vt_ubo_info));
        writes.push_back(make_img_write(fr.pbr_nextgen_set, 21, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &vt_pt_info));
        writes.push_back(make_img_write(fr.pbr_nextgen_set, 22, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &vt_atlas_info));
        writes.push_back(make_img_write(fr.pbr_nextgen_set, 23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &vt_fb_info));
    }
    writes.push_back(make_img_write(fr.pbr_nextgen_set, 24, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &white_img_info));
    if (fr.material_param_buf.buffer != VK_NULL_HANDLE) {
        writes.push_back(make_buf_write(fr.pbr_nextgen_set, 25, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &mat_param_info));
    }

    // Light Cluster compute
    writes.push_back(make_buf_write(fr.light_cluster_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_info));
    writes.push_back(make_buf_write(fr.light_cluster_set, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &lubo_info));
    writes.push_back(make_buf_write(fr.light_cluster_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &lbuf_info));
    writes.push_back(make_buf_write(fr.light_cluster_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ch_info));
    writes.push_back(make_buf_write(fr.light_cluster_set, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ci_info));

    // Tonemap baseline defaults (only before post-process graph takes ownership)
    writes.push_back(make_buf_write(fr.tonemap_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_info));
    if (fr.graph_signature == 0) {
        writes.push_back(make_img_write(fr.tonemap_set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &hdr_img_info));
        writes.push_back(make_img_write(fr.tonemap_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ldr_img_info));
        writes.push_back(make_img_write(fr.tonemap_set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &black_img_info));
        writes.push_back(make_img_write(fr.tonemap_set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &white_img_info));
        writes.push_back(make_img_write(fr.tonemap_set, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &white_img_info));
    }

    ctx_.vk().update_descriptor_sets(ctx_.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    if (ddgi_renderer_.is_initialized()) {
        ddgi_renderer_.update_scene_descriptors(
            slot,
            vertex_buf_.buffer,
            index_buf_.buffer,
            fr.material_buf.buffer,
            shadow_img_.view,
            csm_shadow_img_.is_valid() ? csm_shadow_img_.view : VK_NULL_HANDLE,
            local_shadow_atlas_img_.is_valid() ? local_shadow_atlas_img_.view : VK_NULL_HANDLE,
            ibl_irradiance_img_.is_valid() ? ibl_irradiance_img_.view : VK_NULL_HANDLE);
    }
    if (vgeo_renderer_.is_initialized()) {
        vgeo_renderer_.update_scene_buffers(slot, fr.instance_buf.buffer, fr.prev_instance_buf.buffer);
    }
    if (rt_renderer_.is_initialized()) {
        rt_renderer_.update_scene_descriptors(
            slot,
            vertex_buf_.buffer,
            index_buf_.buffer,
            fr.material_buf.buffer,
            ibl_prefilter_img_.is_valid() ? ibl_prefilter_img_.view : VK_NULL_HANDLE,
            ibl_irradiance_img_.is_valid() ? ibl_irradiance_img_.view : VK_NULL_HANDLE,
            ddgi_bound ? ddgi_renderer_.ddgi_ubo_buffer(slot) : VK_NULL_HANDLE,
            ddgi_bound ? ddgi_renderer_.probe_data_image().view : VK_NULL_HANDLE,
            ddgi_bound ? ddgi_renderer_.irradiance_atlas().view : VK_NULL_HANDLE,
            ddgi_bound ? ddgi_renderer_.ray_buffer() : VK_NULL_HANDLE);
    }
}

void Renderer::write_frame_postprocess_descriptors(FrameResources& fr) {
    const uint32_t slot = fr.slot_index;
    const uint32_t prev_slot = (slot + kMaxFramesInFlight - 1u) % kMaxFramesInFlight;
    const bool rt_active = config_.enable_ray_tracing && rt_renderer_.is_initialized();
    const bool rt_shadows_active = rt_active && config_.rt_shadows && rt_renderer_.has_ray_query() &&
                                   fr.rg_rt_shadow_denoised.is_valid();
    const bool rt_refl_active = rt_active && config_.rt_reflections && rt_renderer_.has_ray_tracing_pipeline() &&
                                fr.rg_rt_refl_raw.is_valid();
    const bool upscale_active = config_.enable_upscaling && upscaler_manager_.is_initialized() &&
                                fr.rg_upscaled_hdr.is_valid();
    const bool legacy_taa_active = config_.enable_taa && !upscale_active;
    const bool ssr_active = (config_.enable_ssr || config_.enable_gi) && !rt_refl_active;
    const bool post_hdr_lit_active = ssr_active || rt_refl_active;
    const bool atmo_active = (config_.enable_atmosphere || config_.enable_volumetric_clouds) &&
                             atmosphere_renderer_.is_initialized() && fr.rg_atmo_hdr.is_valid();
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
    if (csm_shadow_img_.is_valid()) {
        add_img(fr.pbr_nextgen_set, 11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, shadow_sampler_,
                csm_shadow_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (local_shadow_atlas_img_.is_valid()) {
        add_img(fr.pbr_nextgen_set, 12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, shadow_sampler_,
                local_shadow_atlas_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (ibl_irradiance_img_.is_valid()) {
        add_img(fr.pbr_nextgen_set, 13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ibl_sampler_,
                ibl_irradiance_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (ibl_prefilter_img_.is_valid()) {
        add_img(fr.pbr_nextgen_set, 14, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ibl_sampler_,
                ibl_prefilter_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (ibl_brdf_lut_img_.is_valid()) {
        add_img(fr.pbr_nextgen_set, 15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                ibl_brdf_lut_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    const bool ddgi_bound = config_.enable_ddgi && ddgi_renderer_.is_initialized();
    const VkDescriptorBufferInfo ddgi_ubo_info{
        ddgi_bound ? ddgi_renderer_.ddgi_ubo_buffer(slot) : dummy_ddgi_ubo_buf_.buffer,
        0, sizeof(GpuDdgiUniforms)};
    if (ddgi_ubo_info.buffer != VK_NULL_HANDLE) {
        VkWriteDescriptorSet dw{};
        dw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        dw.dstSet = fr.pbr_nextgen_set;
        dw.dstBinding = 16;
        dw.descriptorCount = 1;
        dw.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        dw.pBufferInfo = &ddgi_ubo_info;
        writes.push_back(dw);
        add_img(fr.pbr_nextgen_set, 17, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                ddgi_bound ? ddgi_renderer_.irradiance_atlas().view : default_black_img_.view,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.pbr_nextgen_set, 18, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                ddgi_bound ? ddgi_renderer_.visibility_atlas().view : default_black_img_.view,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.pbr_nextgen_set, 19, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth_sampler_,
                ddgi_bound ? ddgi_renderer_.probe_data_image().view : default_black_img_.view,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    add_img(fr.pbr_nextgen_set, 24, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
            rt_shadows_active ? fr.graph.get_image_view(fr.rg_rt_shadow_denoised) : default_white_img_.view,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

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

    const VkImageView hdr_after_ssr = post_hdr_lit_active ? fr.graph.get_image_view(fr.rg_hdr_lit) : hdr_img_.view;
    if (atmo_active) {
        atmosphere_renderer_.update_pass_views(
            slot,
            hdr_after_ssr,
            depth_img_.view,
            fr.graph.get_image_view(fr.rg_atmo_hdr));
    }
    const VkImageView hdr_after_atmo = atmo_active ? fr.graph.get_image_view(fr.rg_atmo_hdr) : hdr_after_ssr;
    if (legacy_taa_active) {
        VkImageView taa_v = fr.graph.get_image_view(fr.rg_taa_out);
        add_buf(fr.taa_set, 0);
        add_img(fr.taa_set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                hdr_after_atmo, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.taa_set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                velocity_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.taa_set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                taa_history_imgs_[prev_slot].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.taa_set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth_sampler_,
                depth_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add_img(fr.taa_set, 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                taa_v, VK_IMAGE_LAYOUT_GENERAL);
    }

    const VkImageView hdr_final = upscale_active
        ? fr.graph.get_image_view(fr.rg_upscaled_hdr)
        : (legacy_taa_active ? fr.graph.get_image_view(fr.rg_taa_out) : hdr_after_atmo);
    if (config_.enable_bloom) {
        for (uint32_t m = 0; m < kBloomMips; ++m) {
            VkImageView src_v = (m == 0) ? hdr_final : fr.graph.get_image_view(fr.rg_bloom_down[m - 1]);
            VkImageView dst_v = fr.graph.get_image_view(fr.rg_bloom_down[m]);
            add_img(fr.bloom_down_sets[m], 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
                    src_v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            add_img(fr.bloom_down_sets[m], 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                    dst_v, VK_IMAGE_LAYOUT_GENERAL);
        }
        for (uint32_t m = kBloomMips - 1u; m-- > 0u; ) {
            VkImageView low_v = (m == kBloomMips - 2u)
                ? fr.graph.get_image_view(fr.rg_bloom_down[kBloomMips - 1u])
                : fr.graph.get_image_view(fr.rg_bloom_up[m + 1u]);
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
    add_img(fr.tonemap_set, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth_sampler_,
            (cinematic_post_.has_dof() && depth_img_.view != VK_NULL_HANDLE)
                ? depth_img_.view
                : default_white_img_.view,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    add_img(fr.tonemap_set, 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
            reactive_mask_img_.is_valid() ? reactive_mask_img_.view : default_black_img_.view,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    add_img(fr.tonemap_set, 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, linear_sampler_,
            transparency_mask_img_.is_valid() ? transparency_mask_img_.view : default_black_img_.view,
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

    if (ddgi_renderer_.is_initialized()) {
        ddgi_renderer_.update_scene_descriptors(
            slot,
            vertex_buf_.buffer,
            index_buf_.buffer,
            fr.material_buf.buffer,
            shadow_img_.view,
            csm_shadow_img_.is_valid() ? csm_shadow_img_.view : VK_NULL_HANDLE,
            local_shadow_atlas_img_.is_valid() ? local_shadow_atlas_img_.view : VK_NULL_HANDLE,
            ibl_irradiance_img_.is_valid() ? ibl_irradiance_img_.view : VK_NULL_HANDLE);
    }
    if (rt_renderer_.is_initialized()) {
        rt_renderer_.update_scene_descriptors(
            slot,
            vertex_buf_.buffer,
            index_buf_.buffer,
            fr.material_buf.buffer,
            ibl_prefilter_img_.is_valid() ? ibl_prefilter_img_.view : VK_NULL_HANDLE,
            ibl_irradiance_img_.is_valid() ? ibl_irradiance_img_.view : VK_NULL_HANDLE,
            ddgi_bound ? ddgi_renderer_.ddgi_ubo_buffer(slot) : VK_NULL_HANDLE,
            ddgi_bound ? ddgi_renderer_.probe_data_image().view : VK_NULL_HANDLE,
            ddgi_bound ? ddgi_renderer_.irradiance_atlas().view : VK_NULL_HANDLE,
            ddgi_bound ? ddgi_renderer_.ray_buffer() : VK_NULL_HANDLE);
        rt_renderer_.update_pass_views(
            slot,
            fr.rg_rt_prepass_depth.is_valid() ? fr.graph.get_image_view(fr.rg_rt_prepass_depth) : VK_NULL_HANDLE,
            depth_img_.view,
            normal_roughness_img_.is_valid() ? normal_roughness_img_.view : VK_NULL_HANDLE,
            hdr_img_.view,
            post_hdr_lit_active ? fr.graph.get_image_view(fr.rg_hdr_lit) : VK_NULL_HANDLE,
            fr.rg_rt_shadow_raw.is_valid() ? fr.graph.get_image_view(fr.rg_rt_shadow_raw) : VK_NULL_HANDLE,
            fr.rg_rt_shadow_ping.is_valid() ? fr.graph.get_image_view(fr.rg_rt_shadow_ping) : VK_NULL_HANDLE,
            fr.rg_rt_shadow_denoised.is_valid() ? fr.graph.get_image_view(fr.rg_rt_shadow_denoised) : VK_NULL_HANDLE,
            fr.rg_rt_refl_raw.is_valid() ? fr.graph.get_image_view(fr.rg_rt_refl_raw) : VK_NULL_HANDLE,
            fr.rg_rt_refl_ping.is_valid() ? fr.graph.get_image_view(fr.rg_rt_refl_ping) : VK_NULL_HANDLE);
    }
    if (upscale_active) {
        UpscalerPassViews up_views{};
        up_views.curr_hdr_image = atmo_active
            ? fr.graph.get_image(fr.rg_atmo_hdr)
            : (post_hdr_lit_active ? fr.graph.get_image(fr.rg_hdr_lit) : hdr_img_.image);
        up_views.curr_hdr_view = hdr_after_atmo;
        up_views.depth_image = depth_img_.image;
        up_views.depth_view = depth_img_.view;
        up_views.velocity_image = velocity_img_.image;
        up_views.velocity_view = velocity_img_.view;
        up_views.normal_roughness_image = normal_roughness_img_.image;
        up_views.normal_roughness_view = normal_roughness_img_.view;
        up_views.reactive_image = reactive_mask_img_.image;
        up_views.reactive_view = reactive_mask_img_.view;
        up_views.transparency_image = transparency_mask_img_.image;
        up_views.transparency_view = transparency_mask_img_.view;
        up_views.exposure_image = exposure_img_.image;
        up_views.exposure_view = exposure_img_.view;
        up_views.out_upscaled_image = fr.graph.get_image(fr.rg_upscaled_hdr);
        up_views.out_upscaled_view = fr.graph.get_image_view(fr.rg_upscaled_hdr);
        upscaler_manager_.update_pass_views(slot, up_views);
    }
}

uint64_t Renderer::compute_graph_signature() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_combine(h, config_.width);
    h = hash_combine(h, config_.height);
    h = hash_combine(h, render_width_);
    h = hash_combine(h, render_height_);
    h = hash_combine(h, config_.shadow_map_size);
    h = hash_combine(h, config_.csm_shadow_map_size);
    const bool rt_ready = config_.enable_ray_tracing && rt_renderer_.is_initialized();
    const bool up_ready = config_.enable_upscaling && upscaler_manager_.is_initialized();
    const bool ch_ready = config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized();
    const bool atmo_ready = (config_.enable_atmosphere || config_.enable_volumetric_clouds) &&
                            atmosphere_renderer_.is_initialized();
    const uint64_t flags =
        (config_.enable_bindless_textures ? 1ULL : 0ULL) |
        (config_.enable_meshlets ? 2ULL : 0ULL) |
        (config_.enable_gi ? 4ULL : 0ULL) |
        (config_.enable_ssr ? 8ULL : 0ULL) |
        (config_.enable_ssao ? 16ULL : 0ULL) |
        (config_.enable_bloom ? 32ULL : 0ULL) |
        (config_.enable_taa ? 64ULL : 0ULL) |
        (config_.enable_advanced_lighting ? 128ULL : 0ULL) |
        (config_.enable_particles ? 256ULL : 0ULL) |
        ((!config_.enable_advanced_lighting && !custom_material_pipelines_.empty()) ? 512ULL : 0ULL) |
        (config_.enable_ddgi ? 1024ULL : 0ULL) |
        (config_.enable_virtual_geometry ? 2048ULL : 0ULL) |
        (config_.enable_virtual_texturing ? 4096ULL : 0ULL) |
        (rt_ready ? 8192ULL : 0ULL) |
        ((rt_ready && config_.rt_shadows && rt_renderer_.has_ray_query()) ? 16384ULL : 0ULL) |
        ((rt_ready && config_.rt_reflections && rt_renderer_.has_ray_tracing_pipeline()) ? 32768ULL : 0ULL) |
        ((rt_ready && config_.rt_gi && rt_renderer_.has_ray_query()) ? 65536ULL : 0ULL) |
        (up_ready ? 131072ULL : 0ULL) |
        (ch_ready ? 262144ULL : 0ULL) |
        (atmo_ready ? 524288ULL : 0ULL) |
        ((atmo_ready && config_.enable_atmosphere) ? 1048576ULL : 0ULL) |
        ((atmo_ready && config_.enable_volumetric_clouds) ? 2097152ULL : 0ULL) |
        (cinematic_post_.has_dof() ? 4194304ULL : 0ULL);
    h = hash_combine(h, flags);
    if (config_.enable_ddgi) {
        h = hash_combine(h, config_.ddgi_config.probe_count_x);
        h = hash_combine(h, config_.ddgi_config.probe_count_y);
        h = hash_combine(h, config_.ddgi_config.probe_count_z);
    }
    if (rt_ready) {
        h = hash_combine(h, std::min(config_.rt_config.denoise_iterations, kRtMaxDenoiseIterations));
    }
    return h;
}

Status Renderer::rebuild_frame_graph(FrameResources& fr, uint32_t slot) {
    const uint32_t prev_slot = (slot + kMaxFramesInFlight - 1u) % kMaxFramesInFlight;
    const auto& vk = ctx_.vk();
    const bool nextgen_pbr = uses_nextgen_pbr() && pbr_nextgen_pipeline_ != VK_NULL_HANDLE;
    const bool adv_lighting = nextgen_pbr && config_.enable_advanced_lighting &&
                              light_cluster_pipeline_ != VK_NULL_HANDLE &&
                              shadow_matrix_pipeline_ != VK_NULL_HANDLE &&
                              pbr_transparent_pipeline_ != VK_NULL_HANDLE;
    const bool ddgi_active = nextgen_pbr && config_.enable_ddgi && ddgi_renderer_.is_initialized();
    const bool vgeo_active = nextgen_pbr && config_.enable_virtual_geometry && vgeo_renderer_.is_initialized();
    const bool vt_active = nextgen_pbr && config_.enable_virtual_texturing && vt_renderer_.is_initialized();
    const bool rt_active = nextgen_pbr && config_.enable_ray_tracing && rt_renderer_.is_initialized();
    const bool rt_shadows_active = rt_active && config_.rt_shadows && rt_renderer_.has_ray_query();
    const bool rt_refl_active = rt_active && config_.rt_reflections && rt_renderer_.has_ray_tracing_pipeline();
    const bool rt_gi_active = rt_active && ddgi_active && config_.rt_gi && rt_renderer_.has_ray_query();
    const bool upscale_active = nextgen_pbr && config_.enable_upscaling && upscaler_manager_.is_initialized();
    const bool legacy_taa_active = config_.enable_taa && !upscale_active;
    const bool ssr_active = (config_.enable_ssr || config_.enable_gi) && !rt_refl_active;
    const bool post_hdr_lit_active = ssr_active || rt_refl_active;
    const bool atmo_active = (config_.enable_atmosphere || config_.enable_volumetric_clouds) &&
                             atmosphere_renderer_.is_initialized();

    if (nextgen_pbr || config_.enable_bloom) {
        if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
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
    fr.rg_reactive_mask = fr.graph.import_image(
        "ReactiveMask", reactive_mask_img_.image, reactive_mask_img_.view,
        reactive_mask_img_.width, reactive_mask_img_.height, reactive_mask_img_.format,
        VK_IMAGE_ASPECT_COLOR_BIT, reactive_mask_state_.layout);
    fr.rg_transparency_mask = fr.graph.import_image(
        "TransparencyMask", transparency_mask_img_.image, transparency_mask_img_.view,
        transparency_mask_img_.width, transparency_mask_img_.height, transparency_mask_img_.format,
        VK_IMAGE_ASPECT_COLOR_BIT, transparency_mask_state_.layout);
    fr.rg_exposure = fr.graph.import_image(
        "PreExposure", exposure_img_.image, exposure_img_.view,
        exposure_img_.width, exposure_img_.height, exposure_img_.format,
        VK_IMAGE_ASPECT_COLOR_BIT, exposure_state_.layout);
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
        fr.rg_csm_shadow = fr.graph.import_image(
            "CsmShadowMap", csm_shadow_img_.image, csm_shadow_img_.view,
            csm_shadow_img_.width, csm_shadow_img_.height, csm_shadow_img_.format,
            VK_IMAGE_ASPECT_DEPTH_BIT, csm_shadow_state_.layout,
            1, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, kMaxCascades);
        fr.rg_local_shadow_atlas = fr.graph.import_image(
            "LocalShadowAtlas", local_shadow_atlas_img_.image, local_shadow_atlas_img_.view,
            local_shadow_atlas_img_.width, local_shadow_atlas_img_.height, local_shadow_atlas_img_.format,
            VK_IMAGE_ASPECT_DEPTH_BIT, local_shadow_atlas_state_.layout);
        if (ddgi_active) {
            const rhi::GpuImage& irr = ddgi_renderer_.irradiance_atlas();
            const rhi::GpuImage& vis = ddgi_renderer_.visibility_atlas();
            const rhi::GpuImage& pd = ddgi_renderer_.probe_data_image();
            fr.rg_ddgi_irradiance = fr.graph.import_image(
                "DdgiIrradiance", irr.image, irr.view,
                irr.width, irr.height, irr.format,
                VK_IMAGE_ASPECT_COLOR_BIT, ddgi_irradiance_state_.layout);
            fr.rg_ddgi_visibility = fr.graph.import_image(
                "DdgiVisibility", vis.image, vis.view,
                vis.width, vis.height, vis.format,
                VK_IMAGE_ASPECT_COLOR_BIT, ddgi_visibility_state_.layout);
            fr.rg_ddgi_probe_data = fr.graph.import_image(
                "DdgiProbeData", pd.image, pd.view,
                pd.width, pd.height, pd.format,
                VK_IMAGE_ASPECT_COLOR_BIT, ddgi_probe_data_state_.layout);
        } else {
            fr.rg_ddgi_irradiance = {};
            fr.rg_ddgi_visibility = {};
            fr.rg_ddgi_probe_data = {};
        }
        if (vgeo_active) {
            const rhi::GpuImage& hiz = vgeo_renderer_.hiz_image();
            fr.rg_hiz = fr.graph.import_image(
                "VGeoHiZ", hiz.image, hiz.view,
                hiz.width, hiz.height, hiz.format,
                VK_IMAGE_ASPECT_COLOR_BIT, hiz_state_.layout,
                hiz.mip_levels);
            fr.rg_vgeo_counters = fr.graph.import_buffer(
                "VGeoCounters", vgeo_renderer_.counters_buffer(slot), sizeof(GpuVGeoCounters));
        } else {
            fr.rg_hiz = {};
            fr.rg_vgeo_counters = {};
        }
        if (vt_active) {
            const rhi::GpuImage& vta = vt_renderer_.physical_atlas_image();
            const rhi::GpuImage& vtp = vt_renderer_.page_table_image();
            const rhi::GpuImage& vtf = vt_renderer_.feedback_image();
            fr.rg_vt_atlas = fr.graph.import_image(
                "VtPhysicalAtlas", vta.image, vta.view,
                vta.width, vta.height, vta.format,
                VK_IMAGE_ASPECT_COLOR_BIT, vt_atlas_state_.layout);
            fr.rg_vt_page_table = fr.graph.import_image(
                "VtPageTable", vtp.image, vtp.view,
                vtp.width, vtp.height, vtp.format,
                VK_IMAGE_ASPECT_COLOR_BIT, vt_page_table_state_.layout,
                vtp.mip_levels, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1u, vtp.array_layers);
            fr.rg_vt_feedback = fr.graph.import_image(
                "VtFeedback", vtf.image, vtf.view,
                vtf.width, vtf.height, vtf.format,
                VK_IMAGE_ASPECT_COLOR_BIT, vt_feedback_state_.layout);
        } else {
            fr.rg_vt_atlas = {};
            fr.rg_vt_page_table = {};
            fr.rg_vt_feedback = {};
        }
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
    fr.rg_cluster_headers = fr.graph.import_buffer(
        "ClusterHeaders", fr.cluster_header_buf.buffer, fr.cluster_header_buf.size);
    fr.rg_cluster_indices = fr.graph.import_buffer(
        "ClusterIndices", fr.cluster_index_buf.buffer, fr.cluster_index_buf.size);
    if (config_.enable_particles && particle_renderer_.is_initialized()) {
        fr.rg_particle_pool = fr.graph.import_buffer(
            "ParticlePool", particle_renderer_.pool_buffer(), particle_renderer_.pool_buffer_size());
    } else {
        fr.rg_particle_pool = {};
    }
    if (rt_active) {
        fr.rg_rt_inst_descs = fr.graph.import_buffer(
            "RtInstDescs", rt_renderer_.rt_inst_desc_buffer(slot), rt_renderer_.rt_inst_desc_buffer_size(slot));
    } else {
        fr.rg_rt_inst_descs = {};
    }

    const RGBufferHandle rg_main_ind = fr.rg_main_ind;
    const RGBufferHandle rg_main_vis = fr.rg_main_vis;
    const RGBufferHandle rg_shadow_ind = fr.rg_shadow_ind;
    const RGBufferHandle rg_shadow_vis = fr.rg_shadow_vis;
    const RGBufferHandle rg_counts = fr.rg_counts;

    // Transient images (internal render resolution for geometry/lighting/RT; display resolution for Upscale/Bloom)
    if (config_.enable_ssao) {
        const uint32_t hw = std::max(1u, (render_width_ + 1u) / 2u);
        const uint32_t hh = std::max(1u, (render_height_ + 1u) / 2u);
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

    if (rt_shadows_active) {
        RGImageDesc dp{};
        dp.name = "RtPrepassDepth";
        dp.width = render_width_;
        dp.height = render_height_;
        dp.format = VK_FORMAT_D32_SFLOAT;
        dp.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        dp.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        fr.rg_rt_prepass_depth = fr.graph.create_image(dp);

        RGImageDesc sd{};
        sd.width = render_width_;
        sd.height = render_height_;
        sd.format = VK_FORMAT_R16G16_SFLOAT;
        sd.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        sd.name = "RtShadowRaw";
        fr.rg_rt_shadow_raw = fr.graph.create_image(sd);
        sd.name = "RtShadowPing";
        fr.rg_rt_shadow_ping = fr.graph.create_image(sd);
        sd.name = "RtShadowDenoised";
        fr.rg_rt_shadow_denoised = fr.graph.create_image(sd);
    } else {
        fr.rg_rt_prepass_depth = {};
        fr.rg_rt_shadow_raw = {};
        fr.rg_rt_shadow_ping = {};
        fr.rg_rt_shadow_denoised = {};
    }

    if (rt_refl_active) {
        RGImageDesc rd{};
        rd.width = render_width_;
        rd.height = render_height_;
        rd.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        rd.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        rd.name = "RtReflRaw";
        fr.rg_rt_refl_raw = fr.graph.create_image(rd);
        rd.name = "RtReflPing";
        fr.rg_rt_refl_ping = fr.graph.create_image(rd);
    } else {
        fr.rg_rt_refl_raw = {};
        fr.rg_rt_refl_ping = {};
    }

    if (post_hdr_lit_active) {
        RGImageDesc d{};
        d.name = "HdrLit";
        d.width = render_width_;
        d.height = render_height_;
        d.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        d.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        fr.rg_hdr_lit = fr.graph.create_image(d);
    } else {
        fr.rg_hdr_lit = {};
    }

    if (atmo_active) {
        RGImageDesc d{};
        d.name = "AtmoCompositeHdr";
        d.width = render_width_;
        d.height = render_height_;
        d.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        d.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        fr.rg_atmo_hdr = fr.graph.create_image(d);
    } else {
        fr.rg_atmo_hdr = {};
    }

    if (legacy_taa_active) {
        RGImageDesc d{};
        d.name = "TaaOut";
        d.width = render_width_;
        d.height = render_height_;
        d.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        d.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        fr.rg_taa_out = fr.graph.create_image(d);
    } else {
        fr.rg_taa_out = {};
    }

    if (upscale_active) {
        RGImageDesc d{};
        d.name = "UpscaledHdr";
        d.width = config_.width;
        d.height = config_.height;
        d.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        d.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        fr.rg_upscaled_hdr = fr.graph.create_image(d);
    } else {
        fr.rg_upscaled_hdr = {};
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

    // Optional Pass: Rank 29 RT Dynamic BLAS Refits + Double-Buffered TLAS Build
    if (rt_active) {
        fr.graph.add_compute_pass(
            "RtAccelBuild",
            [&](RGPassBuilder& b) {
                b.write(fr.rg_rt_inst_descs, RGUsage::StorageWrite);
                b.set_side_effect(true);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1ULL << 21);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 42u);
                rt_renderer_.record_accel_builds(cmd, fr.slot_index);
                write_timestamp(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, fr.timestamp_pool, 43u);
            });
    }

    // Optional Pass: Legacy GI Probe Update (only when enable_gi && !enable_ddgi)
    if (config_.enable_gi && !ddgi_active && nextgen_pbr) {
        fr.graph.add_compute_pass(
            "GiProbe",
            [&](RGPassBuilder& b) {
                b.write(fr.rg_gi_probes, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1u << 4);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 8);
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gi_pipeline_);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            gi_pipe_layout_, 0, 1, &fr.gi_set, 0, nullptr);
                vk.cmd_dispatch(cmd, 8, 2, 8);
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 9);
            });
    }

    // Optional Pass: Rank 11 Clustered Forward+ Light Assignment (16x9x24 froxels)
    if (adv_lighting) {
        fr.graph.add_compute_pass(
            "LightCluster",
            [&](RGPassBuilder& b) {
                b.write(fr.rg_cluster_headers, RGUsage::StorageWrite);
                b.write(fr.rg_cluster_indices, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1u << 8);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 16);
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, light_cluster_pipeline_);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            light_cluster_pipe_layout_, 0, 1, &fr.light_cluster_set, 0, nullptr);
                vk.cmd_dispatch(cmd, 1u, 1u, kClusterZ);
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 17);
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
            fr.submitted_pass_ts_mask |= (1u << 0);
            write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 0);
            const uint32_t inst_count = fr.submitted_opaque_instances;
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
            if (foliage_renderer_.is_initialized()) {
                foliage_renderer_.record_cull(
                    cmd, fr.slot_index, fr.submitted_csm_active, fr.submitted_sun_cast_shadows);
            }
            write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 1);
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
            fr.submitted_pass_ts_mask |= (1u << 1);
            write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 2);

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
            if (fr.submitted_opaque_instances > 0 && fr.submitted_sun_cast_shadows) {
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
            if (fr.submitted_sun_cast_shadows && shadow_matrix_pipeline_ != VK_NULL_HANDLE &&
                (!fr.submitted_custom_opaque_draws.empty() || !fr.submitted_vgeo_shadow_draws.empty())) {
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_matrix_pipeline_);
                VkViewport vp{0.0f, 0.0f, static_cast<float>(shadow_img_.width),
                              static_cast<float>(shadow_img_.height), 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {shadow_img_.width, shadow_img_.height}};
                vk.cmd_set_viewport(cmd, 0, 1, &vp);
                vk.cmd_set_scissor(cmd, 0, 1, &sc);
                vk.cmd_set_depth_bias(cmd, 1.25f, 0.0f, 1.75f);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            shadow_matrix_pipe_layout_, 0, 1, &fr.shadow_set, 0, nullptr);
                const VkDeviceSize zero_off = 0;
                vk.cmd_bind_vertex_buffers(cmd, 0, 1, &vertex_buf_.buffer, &zero_off);
                vk.cmd_bind_index_buffer(cmd, index_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);
                const ShadowMatrixPush pc{fr.submitted_light_vp};
                vk.cmd_push_constants(cmd, shadow_matrix_pipe_layout_,
                                      VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                for (const DirectDrawItem& item : fr.submitted_custom_opaque_draws) {
                    if (item.cast_shadows) {
                        vk.cmd_draw_indexed(cmd, item.index_count, 1u,
                                            item.first_index, item.vertex_offset, item.inst_idx);
                    }
                }
                for (const DirectDrawItem& item : fr.submitted_vgeo_shadow_draws) {
                    if (item.cast_shadows) {
                        vk.cmd_draw_indexed(cmd, item.index_count, 1u,
                                            item.first_index, item.vertex_offset, item.inst_idx);
                    }
                }
            }
            if (fr.submitted_sun_cast_shadows && terrain_renderer_.is_initialized()) {
                terrain_renderer_.record_shadow_draws(
                    cmd, fr.slot_index, fr.submitted_light_vp, shadow_img_.width, shadow_img_.height);
            }
            if (fr.submitted_sun_cast_shadows && foliage_renderer_.is_initialized()) {
                foliage_renderer_.record_shadow_draws(
                    cmd, fr.slot_index, vertex_buf_.buffer, index_buf_.buffer,
                    fr.submitted_light_vp, shadow_img_.width, shadow_img_.height);
            }
            if (fr.submitted_sun_cast_shadows && config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized()) {
                cloth_hair_renderer_.record_hair_shadow_draws(
                    cmd, fr.slot_index, fr.submitted_light_vp, shadow_img_.width, shadow_img_.height);
            }
            vk.cmd_end_rendering(cmd);
            write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fr.timestamp_pool, 3);
        });

    // Optional Passes: Rank 11 4-Cascade CSM Shadow Map & 2048x2048 Local Shadow Atlas
    if (adv_lighting) {
        fr.graph.add_graphics_pass(
            "CsmShadow",
            [&](RGPassBuilder& b) {
                b.write(fr.rg_csm_shadow, RGUsage::DepthAttachment);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                if (!fr.submitted_csm_active) {
                    return;
                }
                fr.submitted_pass_ts_mask |= (1u << 9);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 18);
                const VkDeviceSize zero_off = 0;
                for (uint32_t c = 0; c < kMaxCascades; ++c) {
                    VkRenderingAttachmentInfo datt{};
                    datt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                    datt.imageView = csm_layer_views_[c];
                    datt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                    datt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    datt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    datt.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};

                    VkRenderingInfo ri{};
                    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                    ri.renderArea = VkRect2D{{0, 0}, {csm_shadow_img_.width, csm_shadow_img_.height}};
                    ri.layerCount = 1;
                    ri.pDepthAttachment = &datt;

                    vk.cmd_begin_rendering(cmd, &ri);
                    if (!fr.submitted_shadow_draws.empty()) {
                        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_matrix_pipeline_);
                        VkViewport vp{0.0f, 0.0f, static_cast<float>(csm_shadow_img_.width),
                                      static_cast<float>(csm_shadow_img_.height), 0.0f, 1.0f};
                        VkRect2D sc{{0, 0}, {csm_shadow_img_.width, csm_shadow_img_.height}};
                        vk.cmd_set_viewport(cmd, 0, 1, &vp);
                        vk.cmd_set_scissor(cmd, 0, 1, &sc);
                        vk.cmd_set_depth_bias(cmd, 1.25f, 0.0f, 1.75f);
                        vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                    shadow_matrix_pipe_layout_, 0, 1, &fr.shadow_set, 0, nullptr);
                        vk.cmd_bind_vertex_buffers(cmd, 0, 1, &vertex_buf_.buffer, &zero_off);
                        vk.cmd_bind_index_buffer(cmd, index_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);

                        const ShadowMatrixPush pc{fr.submitted_csm_vp[c]};
                        vk.cmd_push_constants(cmd, shadow_matrix_pipe_layout_,
                                              VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                        const Frustum& cf = fr.submitted_csm_frustums[c];
                        for (const DirectDrawItem& item : fr.submitted_shadow_draws) {
                            if (cf.intersects_sphere(
                                    Vec3(item.world_sphere.x, item.world_sphere.y, item.world_sphere.z),
                                    item.world_sphere.w)) {
                                vk.cmd_draw_indexed(cmd, item.index_count, 1u,
                                                    item.first_index, item.vertex_offset, item.inst_idx);
                            }
                        }
                    }
                    if (terrain_renderer_.is_initialized()) {
                        terrain_renderer_.record_shadow_draws(
                            cmd, fr.slot_index, fr.submitted_csm_vp[c], csm_shadow_img_.width, csm_shadow_img_.height);
                    }
                    if (foliage_renderer_.is_initialized()) {
                        foliage_renderer_.record_shadow_draws(
                            cmd, fr.slot_index, vertex_buf_.buffer, index_buf_.buffer,
                            fr.submitted_csm_vp[c], csm_shadow_img_.width, csm_shadow_img_.height);
                    }
                    if (config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized()) {
                        cloth_hair_renderer_.record_hair_shadow_draws(
                            cmd, fr.slot_index, fr.submitted_csm_vp[c], csm_shadow_img_.width, csm_shadow_img_.height);
                    }
                    vk.cmd_end_rendering(cmd);
                }
                write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fr.timestamp_pool, 19);
            });

        fr.graph.add_graphics_pass(
            "LocalShadowAtlas",
            [&](RGPassBuilder& b) {
                b.write(fr.rg_local_shadow_atlas, RGUsage::DepthAttachment);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                if (fr.submitted_local_shadows.empty()) {
                    return;
                }
                fr.submitted_pass_ts_mask |= (1u << 10);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 20);
                VkRenderingAttachmentInfo datt{};
                datt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                datt.imageView = local_shadow_atlas_img_.view;
                datt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                datt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                datt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                datt.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};

                VkRenderingInfo ri{};
                ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                ri.renderArea = VkRect2D{{0, 0}, {local_shadow_atlas_img_.width, local_shadow_atlas_img_.height}};
                ri.layerCount = 1;
                ri.pDepthAttachment = &datt;

                vk.cmd_begin_rendering(cmd, &ri);
                if (!fr.submitted_shadow_draws.empty()) {
                    const VkDeviceSize zero_off = 0;
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_matrix_pipeline_);
                    vk.cmd_set_depth_bias(cmd, 1.5f, 0.0f, 2.0f);
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                shadow_matrix_pipe_layout_, 0, 1, &fr.shadow_set, 0, nullptr);
                    vk.cmd_bind_vertex_buffers(cmd, 0, 1, &vertex_buf_.buffer, &zero_off);
                    vk.cmd_bind_index_buffer(cmd, index_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);

                    for (const LocalShadowSlotDesc& sdesc : fr.submitted_local_shadows) {
                        VkViewport vp{static_cast<float>(sdesc.tile_x),
                                      static_cast<float>(sdesc.tile_y),
                                      static_cast<float>(sdesc.tile_size),
                                      static_cast<float>(sdesc.tile_size), 0.0f, 1.0f};
                        VkRect2D sc{{static_cast<int32_t>(sdesc.tile_x), static_cast<int32_t>(sdesc.tile_y)},
                                    {sdesc.tile_size, sdesc.tile_size}};
                        vk.cmd_set_viewport(cmd, 0, 1, &vp);
                        vk.cmd_set_scissor(cmd, 0, 1, &sc);

                        const ShadowMatrixPush pc{sdesc.view_proj};
                        vk.cmd_push_constants(cmd, shadow_matrix_pipe_layout_,
                                              VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                        const Frustum lf = Frustum::from_view_proj(sdesc.view_proj);
                        for (const DirectDrawItem& item : fr.submitted_shadow_draws) {
                            if (lf.intersects_sphere(
                                    Vec3(item.world_sphere.x, item.world_sphere.y, item.world_sphere.z),
                                    item.world_sphere.w)) {
                                vk.cmd_draw_indexed(cmd, item.index_count, 1u,
                                                    item.first_index, item.vertex_offset, item.inst_idx);
                            }
                        }
                    }
                }
                if (config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized()) {
                    for (const LocalShadowSlotDesc& sdesc : fr.submitted_local_shadows) {
                        cloth_hair_renderer_.record_hair_shadow_draws(
                            cmd, fr.slot_index, sdesc.view_proj,
                            sdesc.tile_size, sdesc.tile_size,
                            static_cast<int32_t>(sdesc.tile_x),
                            static_cast<int32_t>(sdesc.tile_y));
                    }
                }
                vk.cmd_end_rendering(cmd);
                write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fr.timestamp_pool, 21);
            });
    }

    // Optional Pass: Rank 26 Geometry-Aware DDGI (Voxel-Card DDGI or Rank 29 Hardware RT-DDGI)
    if (ddgi_active) {
        fr.graph.add_compute_pass(
            "DDGI",
            [&, rt_gi_active](RGPassBuilder& b) {
                if (rt_gi_active) {
                    b.read(fr.rg_rt_inst_descs, RGUsage::StorageRead);
                } else {
                    b.read(fr.rg_shadow, RGUsage::ShaderRead);
                    if (adv_lighting) {
                        b.read(fr.rg_csm_shadow, RGUsage::ShaderRead);
                        b.read(fr.rg_local_shadow_atlas, RGUsage::ShaderRead);
                    }
                }
                b.write(fr.rg_ddgi_irradiance, RGUsage::StorageWrite);
                b.write(fr.rg_ddgi_visibility, RGUsage::StorageWrite);
                b.write(fr.rg_ddgi_probe_data, RGUsage::StorageWrite);
            },
            [&, rt_gi_active](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1ULL << 16);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 32u);
                if (rt_gi_active) {
                    rt_renderer_.record_rt_gi_trace(cmd, fr.slot_index, ddgi_renderer_.total_probe_count());
                    ddgi_renderer_.record_probe_update_only(cmd, fr.slot_index);
                } else {
                    ddgi_renderer_.record_update(cmd, fr.slot_index);
                }
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 33u);
            });
    }

    // Optional Passes: Rank 29 Hardware Ray-Traced Soft Shadows (Depth Prepass -> GL_EXT_ray_query -> À-Trous Denoise)
    if (rt_shadows_active) {
        fr.graph.add_graphics_pass(
            "RtDepthPrepass",
            [&](RGPassBuilder& b) {
                b.read(rg_counts, RGUsage::IndirectRead);
                b.write(fr.rg_rt_prepass_depth, RGUsage::DepthAttachment);
            },
            [&](VkCommandBuffer cmd, const RenderGraph& rg) {
                fr.submitted_pass_ts_mask |= (1ULL << 22);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 44u);

                VkRenderingAttachmentInfo datt{};
                datt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                datt.imageView = rg.get_image_view(fr.rg_rt_prepass_depth);
                datt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                datt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                datt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                datt.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};

                VkRenderingInfo ri{};
                ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                ri.renderArea = VkRect2D{{0, 0}, {render_width_, render_height_}};
                ri.layerCount = 1u;
                ri.pDepthAttachment = &datt;

                vk.cmd_begin_rendering(cmd, &ri);
                if (!fr.submitted_prepass_draws.empty() && shadow_matrix_pipeline_ != VK_NULL_HANDLE) {
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_matrix_pipeline_);
                    VkViewport vp{0.0f, 0.0f, static_cast<float>(render_width_),
                                  static_cast<float>(render_height_), 0.0f, 1.0f};
                    VkRect2D sc{{0, 0}, {render_width_, render_height_}};
                    vk.cmd_set_viewport(cmd, 0, 1, &vp);
                    vk.cmd_set_scissor(cmd, 0, 1, &sc);
                    vk.cmd_set_depth_bias(cmd, 0.0f, 0.0f, 0.0f);
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                shadow_matrix_pipe_layout_, 0, 1, &fr.shadow_set, 0, nullptr);
                    const VkDeviceSize zero_off = 0;
                    vk.cmd_bind_vertex_buffers(cmd, 0, 1, &vertex_buf_.buffer, &zero_off);
                    vk.cmd_bind_index_buffer(cmd, index_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);
                    const ShadowMatrixPush pc{fr.submitted_jittered_vp};
                    vk.cmd_push_constants(cmd, shadow_matrix_pipe_layout_,
                                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                    for (const DirectDrawItem& item : fr.submitted_prepass_draws) {
                        vk.cmd_draw_indexed(cmd, item.index_count, 1u,
                                            item.first_index, item.vertex_offset, item.inst_idx);
                    }
                }
                if (terrain_renderer_.is_initialized()) {
                    terrain_renderer_.record_shadow_draws(
                        cmd, fr.slot_index, fr.submitted_jittered_vp, render_width_, render_height_);
                }
                if (foliage_renderer_.is_initialized()) {
                    foliage_renderer_.record_shadow_draws(
                        cmd, fr.slot_index, vertex_buf_.buffer, index_buf_.buffer,
                        fr.submitted_jittered_vp, render_width_, render_height_);
                }
                if (config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized()) {
                    cloth_hair_renderer_.record_hair_shadow_draws(
                        cmd, fr.slot_index, fr.submitted_jittered_vp, render_width_, render_height_);
                }
                vk.cmd_end_rendering(cmd);
            });

        fr.graph.add_compute_pass(
            "RtShadows",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_rt_inst_descs, RGUsage::StorageRead);
                b.read(fr.rg_rt_prepass_depth, RGUsage::ShaderRead);
                b.write(fr.rg_rt_shadow_raw, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                rt_renderer_.record_rt_shadows(cmd, fr.slot_index);
            });

        // Edge-aware À-Trous shadow denoise chain; final pass ALWAYS writes fr.rg_rt_shadow_denoised.
        struct DenoiseStepPlan {
            uint32_t variant = 2u; // 0=raw->ping, 1=ping->denoised, 2=raw->denoised, 3=denoised->ping
            int32_t step = 1;
            RGImageHandle src{};
            RGImageHandle dst{};
        };
        const uint32_t diters = std::min(config_.rt_config.denoise_iterations, kRtMaxDenoiseIterations);
        std::vector<DenoiseStepPlan> plans;
        if (diters == 0u) {
            plans.push_back({2u, 0, fr.rg_rt_shadow_raw, fr.rg_rt_shadow_denoised});
        } else if (diters == 1u) {
            plans.push_back({2u, 1, fr.rg_rt_shadow_raw, fr.rg_rt_shadow_denoised});
        } else {
            // Odd count starts raw->denoised (variant 2); even count starts raw->ping (variant 0)
            // so the last iteration always lands in rg_rt_shadow_denoised!
            bool cur_in_denoised = (diters % 2u) == 1u;
            for (uint32_t it = 0u; it < diters; ++it) {
                const int32_t stp = 1 << it;
                if (it == 0u) {
                    if (cur_in_denoised) {
                        plans.push_back({2u, stp, fr.rg_rt_shadow_raw, fr.rg_rt_shadow_denoised});
                    } else {
                        plans.push_back({0u, stp, fr.rg_rt_shadow_raw, fr.rg_rt_shadow_ping});
                    }
                } else if (cur_in_denoised) {
                    plans.push_back({3u, stp, fr.rg_rt_shadow_denoised, fr.rg_rt_shadow_ping});
                    cur_in_denoised = false;
                } else {
                    plans.push_back({1u, stp, fr.rg_rt_shadow_ping, fr.rg_rt_shadow_denoised});
                    cur_in_denoised = true;
                }
            }
        }

        for (size_t pi = 0u; pi < plans.size(); ++pi) {
            const DenoiseStepPlan plan = plans[pi];
            const bool is_last = (pi + 1u == plans.size());
            fr.graph.add_compute_pass(
                std::format("RtShadowDenoise{}", pi),
                [&, plan](RGPassBuilder& b) {
                    b.read(fr.rg_rt_prepass_depth, RGUsage::ShaderRead);
                    b.read(plan.src, RGUsage::ShaderRead);
                    b.write(plan.dst, RGUsage::StorageWrite);
                },
                [&, plan, is_last](VkCommandBuffer cmd, const RenderGraph&) {
                    rt_renderer_.record_shadow_denoise_step(cmd, fr.slot_index, plan.variant, plan.step);
                    if (is_last) {
                        write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 45u);
                    }
                });
        }
    }

    // Optional Pass: Rank 28 Virtual Texture Prepare (clear feedback + upload staged physical tiles & page table)
    if (vt_active) {
        fr.graph.add_compute_pass(
            "VtPrepare",
            [&](RGPassBuilder& b) {
                b.write(fr.rg_vt_atlas, RGUsage::TransferDst);
                b.write(fr.rg_vt_page_table, RGUsage::TransferDst);
                b.write(fr.rg_vt_feedback, RGUsage::TransferDst);
                b.set_side_effect(true);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1ULL << 19);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 38u);
                vt_renderer_.record_prepare(cmd, fr.slot_index);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, fr.timestamp_pool, 39u);
            });
    }

    // Clear ReactiveMask, TransparencyMask, and update 1x1 R32F PreExposure GPU texture before geometry passes
    fr.graph.add_transfer_pass(
        "ClearUpscaleMasks",
        [&](RGPassBuilder& b) {
            b.write(fr.rg_reactive_mask, RGUsage::TransferDst);
            b.write(fr.rg_transparency_mask, RGUsage::TransferDst);
            b.write(fr.rg_exposure, RGUsage::TransferDst);
        },
        [&](VkCommandBuffer cmd, const RenderGraph&) {
            const VkClearColorValue zero_col{{0.0f, 0.0f, 0.0f, 0.0f}};
            const VkClearColorValue exp_col{{std::max(config_.exposure, 0.01f), 0.0f, 0.0f, 0.0f}};
            const VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            vk.cmd_clear_color_image(cmd, reactive_mask_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1u, &rng);
            vk.cmd_clear_color_image(cmd, transparency_mask_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1u, &rng);
            vk.cmd_clear_color_image(cmd, exposure_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &exp_col, 1u, &rng);
        });

    // Pass 3: Main PBR (Baseline or Next-Gen)
    fr.graph.add_graphics_pass(
        "PBR",
        [&](RGPassBuilder& b) {
            b.read(rg_main_ind, RGUsage::IndirectRead);
            b.read(rg_main_vis, RGUsage::StorageRead);
            b.read(rg_counts, RGUsage::IndirectRead);
            b.read(fr.rg_shadow, RGUsage::ShaderRead);
            if (nextgen_pbr && config_.enable_gi && !ddgi_active) {
                b.read(fr.rg_gi_probes, RGUsage::ShaderRead);
            }
            if (ddgi_active) {
                b.read(fr.rg_ddgi_irradiance, RGUsage::ShaderRead);
                b.read(fr.rg_ddgi_visibility, RGUsage::ShaderRead);
                b.read(fr.rg_ddgi_probe_data, RGUsage::ShaderRead);
            }
            if (vt_active) {
                b.read(fr.rg_vt_atlas, RGUsage::ShaderRead);
                b.read(fr.rg_vt_page_table, RGUsage::ShaderRead);
                b.write(fr.rg_vt_feedback, RGUsage::StorageWrite);
            }
            if (rt_shadows_active) {
                b.read(fr.rg_rt_shadow_denoised, RGUsage::ShaderRead);
            }
            if (adv_lighting) {
                b.read(fr.rg_cluster_headers, RGUsage::StorageRead);
                b.read(fr.rg_cluster_indices, RGUsage::StorageRead);
                b.read(fr.rg_csm_shadow, RGUsage::ShaderRead);
                b.read(fr.rg_local_shadow_atlas, RGUsage::ShaderRead);
            }
            b.write(fr.rg_hdr, RGUsage::ColorAttachment);
            if (nextgen_pbr) {
                b.write(fr.rg_velocity, RGUsage::ColorAttachment);
                b.write(fr.rg_normal_roughness, RGUsage::ColorAttachment);
                b.write(fr.rg_reactive_mask, RGUsage::ColorAttachment);
            }
            b.write(fr.rg_depth, RGUsage::DepthAttachment);
        },
        [&, nextgen_pbr, atmo_active](VkCommandBuffer cmd, const RenderGraph&) {
            fr.submitted_pass_ts_mask |= (1u << 2);
            write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 4);

            VkRenderingAttachmentInfo color_atts[4]{};
            color_atts[0].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            color_atts[0].imageView = hdr_img_.view;
            color_atts[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            color_atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            if (fr.submitted_debug_view_mode == rhi::DebugViewMode::Overdraw ||
                fr.submitted_debug_view_mode == rhi::DebugViewMode::Depth) {
                color_atts[0].clearValue.color.float32[0] = 0.0f;
                color_atts[0].clearValue.color.float32[1] = 0.0f;
                color_atts[0].clearValue.color.float32[2] = 0.0f;
                color_atts[0].clearValue.color.float32[3] = 1.0f;
            } else if (fr.submitted_debug_view_mode == rhi::DebugViewMode::Wireframe) {
                color_atts[0].clearValue.color.float32[0] = 0.025f;
                color_atts[0].clearValue.color.float32[1] = 0.032f;
                color_atts[0].clearValue.color.float32[2] = 0.048f;
                color_atts[0].clearValue.color.float32[3] = 1.0f;
            } else if (fr.submitted_debug_view_mode != rhi::DebugViewMode::Lit) {
                color_atts[0].clearValue.color.float32[0] = 0.03f;
                color_atts[0].clearValue.color.float32[1] = 0.04f;
                color_atts[0].clearValue.color.float32[2] = 0.06f;
                color_atts[0].clearValue.color.float32[3] = 1.0f;
            } else {
                color_atts[0].clearValue.color.float32[0] = atmo_active ? 0.0f : 0.04f;
                color_atts[0].clearValue.color.float32[1] = atmo_active ? 0.0f : 0.06f;
                color_atts[0].clearValue.color.float32[2] = atmo_active ? 0.0f : 0.10f;
                color_atts[0].clearValue.color.float32[3] = atmo_active ? 0.0f : 1.0f;
            }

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

                color_atts[3].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                color_atts[3].imageView = reactive_mask_img_.view;
                color_atts[3].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_atts[3].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                color_atts[3].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }

            VkRenderingAttachmentInfo depth_att{};
            depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depth_att.imageView = depth_img_.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depth_att.clearValue.depthStencil = VkClearDepthStencilValue{1.0f, 0};

            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = VkRect2D{{0, 0}, {hdr_img_.width, hdr_img_.height}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = nextgen_pbr ? 4u : 1u;
            ri.pColorAttachments = color_atts;
            ri.pDepthAttachment = &depth_att;

            vk.cmd_begin_rendering(cmd, &ri);
            if (fr.submitted_opaque_instances > 0) {
                VkPipeline active_pbr_pipe = nextgen_pbr ? pbr_nextgen_pipeline_ : pbr_pipeline_;
                if (fr.submitted_debug_view_mode == rhi::DebugViewMode::Overdraw) {
                    VkPipeline od = nextgen_pbr ? pbr_nextgen_overdraw_pipeline_ : pbr_overdraw_pipeline_;
                    if (od != VK_NULL_HANDLE) active_pbr_pipe = od;
                } else if (fr.submitted_debug_view_mode == rhi::DebugViewMode::Wireframe) {
                    VkPipeline wf = nextgen_pbr ? pbr_nextgen_wireframe_pipeline_ : pbr_wireframe_pipeline_;
                    if (wf != VK_NULL_HANDLE) active_pbr_pipe = wf;
                }
                if (nextgen_pbr) {
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, active_pbr_pipe);
                    const VkDescriptorSet sets[2] = {fr.pbr_nextgen_set, bindless_tex_set_};
                    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                pbr_nextgen_pipe_layout_, 0, 2, sets, 0, nullptr);
                } else {
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, active_pbr_pipe);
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
            if (nextgen_pbr && !fr.submitted_custom_opaque_draws.empty()) {
                const VkDescriptorSet sets[2] = {fr.pbr_nextgen_set, bindless_tex_set_};
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            pbr_nextgen_pipe_layout_, 0, 2, sets, 0, nullptr);
                VkViewport vp{0.0f, 0.0f, static_cast<float>(hdr_img_.width),
                              static_cast<float>(hdr_img_.height), 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {hdr_img_.width, hdr_img_.height}};
                vk.cmd_set_viewport(cmd, 0, 1, &vp);
                vk.cmd_set_scissor(cmd, 0, 1, &sc);
                const VkDeviceSize custom_zero_off = 0;
                vk.cmd_bind_vertex_buffers(cmd, 0, 1, &vertex_buf_.buffer, &custom_zero_off);
                vk.cmd_bind_index_buffer(cmd, index_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);
                uint64_t bound_custom_id = 0u;
                VkPipeline custom_dbg_pipe = VK_NULL_HANDLE;
                if (fr.submitted_debug_view_mode != rhi::DebugViewMode::Lit) {
                    custom_dbg_pipe = (pbr_custom_debug_pipeline_ != VK_NULL_HANDLE)
                        ? pbr_custom_debug_pipeline_ : pbr_nextgen_pipeline_;
                    if (fr.submitted_debug_view_mode == rhi::DebugViewMode::Overdraw &&
                        pbr_custom_overdraw_pipeline_ != VK_NULL_HANDLE) {
                        custom_dbg_pipe = pbr_custom_overdraw_pipeline_;
                    } else if (fr.submitted_debug_view_mode == rhi::DebugViewMode::Wireframe &&
                               pbr_custom_wireframe_pipeline_ != VK_NULL_HANDLE) {
                        custom_dbg_pipe = pbr_custom_wireframe_pipeline_;
                    }
                    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, custom_dbg_pipe);
                }
                for (const DirectDrawItem& item : fr.submitted_custom_opaque_draws) {
                    if (custom_dbg_pipe == VK_NULL_HANDLE) {
                        auto cit = custom_material_pipelines_.find(item.custom_material_id);
                        if (cit == custom_material_pipelines_.end() || cit->second.pipeline == VK_NULL_HANDLE ||
                            cit->second.alpha_blend) {
                            continue;
                        }
                        if (item.custom_material_id != bound_custom_id) {
                            vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, cit->second.pipeline);
                            bound_custom_id = item.custom_material_id;
                        }
                    }
                    vk.cmd_draw_indexed(cmd, item.index_count, 1u,
                                        item.first_index, item.vertex_offset, item.inst_idx);
                }
            }
            if (terrain_renderer_.is_initialized()) {
                terrain_renderer_.record_pbr_draws(
                    cmd, fr.slot_index, fr.pbr_nextgen_set, bindless_tex_set_, nextgen_pbr,
                    hdr_img_.width, hdr_img_.height, fr.submitted_debug_view_mode);
            }
            if (foliage_renderer_.is_initialized()) {
                foliage_renderer_.record_pbr_draws(
                    cmd, fr.slot_index, vertex_buf_.buffer, index_buf_.buffer,
                    fr.pbr_nextgen_set, bindless_tex_set_, nextgen_pbr,
                    hdr_img_.width, hdr_img_.height, fr.submitted_debug_view_mode);
            }
            if (config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized()) {
                cloth_hair_renderer_.record_hair_draws(
                    cmd, fr.slot_index, fr.pbr_nextgen_set, nextgen_pbr,
                    hdr_img_.width, hdr_img_.height);
            }
            vk.cmd_end_rendering(cmd);
            write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fr.timestamp_pool, 5);
        });

    // Optional Passes: Rank 27 Virtualized Geometry (Two-Phase Hi-Z Occlusion + DAG Cut + VK_EXT_mesh_shader / Indirect Fallback)
    if (vgeo_active) {
        const RGBufferHandle rg_vgeo_cnt = fr.rg_vgeo_counters;
        fr.graph.add_compute_pass(
            "VGeoCullPhase1",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_hiz, RGUsage::ShaderRead);
                b.write(rg_vgeo_cnt, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1ULL << 17);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 34u);
                vgeo_renderer_.record_cull_phase1(cmd, fr.slot_index);
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 35u);
            });

        fr.graph.add_graphics_pass(
            "VGeoDrawPhase1",
            [&](RGPassBuilder& b) {
                b.read(rg_vgeo_cnt, RGUsage::IndirectRead);
                b.read(fr.rg_shadow, RGUsage::ShaderRead);
                if (ddgi_active) {
                    b.read(fr.rg_ddgi_irradiance, RGUsage::ShaderRead);
                    b.read(fr.rg_ddgi_visibility, RGUsage::ShaderRead);
                    b.read(fr.rg_ddgi_probe_data, RGUsage::ShaderRead);
                }
                if (vt_active) {
                    b.read(fr.rg_vt_atlas, RGUsage::ShaderRead);
                    b.read(fr.rg_vt_page_table, RGUsage::ShaderRead);
                    b.write(fr.rg_vt_feedback, RGUsage::StorageWrite);
                }
                if (rt_shadows_active) {
                    b.read(fr.rg_rt_shadow_denoised, RGUsage::ShaderRead);
                }
                if (adv_lighting) {
                    b.read(fr.rg_cluster_headers, RGUsage::StorageRead);
                    b.read(fr.rg_cluster_indices, RGUsage::StorageRead);
                    b.read(fr.rg_csm_shadow, RGUsage::ShaderRead);
                    b.read(fr.rg_local_shadow_atlas, RGUsage::ShaderRead);
                }
                b.write(fr.rg_hdr, RGUsage::ColorAttachment);
                b.write(fr.rg_velocity, RGUsage::ColorAttachment);
                b.write(fr.rg_normal_roughness, RGUsage::ColorAttachment);
                b.write(fr.rg_reactive_mask, RGUsage::ColorAttachment);
                b.write(fr.rg_depth, RGUsage::DepthAttachment);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1ULL << 18);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 36u);
                vgeo_renderer_.record_draw_phase(
                    cmd, fr.slot_index, 0u,
                    fr.pbr_nextgen_set, bindless_tex_set_,
                    hdr_img_.view, velocity_img_.view, normal_roughness_img_.view, reactive_mask_img_.view, depth_img_.view,
                    hdr_img_.width, hdr_img_.height);
            });

        fr.graph.add_compute_pass(
            "HiZBuild",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.write(fr.rg_hiz, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                vgeo_renderer_.record_hiz_build(cmd, false);
            });

        fr.graph.add_compute_pass(
            "VGeoCullPhase2",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_hiz, RGUsage::ShaderRead);
                b.write(rg_vgeo_cnt, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                vgeo_renderer_.record_cull_phase2(cmd, fr.slot_index);
            });

        fr.graph.add_graphics_pass(
            "VGeoDrawPhase2",
            [&](RGPassBuilder& b) {
                b.read(rg_vgeo_cnt, RGUsage::IndirectRead);
                b.read(fr.rg_shadow, RGUsage::ShaderRead);
                if (ddgi_active) {
                    b.read(fr.rg_ddgi_irradiance, RGUsage::ShaderRead);
                    b.read(fr.rg_ddgi_visibility, RGUsage::ShaderRead);
                    b.read(fr.rg_ddgi_probe_data, RGUsage::ShaderRead);
                }
                if (vt_active) {
                    b.read(fr.rg_vt_atlas, RGUsage::ShaderRead);
                    b.read(fr.rg_vt_page_table, RGUsage::ShaderRead);
                    b.write(fr.rg_vt_feedback, RGUsage::StorageWrite);
                }
                if (rt_shadows_active) {
                    b.read(fr.rg_rt_shadow_denoised, RGUsage::ShaderRead);
                }
                if (adv_lighting) {
                    b.read(fr.rg_cluster_headers, RGUsage::StorageRead);
                    b.read(fr.rg_cluster_indices, RGUsage::StorageRead);
                    b.read(fr.rg_csm_shadow, RGUsage::ShaderRead);
                    b.read(fr.rg_local_shadow_atlas, RGUsage::ShaderRead);
                }
                b.write(fr.rg_hdr, RGUsage::ColorAttachment);
                b.write(fr.rg_velocity, RGUsage::ColorAttachment);
                b.write(fr.rg_normal_roughness, RGUsage::ColorAttachment);
                b.write(fr.rg_reactive_mask, RGUsage::ColorAttachment);
                b.write(fr.rg_depth, RGUsage::DepthAttachment);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                vgeo_renderer_.record_draw_phase(
                    cmd, fr.slot_index, 1u,
                    fr.pbr_nextgen_set, bindless_tex_set_,
                    hdr_img_.view, velocity_img_.view, normal_roughness_img_.view, reactive_mask_img_.view, depth_img_.view,
                    hdr_img_.width, hdr_img_.height);
            });

        fr.graph.add_compute_pass(
            "HiZBuildFinal",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.write(fr.rg_hiz, RGUsage::StorageWrite);
                b.set_side_effect(true);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                vgeo_renderer_.record_hiz_build(cmd, true);
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 37u);
            });
    }

    // Optional Pass: Rank 28 Virtual Texture Feedback Resolve (deduplicates 1/16 feedback into readback buffer)
    if (vt_active) {
        fr.graph.add_compute_pass(
            "VtFeedbackResolve",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_vt_feedback, RGUsage::StorageRead);
                b.set_side_effect(true);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1ULL << 20);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 40u);
                vt_renderer_.record_feedback_resolve(cmd, fr.slot_index);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, fr.timestamp_pool, 41u);
            });
    }

    // Optional Pass: Rank 11 Sorted Back-to-Front Alpha-Blended Transparent Pass (+ Rank 20 custom transparent materials)
    if (adv_lighting || (nextgen_pbr && !custom_material_pipelines_.empty())) {
        fr.graph.add_graphics_pass(
            "Transparent",
            [&, adv_lighting](RGPassBuilder& b) {
                if (adv_lighting) {
                    b.read(fr.rg_cluster_headers, RGUsage::StorageRead);
                    b.read(fr.rg_cluster_indices, RGUsage::StorageRead);
                    b.read(fr.rg_csm_shadow, RGUsage::ShaderRead);
                    b.read(fr.rg_local_shadow_atlas, RGUsage::ShaderRead);
                }
                b.write(fr.rg_hdr, RGUsage::ColorAttachment);
                b.write(fr.rg_reactive_mask, RGUsage::ColorAttachment);
                b.write(fr.rg_transparency_mask, RGUsage::ColorAttachment);
                b.write(fr.rg_depth, RGUsage::DepthAttachment);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                if (fr.submitted_transparent_draws.empty()) {
                    return;
                }
                fr.submitted_pass_ts_mask |= (1u << 11);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 22);
                VkRenderingAttachmentInfo color_atts[3]{};
                const VkImageView tr_views[3] = {hdr_img_.view, reactive_mask_img_.view, transparency_mask_img_.view};
                for (int ci = 0; ci < 3; ++ci) {
                    color_atts[ci].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                    color_atts[ci].imageView = tr_views[ci];
                    color_atts[ci].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    color_atts[ci].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    color_atts[ci].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                }

                VkRenderingAttachmentInfo depth_att{};
                depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                depth_att.imageView = depth_img_.view;
                depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

                VkRenderingInfo ri{};
                ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                ri.renderArea = VkRect2D{{0, 0}, {hdr_img_.width, hdr_img_.height}};
                ri.layerCount = 1;
                ri.colorAttachmentCount = 3;
                ri.pColorAttachments = color_atts;
                ri.pDepthAttachment = &depth_att;

                vk.cmd_begin_rendering(cmd, &ri);
                const VkDescriptorSet sets[2] = {fr.pbr_nextgen_set, bindless_tex_set_};
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            pbr_nextgen_pipe_layout_, 0, 2, sets, 0, nullptr);
                VkViewport vp{0.0f, 0.0f, static_cast<float>(hdr_img_.width),
                              static_cast<float>(hdr_img_.height), 0.0f, 1.0f};
                VkRect2D sc{{0, 0}, {hdr_img_.width, hdr_img_.height}};
                vk.cmd_set_viewport(cmd, 0, 1, &vp);
                vk.cmd_set_scissor(cmd, 0, 1, &sc);
                const VkDeviceSize zero_off = 0;
                vk.cmd_bind_vertex_buffers(cmd, 0, 1, &vertex_buf_.buffer, &zero_off);
                vk.cmd_bind_index_buffer(cmd, index_buf_.buffer, 0, VK_INDEX_TYPE_UINT32);
                const bool dbg_active = (fr.submitted_debug_view_mode != rhi::DebugViewMode::Lit);
                VkPipeline default_tr_pipe = pbr_transparent_pipeline_;
                if (fr.submitted_debug_view_mode == rhi::DebugViewMode::Overdraw &&
                    pbr_transparent_overdraw_pipeline_ != VK_NULL_HANDLE) {
                    default_tr_pipe = pbr_transparent_overdraw_pipeline_;
                } else if (fr.submitted_debug_view_mode == rhi::DebugViewMode::Wireframe &&
                           pbr_transparent_wireframe_pipeline_ != VK_NULL_HANDLE) {
                    default_tr_pipe = pbr_transparent_wireframe_pipeline_;
                }
                VkPipeline bound_pipe = VK_NULL_HANDLE;
                for (const DirectDrawItem& item : fr.submitted_transparent_draws) {
                    VkPipeline want_pipe = default_tr_pipe;
                    if (!dbg_active && item.custom_material_id != 0u) {
                        auto cit = custom_material_pipelines_.find(item.custom_material_id);
                        if (cit != custom_material_pipelines_.end() && cit->second.pipeline != VK_NULL_HANDLE &&
                            cit->second.alpha_blend) {
                            want_pipe = cit->second.pipeline;
                        }
                    }
                    if (want_pipe == VK_NULL_HANDLE) {
                        continue;
                    }
                    if (want_pipe != bound_pipe) {
                        vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, want_pipe);
                        bound_pipe = want_pipe;
                    }
                    vk.cmd_draw_indexed(cmd, item.index_count, 1u,
                                        item.first_index, item.vertex_offset, item.inst_idx);
                }
                vk.cmd_end_rendering(cmd);
                write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fr.timestamp_pool, 23);
            });
    }

    // Rank 15 Particle Compute Sim + Soft Depth-Fade Billboard & Ribbon Pass (after PBR/Transparent, before post)
    if (config_.enable_particles && particle_renderer_.is_initialized() && fr.rg_particle_pool.is_valid()) {
        const RGBufferHandle rg_ppool = fr.rg_particle_pool;
        fr.graph.add_compute_pass(
            "ParticleSim",
            [&](RGPassBuilder& b) {
                b.write(rg_ppool, RGUsage::StorageWrite);
            },
            [&, slot](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1u << 12);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 24);
                particle_renderer_.record_compute(cmd, slot);
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 25);
            });

        fr.graph.add_graphics_pass(
            "Particles",
            [&](RGPassBuilder& b) {
                b.read(rg_ppool, RGUsage::StorageRead);
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.write(fr.rg_hdr, RGUsage::ColorAttachment);
                b.write(fr.rg_reactive_mask, RGUsage::ColorAttachment);
                b.write(fr.rg_transparency_mask, RGUsage::ColorAttachment);
            },
            [&, slot](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1u << 13);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 26);
                if (fr.submitted_debug_view_mode == rhi::DebugViewMode::Lit ||
                    fr.submitted_debug_view_mode == rhi::DebugViewMode::ReactiveMask) {
                    particle_renderer_.record_graphics(
                        cmd, slot, hdr_img_.view, reactive_mask_img_.view, transparency_mask_img_.view,
                        hdr_img_.width, hdr_img_.height);
                }
                write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fr.timestamp_pool, 27);
            });
    }

    // Optional Pass: SSAO + Bilateral Blur (transient R8_UNORM at half internal render resolution)
    if (config_.enable_ssao) {
        const uint32_t hw = std::max(1u, (render_width_ + 1u) / 2u);
        const uint32_t hh = std::max(1u, (render_height_ + 1u) / 2u);

        fr.graph.add_compute_pass(
            "SSAO",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.read(fr.rg_normal_roughness, RGUsage::ShaderRead);
                b.write(fr.rg_ssao_raw, RGUsage::StorageWrite);
            },
            [&, hw, hh](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1u << 5);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 10);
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
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 11);
            });
    }

    // Optional Pass: Rank 29 Hardware RT Reflections (VK_KHR_ray_tracing_pipeline + SBT) OR Fallback SSR
    if (rt_refl_active) {
        fr.graph.add_ray_tracing_pass(
            "RtReflections",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_rt_inst_descs, RGUsage::StorageRead);
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.read(fr.rg_normal_roughness, RGUsage::ShaderRead);
                b.write(fr.rg_rt_refl_raw, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1ULL << 23);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 46u);
                rt_renderer_.record_rt_reflections(cmd, fr.slot_index);
            });

        if (config_.rt_config.denoise_iterations > 0u) {
            fr.graph.add_compute_pass(
                "RtReflDenoise0",
                [&](RGPassBuilder& b) {
                    b.read(fr.rg_depth, RGUsage::ShaderRead);
                    b.read(fr.rg_normal_roughness, RGUsage::ShaderRead);
                    b.read(fr.rg_rt_refl_raw, RGUsage::ShaderRead);
                    b.write(fr.rg_rt_refl_ping, RGUsage::StorageWrite);
                },
                [&](VkCommandBuffer cmd, const RenderGraph&) {
                    rt_renderer_.record_refl_denoise_step(cmd, fr.slot_index, 0u, 1);
                });

            fr.graph.add_compute_pass(
                "RtReflDenoise1",
                [&](RGPassBuilder& b) {
                    b.read(fr.rg_depth, RGUsage::ShaderRead);
                    b.read(fr.rg_normal_roughness, RGUsage::ShaderRead);
                    b.read(fr.rg_rt_refl_ping, RGUsage::ShaderRead);
                    b.write(fr.rg_rt_refl_raw, RGUsage::StorageWrite);
                },
                [&](VkCommandBuffer cmd, const RenderGraph&) {
                    rt_renderer_.record_refl_denoise_step(cmd, fr.slot_index, 1u, 2);
                });
        }

        fr.graph.add_compute_pass(
            "RtReflComposite",
            [&](RGPassBuilder& b) {
                b.read(fr.rg_hdr, RGUsage::ShaderRead);
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.read(fr.rg_normal_roughness, RGUsage::ShaderRead);
                b.read(fr.rg_rt_refl_raw, RGUsage::ShaderRead);
                b.write(fr.rg_hdr_lit, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                rt_renderer_.record_refl_composite(cmd, fr.slot_index);
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 47u);
            });
    } else if (ssr_active) {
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
                fr.submitted_pass_ts_mask |= (1u << 14);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 28);
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ssr_pipeline_);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            ssr_pipe_layout_, 0, 1, &fr.ssr_set, 0, nullptr);
                vk.cmd_dispatch(cmd, (render_width_ + 7u) / 8u, (render_height_ + 7u) / 8u, 1);
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 29);
            });
    }

    const RGImageHandle rg_hdr_after_ssr = post_hdr_lit_active ? fr.rg_hdr_lit : fr.rg_hdr;

    // Optional Pass: Rank 32 Hillaire 2020 Sky-Atmosphere LUTs + Temporal Volumetric Clouds + Composite
    if (atmo_active) {
        fr.graph.add_compute_pass(
            "AtmoClouds",
            [&](RGPassBuilder& b) {
                b.read(rg_hdr_after_ssr, RGUsage::ShaderRead);
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.write(fr.rg_atmo_hdr, RGUsage::StorageWrite);
            },
            [&, slot](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1ULL << 26);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 52u);
                atmosphere_renderer_.record_all(cmd, slot);
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 53u);
            });
    }

    const RGImageHandle rg_hdr_after_atmo = atmo_active ? fr.rg_atmo_hdr : rg_hdr_after_ssr;

    // Optional Pass: Rank 30 Temporal Upscaling (internal render_w x render_h -> display width x height)
    // Replaces legacy 1:1 TAA when enabled.
    if (upscale_active) {
        fr.graph.add_compute_pass(
            "TemporalUpscale",
            [&](RGPassBuilder& b) {
                b.read(rg_hdr_after_atmo, RGUsage::ShaderRead);
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.read(fr.rg_velocity, RGUsage::ShaderRead);
                b.read(fr.rg_normal_roughness, RGUsage::ShaderRead);
                b.read(fr.rg_reactive_mask, RGUsage::ShaderRead);
                b.read(fr.rg_transparency_mask, RGUsage::ShaderRead);
                b.read(fr.rg_exposure, RGUsage::ShaderRead);
                b.write(fr.rg_upscaled_hdr, RGUsage::StorageWrite);
            },
            [&, slot](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1ULL << 24);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 48u);
                last_upscale_record_status_ = upscaler_manager_.record_upscale(cmd, slot, fr.submitted_upscale_dispatch);
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 49u);
            });
    } else if (legacy_taa_active) {
        fr.graph.add_compute_pass(
            "TAA",
            [&](RGPassBuilder& b) {
                b.read(rg_hdr_after_atmo, RGUsage::ShaderRead);
                b.read(fr.rg_velocity, RGUsage::ShaderRead);
                b.read(fr.rg_taa_history_read, RGUsage::ShaderRead);
                b.read(fr.rg_depth, RGUsage::ShaderRead);
                b.write(fr.rg_taa_out, RGUsage::StorageWrite);
            },
            [&](VkCommandBuffer cmd, const RenderGraph&) {
                fr.submitted_pass_ts_mask |= (1u << 7);
                write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 14);
                vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taa_pipeline_);
                vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            taa_pipe_layout_, 0, 1, &fr.taa_set, 0, nullptr);
                vk.cmd_dispatch(cmd, (render_width_ + 7u) / 8u, (render_height_ + 7u) / 8u, 1);
                write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 15);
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
                blit.srcOffsets[1] = VkOffset3D{static_cast<int32_t>(render_width_),
                                                static_cast<int32_t>(render_height_), 1};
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

    const RGImageHandle rg_hdr_final = upscale_active
        ? fr.rg_upscaled_hdr
        : (legacy_taa_active ? fr.rg_taa_out : rg_hdr_after_atmo);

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
                        fr.submitted_pass_ts_mask |= (1u << 6);
                        write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 12);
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

        for (uint32_t m = kBloomMips - 1u; m-- > 0u; ) {
            const RGImageHandle low_hnd = (m == kBloomMips - 2u)
                ? fr.rg_bloom_down[kBloomMips - 1u]
                : fr.rg_bloom_up[m + 1u];
            const RGImageHandle cur_hnd = fr.rg_bloom_down[m];
            const RGImageHandle dst_hnd = fr.rg_bloom_up[m];
            const BloomUpPush pc{
                1.0f / static_cast<float>(mip_w[m + 1u]),
                1.0f / static_cast<float>(mip_h[m + 1u]),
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
                    if (m == 0u) {
                        write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 13);
                    }
                });
        }
    }

    // Final Pass: Tonemap -> LDR (+ optional Rank 12 Cinematic DOF / Fade / Letterbox)
    const bool dof_active = cinematic_post_.has_dof();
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
            if (dof_active) {
                b.read(fr.rg_depth, RGUsage::ShaderRead);
            }
            b.read(fr.rg_reactive_mask, RGUsage::ShaderRead);
            b.read(fr.rg_transparency_mask, RGUsage::ShaderRead);
            b.write(fr.rg_ldr, RGUsage::StorageWrite);
        },
        [&](VkCommandBuffer cmd, const RenderGraph&) {
            fr.submitted_pass_ts_mask |= (1u << 3);
            write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 6);
            vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tonemap_pipeline_);
            vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        tonemap_pipe_layout_, 0, 1, &fr.tonemap_set, 0, nullptr);
            TonemapPush tpc{};
            if (cinematic_post_.active) {
                tpc.dof_params = Float4{
                    cinematic_post_.dof_focus_dist,
                    cinematic_post_.dof_aperture,
                    cinematic_post_.dof_focal_length,
                    cinematic_post_.letterbox_aspect
                };
                tpc.fade_rgba = cinematic_post_.fade_rgba;
                tpc.cine_misc = Float4{
                    cinematic_post_.exposure,
                    cinematic_post_.bloom_intensity,
                    last_cam_near_z_,
                    last_cam_far_z_
                };
            } else {
                tpc.cine_misc = Float4{0.0f, -1.0f, last_cam_near_z_, last_cam_far_z_};
            }
            vk.cmd_push_constants(cmd, tonemap_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                  0, sizeof(TonemapPush), &tpc);
            vk.cmd_dispatch(cmd, (config_.width + 7u) / 8u, (config_.height + 7u) / 8u, 1);
            write_timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, fr.timestamp_pool, 7);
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
    const bool needs_grow =
        (vertex_count > gpu_vertex_capacity_) ||
        (index_count > gpu_index_capacity_) ||
        (mesh_desc_count > gpu_mesh_desc_capacity_) ||
        (meshlet_count > gpu_meshlet_capacity_);
    if (needs_grow && initialized_ && ctx_.is_initialized() && ctx_.vk().device_wait_idle) {
        ctx_.vk().device_wait_idle(ctx_.device());
        // GPU is now completely idle: reclaim any previously deferred mesh pool buffers
        // immediately so buffer growth never stacks old + new VRAM slabs simultaneously.
        for (DeferredBufferEviction& db : deferred_buffer_evictions_) {
            if (db.buffer.is_valid()) {
                ctx_.destroy_buffer(db.buffer);
            }
        }
        deferred_buffer_evictions_.clear();
    }

    const VkBufferUsageFlags rt_build_input_flags = ctx_.has_acceleration_structure()
        ? static_cast<VkBufferUsageFlags>(
              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR)
        : 0u;

    auto compute_grow_cap = [](size_t requested, size_t current, size_t max_linear_step) noexcept -> size_t {
        if (current == 0u) {
            return requested;
        }
        // Double while small, cap overhead at +25% once pools are multi-MiB
        const size_t step = (current < max_linear_step) ? current : (current / 4u);
        return std::max<size_t>(requested, current + std::max<size_t>(step, 1u));
    };

    if (vertex_count > gpu_vertex_capacity_) {
        const size_t new_cap = compute_grow_cap(vertex_count, gpu_vertex_capacity_, 65536u);
        ctx_.destroy_buffer(vertex_buf_);
        ++vertex_buf_generation_;
        auto res = ctx_.create_buffer(
            new_cap * sizeof(assets::PackedVertex),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | rt_build_input_flags,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!res) return std::unexpected(res.error());
        vertex_buf_ = *res;
        gpu_vertex_capacity_ = new_cap;
        uploaded_vertices_ = 0;
        reallocated = true;
    }

    if (index_count > gpu_index_capacity_) {
        const size_t new_cap = compute_grow_cap(index_count, gpu_index_capacity_, 262144u);
        ctx_.destroy_buffer(index_buf_);
        auto res = ctx_.create_buffer(
            new_cap * sizeof(uint32_t),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | rt_build_input_flags,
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
            fr.descriptors_dirty = false;
        }
    }
    return {};
}

Status Renderer::sync_mesh_pool(const assets::AssetRegistry& assets, uint32_t min_skinned_verts) {
    const uint64_t cur_reg_id = assets.registry_id();
    const uint64_t cur_mesh_rev = assets.mesh_revision();
    const bool want_vgeo = config_.enable_virtual_geometry && vgeo_renderer_.is_initialized();
    const bool skin_needs_cap =
        (skinning_cb_ != nullptr || (config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized())) &&
        (min_skinned_verts > skinned_slot_vertex_cap_ || skinned_slot_vertex_cap_ == 0u);
    if (cur_reg_id != 0u &&
        synced_mesh_registry_id_ == cur_reg_id &&
        synced_mesh_revision_ == cur_mesh_rev &&
        synced_meshlets_enabled_ == config_.enable_meshlets &&
        synced_vgeo_enabled_ == want_vgeo &&
        !skin_needs_cap &&
        frame_streaming_pending_uploads_ == 0u) {
        return {};
    }

    const std::vector<uint64_t> ids = assets.all_mesh_ids();
    bool has_new = false;
    size_t min_dirty_lod = uploaded_mesh_lods_;

    const uint64_t upload_budget = config_.streaming_upload_budget_bytes_per_frame;
    for (uint64_t id : ids) {
        if (asset_to_gpu_mesh_.find(id) != asset_to_gpu_mesh_.end()) {
            continue;
        }
        const assets::MeshData* md = assets.get_mesh(id);
        if (!md || md->vertices.empty() || md->indices.empty()) {
            continue;
        }

        const uint64_t mesh_bytes =
            static_cast<uint64_t>(md->vertices.size()) * sizeof(assets::PackedVertex) +
            static_cast<uint64_t>(md->indices.size()) * sizeof(uint32_t);
        if (upload_budget > 0ULL && has_new &&
            frame_streaming_upload_bytes_ + mesh_bytes > upload_budget) {
            ++frame_streaming_pending_uploads_;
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
        cpu_mesh_vertex_counts_.push_back(static_cast<uint32_t>(md->vertices.size()));
        cpu_mesh_lod_descs_.push_back(GpuMeshLodDesc{});
        mesh_has_meshlets_.push_back(false);

        asset_to_gpu_mesh_.emplace(id, gpu_id);
        frame_streaming_upload_bytes_ += mesh_bytes;
        has_new = true;
    }

    // Build meshlets for any mesh lacking them whenever enable_meshlets is active
    if (config_.enable_meshlets) {
        struct NewMesh {
            uint32_t gpu_id = 0u;
            const assets::MeshData* mesh = nullptr;
            assets::MeshletBuildResult built;
        };
        std::vector<NewMesh> new_meshes;
        for (uint64_t id : ids) {
            auto it = asset_to_gpu_mesh_.find(id);
            if (it == asset_to_gpu_mesh_.end()) continue;
            const uint32_t gpu_id = it->second;
            if (gpu_id < mesh_has_meshlets_.size() && mesh_has_meshlets_[gpu_id]) {
                continue;
            }
            const assets::MeshData* md = assets.get_mesh(id);
            if (!md || md->vertices.empty() || md->indices.empty()) continue;
            new_meshes.push_back({.gpu_id = gpu_id, .mesh = md, .built = {}});
        }

        // A town brings dozens of meshes in one frame. Each result depends only on its own mesh, and they are appended
        // in the same order as before, so the number of threads makes no difference.
        const auto build = [&new_meshes](uint32_t i) {
            new_meshes[i].built = assets::build_mesh_lods_and_meshlets(*new_meshes[i].mesh);
        };
        const uint32_t new_count = static_cast<uint32_t>(new_meshes.size());
        if (job_system_ != nullptr) {
            job_system_->run_with_free_workers(new_count, build);
        } else {
            for (uint32_t i = 0u; i < new_count; ++i) build(i);
        }

        for (const NewMesh& fresh : new_meshes) {
            const uint32_t gpu_id = fresh.gpu_id;
            const assets::MeshletBuildResult& mb = fresh.built;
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

    // Build Hierarchical Cluster DAGs for Rank 27 Virtualized Geometry whenever active
    if (config_.enable_virtual_geometry && vgeo_renderer_.is_initialized()) {
        for (uint64_t id : ids) {
            if (asset_to_gpu_mesh_.find(id) == asset_to_gpu_mesh_.end()) continue;
            if (vgeo_renderer_.has_mesh(id)) continue;
            const assets::MeshData* md = assets.get_mesh(id);
            if (!md || md->vertices.empty() || md->indices.empty()) continue;
            if (auto vst = vgeo_renderer_.sync_mesh_dag(id, *md); !vst) {
                return vst;
            }
        }
    }

    // Reserve dynamic vertex/descriptor tail if skinning OR Rank 31 cloth/hair is active
    uint32_t req_skin_slot_cap = 0;
    uint32_t req_skin_desc_cap = 0;
    if (skinning_cb_ != nullptr || (config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized())) {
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
        if (frame_streaming_pending_uploads_ == 0u) {
            synced_mesh_registry_id_ = cur_reg_id;
            synced_mesh_revision_ = cur_mesh_rev;
            synced_meshlets_enabled_ = config_.enable_meshlets;
            synced_vgeo_enabled_ = want_vgeo;
        }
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

    if (config_.enable_ray_tracing && rt_renderer_.is_initialized()) {
        if (auto rst = rt_renderer_.sync_static_blases(vertex_buf_, index_buf_, cpu_mesh_descs_); !rst) {
            return rst;
        }
    }
    if (frame_streaming_pending_uploads_ == 0u) {
        synced_mesh_registry_id_ = cur_reg_id;
        synced_mesh_revision_ = cur_mesh_rev;
        synced_meshlets_enabled_ = config_.enable_meshlets;
        synced_vgeo_enabled_ = want_vgeo;
    }
    return {};
}

Status Renderer::sync_texture_pool(const assets::AssetRegistry& assets) {
    if (!config_.enable_bindless_textures && !uses_nextgen_pbr()) {
        return {};
    }
    const uint64_t cur_reg_id = assets.registry_id();
    const uint64_t cur_tex_rev = assets.texture_revision();
    if (cur_reg_id != 0u &&
        synced_tex_registry_id_ == cur_reg_id &&
        synced_tex_revision_ == cur_tex_rev &&
        frame_streaming_pending_uploads_ == 0u) {
        return {};
    }
    const std::vector<uint64_t> ids = assets.all_texture_ids();
    const uint64_t upload_budget = config_.streaming_upload_budget_bytes_per_frame;

    struct PendingTexUpload {
        uint64_t asset_id = 0ULL;
        rhi::GpuImage gpu_img{};
        std::vector<uint8_t> decoded_storage;
        const void* src_ptr = nullptr;
        size_t src_bytes = 0u;
        VkDeviceSize staging_offset = 0ULL;
        std::vector<VkBufferImageCopy> regions;
        bool generate_mipmaps = false;
    };

    std::vector<PendingTexUpload> pending;
    VkDeviceSize total_staging_bytes = 0ULL;
    size_t uploaded_this_frame = 0u;
    size_t avail_slots = free_bindless_slots_.size() +
        ((next_bindless_slot_ < max_tex_slots_) ? static_cast<size_t>(max_tex_slots_ - next_bindless_slot_) : 0u);
    constexpr VkDeviceSize kMaxStagingBatchBytes = 32ULL * 1024ULL * 1024ULL;

    auto cleanup_pending_images = [&]() noexcept {
        for (PendingTexUpload& p : pending) {
            if (p.gpu_img.is_valid()) {
                ctx_.destroy_image(p.gpu_img);
            }
        }
        pending.clear();
        total_staging_bytes = 0ULL;
    };

    auto push_validated_mip = [&](PendingTexUpload& item,
                                  uint32_t mip_level,
                                  uint32_t w,
                                  uint32_t h,
                                  size_t data_offset,
                                  size_t data_size) -> Status {
        if (mip_level >= item.gpu_img.mip_levels || mip_level >= 32u) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Out-of-bounds texture mip level"));
        }
        const uint32_t max_mw = std::max(1u, item.gpu_img.width >> mip_level);
        const uint32_t max_mh = std::max(1u, item.gpu_img.height >> mip_level);
        if (w == 0u || h == 0u || w > max_mw || h > max_mh ||
            data_size == 0u || data_offset > item.src_bytes ||
            data_size > item.src_bytes - data_offset) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Out-of-bounds texture mip copy descriptor"));
        }
        VkBufferImageCopy r{};
        r.bufferOffset = static_cast<VkDeviceSize>(data_offset);
        r.imageSubresource = VkImageSubresourceLayers{item.gpu_img.aspect, mip_level, 0u, 1u};
        r.imageExtent = VkExtent3D{w, h, 1u};
        item.regions.push_back(r);
        return {};
    };

    auto flush_tex_batch = [&]() -> Status {
        if (pending.empty()) {
            return {};
        }

        auto staging_res = ctx_.create_buffer(
            total_staging_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!staging_res) {
            cleanup_pending_images();
            return std::unexpected(staging_res.error());
        }
        rhi::GpuBuffer staging = *staging_res;
        auto* mapped = static_cast<uint8_t*>(staging.alloc.mapped);
        for (const PendingTexUpload& p : pending) {
            std::memcpy(mapped + p.staging_offset, p.src_ptr, p.src_bytes);
        }

        Status ust = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
            const auto& vk = ctx_.vk();

            std::vector<VkImageMemoryBarrier2> to_dst_bars;
            to_dst_bars.reserve(pending.size());
            for (const PendingTexUpload& p : pending) {
                VkImageMemoryBarrier2 b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                b.srcAccessMask = VK_ACCESS_2_NONE;
                b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                b.oldLayout = p.gpu_img.layout;
                b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = p.gpu_img.image;
                b.subresourceRange = VkImageSubresourceRange{p.gpu_img.aspect, 0, p.gpu_img.mip_levels, 0, 1};
                to_dst_bars.push_back(b);
            }
            VkDependencyInfo dep_dst{};
            dep_dst.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep_dst.imageMemoryBarrierCount = static_cast<uint32_t>(to_dst_bars.size());
            dep_dst.pImageMemoryBarriers = to_dst_bars.data();
            vk.cmd_pipeline_barrier2(cmd, &dep_dst);

            std::vector<VkImageMemoryBarrier2> to_ro_bars;
            to_ro_bars.reserve(pending.size());
            for (const PendingTexUpload& p : pending) {
                vk.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    p.gpu_img.image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    static_cast<uint32_t>(p.regions.size()),
                    p.regions.data());

                if (p.generate_mipmaps && p.gpu_img.mip_levels > 1u) {
                    int32_t mip_w = static_cast<int32_t>(p.gpu_img.width);
                    int32_t mip_h = static_cast<int32_t>(p.gpu_img.height);
                    for (uint32_t m = 1u; m < p.gpu_img.mip_levels; ++m) {
                        VkImageMemoryBarrier2 src_bar{};
                        src_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                        src_bar.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                        src_bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                        src_bar.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                        src_bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                        src_bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        src_bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        src_bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        src_bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        src_bar.image = p.gpu_img.image;
                        src_bar.subresourceRange = VkImageSubresourceRange{p.gpu_img.aspect, m - 1u, 1u, 0u, 1u};
                        VkDependencyInfo dep_src{};
                        dep_src.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                        dep_src.imageMemoryBarrierCount = 1u;
                        dep_src.pImageMemoryBarriers = &src_bar;
                        vk.cmd_pipeline_barrier2(cmd, &dep_src);

                        const int32_t next_w = std::max<int32_t>(1, mip_w / 2);
                        const int32_t next_h = std::max<int32_t>(1, mip_h / 2);
                        VkImageBlit blit{};
                        blit.srcSubresource = VkImageSubresourceLayers{p.gpu_img.aspect, m - 1u, 0u, 1u};
                        blit.srcOffsets[0] = VkOffset3D{0, 0, 0};
                        blit.srcOffsets[1] = VkOffset3D{mip_w, mip_h, 1};
                        blit.dstSubresource = VkImageSubresourceLayers{p.gpu_img.aspect, m, 0u, 1u};
                        blit.dstOffsets[0] = VkOffset3D{0, 0, 0};
                        blit.dstOffsets[1] = VkOffset3D{next_w, next_h, 1};
                        vk.cmd_blit_image(
                            cmd,
                            p.gpu_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            p.gpu_img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            1u, &blit, VK_FILTER_LINEAR);

                        VkImageMemoryBarrier2 done_bar{};
                        done_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                        done_bar.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                        done_bar.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                        done_bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        done_bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                        done_bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        done_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        done_bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        done_bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        done_bar.image = p.gpu_img.image;
                        done_bar.subresourceRange = VkImageSubresourceRange{p.gpu_img.aspect, m - 1u, 1u, 0u, 1u};
                        VkDependencyInfo dep_done{};
                        dep_done.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                        dep_done.imageMemoryBarrierCount = 1u;
                        dep_done.pImageMemoryBarriers = &done_bar;
                        vk.cmd_pipeline_barrier2(cmd, &dep_done);

                        mip_w = next_w;
                        mip_h = next_h;
                    }
                    VkImageMemoryBarrier2 last_bar{};
                    last_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                    last_bar.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    last_bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    last_bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    last_bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                    last_bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    last_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    last_bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    last_bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    last_bar.image = p.gpu_img.image;
                    last_bar.subresourceRange = VkImageSubresourceRange{
                        p.gpu_img.aspect, p.gpu_img.mip_levels - 1u, 1u, 0u, 1u};
                    to_ro_bars.push_back(last_bar);
                } else {
                    VkImageMemoryBarrier2 ro{};
                    ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                    ro.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    ro.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    ro.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    ro.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                    ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    ro.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    ro.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    ro.image = p.gpu_img.image;
                    ro.subresourceRange = VkImageSubresourceRange{p.gpu_img.aspect, 0u, p.gpu_img.mip_levels, 0u, 1u};
                    to_ro_bars.push_back(ro);
                }
            }

            if (!to_ro_bars.empty()) {
                VkDependencyInfo dep_ro{};
                dep_ro.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep_ro.imageMemoryBarrierCount = static_cast<uint32_t>(to_ro_bars.size());
                dep_ro.pImageMemoryBarriers = to_ro_bars.data();
                vk.cmd_pipeline_barrier2(cmd, &dep_ro);
            }
        });

        ctx_.destroy_buffer(staging);
        if (!ust) {
            cleanup_pending_images();
            return ust;
        }

        std::vector<VkDescriptorImageInfo> new_infos;
        std::vector<uint32_t> new_slots;
        new_infos.reserve(pending.size());
        new_slots.reserve(pending.size());

        for (PendingTexUpload& p : pending) {
            p.gpu_img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            uint32_t slot_idx = 0u;
            if (!free_bindless_slots_.empty()) {
                slot_idx = free_bindless_slots_.back();
                free_bindless_slots_.pop_back();
            } else {
                slot_idx = next_bindless_slot_++;
            }
            if (slot_idx >= bindless_slots_.size()) {
                bindless_slots_.resize(slot_idx + 1u);
            }
            bindless_slots_[slot_idx] = BindlessTextureSlot{p.gpu_img, p.asset_id, true};
            asset_to_bindless_slot_.emplace(p.asset_id, slot_idx);
            new_infos.push_back(VkDescriptorImageInfo{
                tex_sampler_, p.gpu_img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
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
            ctx_.vk().update_descriptor_sets(
                ctx_.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }

        const size_t batch_count = pending.size();
        avail_slots = (avail_slots >= batch_count) ? (avail_slots - batch_count) : 0u;
        uploaded_this_frame += batch_count;
        pending.clear();
        total_staging_bytes = 0ULL;
        return {};
    };

    for (uint64_t id : ids) {
        if (asset_to_bindless_slot_.find(id) != asset_to_bindless_slot_.end()) {
            continue;
        }
        if (pending.size() >= avail_slots) {
            core::log_warn("Render", "Bindless texture slot limit ({}) reached", max_tex_slots_);
            break;
        }
        const assets::TextureData* td = assets.get_texture(id);
        if (!td || td->width == 0 || td->height == 0 || !td->has_pixel_payload()) {
            continue;
        }

        const uint64_t est_bytes = td->cpu_byte_size();
        if (upload_budget > 0ULL && (uploaded_this_frame > 0u || !pending.empty()) &&
            frame_streaming_upload_bytes_ + est_bytes > upload_budget) {
            ++frame_streaming_pending_uploads_;
            continue;
        }

        PendingTexUpload item{};
        item.asset_id = id;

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
                    cleanup_pending_images();
                    return std::unexpected(img_res.error());
                }
                item.gpu_img = *img_res;
                item.src_ptr = td->compressed_data.data();
                item.src_bytes = td->compressed_data.size();

                if (!td->mips.empty()) {
                    item.regions.reserve(td->mips.size());
                    for (uint32_t m = 0; m < td->mips.size(); ++m) {
                        if (auto mst = push_validated_mip(
                                item, m, td->mips[m].width, td->mips[m].height,
                                static_cast<size_t>(td->mips[m].data_offset),
                                static_cast<size_t>(td->mips[m].data_size)); !mst) {
                            ctx_.destroy_image(item.gpu_img);
                            cleanup_pending_images();
                            return mst;
                        }
                    }
                } else {
                    uint32_t mw = td->width;
                    uint32_t mh = td->height;
                    size_t off = 0;
                    item.regions.reserve(mips);
                    for (uint32_t m = 0; m < mips; ++m) {
                        const size_t sz = assets::compute_mip_byte_size(mw, mh, td->format);
                        if (auto mst = push_validated_mip(item, m, mw, mh, off, sz); !mst) {
                            ctx_.destroy_image(item.gpu_img);
                            cleanup_pending_images();
                            return mst;
                        }
                        off += sz;
                        mw = std::max(1u, mw / 2u);
                        mh = std::max(1u, mh / 2u);
                    }
                }
            } else {
                // Automatic CPU-decompress fallback for GPUs lacking textureCompressionBC
                auto dec_res = assets::decompress_texture_to_rgba8(*td, false);
                if (!dec_res) {
                    cleanup_pending_images();
                    return std::unexpected(dec_res.error());
                }
                const VkFormat fmt = dec_res->srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
                const uint32_t mips = std::max(1u, static_cast<uint32_t>(dec_res->mips.size()));
                auto img_res = ctx_.create_image_ex(
                    dec_res->width, dec_res->height, 1, mips, fmt,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT);
                if (!img_res) {
                    cleanup_pending_images();
                    return std::unexpected(img_res.error());
                }
                item.gpu_img = *img_res;
                item.decoded_storage = std::move(dec_res->compressed_data);
                item.src_ptr = item.decoded_storage.data();
                item.src_bytes = item.decoded_storage.size();
                item.regions.reserve(dec_res->mips.size());
                for (uint32_t m = 0; m < dec_res->mips.size(); ++m) {
                    if (auto mst = push_validated_mip(
                            item, m, dec_res->mips[m].width, dec_res->mips[m].height,
                            static_cast<size_t>(dec_res->mips[m].data_offset),
                            static_cast<size_t>(dec_res->mips[m].data_size)); !mst) {
                        ctx_.destroy_image(item.gpu_img);
                        cleanup_pending_images();
                        return mst;
                    }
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
                cleanup_pending_images();
                return std::unexpected(img_res.error());
            }
            item.gpu_img = *img_res;

            if (has_cpu_mips) {
                item.src_ptr = td->compressed_data.data();
                item.src_bytes = td->compressed_data.size();
                item.regions.reserve(td->mips.size());
                for (uint32_t m = 0; m < td->mips.size(); ++m) {
                    if (auto mst = push_validated_mip(
                            item, m, td->mips[m].width, td->mips[m].height,
                            static_cast<size_t>(td->mips[m].data_offset),
                            static_cast<size_t>(td->mips[m].data_size)); !mst) {
                        ctx_.destroy_image(item.gpu_img);
                        cleanup_pending_images();
                        return mst;
                    }
                }
            } else {
                item.src_ptr = td->rgba8.data();
                item.src_bytes = td->rgba8.size();
                const size_t expected_rgba_bytes =
                    static_cast<size_t>(item.gpu_img.width) * static_cast<size_t>(item.gpu_img.height) * 4u;
                if (auto mst = push_validated_mip(
                        item, 0u, item.gpu_img.width, item.gpu_img.height, 0u, expected_rgba_bytes); !mst) {
                    ctx_.destroy_image(item.gpu_img);
                    cleanup_pending_images();
                    return mst;
                }
                item.generate_mipmaps = (mips > 1u && item.gpu_img.depth == 1u);
            }
        }

        if (!item.src_ptr || item.src_bytes == 0u || item.regions.empty()) {
            ctx_.destroy_image(item.gpu_img);
            continue;
        }

        // Flush batch before exceeding 32 MiB host-visible staging cap (prevents APU/BAR OOM)
        const VkDeviceSize aligned_off = (total_staging_bytes + 255ULL) & ~255ULL;
        if (!pending.empty() &&
            aligned_off + static_cast<VkDeviceSize>(item.src_bytes) > kMaxStagingBatchBytes) {
            if (auto fst = flush_tex_batch(); !fst) {
                ctx_.destroy_image(item.gpu_img);
                return fst;
            }
        }

        // 256-byte aligned slice inside the combined frame staging buffer
        total_staging_bytes = (total_staging_bytes + 255ULL) & ~255ULL;
        item.staging_offset = total_staging_bytes;
        for (VkBufferImageCopy& r : item.regions) {
            r.bufferOffset += item.staging_offset;
        }
        total_staging_bytes += static_cast<VkDeviceSize>(item.src_bytes);
        frame_streaming_upload_bytes_ += static_cast<uint64_t>(item.src_bytes);
        pending.push_back(std::move(item));
    }

    if (auto fst = flush_tex_batch(); !fst) {
        return fst;
    }
    if (frame_streaming_pending_uploads_ == 0u) {
        synced_tex_registry_id_ = cur_reg_id;
        synced_tex_revision_ = cur_tex_rev;
    }
    return {};
}

uint32_t Renderer::evict_unused_textures(const assets::AssetRegistry& assets) {
    synced_tex_registry_id_ = 0u;
    if (!initialized_) {
        return 0u;
    }
    if (alt_backend_) {
#if defined(STRATUM_ENABLE_OPENGL)
        if (active_backend_ == rhi::RhiBackendKind::OpenGL) {
            return static_cast<rhi::GlRhiBackend*>(alt_backend_.get())->evict_unused_textures(assets);
        }
#else
        (void)assets;
#endif
        return 0u;
    }

    std::vector<std::pair<uint64_t, uint32_t>> to_evict;
    for (const auto& [asset_id, slot_idx] : asset_to_bindless_slot_) {
        if (assets.get_texture(asset_id) == nullptr) {
            to_evict.emplace_back(asset_id, slot_idx);
        }
    }

    if (to_evict.empty() && deferred_texture_evictions_.empty()) {
        return 0u;
    }

    if (ctx_.is_initialized() && ctx_.vk().device_wait_idle) {
        ctx_.vk().device_wait_idle(ctx_.device());
    }

    // Drain any previously deferred texture evictions now that the GPU is idle
    if (!deferred_texture_evictions_.empty()) {
        (void)flush_deferred_evictions(true);
    }

    if (to_evict.empty()) {
        return 0u;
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

uint32_t Renderer::evict_unused_meshes(const assets::AssetRegistry& assets) {
    synced_mesh_registry_id_ = 0u;
    if (!initialized_) {
        return 0u;
    }
    if (alt_backend_) {
#if defined(STRATUM_ENABLE_OPENGL)
        if (active_backend_ == rhi::RhiBackendKind::OpenGL) {
            return static_cast<rhi::GlRhiBackend*>(alt_backend_.get())->evict_unused_meshes(assets);
        }
#else
        (void)assets;
#endif
        return 0u;
    }

    std::vector<uint64_t> to_evict;
    uint32_t max_live_gpu_id = 0u;
    size_t live_count = 0u;
    for (const auto& [asset_id, gpu_id] : asset_to_gpu_mesh_) {
        if (assets.get_mesh(asset_id) == nullptr) {
            to_evict.push_back(asset_id);
        } else {
            ++live_count;
            max_live_gpu_id = std::max(max_live_gpu_id, gpu_id + 1u);
        }
    }
    if (to_evict.empty() && deferred_mesh_evictions_.empty() &&
        uncompacted_dead_mesh_count_ == 0u && deferred_buffer_evictions_.empty()) {
        return 0u;
    }

    if (ctx_.is_initialized() && ctx_.vk().device_wait_idle) {
        ctx_.vk().device_wait_idle(ctx_.device());
    }

    if (vgeo_renderer_.is_initialized()) {
        for (uint64_t id : to_evict) {
            (void)vgeo_renderer_.invalidate_mesh(id);
        }
    }

    // Fast path: if all evicted meshes form a contiguous suffix [live_count .. N-1]
    // and buffer slack is modest (< 64 KiB), pop only the tail so static
    // scene meshes & their compacted RT BLASes are never destroyed or rebuilt!
    const bool no_pending_deferred = deferred_mesh_evictions_.empty() &&
                                     uncompacted_dead_mesh_count_ == 0u &&
                                     deferred_buffer_evictions_.empty();
    if (no_pending_deferred && !to_evict.empty() &&
        live_count == static_cast<size_t>(max_live_gpu_id) && live_count < cpu_mesh_descs_.size()) {
        const size_t new_vtx = (live_count == 0u)
            ? 0u
            : static_cast<size_t>(std::max<int32_t>(0, cpu_mesh_descs_[live_count].vertex_offset));
        const uint64_t vtx_slack_bytes = (gpu_vertex_capacity_ > new_vtx)
            ? static_cast<uint64_t>(gpu_vertex_capacity_ - new_vtx) * sizeof(assets::PackedVertex)
            : 0ULL;
        if (vtx_slack_bytes < 64ULL * 1024ULL) {
            for (uint64_t id : to_evict) {
                asset_to_gpu_mesh_.erase(id);
            }
            size_t new_idx = 0u;
            size_t new_ml = 0u;
            for (size_t g = 0u; g < live_count; ++g) {
                const GpuMeshDesc& d = cpu_mesh_descs_[g];
                new_idx = std::max<size_t>(new_idx, static_cast<size_t>(d.index_offset) + d.index_count);
                if (g < mesh_has_meshlets_.size() && mesh_has_meshlets_[g] && g < cpu_mesh_lod_descs_.size()) {
                    const GpuMeshLodDesc& ld = cpu_mesh_lod_descs_[g];
                    for (uint32_t l = 0u; l < ld.lod_count && l < assets::kMaxMeshLods; ++l) {
                        new_idx = std::max<size_t>(
                            new_idx, static_cast<size_t>(ld.lods[l].index_offset) + ld.lods[l].index_count);
                        new_ml = std::max<size_t>(
                            new_ml, static_cast<size_t>(ld.lods[l].meshlet_offset) + ld.lods[l].meshlet_count);
                    }
                }
            }
            cpu_vertices_.resize(std::min(new_vtx, cpu_vertices_.size()));
            cpu_indices_.resize(std::min(new_idx, cpu_indices_.size()));
            cpu_mesh_descs_.resize(live_count);
            cpu_mesh_vertex_counts_.resize(live_count);
            cpu_mesh_lod_descs_.resize(live_count);
            cpu_meshlets_.resize(std::min(new_ml, cpu_meshlets_.size()));
            mesh_has_meshlets_.resize(live_count);
            uploaded_vertices_ = std::min(uploaded_vertices_, cpu_vertices_.size());
            uploaded_indices_ = std::min(uploaded_indices_, cpu_indices_.size());
            uploaded_mesh_descs_ = std::min(uploaded_mesh_descs_, cpu_mesh_descs_.size());
            uploaded_mesh_lods_ = std::min(uploaded_mesh_lods_, cpu_mesh_lod_descs_.size());
            uploaded_meshlets_ = std::min(uploaded_meshlets_, cpu_meshlets_.size());
            if (rt_renderer_.is_initialized()) {
                rt_renderer_.truncate_static_blases(live_count);
            }
            return static_cast<uint32_t>(to_evict.size());
        }
    }

    for (uint64_t id : to_evict) {
        auto mit = asset_to_gpu_mesh_.find(id);
        const uint32_t old_gid = (mit != asset_to_gpu_mesh_.end()) ? mit->second : 0u;
        if (mit != asset_to_gpu_mesh_.end()) {
            asset_to_gpu_mesh_.erase(mit);
        }
        deferred_mesh_evictions_.push_back(DeferredMeshEviction{id, old_gid, 0ULL});
    }
    if (!to_evict.empty() || !deferred_mesh_evictions_.empty() || uncompacted_dead_mesh_count_ > 0u) {
        compact_and_shrink_mesh_pool(true);
    }
    if (!deferred_buffer_evictions_.empty()) {
        for (DeferredBufferEviction& db : deferred_buffer_evictions_) {
            if (db.buffer.is_valid()) {
                ctx_.destroy_buffer(db.buffer);
            }
        }
        deferred_buffer_evictions_.clear();
    }

    return static_cast<uint32_t>(to_evict.size());
}

bool Renderer::defer_evict_texture(uint64_t texture_asset_id) {
    synced_tex_registry_id_ = 0u;
    if (!initialized_ || texture_asset_id == 0ULL) {
        return false;
    }
    if (alt_backend_) {
        return invalidate_texture(texture_asset_id);
    }
    auto it = asset_to_bindless_slot_.find(texture_asset_id);
    if (it == asset_to_bindless_slot_.end()) {
        return false;
    }
    const uint32_t slot_idx = it->second;
    asset_to_bindless_slot_.erase(it);

    rhi::GpuImage detached{};
    if (slot_idx < bindless_slots_.size() && bindless_slots_[slot_idx].occupied) {
        detached = bindless_slots_[slot_idx].image;
        bindless_slots_[slot_idx].image = rhi::GpuImage{};
        bindless_slots_[slot_idx].occupied = false;
        bindless_slots_[slot_idx].asset_id = 0;
    }

    if (frame_index_ == 0ULL) {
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
        if (detached.is_valid()) {
            ctx_.destroy_image(detached);
        }
        free_bindless_slots_.push_back(slot_idx);
        return true;
    }

    // Fence-safe across kMaxFramesInFlight = 2: hold GpuImage and descriptor slot until
    // both in-flight frame slots have waited on their fences after this eviction!
    deferred_texture_evictions_.push_back(DeferredTextureEviction{
        detached,
        slot_idx,
        frame_index_ + static_cast<uint64_t>(kMaxFramesInFlight)
    });
    return true;
}

bool Renderer::defer_evict_mesh(uint64_t mesh_asset_id) {
    synced_mesh_registry_id_ = 0u;
    if (!initialized_ || mesh_asset_id == 0ULL) {
        return false;
    }
    if (alt_backend_) {
        return invalidate_mesh(mesh_asset_id);
    }
    auto it = asset_to_gpu_mesh_.find(mesh_asset_id);
    if (it == asset_to_gpu_mesh_.end()) {
        return false;
    }
    const uint32_t old_gpu_id = it->second;
    asset_to_gpu_mesh_.erase(it);
    const uint64_t target_frame = (frame_index_ == 0ULL)
        ? 0ULL
        : (frame_index_ + static_cast<uint64_t>(kMaxFramesInFlight));
    deferred_mesh_evictions_.push_back(DeferredMeshEviction{mesh_asset_id, old_gpu_id, target_frame});
    if (frame_index_ == 0ULL) {
        compact_and_shrink_mesh_pool(true);
    }
    return true;
}

void Renderer::defer_evict_asset(uint64_t asset_id, assets::AssetKind kind) {
    if (kind == assets::AssetKind::Texture) {
        (void)defer_evict_texture(asset_id);
    } else {
        (void)defer_evict_mesh(asset_id);
    }
}

uint32_t Renderer::defer_evict_unused_textures(const assets::AssetRegistry& assets) {
    if (!initialized_) {
        return 0u;
    }
    if (alt_backend_) {
        return evict_unused_textures(assets);
    }
    std::vector<uint64_t> ids;
    for (const auto& [asset_id, slot_idx] : asset_to_bindless_slot_) {
        (void)slot_idx;
        if (assets.get_texture(asset_id) == nullptr) {
            ids.push_back(asset_id);
        }
    }
    uint32_t count = 0u;
    for (uint64_t id : ids) {
        if (defer_evict_texture(id)) {
            ++count;
        }
    }
    return count;
}

uint32_t Renderer::defer_evict_unused_meshes(const assets::AssetRegistry& assets) {
    if (!initialized_) {
        return 0u;
    }
    if (alt_backend_) {
        return evict_unused_meshes(assets);
    }
    std::vector<uint64_t> ids;
    for (const auto& [asset_id, gpu_id] : asset_to_gpu_mesh_) {
        (void)gpu_id;
        if (assets.get_mesh(asset_id) == nullptr) {
            ids.push_back(asset_id);
        }
    }
    uint32_t count = 0u;
    for (uint64_t id : ids) {
        if (defer_evict_mesh(id)) {
            ++count;
        }
    }
    return count;
}

void Renderer::compact_and_shrink_mesh_pool(bool wait_all) {
    synced_mesh_registry_id_ = 0u;
    if (!initialized_ || alt_backend_ || !ctx_.is_initialized()) {
        deferred_mesh_evictions_.clear();
        uncompacted_dead_mesh_count_ = 0u;
        return;
    }

    if (vgeo_renderer_.is_initialized()) {
        for (const DeferredMeshEviction& dm : deferred_mesh_evictions_) {
            if (!asset_to_gpu_mesh_.contains(dm.asset_id)) {
                (void)vgeo_renderer_.invalidate_mesh(dm.asset_id);
            }
        }
    }
    deferred_mesh_evictions_.clear();
    uncompacted_dead_mesh_count_ = 0u;
    ++mesh_compactions_total_;

    // Collect surviving meshes sorted deterministically by previous gpu_id
    std::vector<std::pair<uint32_t, uint64_t>> survivors;
    survivors.reserve(asset_to_gpu_mesh_.size());
    for (const auto& [asset_id, gpu_id] : asset_to_gpu_mesh_) {
        if (gpu_id < cpu_mesh_descs_.size() && gpu_id < cpu_mesh_vertex_counts_.size()) {
            survivors.emplace_back(gpu_id, asset_id);
        }
    }
    std::sort(survivors.begin(), survivors.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<assets::PackedVertex> new_verts;
    std::vector<uint32_t> new_indices;
    std::vector<GpuMeshDesc> new_descs;
    std::vector<uint32_t> new_vcounts;
    std::vector<GpuMeshLodDesc> new_lods;
    std::vector<assets::MeshletDesc> new_meshlets;
    std::vector<bool> new_has_ml;
    std::unordered_map<uint64_t, uint32_t> new_map;

    new_descs.reserve(survivors.size());
    new_vcounts.reserve(survivors.size());
    new_lods.reserve(survivors.size());
    new_has_ml.reserve(survivors.size());
    new_map.reserve(survivors.size());

    for (const auto& [old_gpu_id, asset_id] : survivors) {
        const GpuMeshDesc& old_desc = cpu_mesh_descs_[old_gpu_id];
        const size_t v_off = static_cast<size_t>(std::max<int32_t>(0, old_desc.vertex_offset));
        const size_t v_cnt = static_cast<size_t>(cpu_mesh_vertex_counts_[old_gpu_id]);
        const size_t i_off = static_cast<size_t>(old_desc.index_offset);
        const size_t i_cnt = static_cast<size_t>(old_desc.index_count);
        if (v_off + v_cnt > cpu_vertices_.size() || i_off + i_cnt > cpu_indices_.size()) {
            continue;
        }

        const uint32_t new_gpu_id = static_cast<uint32_t>(new_descs.size());
        const int32_t dst_v_off = static_cast<int32_t>(new_verts.size());
        const uint32_t dst_i_off = static_cast<uint32_t>(new_indices.size());

        new_verts.insert(new_verts.end(),
                         cpu_vertices_.begin() + static_cast<std::ptrdiff_t>(v_off),
                         cpu_vertices_.begin() + static_cast<std::ptrdiff_t>(v_off + v_cnt));
        new_indices.insert(new_indices.end(),
                           cpu_indices_.begin() + static_cast<std::ptrdiff_t>(i_off),
                           cpu_indices_.begin() + static_cast<std::ptrdiff_t>(i_off + i_cnt));

        GpuMeshDesc nd = old_desc;
        nd.vertex_offset = dst_v_off;
        nd.index_offset = dst_i_off;
        new_descs.push_back(nd);
        new_vcounts.push_back(static_cast<uint32_t>(v_cnt));

        // Preserve pre-built meshlets & LODs if present
        bool copied_ml = false;
        GpuMeshLodDesc nlod{};
        if (old_gpu_id < mesh_has_meshlets_.size() && mesh_has_meshlets_[old_gpu_id] &&
            old_gpu_id < cpu_mesh_lod_descs_.size()) {
            const GpuMeshLodDesc& old_lod = cpu_mesh_lod_descs_[old_gpu_id];
            nlod.lod_count = old_lod.lod_count;
            copied_ml = true;
            for (uint32_t l = 0u; l < old_lod.lod_count && l < assets::kMaxMeshLods; ++l) {
                const auto& src_l = old_lod.lods[l];
                nlod.lods[l] = src_l;
                nlod.lods[l].index_offset = static_cast<uint32_t>(new_indices.size());
                if (static_cast<size_t>(src_l.index_offset) + src_l.index_count <= cpu_indices_.size()) {
                    new_indices.insert(
                        new_indices.end(),
                        cpu_indices_.begin() + static_cast<std::ptrdiff_t>(src_l.index_offset),
                        cpu_indices_.begin() + static_cast<std::ptrdiff_t>(src_l.index_offset + src_l.index_count));
                }
                nlod.lods[l].meshlet_offset = static_cast<uint32_t>(new_meshlets.size());
                if (static_cast<size_t>(src_l.meshlet_offset) + src_l.meshlet_count <= cpu_meshlets_.size()) {
                    const uint32_t tri_delta = nlod.lods[l].index_offset - src_l.index_offset;
                    for (uint32_t m = 0u; m < src_l.meshlet_count; ++m) {
                        assets::MeshletDesc md = cpu_meshlets_[src_l.meshlet_offset + m];
                        md.vertex_offset = static_cast<uint32_t>(dst_v_off);
                        md.triangle_offset += tri_delta;
                        new_meshlets.push_back(md);
                    }
                }
            }
        }
        new_lods.push_back(nlod);
        new_has_ml.push_back(copied_ml);
        new_map.emplace(asset_id, new_gpu_id);
    }

    if (rt_renderer_.is_initialized()) {
        rt_renderer_.reset_static_blases();
    }

    cpu_vertices_ = std::move(new_verts);
    cpu_indices_ = std::move(new_indices);
    cpu_mesh_descs_ = std::move(new_descs);
    cpu_mesh_vertex_counts_ = std::move(new_vcounts);
    cpu_mesh_lod_descs_ = std::move(new_lods);
    cpu_meshlets_ = std::move(new_meshlets);
    mesh_has_meshlets_ = std::move(new_has_ml);
    asset_to_gpu_mesh_ = std::move(new_map);

    // Always allocate fresh compact GPU mesh buffers and defer-destroy the old ones across
    // kMaxFramesInFlight = 2 (or destroy immediately when wait_all == true) so an in-flight
    // previous frame slot never hits a WRITE_AFTER_READ or use-after-free hazard AND oversized
    // mesh VRAM genuinely shrinks!
    const size_t req_vtx = std::max<size_t>(
        64u, cpu_vertices_.size() + static_cast<size_t>(kMaxFramesInFlight) * skinned_slot_vertex_cap_);
    const size_t req_idx = std::max<size_t>(128u, cpu_indices_.size());
    const size_t req_desc = std::max<size_t>(
        16u, cpu_mesh_descs_.size() + static_cast<size_t>(kMaxFramesInFlight) * frames_[0].skinned_desc_capacity);
    const size_t req_ml = std::max<size_t>(64u, cpu_meshlets_.size());

    const VkBufferUsageFlags rt_build_input_flags = ctx_.has_acceleration_structure()
        ? static_cast<VkBufferUsageFlags>(
              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR)
        : 0u;

    auto retire_buf = [&](rhi::GpuBuffer& old_buf) {
        if (!old_buf.is_valid()) return;
        if (wait_all || frame_index_ == 0ULL) {
            ctx_.destroy_buffer(old_buf);
        } else {
            deferred_buffer_evictions_.push_back(DeferredBufferEviction{
                old_buf, frame_index_ + static_cast<uint64_t>(kMaxFramesInFlight)});
            old_buf = rhi::GpuBuffer{};
        }
    };

    auto vres = ctx_.create_buffer(
        req_vtx * sizeof(assets::PackedVertex),
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | rt_build_input_flags,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto ires = ctx_.create_buffer(
        req_idx * sizeof(uint32_t),
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | rt_build_input_flags,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto dres = ctx_.create_buffer(
        req_desc * sizeof(GpuMeshDesc),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto lres = ctx_.create_buffer(
        req_desc * sizeof(GpuMeshLodDesc),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto mres = ctx_.create_buffer(
        req_ml * sizeof(assets::MeshletDesc),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    if (vres && ires && dres && lres && mres) {
        retire_buf(vertex_buf_);
        ++vertex_buf_generation_;
        retire_buf(index_buf_);
        retire_buf(mesh_desc_buf_);
        retire_buf(mesh_lod_buf_);
        retire_buf(meshlet_buf_);

        vertex_buf_ = *vres;
        index_buf_ = *ires;
        mesh_desc_buf_ = *dres;
        mesh_lod_buf_ = *lres;
        meshlet_buf_ = *mres;

        (void)ctx_.immediate_submit([&](VkCommandBuffer cmd) {
            ctx_.vk().cmd_fill_buffer(cmd, mesh_lod_buf_.buffer, 0, mesh_lod_buf_.size, 0);
        });

        gpu_vertex_capacity_ = req_vtx;
        gpu_index_capacity_ = req_idx;
        gpu_mesh_desc_capacity_ = req_desc;
        gpu_meshlet_capacity_ = req_ml;
    } else {
        if (vres) ctx_.destroy_buffer(*vres);
        if (ires) ctx_.destroy_buffer(*ires);
        if (dres) ctx_.destroy_buffer(*dres);
        if (lres) ctx_.destroy_buffer(*lres);
        if (mres) ctx_.destroy_buffer(*mres);
        if (!wait_all && ctx_.vk().device_wait_idle) {
            ctx_.vk().device_wait_idle(ctx_.device());
        }
    }

    uploaded_vertices_ = 0u;
    uploaded_indices_ = 0u;
    uploaded_mesh_descs_ = 0u;
    uploaded_mesh_lods_ = 0u;
    uploaded_meshlets_ = 0u;

    if (wait_all) {
        for (FrameResources& fr : frames_) {
            write_frame_descriptors(fr);
            if (fr.graph_signature != 0) {
                write_frame_postprocess_descriptors(fr);
            }
            fr.descriptors_dirty = false;
        }
    } else {
        for (FrameResources& fr : frames_) {
            fr.descriptors_dirty = true;
        }
    }
}

uint32_t Renderer::flush_deferred_evictions(bool wait_all) {
    if (!initialized_ || alt_backend_ || !ctx_.is_initialized()) {
        return 0u;
    }
    if (deferred_texture_evictions_.empty() &&
        deferred_buffer_evictions_.empty() &&
        deferred_mesh_evictions_.empty() &&
        deferred_pipeline_evictions_.empty() &&
        (!wait_all || uncompacted_dead_mesh_count_ == 0u)) {
        return 0u;
    }
    if (wait_all && ctx_.vk().device_wait_idle) {
        ctx_.vk().device_wait_idle(ctx_.device());
    }

    uint32_t retired_count = 0u;

    // 1. Retire deferred textures whose kMaxFramesInFlight fences have all completed
    std::vector<DeferredTextureEviction> ready_tex;
    std::vector<DeferredTextureEviction> keep_tex;
    for (DeferredTextureEviction& de : deferred_texture_evictions_) {
        if (wait_all || frame_index_ >= de.retire_at_frame) {
            ready_tex.push_back(de);
        } else {
            keep_tex.push_back(de);
        }
    }
    deferred_texture_evictions_ = std::move(keep_tex);

    if (!ready_tex.empty()) {
        // Fallback descriptor sets without UPDATE_AFTER_BIND require GPU idle before updating
        if (!wait_all && !ctx_.has_bindless_textures() && ctx_.vk().device_wait_idle) {
            ctx_.vk().device_wait_idle(ctx_.device());
        }
        if (bindless_tex_set_ != VK_NULL_HANDLE) {
            const VkDescriptorImageInfo fallback_info{
                tex_sampler_, default_white_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            };
            std::vector<VkWriteDescriptorSet> writes;
            writes.reserve(ready_tex.size());
            for (const DeferredTextureEviction& de : ready_tex) {
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = bindless_tex_set_;
                w.dstBinding = 0;
                w.dstArrayElement = de.bindless_slot;
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                w.pImageInfo = &fallback_info;
                writes.push_back(w);
            }
            ctx_.vk().update_descriptor_sets(
                ctx_.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
        for (DeferredTextureEviction& de : ready_tex) {
            if (de.image.is_valid()) {
                ctx_.destroy_image(de.image);
            }
            free_bindless_slots_.push_back(de.bindless_slot);
            ++retired_count;
        }
    }

    // 2. Retire deferred GPU buffers whose kMaxFramesInFlight fences have all completed
    std::vector<DeferredBufferEviction> keep_bufs;
    for (DeferredBufferEviction& db : deferred_buffer_evictions_) {
        if (wait_all || frame_index_ >= db.retire_at_frame) {
            if (db.buffer.is_valid()) {
                ctx_.destroy_buffer(db.buffer);
            }
            ++retired_count;
        } else {
            keep_bufs.push_back(db);
        }
    }
    deferred_buffer_evictions_ = std::move(keep_bufs);

    // 3. Per-entry fence-safe mesh eviction & threshold-based GPU mesh pool compaction:
    //    each evicted mesh carries its own retire_at_frame (preventing premature invalidation
    //    across consecutive frames), while wait_all always compacts any uncompacted dead VRAM!
    std::vector<DeferredMeshEviction> ready_meshes;
    std::vector<DeferredMeshEviction> keep_meshes;
    ready_meshes.reserve(deferred_mesh_evictions_.size());
    keep_meshes.reserve(deferred_mesh_evictions_.size());
    for (const DeferredMeshEviction& dm : deferred_mesh_evictions_) {
        if (wait_all || frame_index_ >= dm.retire_at_frame) {
            ready_meshes.push_back(dm);
        } else {
            keep_meshes.push_back(dm);
        }
    }
    deferred_mesh_evictions_ = std::move(keep_meshes);

    for (const DeferredMeshEviction& dm : ready_meshes) {
        if (vgeo_renderer_.is_initialized() && !asset_to_gpu_mesh_.contains(dm.asset_id)) {
            (void)vgeo_renderer_.invalidate_mesh(dm.asset_id);
        }
        if (rt_renderer_.is_initialized()) {
            rt_renderer_.invalidate_mesh(dm.gpu_id);
        }
        ++uncompacted_dead_mesh_count_;
        ++retired_count;
    }

    if (!ready_meshes.empty() || (wait_all && uncompacted_dead_mesh_count_ > 0u)) {
        uint64_t live_mesh_bytes = 0ULL;
        for (const auto& [aid, gid] : asset_to_gpu_mesh_) {
            (void)aid;
            live_mesh_bytes += compute_mesh_gpu_bytes(gid);
        }
        const uint64_t pool_bytes =
            static_cast<uint64_t>(vertex_buf_.alloc.size) +
            static_cast<uint64_t>(index_buf_.alloc.size) +
            static_cast<uint64_t>(mesh_desc_buf_.alloc.size) +
            static_cast<uint64_t>(mesh_lod_buf_.alloc.size) +
            static_cast<uint64_t>(meshlet_buf_.alloc.size);
        const uint64_t dead_bytes = (pool_bytes > live_mesh_bytes) ? (pool_bytes - live_mesh_bytes) : 0ULL;

        const bool should_compact =
            wait_all ||
            asset_to_gpu_mesh_.empty() ||
            (dead_bytes >= 256ULL * 1024ULL && dead_bytes * 100ULL >= pool_bytes * 35ULL) ||
            uncompacted_dead_mesh_count_ >= 8u;

        if (should_compact) {
            if (wait_all || deferred_mesh_evictions_.empty()) {
                compact_and_shrink_mesh_pool(wait_all);
            } else {
                // Newer evictions remain in flight on GPU: only force a sync compaction if
                // severe dead VRAM accumulates so continuous streaming never starves reclamation.
                const bool severe_dead =
                    (dead_bytes >= 512ULL * 1024ULL && dead_bytes * 100ULL >= pool_bytes * 50ULL) ||
                    uncompacted_dead_mesh_count_ >= 16u;
                if (severe_dead && ctx_.vk().device_wait_idle) {
                    ctx_.vk().device_wait_idle(ctx_.device());
                    retired_count += static_cast<uint32_t>(deferred_mesh_evictions_.size());
                    compact_and_shrink_mesh_pool(true);
                }
            }
        }
    }

    // 4. Retire deferred custom VkPipelines whose kMaxFramesInFlight fences have all completed
    if (!deferred_pipeline_evictions_.empty()) {
        std::vector<DeferredPipelineEviction> keep_pipes;
        keep_pipes.reserve(deferred_pipeline_evictions_.size());
        for (DeferredPipelineEviction& dp : deferred_pipeline_evictions_) {
            if (wait_all || frame_index_ >= dp.retire_at_frame) {
                if (dp.pipeline != VK_NULL_HANDLE && ctx_.vk().destroy_pipeline) {
                    ctx_.vk().destroy_pipeline(ctx_.device(), dp.pipeline, nullptr);
                    ++deferred_pipelines_destroyed_;
                    ++retired_count;
                }
            } else {
                keep_pipes.push_back(dp);
            }
        }
        deferred_pipeline_evictions_ = std::move(keep_pipes);
    }

    return retired_count;
}

size_t Renderer::pending_deferred_eviction_count() const noexcept {
    return deferred_texture_evictions_.size() +
           deferred_buffer_evictions_.size() +
           deferred_mesh_evictions_.size() +
           deferred_pipeline_evictions_.size();
}

uint64_t Renderer::compute_mesh_gpu_bytes(uint32_t gpu_id) const noexcept {
    if (gpu_id >= cpu_mesh_descs_.size() || gpu_id >= cpu_mesh_vertex_counts_.size()) {
        return 0ULL;
    }
    const GpuMeshDesc& desc = cpu_mesh_descs_[gpu_id];
    uint64_t bytes =
        static_cast<uint64_t>(cpu_mesh_vertex_counts_[gpu_id]) * sizeof(assets::PackedVertex) +
        static_cast<uint64_t>(desc.index_count) * sizeof(uint32_t) +
        sizeof(GpuMeshDesc) + sizeof(GpuMeshLodDesc);
    if (gpu_id < mesh_has_meshlets_.size() && mesh_has_meshlets_[gpu_id] &&
        gpu_id < cpu_mesh_lod_descs_.size()) {
        const GpuMeshLodDesc& lod = cpu_mesh_lod_descs_[gpu_id];
        for (uint32_t l = 0u; l < lod.lod_count && l < assets::kMaxMeshLods; ++l) {
            bytes += static_cast<uint64_t>(lod.lods[l].index_count) * sizeof(uint32_t);
            bytes += static_cast<uint64_t>(lod.lods[l].meshlet_count) * sizeof(assets::MeshletDesc);
        }
    }
    return bytes;
}

uint64_t Renderer::gpu_asset_memory_bytes() const noexcept {
    if (!initialized_) {
        return 0ULL;
    }
    if (alt_backend_) {
        return alt_backend_->allocated_bytes();
    }
    uint64_t total = 0ULL;
    for (const BindlessTextureSlot& slot : bindless_slots_) {
        if (slot.occupied && slot.image.is_valid()) {
            total += static_cast<uint64_t>(slot.image.alloc.size);
        }
    }
    for (const DeferredTextureEviction& de : deferred_texture_evictions_) {
        if (de.image.is_valid()) {
            total += static_cast<uint64_t>(de.image.alloc.size);
        }
    }
    total += static_cast<uint64_t>(vertex_buf_.alloc.size);
    total += static_cast<uint64_t>(index_buf_.alloc.size);
    total += static_cast<uint64_t>(mesh_desc_buf_.alloc.size);
    total += static_cast<uint64_t>(mesh_lod_buf_.alloc.size);
    total += static_cast<uint64_t>(meshlet_buf_.alloc.size);
    for (const DeferredBufferEviction& db : deferred_buffer_evictions_) {
        if (db.buffer.is_valid()) {
            total += static_cast<uint64_t>(db.buffer.alloc.size);
        }
    }
    return total;
}

void Renderer::sync_residency_gpu_usage(assets::AssetRegistry& assets) const {
    if (!initialized_ || alt_backend_) {
        return;
    }
    for (const auto& [asset_id, slot_idx] : asset_to_bindless_slot_) {
        if (slot_idx < bindless_slots_.size() && bindless_slots_[slot_idx].occupied) {
            const uint64_t sz = static_cast<uint64_t>(bindless_slots_[slot_idx].image.alloc.size);
            if (sz > 0ULL) {
                assets.set_asset_gpu_bytes(asset_id, assets::AssetKind::Texture, sz);
            }
        }
    }
    for (const auto& [asset_id, gpu_id] : asset_to_gpu_mesh_) {
        const uint64_t sz = compute_mesh_gpu_bytes(gpu_id);
        if (sz > 0ULL) {
            assets.set_asset_gpu_bytes(asset_id, assets::AssetKind::Mesh, sz);
        }
    }
}

bool Renderer::invalidate_mesh(uint64_t mesh_asset_id) {
    synced_mesh_registry_id_ = 0u;
    if (!initialized_) {
        return false;
    }
    if (alt_backend_) {
#if defined(STRATUM_ENABLE_OPENGL)
        if (active_backend_ == rhi::RhiBackendKind::OpenGL) {
            static_cast<rhi::GlRhiBackend*>(alt_backend_.get())->invalidate_mesh(mesh_asset_id);
        }
#else
        (void)mesh_asset_id;
#endif
        return true;
    }
    auto it = asset_to_gpu_mesh_.find(mesh_asset_id);
    if (it == asset_to_gpu_mesh_.end()) {
        return false;
    }
    if (ctx_.is_initialized() && ctx_.vk().device_wait_idle) {
        ctx_.vk().device_wait_idle(ctx_.device());
    }
    const uint32_t gpu_id = it->second;
    asset_to_gpu_mesh_.erase(it);
    if (vgeo_renderer_.is_initialized()) {
        vgeo_renderer_.invalidate_mesh(mesh_asset_id);
    }
    if (rt_renderer_.is_initialized()) {
        rt_renderer_.invalidate_mesh(gpu_id);
    }
    return true;
}

Status Renderer::update_dynamic_mesh_vertices(uint64_t mesh_asset_id,
                                              std::span<const assets::PackedVertex> vertices) {
    if (!initialized_ || vertices.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid update_dynamic_mesh_vertices arguments"));
    }
    if (alt_backend_) {
        (void)invalidate_mesh(mesh_asset_id);
        return {};
    }
    auto it = asset_to_gpu_mesh_.find(mesh_asset_id);
    if (it == asset_to_gpu_mesh_.end() || it->second >= cpu_mesh_descs_.size()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Mesh asset not synced in Renderer"));
    }
    const uint32_t gpu_id = it->second;
    const GpuMeshDesc& desc = cpu_mesh_descs_[gpu_id];
    const size_t v_off = static_cast<size_t>(std::max(desc.vertex_offset, 0));
    if (v_off + vertices.size() > cpu_vertices_.size()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Updated vertex slice exceeds mesh allocation"));
    }

    ctx_.vk().device_wait_idle(ctx_.device());
    std::memcpy(cpu_vertices_.data() + v_off, vertices.data(), vertices.size() * sizeof(assets::PackedVertex));

    const VkDeviceSize byte_size = vertices.size() * sizeof(assets::PackedVertex);
    auto staging_res = ctx_.create_buffer(
        byte_size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!staging_res) return std::unexpected(staging_res.error());
    rhi::GpuBuffer staging = *staging_res;
    std::memcpy(staging.alloc.mapped, vertices.data(), byte_size);

    Status st = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        VkBufferCopy cpy{0ULL, static_cast<VkDeviceSize>(v_off) * sizeof(assets::PackedVertex), byte_size};
        ctx_.vk().cmd_copy_buffer(cmd, staging.buffer, vertex_buf_.buffer, 1u, &cpy);
    });
    ctx_.destroy_buffer(staging);
    if (!st) return st;

    if (rt_renderer_.is_initialized()) {
        rt_renderer_.mark_mesh_dynamic(gpu_id);
    }
    return {};
}

bool Renderer::invalidate_texture(uint64_t texture_asset_id) {
    synced_tex_registry_id_ = 0u;
    if (!initialized_) {
        return false;
    }
    if (alt_backend_) {
#if defined(STRATUM_ENABLE_OPENGL)
        if (active_backend_ == rhi::RhiBackendKind::OpenGL) {
            static_cast<rhi::GlRhiBackend*>(alt_backend_.get())->invalidate_texture(texture_asset_id);
            return true;
        }
#endif
        if (active_backend_ == rhi::RhiBackendKind::Software) {
            return static_cast<rhi::SoftwareRhiBackend*>(alt_backend_.get())->invalidate_texture(texture_asset_id);
        }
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
    if (config.backend != config_.backend) {
        return init(config);
    }
    if (alt_backend_) {
        const uint32_t old_w = config_.width;
        const uint32_t old_h = config_.height;
        config_ = config;
        if (config_.width != old_w || config_.height != old_h) {
            if (auto st = alt_backend_->resize(config_.width, config_.height); !st) {
                return st;
            }
            render_width_ = config_.width;
            render_height_ = config_.height;
        }
        if (active_backend_ == rhi::RhiBackendKind::OpenGL) {
#if defined(STRATUM_ENABLE_OPENGL)
            auto* gl_dev = static_cast<rhi::GlRhiBackend*>(alt_backend_.get());
            gl_dev->set_exposure(config_.exposure);
            gl_dev->set_ambient_color(config_.ambient_color);
            gl_dev->set_bloom(config_.enable_bloom, config_.enable_bloom ? 0.35f : 0.0f);
            gl_dev->set_atmosphere_enabled(config_.enable_atmosphere);
            gl_dev->set_pbr_maps_enabled(config_.enable_pbr_maps);
#endif
        } else if (active_backend_ == rhi::RhiBackendKind::Software) {
            auto* sw_dev = static_cast<rhi::SoftwareRhiBackend*>(alt_backend_.get());
            sw_dev->set_exposure(config_.exposure);
            sw_dev->set_ambient_color(config_.ambient_color);
            sw_dev->set_bloom(config_.enable_bloom, config_.enable_bloom ? 0.35f : 0.0f);
            sw_dev->set_atmosphere_enabled(config_.enable_atmosphere);
            sw_dev->set_pbr_maps_enabled(config_.enable_pbr_maps);
        }
        return {};
    }
    ctx_.vk().device_wait_idle(ctx_.device());
    const RendererConfig old_cfg = config_;
    const uint32_t old_w = config_.width;
    const uint32_t old_h = config_.height;
    const uint32_t old_rw = render_width_;
    const uint32_t old_rh = render_height_;
    const uint32_t old_s = config_.shadow_map_size;
    const uint32_t old_csm = config_.csm_shadow_map_size;
    config_ = config;
    config_.shadow_map_size = std::max<uint32_t>(config_.shadow_map_size, 256u);
    config_.csm_shadow_map_size = std::max<uint32_t>(config_.csm_shadow_map_size, 256u);
    update_internal_resolution();

    const bool display_changed = (config_.width != old_w || config_.height != old_h);
    const bool render_changed = (render_width_ != old_rw || render_height_ != old_rh);
    const bool shadow_changed = (config_.shadow_map_size != old_s || config_.csm_shadow_map_size != old_csm);

    if (display_changed || render_changed || shadow_changed) {
        if (auto st = create_render_targets(render_width_, render_height_, config_.width, config_.height); !st) {
            return st;
        }
        if (uses_nextgen_pbr() || config_.enable_bloom) {
            if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
                return st;
            }
        }
        if (particle_renderer_.is_initialized()) {
            particle_renderer_.update_depth_view(depth_img_.view);
        }
        if (vgeo_renderer_.is_initialized()) {
            if (auto st = vgeo_renderer_.resize(render_width_, render_height_, depth_img_.view); !st) return st;
            hiz_state_ = RenderGraph::RGImageState{
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
            };
        }
        if (vt_renderer_.is_initialized()) {
            if (auto st = vt_renderer_.resize(render_width_, render_height_); !st) return st;
            vt_feedback_state_ = RenderGraph::RGImageState{
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            };
        }
        if (rt_renderer_.is_initialized()) {
            rt_renderer_.resize(render_width_, render_height_);
        }
        if (atmosphere_renderer_.is_initialized()) {
            if (auto st = atmosphere_renderer_.resize(render_width_, render_height_); !st) return st;
        }
        if (!config_.headless && display_changed) {
            if (auto st = create_swapchain(config_.width, config_.height); !st) return st;
        }
        upscale_reset_pending_ = true;
        for (FrameResources& fr : frames_) {
            write_frame_descriptors(fr);
            fr.graph_signature = 0u;
        }
    }

    const bool upscaler_cfg_changed =
        (config_.enable_upscaling != old_cfg.enable_upscaling) ||
        (config_.upscaler_backend != old_cfg.upscaler_backend) ||
        (config_.upscaler_quality != old_cfg.upscaler_quality) ||
        (std::abs(config_.upscaler_sharpness - old_cfg.upscaler_sharpness) > 1e-6f) ||
        (config_.upscaler_bilinear_only != old_cfg.upscaler_bilinear_only) ||
        (config_.upscaler_circuit_breaker_threshold != old_cfg.upscaler_circuit_breaker_threshold) ||
        (config_.width != old_w) || (config_.height != old_h) ||
        (render_width_ != old_rw) || (render_height_ != old_rh);
    const bool non_upscaler_only_change = [&]() {
        if (upscaler_cfg_changed) return false;
        RendererConfig norm_old = old_cfg;
        RendererConfig norm_new = config_;
        auto zero_upscaler = [](RendererConfig& c) {
            c.width = 0u;
            c.height = 0u;
            c.enable_upscaling = false;
            c.upscaler_backend = UpscalerBackend::Auto;
            c.upscaler_quality = UpscalerQuality::Quality;
            c.upscaler_sharpness = 0.0f;
            c.upscaler_bilinear_only = false;
            c.upscaler_circuit_breaker_threshold = 1u;
        };
        zero_upscaler(norm_old);
        zero_upscaler(norm_new);
        return norm_old != norm_new;
    }();

    if (auto st = sync_ddgi_renderer_state(); !st) return st;
    if (auto st = sync_vgeo_renderer_state(); !st) return st;
    if (auto st = sync_vt_renderer_state(); !st) return st;
    if (auto st = sync_rt_renderer_state(); !st) return st;
    if (!upscaler_manager_.is_initialized() || !config_.enable_upscaling ||
        upscaler_cfg_changed || !non_upscaler_only_change) {
        if (auto st = sync_upscaler_state(); !st) return st;
    }
    if (auto st = sync_cloth_hair_state(); !st) return st;
    if (auto st = sync_atmosphere_state(); !st) return st;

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
                                                                    uint32_t vertex_count,
                                                                    const Float4* bounds_sphere_override) {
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
    if (bounds_sphere_override != nullptr) {
        desc.sphere[0] = bounds_sphere_override->x;
        desc.sphere[1] = bounds_sphere_override->y;
        desc.sphere[2] = bounds_sphere_override->z;
        desc.sphere[3] = bounds_sphere_override->w;
    } else {
        // Conservative bounds expansion for dynamic skinned poses (1.5x radius)
        desc.sphere[3] *= 1.5f;
    }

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
    slice.vertex_buffer_generation = vertex_buf_generation_;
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

void Renderer::set_particle_step_params(uint32_t fixed_steps,
                                        float fixed_dt,
                                        Vec3 world_gravity,
                                        const particles::ParticleSystemCpu* cpu_particles) noexcept {
    has_explicit_particle_step_ = true;
    particle_step_ticks_ = fixed_steps;
    particle_step_dt_ = fixed_dt;
    particle_step_gravity_ = world_gravity;
    external_cpu_particles_ = cpu_particles;
}

void Renderer::trigger_particle_burst(ecs::Entity entity, uint32_t count, uint32_t substep_index) {
    if (particle_renderer_.is_initialized()) {
        particle_renderer_.trigger_burst(entity, count, substep_index);
    }
}

void Renderer::reset_particles() noexcept {
    if (particle_renderer_.is_initialized()) {
        particle_renderer_.reset_emitters();
    }
    has_explicit_particle_step_ = false;
    external_cpu_particles_ = nullptr;
}

void Renderer::reset_terrains() noexcept {
    if (terrain_renderer_.is_initialized()) {
        terrain_renderer_.reset_terrains();
    }
}

void Renderer::reset_foliage() noexcept {
    if (foliage_renderer_.is_initialized()) {
        foliage_renderer_.reset_foliage();
    }
}

void Renderer::set_foliage_bend_stamps(std::span<const terrain::FoliageBendInteract> stamps) {
    if (foliage_renderer_.is_initialized()) {
        foliage_renderer_.set_bend_stamps(stamps);
    }
}

Status Renderer::update_dynamic_mesh_vertices(uint64_t mesh_asset_id,
                                              const assets::MeshData& mesh) {
    if (!initialized_ || alt_backend_) {
        return {};
    }
    auto it = asset_to_gpu_mesh_.find(mesh_asset_id);
    if (it == asset_to_gpu_mesh_.end()) {
        return {};
    }
    if (it->second >= cpu_mesh_descs_.size() || it->second >= cpu_mesh_vertex_counts_.size()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "update_dynamic_mesh_vertices: mesh descriptor index out of bounds"));
    }
    const GpuMeshDesc& md = cpu_mesh_descs_[it->second];
    const size_t expected_count = static_cast<size_t>(cpu_mesh_vertex_counts_[it->second]);
    const size_t count = mesh.vertices.size();
    if (md.vertex_offset < 0 || count == 0u || count != expected_count) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "update_dynamic_mesh_vertices: vertex count mismatch with allocated mesh slice"));
    }
    const size_t start_v = static_cast<size_t>(md.vertex_offset);
    if (start_v + count > cpu_vertices_.size() || start_v + count > uploaded_vertices_) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "update_dynamic_mesh_vertices: vertex slice exceeds uploaded mesh pool"));
    }
    if (!vertex_buf_.is_valid()) {
        return std::unexpected(make_error(
            ErrorCode::VulkanError,
            "update_dynamic_mesh_vertices: GPU vertex buffer is not initialized"));
    }

    const VkDeviceSize v_bytes = static_cast<VkDeviceSize>(count) * sizeof(assets::PackedVertex);
    const VkDeviceSize v_dst_off = static_cast<VkDeviceSize>(start_v) * sizeof(assets::PackedVertex);

    auto staging_res = ctx_.create_buffer(
        v_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!staging_res) {
        return std::unexpected(staging_res.error());
    }
    rhi::GpuBuffer staging = *staging_res;
    if (staging.alloc.mapped == nullptr) {
        ctx_.destroy_buffer(staging);
        return std::unexpected(make_error(
            ErrorCode::VulkanError,
            "update_dynamic_mesh_vertices: staging buffer is not host-mapped"));
    }
    std::memcpy(staging.alloc.mapped, mesh.vertices.data(), static_cast<size_t>(v_bytes));

    ctx_.vk().device_wait_idle(ctx_.device());
    Status st = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        VkBufferCopy cpy{0u, v_dst_off, v_bytes};
        ctx_.vk().cmd_copy_buffer(cmd, staging.buffer, vertex_buf_.buffer, 1u, &cpy);

        VkBufferMemoryBarrier2 bar{};
        bar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bar.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        bar.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                           VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        bar.dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                            VK_ACCESS_2_SHADER_READ_BIT;
        bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.buffer = vertex_buf_.buffer;
        bar.offset = v_dst_off;
        bar.size = v_bytes;

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1u;
        dep.pBufferMemoryBarriers = &bar;
        ctx_.vk().cmd_pipeline_barrier2(cmd, &dep);
    });
    ctx_.destroy_buffer(staging);
    if (!st) {
        return st;
    }

    std::memcpy(cpu_vertices_.data() + start_v,
                mesh.vertices.data(),
                count * sizeof(assets::PackedVertex));
    return {};
}

void Renderer::update_internal_resolution() noexcept {
    if (config_.enable_upscaling && uses_nextgen_pbr()) {
        const UpscalerResolution res =
            compute_upscaler_resolution(config_.width, config_.height, config_.upscaler_quality);
        render_width_ = res.render_width;
        render_height_ = res.render_height;
        upscale_mip_lod_bias_ = res.mip_lod_bias;
        upscale_jitter_phases_ = res.jitter_phase_count;
    } else {
        render_width_ = std::max(config_.width, 1u);
        render_height_ = std::max(config_.height, 1u);
        upscale_mip_lod_bias_ = 0.0f;
        upscale_jitter_phases_ = 16u;
    }
}

Status Renderer::sync_ddgi_renderer_state() {
    const RenderGraph::RGImageState init_ro{
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    };

    if (config_.enable_ddgi) {
        if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
            return st;
        }
        if (!ddgi_renderer_.is_initialized()) {
            DdgiRendererInit dinit{};
            dinit.ctx = &ctx_;
            dinit.bindless_set_layout = bindless_set_layout_;
            dinit.bindless_tex_set = bindless_tex_set_;
            dinit.linear_sampler = linear_sampler_;
            dinit.shadow_sampler = shadow_sampler_;
            dinit.ibl_sampler = ibl_sampler_;
            dinit.scene_ubo_buffers = {frames_[0].ubo_buf.buffer, frames_[1].ubo_buf.buffer};
            dinit.scene_ubo_size = sizeof(GpuSceneUniforms);
            dinit.lighting_ubo_buffers = {frames_[0].lighting_ubo_buf.buffer, frames_[1].lighting_ubo_buf.buffer};
            dinit.lighting_ubo_size = sizeof(GpuLightingUniforms);
            dinit.light_buffers = {frames_[0].light_buf.buffer, frames_[1].light_buf.buffer};
            dinit.default_black_view = default_black_img_.view;
            dinit.volume_config = config_.ddgi_config;
            if (auto st = ddgi_renderer_.init(dinit); !st) {
                return st;
            }
            ddgi_irradiance_state_ = init_ro;
            ddgi_visibility_state_ = init_ro;
            ddgi_probe_data_state_ = init_ro;
            for (FrameResources& fr : frames_) {
                write_frame_descriptors(fr);
                fr.graph_signature = 0u;
            }
        } else {
            bool atlases_recreated = false;
            if (auto st = ddgi_renderer_.set_config(config_.ddgi_config, atlases_recreated); !st) {
                return st;
            }
            if (atlases_recreated) {
                ddgi_irradiance_state_ = init_ro;
                ddgi_visibility_state_ = init_ro;
                ddgi_probe_data_state_ = init_ro;
                for (FrameResources& fr : frames_) {
                    write_frame_descriptors(fr);
                    fr.graph_signature = 0u;
                }
            }
        }
    } else if (ddgi_renderer_.is_initialized()) {
        ddgi_renderer_.shutdown();
        ddgi_irradiance_state_ = RenderGraph::RGImageState{};
        ddgi_visibility_state_ = RenderGraph::RGImageState{};
        ddgi_probe_data_state_ = RenderGraph::RGImageState{};
        for (FrameResources& fr : frames_) {
            write_frame_descriptors(fr);
            fr.graph_signature = 0u;
        }
    }
    return {};
}

Status Renderer::set_ddgi_config(const DdgiVolumeConfig& cfg) {
    config_.ddgi_config = cfg;
    if (!initialized_ || !config_.enable_ddgi || alt_backend_) {
        return {};
    }
    ctx_.vk().device_wait_idle(ctx_.device());
    if (auto st = sync_ddgi_renderer_state(); !st) {
        return st;
    }
    for (uint32_t i = 0u; i < kMaxFramesInFlight; ++i) {
        if (frames_[i].graph_signature != compute_graph_signature()) {
            if (auto st = rebuild_frame_graph(frames_[i], i); !st) {
                return st;
            }
        }
    }
    return {};
}

void Renderer::reset_ddgi() noexcept {
    if (ddgi_renderer_.is_initialized()) {
        ddgi_renderer_.reset_history();
    }
}

Status Renderer::sync_vgeo_renderer_state() {
    const RenderGraph::RGImageState init_ro{
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    };

    if (config_.enable_virtual_geometry) {
        if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
            return st;
        }
        if (!vgeo_renderer_.is_initialized()) {
            VirtualGeometryRendererInit vinit{};
            vinit.ctx = &ctx_;
            vinit.pbr_nextgen_set_layout = pbr_nextgen_set_layout_;
            vinit.bindless_set_layout = bindless_set_layout_;
            vinit.depth_sampler = depth_sampler_;
            vinit.scene_ubo_buffers = {frames_[0].ubo_buf.buffer, frames_[1].ubo_buf.buffer};
            vinit.scene_ubo_size = sizeof(GpuSceneUniforms);
            vinit.width = render_width_;
            vinit.height = render_height_;
            vinit.depth_view = depth_img_.view;
            vinit.prefer_mesh_shaders = config_.prefer_mesh_shaders;
            vinit.error_threshold_px = config_.vgeo_error_threshold_px;
            vinit.min_mesh_triangles = config_.vgeo_min_mesh_triangles;
            if (auto st = vgeo_renderer_.init(vinit); !st) {
                return st;
            }
            hiz_state_ = init_ro;
            for (FrameResources& fr : frames_) {
                vgeo_renderer_.update_scene_buffers(fr.slot_index, fr.instance_buf.buffer, fr.prev_instance_buf.buffer);
                fr.graph_signature = 0u;
            }
        } else {
            vgeo_renderer_.set_options(config_.prefer_mesh_shaders,
                                       config_.vgeo_error_threshold_px,
                                       config_.vgeo_min_mesh_triangles);
        }
    } else if (vgeo_renderer_.is_initialized()) {
        vgeo_renderer_.shutdown();
        hiz_state_ = RenderGraph::RGImageState{};
        for (FrameResources& fr : frames_) {
            fr.graph_signature = 0u;
        }
    }
    return {};
}

void Renderer::reset_virtual_geometry() noexcept {
    if (vgeo_renderer_.is_initialized()) {
        vgeo_renderer_.reset_history();
    }
}

Status Renderer::sync_vt_renderer_state() {
    const RenderGraph::RGImageState init_ro{
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    };
    const RenderGraph::RGImageState init_gen{
        VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    };

    if (config_.enable_virtual_texturing) {
        if (!ctx_.has_fragment_stores_and_atomics()) {
            vt_fallback_active_ = true;
            vt_status_reason_ = std::format(
                "fragmentStoresAndAtomics unsupported on {}; falling back to standard PBR texture sampling",
                ctx_.device_properties().deviceName);
            core::log_warn("VT", "{}", vt_status_reason_);
            if (vt_renderer_.is_initialized()) {
                vt_renderer_.shutdown();
                vt_atlas_state_ = RenderGraph::RGImageState{};
                vt_page_table_state_ = RenderGraph::RGImageState{};
                vt_feedback_state_ = RenderGraph::RGImageState{};
                for (FrameResources& fr : frames_) {
                    write_frame_descriptors(fr);
                    fr.graph_signature = 0u;
                }
            }
            return {};
        }

        if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
            return st;
        }
        const float effective_vt_bias = config_.vt_mip_bias +
            ((config_.enable_upscaling && !config_.upscaler_bilinear_only) ? upscale_mip_lod_bias_ : 0.0f);
        const uint64_t req_vram = std::max<uint64_t>(config_.vt_max_physical_vram_bytes, 1024ULL * 1024ULL);
        uint32_t req_uploads = std::clamp(config_.vt_max_uploads_per_frame, 1u, 16u);
        if (req_vram <= 4ULL * 1024ULL * 1024ULL) {
            req_uploads = std::min(req_uploads, 6u);
        }

        if (!vt_renderer_.is_initialized()) {
            VirtualTextureRendererInit vtinit{};
            vtinit.ctx = &ctx_;
            vtinit.width = render_width_;
            vtinit.height = render_height_;
            vtinit.max_physical_vram_bytes = config_.vt_max_physical_vram_bytes;
            vtinit.max_uploads_per_frame = config_.vt_max_uploads_per_frame;
            vtinit.mip_bias = effective_vt_bias;
            if (auto st = vt_renderer_.init(vtinit); !st) {
                vt_fallback_active_ = true;
                vt_status_reason_ = "VirtualTextureRenderer init failed: " + st.error().message;
                return st;
            }
            vt_atlas_state_ = init_ro;
            vt_page_table_state_ = init_ro;
            vt_feedback_state_ = init_gen;
            for (FrameResources& fr : frames_) {
                write_frame_descriptors(fr);
                fr.graph_signature = 0u;
            }
        } else if (req_vram != vt_renderer_.max_vram_bytes() ||
                   req_uploads > vt_renderer_.max_allocated_uploads()) {
            VirtualTextureRendererInit vtinit{};
            vtinit.ctx = &ctx_;
            vtinit.width = render_width_;
            vtinit.height = render_height_;
            vtinit.max_physical_vram_bytes = config_.vt_max_physical_vram_bytes;
            vtinit.max_uploads_per_frame = config_.vt_max_uploads_per_frame;
            vtinit.mip_bias = effective_vt_bias;
            if (auto st = vt_renderer_.reconfigure(vtinit); !st) {
                vt_fallback_active_ = true;
                vt_status_reason_ = "VirtualTextureRenderer reconfigure failed: " + st.error().message;
                vt_atlas_state_ = RenderGraph::RGImageState{};
                vt_page_table_state_ = RenderGraph::RGImageState{};
                vt_feedback_state_ = RenderGraph::RGImageState{};
                for (FrameResources& fr : frames_) {
                    write_frame_descriptors(fr);
                    fr.graph_signature = 0u;
                }
                return st;
            }
            vt_atlas_state_ = init_ro;
            vt_page_table_state_ = init_ro;
            vt_feedback_state_ = init_gen;
            for (FrameResources& fr : frames_) {
                write_frame_descriptors(fr);
                fr.graph_signature = 0u;
            }
        } else {
            vt_renderer_.set_options(effective_vt_bias, config_.vt_max_uploads_per_frame);
        }
        vt_fallback_active_ = false;
        vt_status_reason_ = std::format(
            "Virtual texturing active via physical_tile_atlas (fragmentStoresAndAtomics feedback; sparse_probe_verified={})",
            vt_renderer_.gpu_stats().sparse_hardware_verified ? "true" : "false");
    } else {
        vt_fallback_active_ = false;
        vt_status_reason_ = "Virtual texturing disabled in config";
        if (vt_renderer_.is_initialized()) {
            vt_renderer_.shutdown();
            vt_atlas_state_ = RenderGraph::RGImageState{};
            vt_page_table_state_ = RenderGraph::RGImageState{};
            vt_feedback_state_ = RenderGraph::RGImageState{};
            for (FrameResources& fr : frames_) {
                write_frame_descriptors(fr);
                fr.graph_signature = 0u;
            }
        }
    }
    return {};
}

Result<uint32_t> Renderer::register_procedural_virtual_texture(
    uint64_t asset_id,
    const assets::ProceduralVirtualTextureSource& source,
    float uv_scale) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (!vt_renderer_.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Virtual Texturing is not enabled on Renderer"));
    }
    return vt_renderer_.register_procedural_vt(asset_id, source, uv_scale);
}

Result<uint32_t> Renderer::register_stvt_virtual_texture(
    uint64_t asset_id,
    assets::VirtualTextureAsset asset,
    float uv_scale) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (!vt_renderer_.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Virtual Texturing is not enabled on Renderer"));
    }
    return vt_renderer_.register_stvt_asset(asset_id, std::move(asset), uv_scale);
}

void Renderer::set_terrain_virtual_texture(uint64_t asset_id,
                                           float uv_scale,
                                           float blend_weight) noexcept {
    if (vt_renderer_.is_initialized()) {
        vt_renderer_.set_terrain_virtual_texture(asset_id, uv_scale, blend_weight);
    }
}

void Renderer::reset_virtual_texturing() noexcept {
    if (vt_renderer_.is_initialized()) {
        vt_renderer_.reset_streaming_cache();
    }
}

Status Renderer::sync_rt_renderer_state() {
    if (config_.enable_ray_tracing) {
        if (!ctx_.has_acceleration_structure() ||
            (!ctx_.has_ray_query() && !ctx_.has_ray_tracing_pipeline())) {
            rt_fallback_active_ = true;
            rt_status_reason_ = std::format(
                "Hardware ray tracing extensions unavailable on {}; falling back to CSM/SSR/Voxel-DDGI",
                ctx_.device_properties().deviceName);
            core::log_warn("RT", "{}", rt_status_reason_);
            if (rt_renderer_.is_initialized()) {
                rt_renderer_.shutdown();
                for (FrameResources& fr : frames_) {
                    write_frame_descriptors(fr);
                    fr.graph_signature = 0u;
                }
            }
            return {};
        }

        if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
            return st;
        }

        if (!rt_renderer_.is_initialized()) {
            RayTracingRendererInit rinit{};
            rinit.ctx = &ctx_;
            rinit.bindless_set_layout = bindless_set_layout_;
            rinit.bindless_tex_set = bindless_tex_set_;
            rinit.linear_sampler = linear_sampler_;
            rinit.depth_sampler = depth_sampler_;
            rinit.ibl_sampler = ibl_sampler_;
            rinit.scene_ubo_buffers = {frames_[0].ubo_buf.buffer, frames_[1].ubo_buf.buffer};
            rinit.scene_ubo_size = sizeof(GpuSceneUniforms);
            rinit.lighting_ubo_buffers = {frames_[0].lighting_ubo_buf.buffer, frames_[1].lighting_ubo_buf.buffer};
            rinit.lighting_ubo_size = sizeof(GpuLightingUniforms);
            rinit.light_buffers = {frames_[0].light_buf.buffer, frames_[1].light_buf.buffer};
            rinit.default_black_view = default_black_img_.view;
            rinit.default_white_view = default_white_img_.view;
            rinit.default_black_cube_view = default_black_cube_img_.view;
            rinit.width = render_width_;
            rinit.height = render_height_;
            rinit.quality = config_.rt_config;
            if (auto st = rt_renderer_.init(rinit); !st) {
                rt_fallback_active_ = true;
                rt_status_reason_ = "RayTracingRenderer init failed: " + st.error().message;
                return st;
            }
            for (FrameResources& fr : frames_) {
                write_frame_descriptors(fr);
                fr.graph_signature = 0u;
            }
            if (!cpu_mesh_descs_.empty() && vertex_buf_.is_valid() && index_buf_.is_valid()) {
                if (auto bst = rt_renderer_.sync_static_blases(vertex_buf_, index_buf_, cpu_mesh_descs_); !bst) {
                    rt_fallback_active_ = true;
                    rt_status_reason_ = "RayTracingRenderer BLAS sync failed: " + bst.error().message;
                    return bst;
                }
            }
        } else {
            rt_renderer_.set_quality(config_.rt_config);
            rt_renderer_.resize(render_width_, render_height_);
        }
        rt_fallback_active_ = false;
        rt_status_reason_ = std::format(
            "Hardware ray tracing active (ray_query={}, rt_pipeline={})",
            ctx_.has_ray_query() ? "true" : "false",
            ctx_.has_ray_tracing_pipeline() ? "true" : "false");
    } else {
        rt_fallback_active_ = false;
        rt_status_reason_ = "Ray tracing disabled in config";
        if (rt_renderer_.is_initialized()) {
            for (FrameResources& fr : frames_) {
                fr.graph_signature = 0u;
            }
            rt_renderer_.shutdown();
            for (FrameResources& fr : frames_) {
                write_frame_descriptors(fr);
            }
        }
    }
    return {};
}

Status Renderer::sync_upscaler_state() {
    if (config_.enable_upscaling) {
        if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
            return st;
        }
        UpscalerCreateDesc udesc{};
        udesc.render_width = render_width_;
        udesc.render_height = render_height_;
        udesc.display_width = config_.width;
        udesc.display_height = config_.height;
        udesc.quality = config_.upscaler_quality;
        udesc.sharpness = config_.upscaler_sharpness;
        udesc.bilinear_only = config_.upscaler_bilinear_only;
        udesc.circuit_breaker_threshold = std::max(config_.upscaler_circuit_breaker_threshold, 1u);

        if (!upscaler_manager_.is_initialized()) {
            if (auto st = upscaler_manager_.init(ctx_, config_.upscaler_backend, udesc, plugin_mgr_); !st) {
                return st;
            }
            upscale_reset_pending_ = true;
            for (FrameResources& fr : frames_) {
                fr.graph_signature = 0u;
            }
        } else {
            if (auto st = upscaler_manager_.reconfigure(config_.upscaler_backend, udesc, plugin_mgr_); !st) {
                return st;
            }
            upscale_reset_pending_ = true;
            for (FrameResources& fr : frames_) {
                fr.graph_signature = 0u;
            }
        }
    } else if (upscaler_manager_.is_initialized()) {
        upscaler_manager_.shutdown();
        upscale_reset_pending_ = true;
        for (FrameResources& fr : frames_) {
            fr.graph_signature = 0u;
        }
    }
    return {};
}

Status Renderer::reset_upscaler_circuit_breaker() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (alt_backend_ || !upscaler_manager_.is_initialized()) {
        upscale_reset_pending_ = true;
        return {};
    }
    ctx_.vk().device_wait_idle(ctx_.device());
    if (auto st = sync_upscaler_state(); !st) {
        return st;
    }
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        if (frames_[i].graph_signature != compute_graph_signature()) {
            if (auto st = rebuild_frame_graph(frames_[i], i); !st) {
                return st;
            }
        }
    }
    return {};
}

Status Renderer::sync_cloth_hair_state() {
    if (config_.enable_cloth_hair) {
        if (!cloth_hair_renderer_.is_initialized()) {
            ClothHairRendererInit ch_init{};
            ch_init.ctx = &ctx_;
            ch_init.pbr_nextgen_set_layout = pbr_nextgen_set_layout_;
            ch_init.hdr_format = VK_FORMAT_R16G16B16A16_SFLOAT;
            ch_init.velocity_format = VK_FORMAT_R16G16_SFLOAT;
            ch_init.normal_roughness_format = VK_FORMAT_R16G16B16A16_SFLOAT;
            ch_init.depth_format = VK_FORMAT_D32_SFLOAT;
            if (auto st = cloth_hair_renderer_.init(ch_init); !st) {
                return st;
            }
            for (FrameResources& fr : frames_) {
                fr.graph_signature = 0u;
            }
        }
    } else if (cloth_hair_renderer_.is_initialized()) {
        cloth_hair_renderer_.shutdown();
        for (FrameResources& fr : frames_) {
            fr.graph_signature = 0u;
        }
    }
    return {};
}

Status Renderer::sync_atmosphere_state() {
    const bool want = config_.enable_atmosphere || config_.enable_volumetric_clouds;
    if (want) {
        if (!atmosphere_renderer_.is_initialized()) {
            if (auto st = atmosphere_renderer_.init(&ctx_, render_width_, render_height_); !st) {
                return st;
            }
            for (FrameResources& fr : frames_) {
                fr.graph_signature = 0u;
            }
        } else {
            if (auto st = atmosphere_renderer_.resize(render_width_, render_height_); !st) {
                return st;
            }
        }
    } else if (atmosphere_renderer_.is_initialized()) {
        atmosphere_renderer_.shutdown();
        for (FrameResources& fr : frames_) {
            fr.graph_signature = 0u;
        }
    }
    return {};
}

void Renderer::reset_cloth_hair() noexcept {
    if (cloth_hair_renderer_.is_initialized()) {
        cloth_hair_renderer_.reset_simulations();
    }
}

void Renderer::write_timestamp(VkCommandBuffer cmd,
                               VkPipelineStageFlagBits stage,
                               VkQueryPool pool,
                               uint32_t query) const noexcept {
    if (pool != VK_NULL_HANDLE && ctx_.has_timestamps() && ctx_.vk().cmd_write_timestamp) {
        ctx_.vk().cmd_write_timestamp(cmd, stage, pool, query);
    }
}

void Renderer::readback_slot_timestamps(FrameResources& fr, bool wait_for_results) noexcept {
    if (!fr.query_submitted || fr.timestamps_read_back) {
        return;
    }
    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();
    const bool can_read_ts = (fr.timestamp_pool != VK_NULL_HANDLE) && ctx_.has_timestamps();
    const VkQueryResultFlags flags = static_cast<VkQueryResultFlags>(VK_QUERY_RESULT_64_BIT) |
        (wait_for_results ? static_cast<VkQueryResultFlags>(VK_QUERY_RESULT_WAIT_BIT) : 0u);
    const double period_ns = static_cast<double>(ctx_.timestamp_period_ns());
    const double ns_to_ms = period_ns * 1e-6;

    uint64_t ts[FrameResources::kMaxTimestampQueries]{};
    static constexpr uint32_t kNumTrackedPasses = 27u;
    bool pair_ok[kNumTrackedPasses]{};

    struct PassDesc {
        const char* name;
        uint32_t bit;
        uint32_t q_start;
    };
    static constexpr PassDesc kPasses[kNumTrackedPasses] = {
        {"Cull", 0u, 0u},
        {"Shadow", 1u, 2u},
        {"PBR", 2u, 4u},
        {"Tonemap", 3u, 6u},
        {"GI", 4u, 8u},
        {"SSAO", 5u, 10u},
        {"Bloom", 6u, 12u},
        {"TAA", 7u, 14u},
        {"LightCluster", 8u, 16u},
        {"CSM", 9u, 18u},
        {"LocalShadowAtlas", 10u, 20u},
        {"Transparent", 11u, 22u},
        {"ParticleSim", 12u, 24u},
        {"Particles", 13u, 26u},
        {"SSR", 14u, 28u},
        {"UI", 15u, 30u},
        {"DDGI", 16u, 32u},
        {"VGeoCull1", 17u, 34u},
        {"VGeoMain", 18u, 36u},
        {"VtPrepare", 19u, 38u},
        {"VtResolve", 20u, 40u},
        {"RtAccelBuild", 21u, 42u},
        {"RtShadows", 22u, 44u},
        {"RtReflections", 23u, 46u},
        {"TemporalUpscale", 24u, 48u},
        {"ClothHairSim", 25u, 50u},
        {"AtmoClouds", 26u, 52u},
    };

    for (uint32_t p = 0u; can_read_ts && p < kNumTrackedPasses; ++p) {
        if ((fr.submitted_pass_ts_mask & (1ULL << kPasses[p].bit)) == 0ULL) {
            continue;
        }
        uint64_t pair[2]{};
        if (vk.get_query_pool_results(dev, fr.timestamp_pool, kPasses[p].q_start, 2u,
                                      sizeof(pair), pair, sizeof(uint64_t), flags) == VK_SUCCESS) {
            ts[kPasses[p].q_start] = pair[0];
            ts[kPasses[p].q_start + 1u] = pair[1];
            pair_ok[p] = true;
        }
    }

    auto pair_ms = [&](uint32_t p) noexcept -> float {
        if (!pair_ok[p]) return 0.0f;
        const uint64_t a = ts[kPasses[p].q_start];
        const uint64_t b = ts[kPasses[p].q_start + 1u];
        return (b >= a) ? static_cast<float>(static_cast<double>(b - a) * ns_to_ms) : 0.0f;
    };

    for (uint32_t p = 0u; p < kNumTrackedPasses; ++p) {
        last_tracked_pass_ms_[p] = pair_ms(p);
    }

    if (pair_ok[0] && pair_ok[1] && pair_ok[2] && pair_ok[3]) {
        last_stats_.cull_ms = pair_ms(0u);
        last_stats_.shadow_ms = pair_ms(1u);
        last_stats_.pbr_ms = pair_ms(2u);
        last_stats_.tonemap_ms = pair_ms(3u);
        last_stats_.total_gpu_ms = (ts[7] >= ts[0])
            ? static_cast<float>(static_cast<double>(ts[7] - ts[0]) * ns_to_ms)
            : 0.0f;
    }
    last_stats_.gi_ms = pair_ms(4u);
    last_stats_.ddgi_ms = pair_ms(16u);
    last_stats_.vgeo_ms = pair_ms(17u) + pair_ms(18u);
    last_stats_.vt_ms = pair_ms(19u) + pair_ms(20u);
    last_stats_.rt_ms = pair_ms(21u) + pair_ms(22u) + pair_ms(23u);
    last_stats_.upscale_ms = pair_ms(24u);
    last_stats_.cloth_hair_ms = pair_ms(25u);
    last_stats_.clouds_atmo_ms = pair_ms(26u);
    last_stats_.ssao_ms = pair_ms(5u);
    last_stats_.bloom_ms = pair_ms(6u);
    last_stats_.taa_ms = pair_ms(7u);

    if (core::Profiler::is_enabled()) {
        uint64_t min_ticks = UINT64_MAX;
        for (uint32_t p = 0u; p < kNumTrackedPasses; ++p) {
            if (pair_ok[p] && ts[kPasses[p].q_start] < min_ticks) {
                min_ticks = ts[kPasses[p].q_start];
            }
        }
        if (min_ticks != UINT64_MAX) {
            for (uint32_t p = 0u; p < kNumTrackedPasses; ++p) {
                if (!pair_ok[p]) continue;
                const uint64_t a = ts[kPasses[p].q_start];
                const uint64_t b = ts[kPasses[p].q_start + 1u];
                const uint64_t rel_a_ns = (a >= min_ticks)
                    ? static_cast<uint64_t>(static_cast<double>(a - min_ticks) * period_ns)
                    : 0ULL;
                const uint64_t rel_b_ns = (b >= min_ticks)
                    ? static_cast<uint64_t>(static_cast<double>(b - min_ticks) * period_ns)
                    : rel_a_ns;
                const uint64_t start_ns = fr.submitted_cpu_start_ns + rel_a_ns;
                const uint64_t end_ns = fr.submitted_cpu_start_ns + std::max(rel_a_ns, rel_b_ns);
                core::Profiler::record_gpu_span(kPasses[p].name, start_ns, end_ns, fr.submitted_frame_index);
            }
        }
    }

    if (fr.count_readback_buf.alloc.mapped) {
        const uint32_t* counts = static_cast<const uint32_t*>(fr.count_readback_buf.alloc.mapped);
        last_stats_.main_visible_draws = counts[0];
        last_stats_.shadow_visible_draws = counts[1];
        last_stats_.meshlet_visible_draws = ((fr.submitted_nextgen_mask & 2u) != 0u) ? counts[0] : 0u;
        last_stats_.lod_draw_counts[0] = counts[2];
        last_stats_.lod_draw_counts[1] = counts[3];
        last_stats_.lod_draw_counts[2] = counts[4];
    }
    last_stats_.custom_material_draws = fr.submitted_custom_draws;
    last_stats_.custom_material_pipelines = static_cast<uint32_t>(custom_material_pipelines_.size());
    fr.timestamps_read_back = true;
}

Result<FrameStats> Renderer::render_world(const ecs::World& world,
                                          const assets::AssetRegistry& assets) {
    STRATUM_PROFILE_CAT("Renderer::render_world", "render");
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }

    if (alt_backend_) [[unlikely]] {
        if (!config_.headless && config_.window && config_.window->was_resized()) {
            const uint32_t nw = config_.window->width();
            const uint32_t nh = config_.window->height();
            if (nw > 0u && nh > 0u) {
                if (auto st = alt_backend_->resize(nw, nh); !st) {
                    return std::unexpected(st.error());
                }
                config_.width = nw;
                config_.height = nh;
                render_width_ = nw;
                render_height_ = nh;
                config_.window->clear_resized();
            }
        }
        auto rres = alt_backend_->render_world(world, assets);
        if (!rres) {
            return std::unexpected(rres.error());
        }
        ++frame_index_;
        last_stats_ = FrameStats{};
        last_stats_.total_instances = rres->total_instances;
        last_stats_.main_visible_draws = rres->visible_draws;
        last_stats_.shadow_visible_draws = rres->shadow_draws;
        last_stats_.cpu_record_ms = rres->cpu_ms;
        last_stats_.total_gpu_ms = rres->gpu_ms;
        last_stats_.render_width = config_.width;
        last_stats_.render_height = config_.height;
        const rhi::ShaderCacheStats scs = rhi::global_shader_cache().stats();
        last_stats_.pipeline_cache_warm = false;
        last_stats_.pipeline_cache_bytes = 0u;
        last_stats_.shader_cache_hits = scs.hits;
        last_stats_.shader_cache_misses = scs.misses;
        hitch_tracker_.record_frame_ms(static_cast<double>(rres->cpu_ms));

        if (frame_debug_capture_armed_) [[unlikely]] {
            frame_debug_capture_armed_ = false;
            pending_frame_debug_capture_ = core::FrameDebugCapture{};
            pending_frame_debug_capture_.frame_index = frame_index_;
            pending_frame_debug_capture_.cpu_frame_ms = static_cast<double>(rres->cpu_ms);
            pending_frame_debug_capture_.gpu_frame_ms = static_cast<double>(rres->gpu_ms);
            pending_frame_debug_capture_.backend = std::string(rhi::to_string(active_backend_));
            pending_frame_debug_capture_.gpu_name = alt_backend_->capabilities().device_name;
            pending_frame_debug_capture_.width = config_.width;
            pending_frame_debug_capture_.height = config_.height;
            pending_frame_debug_capture_.render_width = config_.width;
            pending_frame_debug_capture_.render_height = config_.height;

            if (rres->shadow_draws > 0u) {
                core::FrameDebugPass sp{};
                sp.pass_index = static_cast<uint32_t>(pending_frame_debug_capture_.passes.size());
                sp.declaration_index = sp.pass_index;
                sp.name = "Shadow";
                sp.stage = "Graphics";
                sp.writes = {"ShadowMap"};
                sp.draw_calls = rres->shadow_draws;
                sp.instances = rres->shadow_draws;
                sp.pipeline_binds = 1u;
                sp.cpu_submit_ms = static_cast<double>(rres->cpu_ms) * 0.2;
                pending_frame_debug_capture_.passes.push_back(std::move(sp));
            }
            {
                core::FrameDebugPass mp{};
                mp.pass_index = static_cast<uint32_t>(pending_frame_debug_capture_.passes.size());
                mp.declaration_index = mp.pass_index;
                mp.name = (active_backend_ == rhi::RhiBackendKind::OpenGL) ? "OpenGL_PBR" : "Software_PBR";
                mp.stage = "Graphics";
                if (rres->shadow_draws > 0u) {
                    mp.depends_on.push_back(0u);
                    mp.reads.push_back("ShadowMap");
                }
                mp.writes = {"LDRColor", "Depth"};
                mp.draw_calls = rres->visible_draws;
                mp.triangles = rres->triangles_rendered;
                mp.instances = rres->total_instances;
                mp.pipeline_binds = rres->visible_draws > 0u ? 1u : 0u;
                mp.gpu_ms = static_cast<double>(rres->gpu_ms);
                mp.cpu_submit_ms = static_cast<double>(rres->cpu_ms) * (rres->shadow_draws > 0u ? 0.8 : 1.0);
                pending_frame_debug_capture_.passes.push_back(std::move(mp));
            }
            {
                core::FrameDebugResource ldr_r{};
                ldr_r.name = "LDRColor";
                ldr_r.is_image = true;
                ldr_r.format = "R8G8B8A8_UNORM";
                ldr_r.width = config_.width;
                ldr_r.height = config_.height;
                ldr_r.transient = false;
                ldr_r.alive = true;
                ldr_r.is_output = true;
                ldr_r.first_pass = 0u;
                ldr_r.last_pass = static_cast<uint32_t>(pending_frame_debug_capture_.passes.size() - 1u);
                ldr_r.size_bytes = static_cast<uint64_t>(config_.width) * config_.height * 4ULL;
                pending_frame_debug_capture_.resources.push_back(std::move(ldr_r));
            }
            pending_frame_debug_capture_.pipeline_hitch = pipeline_hitch_stats();
            pending_frame_debug_capture_.recompute_totals();
            has_pending_frame_debug_capture_ = true;
        }
        return last_stats_;
    }

    const auto cpu_start = std::chrono::steady_clock::now();
    const uint64_t submit_cpu_start_ns = core::Profiler::now_ns();

    // Handle swapchain resize in windowed mode
    if (!config_.headless && config_.window && config_.window->was_resized()) {
        const uint32_t nw = config_.window->width();
        const uint32_t nh = config_.window->height();
        if (nw > 0 && nh > 0) {
            ctx_.vk().device_wait_idle(ctx_.device());
            config_.width = nw;
            config_.height = nh;
            update_internal_resolution();
            if (auto st = create_render_targets(render_width_, render_height_, nw, nh); !st) {
                return std::unexpected(st.error());
            }
            if (uses_nextgen_pbr() || config_.enable_bloom) {
                if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
                    return std::unexpected(st.error());
                }
            }
            if (particle_renderer_.is_initialized()) {
                particle_renderer_.update_depth_view(depth_img_.view);
            }
            if (vgeo_renderer_.is_initialized()) {
                if (auto st = vgeo_renderer_.resize(render_width_, render_height_, depth_img_.view); !st) {
                    return std::unexpected(st.error());
                }
                hiz_state_ = RenderGraph::RGImageState{
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
                };
            }
            if (vt_renderer_.is_initialized()) {
                if (auto st = vt_renderer_.resize(render_width_, render_height_); !st) {
                    return std::unexpected(st.error());
                }
                const float effective_vt_bias = config_.vt_mip_bias +
                    ((config_.enable_upscaling && !config_.upscaler_bilinear_only) ? upscale_mip_lod_bias_ : 0.0f);
                vt_renderer_.set_options(effective_vt_bias, config_.vt_max_uploads_per_frame);
                vt_feedback_state_ = RenderGraph::RGImageState{
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                };
            }
            if (rt_renderer_.is_initialized()) {
                rt_renderer_.resize(render_width_, render_height_);
            }
            if (atmosphere_renderer_.is_initialized()) {
                if (auto st = atmosphere_renderer_.resize(render_width_, render_height_); !st) {
                    return std::unexpected(st.error());
                }
            }
            if (upscaler_manager_.is_initialized()) {
                if (auto st = sync_upscaler_state(); !st) return std::unexpected(st.error());
            }
            if (auto st = create_swapchain(nw, nh); !st) return std::unexpected(st.error());
            upscale_reset_pending_ = true;
            for (FrameResources& f : frames_) {
                write_frame_descriptors(f);
                f.graph_signature = 0u;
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

    // Retire fence-safe deferred GPU texture/buffer/mesh/pipeline evictions whose kMaxFramesInFlight
    // frames have all completed on the GPU (zero UAF / zero SyncVal hazard!).
    (void)flush_deferred_evictions(false);
    // Atomically promote any completed background shader/PSO compiles on the main thread (non-blocking!)
    // and dispatch async prewarm jobs for any newly encountered custom material sources in `world`.
    (void)poll_async_pipeline_promotions();
    dispatch_encountered_material_sources(world);
    frame_streaming_upload_bytes_ = 0ULL;
    frame_streaming_pending_uploads_ = 0u;

    // Estimate dynamic vertices needed for GPU skinning & Rank 31 cloth meshes
    uint32_t est_skinned_verts = 0;
    if (skinning_cb_ != nullptr) {
        world.each<ecs::SkinnedMeshComponent, ecs::MeshRendererComponent>(
            [&](ecs::Entity, const ecs::SkinnedMeshComponent&, const ecs::MeshRendererComponent& mr) {
                if (const auto* md = assets.get_mesh(mr.mesh_asset_id)) {
                    est_skinned_verts += static_cast<uint32_t>(md->vertices.size());
                }
            });
    }
    if (config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized()) {
        world.each<ecs::ClothComponent, ecs::MeshRendererComponent>(
            [&](ecs::Entity, const ecs::ClothComponent& cc, const ecs::MeshRendererComponent& mr) {
                if (!cc.enabled || !cc.visible || !mr.visible) return;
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
    if (fr.descriptors_dirty) {
        write_frame_descriptors(fr);
        if (fr.graph_signature != 0) {
            write_frame_postprocess_descriptors(fr);
        }
        fr.descriptors_dirty = false;
    }

    // Non-stalling readback of timestamps & draw counts from slot's previous execution
    if (fr.query_submitted) {
        readback_slot_timestamps(fr, false);
        if (particle_renderer_.is_initialized()) {
            particle_renderer_.readback_slot_stats(slot);
        }
        if (foliage_renderer_.is_initialized()) {
            foliage_renderer_.readback_slot_stats(slot);
        }
        if (vgeo_renderer_.is_initialized()) {
            vgeo_renderer_.readback_slot_stats(slot);
            const VGeoGpuStats& vs = vgeo_renderer_.gpu_stats();
            last_stats_.vgeo_visible_clusters = vs.drawn_clusters;
            last_stats_.vgeo_culled_clusters = vs.hiz_occluded_clusters;
            last_stats_.vgeo_mesh_shader_active = vs.using_mesh_shaders;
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

    // Begin command buffer so optional M2 skinning callback can record directly into vertex_buf_.
    // Note: defer vkResetFences until immediately before vkQueueSubmit so any fallible prep step
    // (ensure_frame_capacity, terrain_renderer_.prepare_frame, particle_renderer_.prepare_frame)
    // returning an error cannot leave in_flight_fence unsignaled and deadlock subsequent waits.
    vk.reset_command_pool(dev, fr.cmd_pool, 0);

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.begin_command_buffer(fr.cmd, &cbbi);
    if (fr.timestamp_pool != VK_NULL_HANDLE) {
        vk.cmd_reset_query_pool(fr.cmd, fr.timestamp_pool, 0, FrameResources::kMaxTimestampQueries);
    }
    fr.submitted_pass_ts_mask = 0u;
    fr.timestamps_read_back = false;
    fr.submitted_cpu_start_ns = submit_cpu_start_ns;
    fr.submitted_frame_index = frame_index_ + 1u;

    // M2 Skinning Hook + Rank 31 Cloth & Hair XPBD Compute/Upload Hook
    skinned_entity_mesh_override_.clear();
    active_skinning_slot_ = slot;
    active_skinning_vtx_cursor_ = 0;
    active_skinning_desc_cursor_ = 0;

    if (skinning_cb_ != nullptr) {
        SkinningDispatchContext sctx{fr.cmd, slot, &vk};
        skinning_cb_(sctx, skinning_user_data_);
    }
    const bool had_skinning_writes = (active_skinning_desc_cursor_ > 0);

    bool cloth_wrote_vtx = false;
    if (config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized()) {
        ClothHairStepParams ch_params{};
        if (has_explicit_cloth_hair_step_) {
            ch_params = std::move(cloth_hair_step_params_);
            cloth_hair_step_params_ = ClothHairStepParams{};
            has_explicit_cloth_hair_step_ = false;
        }
        auto alloc_cb = [this](uint64_t ep, uint64_t mesh_id, uint32_t vcnt,
                               const Float4* bounds_override) -> Result<SkinnedTargetSlice> {
            return allocate_skinned_mesh_instance(ep, mesh_id, vcnt, bounds_override);
        };
        if (auto cst = cloth_hair_renderer_.prepare_frame(
                world, slot, vertex_buf_.buffer, ch_params, alloc_cb); !cst) {
            return std::unexpected(cst.error());
        }
        bool cloth_wrote_ts = false;
        cloth_wrote_vtx = cloth_hair_renderer_.record_compute(
            fr.cmd, slot, vertex_buf_.buffer, fr.timestamp_pool, 50u, 51u,
            had_skinning_writes, &cloth_wrote_ts);
        if (cloth_wrote_ts) {
            fr.submitted_pass_ts_mask |= (1ULL << 25);
        }
        const ClothHairGpuStats& chs = cloth_hair_renderer_.gpu_stats();
        last_stats_.cloth_hair_active = (chs.active_cloth_entities > 0u || chs.active_hair_entities > 0u);
        last_stats_.active_cloth_vertices = chs.active_cloth_vertices;
        last_stats_.active_hair_strands = chs.active_hair_child_strands;
    } else {
        has_explicit_cloth_hair_step_ = false;
        last_stats_.cloth_hair_active = false;
        last_stats_.active_cloth_vertices = 0u;
        last_stats_.active_hair_strands = 0u;
    }

    if (active_skinning_desc_cursor_ > 0) {
        const VkDeviceSize copy_bytes =
            static_cast<VkDeviceSize>(active_skinning_desc_cursor_) * sizeof(GpuMeshDesc);
        const VkDeviceSize dst_off =
            static_cast<VkDeviceSize>(cpu_mesh_descs_.size() + slot * fr.skinned_desc_capacity) * sizeof(GpuMeshDesc);
        VkBufferCopy cpy{0, dst_off, copy_bytes};
        // Each frame slot has its own range, so the previous frame can still be reading the rest
        rhi::declare_disjoint_copy_writes(vk, fr.cmd, mesh_desc_buf_.buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        vk.cmd_copy_buffer(fr.cmd, fr.skinned_desc_staging_buf.buffer, mesh_desc_buf_.buffer, 1, &cpy);

        VkBufferMemoryBarrier2 bmbs[2]{};
        bmbs[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bmbs[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            (cloth_wrote_vtx ? VK_PIPELINE_STAGE_2_COPY_BIT : 0ULL);
        bmbs[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            (cloth_wrote_vtx ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0ULL);
        bmbs[0].dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            (ctx_.has_acceleration_structure()
                ? VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
                : 0ULL);
        bmbs[0].dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
            (ctx_.has_acceleration_structure()
                ? VK_ACCESS_2_SHADER_READ_BIT
                : 0ULL);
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

    // Extract camera & directional light from ECS
    Vec3 cam_pos(0.0f, 5.0f, 15.0f);
    Vec3 cam_fwd(0.0f, -0.25f, -1.0f);
    Vec3 cam_up(0.0f, 1.0f, 0.0f);
    float fov_deg = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    bool cam_force_reset = false;
    bool found_primary_cam = false;
    WorldCoord3 cam_world{0.0, 0.0, 0.0};
    bool cam_has_world_coord = false;

    world.each<ecs::CameraComponent, ecs::TransformComponent>(
        [&](ecs::Entity e, const ecs::CameraComponent& cc, const ecs::TransformComponent& tf) {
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
                cam_force_reset = cc.force_history_reset;
                if (const auto* wc = world.get<ecs::WorldCoordComponent>(e)) {
                    cam_world = wc->position;
                    cam_has_world_coord = true;
                } else {
                    cam_world = local_to_world(cam_pos, world_origin_);
                    cam_has_world_coord = false;
                }
                found_primary_cam = true;
            }
        });
    if (!found_primary_cam) {
        cam_world = local_to_world(cam_pos, world_origin_);
    }

    const bool camera_relative_active = config_.enable_camera_relative_rendering || cam_has_world_coord;
    const Vec3 gpu_cam_pos = camera_relative_active ? Vec3::zero() : cam_pos;
    const Vec3 cam_world_delta = (camera_relative_active && has_prev_frame_)
        ? world_to_local(cam_world, prev_cam_world_)
        : Vec3::zero();

    Vec3 sun_dir = normalize(Vec3(-0.4f, -1.0f, -0.3f));
    Float3 sun_color{1.0f, 0.96f, 0.9f};
    float sun_intensity = 3.0f;
    bool sun_cast_shadows = true;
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
                sun_cast_shadows = lc.cast_shadows;
                found_light = true;
            }
        });

    const bool nextgen_pbr = uses_nextgen_pbr() && pbr_nextgen_pipeline_ != VK_NULL_HANDLE;
    const bool adv_lighting = nextgen_pbr && config_.enable_advanced_lighting &&
                              light_cluster_pipeline_ != VK_NULL_HANDLE &&
                              shadow_matrix_pipeline_ != VK_NULL_HANDLE &&
                              pbr_transparent_pipeline_ != VK_NULL_HANDLE;

    // Extract Rank 11 local lights (point/spot/area), local shadow atlas slots, and environment settings
    // only when advanced lighting is active (unused in baseline PBR).
    if (adv_lighting) {
        extract_world_lighting(world, lighting_extract_, camera_relative_active, cam_world, world_origin_.origin_world_m);
    } else {
        lighting_extract_.lights.clear();
        lighting_extract_.local_shadows.clear();
        lighting_extract_.has_environment = false;
    }
    Float3 effective_ambient = config_.ambient_color;
    const Float3 base_sun_color = sun_color;

    // Extract Rank 32 Physical Sky-Atmosphere & Volumetric Clouds state and derive sun/sky/ambient sync
    const bool atmo_active = (config_.enable_atmosphere || config_.enable_volumetric_clouds) &&
                             atmosphere_renderer_.is_initialized();
    AtmosphereParams atmo_params{};
    VolumetricCloudParams cloud_params{};
    bool atmo_enabled_in_scene = config_.enable_atmosphere;
    bool clouds_enabled_in_scene = config_.enable_volumetric_clouds;
    PhysicalSkyLighting phys_sky{};
    if (atmo_active) {
        bool found_atmo = false;
        world.each<ecs::AtmosphereComponent>(
            [&](ecs::Entity, const ecs::AtmosphereComponent& ac) {
                if (!found_atmo) {
                    found_atmo = true;
                    atmo_params = atmosphere_params_from_component(ac);
                    atmo_enabled_in_scene = config_.enable_atmosphere && ac.enabled;
                    if (ac.drive_directional_sun && ac.enabled) {
                        sun_dir = sun_direction_from_angles(ac.sun_elevation_deg, ac.sun_azimuth_deg);
                    }
                }
            });
        bool found_clouds = false;
        world.each<ecs::VolumetricCloudComponent>(
            [&](ecs::Entity, const ecs::VolumetricCloudComponent& vc) {
                if (!found_clouds) {
                    found_clouds = true;
                    cloud_params = cloud_params_from_component(vc);
                    clouds_enabled_in_scene = config_.enable_volumetric_clouds && vc.enabled;
                }
            });
        if (atmo_enabled_in_scene || clouds_enabled_in_scene) {
            phys_sky = compute_physical_sun_and_sky_lighting(
                sun_dir, sun_intensity, atmo_params,
                clouds_enabled_in_scene ? &cloud_params : nullptr);
            if (atmo_enabled_in_scene) {
                sun_color = phys_sky.sun_color;
                sun_intensity = phys_sky.sun_intensity;
                effective_ambient = phys_sky.ambient_color;
            }
        }
    }

    // One-shot / lazy procedural sky + split-sum IBL generation (never per-frame in steady state)
    if (adv_lighting && nextgen_targets_ready_) {
        const float ibl_eps = atmo_active ? 0.06f : 1e-3f;
        const bool ibl_dirty =
            !ibl_generated_ ||
            std::abs(ibl_last_sun_dir_int_.x - sun_dir.x) > ibl_eps ||
            std::abs(ibl_last_sun_dir_int_.y - sun_dir.y) > ibl_eps ||
            std::abs(ibl_last_sun_dir_int_.z - sun_dir.z) > ibl_eps ||
            std::abs(ibl_last_sun_dir_int_.w - std::max(0.0f, sun_intensity)) > (atmo_active ? 0.25f : 1e-3f) ||
            std::abs(ibl_last_ambient_.x - effective_ambient.x) > ibl_eps ||
            std::abs(ibl_last_ambient_.y - effective_ambient.y) > ibl_eps ||
            std::abs(ibl_last_ambient_.z - effective_ambient.z) > ibl_eps;
        if (ibl_dirty) {
            if (frame_index_ > 0) {
                vk.device_wait_idle(dev);
            }
            if (auto ist = generate_ibl_maps(sun_dir, sun_intensity, effective_ambient); !ist) {
                return std::unexpected(ist.error());
            }
        }
    }

    auto resolve_tex_slot = [&](uint64_t tex_id, uint32_t fallback) -> uint32_t {
        if (tex_id == 0) return fallback;
        auto tit = asset_to_bindless_slot_.find(tex_id);
        return (tit != asset_to_bindless_slot_.end()) ? tit->second : fallback;
    };

    auto lookup_mesh_desc = [&](uint32_t gpu_mesh_id) -> const GpuMeshDesc* {
        if (gpu_mesh_id < cpu_mesh_descs_.size()) {
            return &cpu_mesh_descs_[gpu_mesh_id];
        }
        const uint32_t base_slot = static_cast<uint32_t>(cpu_mesh_descs_.size()) + slot * fr.skinned_desc_capacity;
        if (gpu_mesh_id >= base_slot && gpu_mesh_id < base_slot + fr.skinned_desc_capacity &&
            fr.skinned_desc_staging_buf.alloc.mapped) {
            const auto* staging_descs = static_cast<const GpuMeshDesc*>(fr.skinned_desc_staging_buf.alloc.mapped);
            return &staging_descs[gpu_mesh_id - base_slot];
        }
        return nullptr;
    };

    // Gather renderable instances + materials + previous transforms from ECS
    // Partition: [0 .. opaque_count - 1] = Opaque + Mask; [opaque_count .. total - 1] = sorted back-to-front Blend
    cpu_instances_.clear();
    cpu_prev_instances_.clear();
    cpu_materials_.clear();
    cpu_materials_.push_back(GpuMaterialData{});
    cpu_material_params_.clear();
    fr.submitted_shadow_draws.clear();
    fr.submitted_prepass_draws.clear();
    fr.submitted_vgeo_shadow_draws.clear();
    fr.submitted_custom_opaque_draws.clear();
    fr.submitted_transparent_draws.clear();
    cpu_vgeo_submitted_.clear();

    const bool vgeo_active = nextgen_pbr && config_.enable_virtual_geometry && vgeo_renderer_.is_initialized();
    const bool vt_active = nextgen_pbr && config_.enable_virtual_texturing && vt_renderer_.is_initialized();
    const bool rt_active = nextgen_pbr && config_.enable_ray_tracing && rt_renderer_.is_initialized();
    const bool rt_shadows_active = rt_active && config_.rt_shadows && rt_renderer_.has_ray_query();
    const bool rt_refl_active = rt_active && config_.rt_reflections && rt_renderer_.has_ray_tracing_pipeline();
    const bool track_prev_models = nextgen_pbr;
    const bool has_custom_pipelines = nextgen_pbr && !custom_material_pipelines_.empty();
    const bool has_skinning_overrides = !skinned_entity_mesh_override_.empty();
    const bool has_meshlets_enabled = config_.enable_meshlets;

    uint64_t cur_prev_tag = 0u;
    uint64_t prev_prev_tag = 0u;
    if (track_prev_models) {
        if (prev_model_tracking_frame_ == 0u) {
            prev_model_tracking_frame_ = 1u;
        }
        cur_prev_tag = ++prev_model_tracking_frame_;
        prev_prev_tag = cur_prev_tag - 1u;
        const uint32_t slot_cap = world.slot_capacity();
        if (prev_entity_model_slots_.size() < slot_cap) {
            prev_entity_model_slots_.resize(slot_cap);
        }
    } else if (prev_model_tracking_frame_ > 1u) {
        // Advance tag so a future switch to nextgen starts cleanly without stale previous transforms.
        ++prev_model_tracking_frame_;
    }

    // Small direct-mapped L1 cache in front of asset_to_gpu_mesh_ to eliminate per-entity hash lookups.
    struct MeshIdCacheSlot {
        uint64_t asset_id = 0u;
        uint32_t gpu_id = UINT32_MAX;
    };
    constexpr size_t kMeshCacheSize = 64u;
    std::array<MeshIdCacheSlot, kMeshCacheSize> mesh_id_cache{};

    struct PendingDirectDraw {
        GpuInstanceData inst{};
        GpuPrevTransform prev_t{};
        DirectDrawItem draw{};
        uint64_t mesh_asset_id = 0u;
        float dist_sq = 0.0f;
        bool cast_shadows = true;
    };
    std::vector<PendingDirectDraw> pending_custom_opaque;
    std::vector<PendingDirectDraw> pending_vgeo;
    std::vector<PendingDirectDraw> pending_transparent;

    uint32_t max_draw_cmds = 0;

    world.each_chunk_opt<ecs::MaterialComponent, ecs::TransformComponent, ecs::MeshRendererComponent>(
        [&](std::span<const ecs::Entity> entities,
            std::span<const ecs::TransformComponent> tfs,
            std::span<const ecs::MeshRendererComponent> mrs,
            const ecs::MaterialComponent* mats) {
            const size_t n = entities.size();
            for (size_t i = 0; i < n; ++i) {
                const ecs::MeshRendererComponent& mr = mrs[i];
                if (!mr.visible) {
                    continue;
                }
                const ecs::Entity e = entities[i];

                uint32_t gpu_mesh_id = UINT32_MAX;
                bool is_skinned_override = false;
                if (has_skinning_overrides) {
                    if (auto oit = skinned_entity_mesh_override_.find(e.packed());
                        oit != skinned_entity_mesh_override_.end()) {
                        gpu_mesh_id = oit->second;
                        is_skinned_override = true;
                    }
                }
                if (!is_skinned_override) {
                    const uint64_t maid = mr.mesh_asset_id;
                    const size_t cidx = static_cast<size_t>((maid ^ (maid >> 6u)) & (kMeshCacheSize - 1u));
                    if (mesh_id_cache[cidx].asset_id == maid && mesh_id_cache[cidx].gpu_id != UINT32_MAX) {
                        gpu_mesh_id = mesh_id_cache[cidx].gpu_id;
                    } else {
                        auto it = asset_to_gpu_mesh_.find(maid);
                        if (it == asset_to_gpu_mesh_.end()) {
                            continue;
                        }
                        gpu_mesh_id = it->second;
                        mesh_id_cache[cidx] = MeshIdCacheSlot{maid, gpu_mesh_id};
                    }
                }

                const ecs::TransformComponent& tf = tfs[i];
                Mat4 wm = tf.dirty
                    ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(tf.scale))
                    : tf.world_matrix;
                if (camera_relative_active) {
                    // Walk up HierarchyComponent chain (bounded to 64 levels) to find nearest WorldCoordComponent anchor.
                    // Composing from anchor with zero translation preserves full float32 relative precision before
                    // adding double-precision anchor WorldCoord3 and subtracting cam_world!
                    std::array<ecs::Entity, 64> chain{};
                    size_t chain_len = 0u;
                    ecs::Entity cur = e;
                    ecs::Entity wc_anchor = ecs::Entity::null();
                    const ecs::WorldCoordComponent* anchor_wc = nullptr;
                    while (cur.is_valid() && chain_len < chain.size()) {
                        if (const auto* wc = world.get<ecs::WorldCoordComponent>(cur)) {
                            wc_anchor = cur;
                            anchor_wc = wc;
                            break;
                        }
                        chain[chain_len++] = cur;
                        const auto* hc = world.get<ecs::HierarchyComponent>(cur);
                        if (!hc || !hc->parent.is_valid() || !world.is_alive(hc->parent)) {
                            break;
                        }
                        cur = hc->parent;
                    }
                    if (anchor_wc != nullptr) {
                        Mat4 rel_m = Mat4::identity();
                        if (const auto* atf = world.get<ecs::TransformComponent>(wc_anchor)) {
                            rel_m = Mat4::trs(Vec3::zero(), atf->rotation, Vec3(atf->scale));
                        }
                        for (size_t k = chain_len; k > 0u; --k) {
                            if (const auto* ctf = world.get<ecs::TransformComponent>(chain[k - 1u])) {
                                rel_m = rel_m * Mat4::trs(Vec3(ctf->position), ctf->rotation, Vec3(ctf->scale));
                            }
                        }
                        const WorldCoord3 ent_world = anchor_wc->position + WorldCoord3(rel_m.cols[3].xyz());
                        wm = rel_m;
                        wm.cols[3] = Vec4(world_to_local(ent_world, cam_world), 1.0f);
                    } else {
                        const WorldCoord3 ent_world = local_to_world(wm.cols[3].xyz(), world_origin_);
                        wm.cols[3] = Vec4(world_to_local(ent_world, cam_world), 1.0f);
                    }
                }

                uint32_t mat_id = 0;
                bool is_blend = false;
                uint64_t active_custom_mat_id = 0u;
                bool custom_mat_blend = false;
                if (mats != nullptr) {
                    const ecs::MaterialComponent* mc = &mats[i];
                    mat_id = static_cast<uint32_t>(cpu_materials_.size());
                    GpuMaterialData gm{};
                    gm.base_color[0] = mc->base_color.x;
                    gm.base_color[1] = mc->base_color.y;
                    gm.base_color[2] = mc->base_color.z;
                    gm.base_color[3] = mc->base_color.w;
                    gm.metallic = mc->metallic;
                    gm.roughness = mc->roughness;
                    gm.emissive = mc->emissive;
                    gm.flags = mc->flags & 0x0000FFFFu;
                    if (vt_active && mc->virtual_tex_id != 0u) {
                        const uint32_t vt_slot = vt_renderer_.lookup_vt_slot(mc->virtual_tex_id);
                        gm.flags |= ((vt_slot & 0xFFu) << 16u);
                    }
                    gm.albedo_tex_idx = resolve_tex_slot(mc->albedo_tex_id, 0u);
                    gm.normal_tex_idx = resolve_tex_slot(mc->normal_tex_id, 1u);
                    gm.orm_tex_idx = resolve_tex_slot(mc->orm_tex_id, 2u);
                    gm.emissive_tex_idx = resolve_tex_slot(mc->emissive_tex_id, 3u);
                    gm.clearcoat = std::clamp(mc->clearcoat, 0.0f, 1.0f);
                    gm.clearcoat_roughness = std::clamp(mc->clearcoat_roughness, 0.04f, 1.0f);
                    gm.sheen = std::clamp(mc->sheen, 0.0f, 1.0f);
                    gm.subsurface = std::clamp(mc->subsurface, 0.0f, 1.0f);
                    gm.sheen_color_cutoff[0] = mc->sheen_color.x;
                    gm.sheen_color_cutoff[1] = mc->sheen_color.y;
                    gm.sheen_color_cutoff[2] = mc->sheen_color.z;
                    gm.sheen_color_cutoff[3] = std::clamp(mc->alpha_cutoff, 0.0f, 1.0f);
                    gm.subsurface_color_mode[0] = mc->subsurface_color.x;
                    gm.subsurface_color_mode[1] = mc->subsurface_color.y;
                    gm.subsurface_color_mode[2] = mc->subsurface_color.z;
                    gm.subsurface_color_mode[3] = static_cast<float>(mc->alpha_mode);
                    is_blend = adv_lighting && (mc->alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Blend));

                    float mat_heat = baseline_pbr_complexity_heat_;
                    if (gm.clearcoat > 0.001f) mat_heat += 0.05f;
                    if (gm.sheen > 0.001f) mat_heat += 0.04f;
                    if (gm.subsurface > 0.001f) mat_heat += 0.05f;
                    if (gm.albedo_tex_idx != 0u) mat_heat += 0.02f;
                    if (gm.normal_tex_idx != 1u) mat_heat += 0.02f;

                    if (has_custom_pipelines && mc->custom_material_id != 0u) {
                        auto cit = custom_material_pipelines_.find(mc->custom_material_id);
                        if (cit != custom_material_pipelines_.end() && cit->second.pipeline != VK_NULL_HANDLE) {
                            if (cit->second.is_pbr_fallback || cit->second.is_compiling) {
                                ++fallback_draws_while_compiling_;
                            }
                            active_custom_mat_id = mc->custom_material_id;
                            // Match the pipeline's compiled attachment layout (3-MRT opaque vs 1-att alpha-blend)
                            custom_mat_blend = cit->second.alpha_blend;
                            mat_heat = cit->second.complexity.normalized_heat;
                            const size_t param_base = static_cast<size_t>(mat_id) * kRendererMaterialParamStride;
                            const size_t needed = param_base + kRendererMaterialParamStride;
                            if (cpu_material_params_.size() < needed) {
                                cpu_material_params_.resize(needed, Float4{0.0f, 0.0f, 0.0f, 1.0f});
                            }
                            for (const CustomMaterialParamSlot& ps : cit->second.parameter_slots) {
                                if (ps.slot_index < kRendererMaterialParamStride) {
                                    cpu_material_params_[param_base + ps.slot_index] = ps.default_value;
                                }
                            }
                            for (const auto& [pname, pval] : mc->param_overrides) {
                                for (const CustomMaterialParamSlot& ps : cit->second.parameter_slots) {
                                    if (ps.name == pname && ps.slot_index < kRendererMaterialParamStride) {
                                        if (ps.value_kind == 0u) {
                                            cpu_material_params_[param_base + ps.slot_index] = Float4{pval.x, pval.x, pval.x, 1.0f};
                                        } else if (ps.value_kind == 2u) {
                                            cpu_material_params_[param_base + ps.slot_index] = Float4{pval.x, pval.y, pval.z, 1.0f};
                                        } else {
                                            cpu_material_params_[param_base + ps.slot_index] = pval;
                                        }
                                    }
                                }
                            }
                        } else if (prewarm_queue_.latest_material_generation(mc->custom_material_id) > 0ULL) {
                            ++fallback_draws_while_compiling_;
                        }
                    } else if (mc->custom_material_id != 0u &&
                               prewarm_queue_.latest_material_generation(mc->custom_material_id) > 0ULL) {
                        ++fallback_draws_while_compiling_;
                    }
                    const uint32_t heat_u8 = static_cast<uint32_t>(
                        std::clamp(mat_heat, 0.0f, 1.0f) * 255.0f + 0.5f);
                    gm.flags |= ((heat_u8 & 0xFFu) << 24u);
                    cpu_materials_.push_back(gm);
                }

                GpuInstanceData inst{};
                pack_mat4_3x4(wm, inst.model_rows);
                inst.mesh_id = gpu_mesh_id;
                inst.material_id = mat_id;
                inst.color_rgba8 = 0xFFFFFFFFu;
                inst.flags = 1u | (mr.cast_shadows ? 2u : 0u) | ((mr.lod_bias & 3u) << 8u);

                GpuPrevTransform prev_t{};
                if (track_prev_models) {
                    const bool mode_matched = !has_prev_frame_ || (prev_frame_was_camera_relative_ == camera_relative_active);
                    if (e.index < prev_entity_model_slots_.size()) {
                        PrevEntityModelSlot& pslot = prev_entity_model_slots_[e.index];
                        if (mode_matched &&
                            prev_prev_tag != 0u &&
                            pslot.last_seen_frame == prev_prev_tag &&
                            pslot.generation == e.generation) {
                            std::memcpy(prev_t.model_rows, pslot.model_rows, sizeof(prev_t.model_rows));
                            if (camera_relative_active) {
                                prev_t.model_rows[3] -= cam_world_delta.x;
                                prev_t.model_rows[7] -= cam_world_delta.y;
                                prev_t.model_rows[11] -= cam_world_delta.z;
                            }
                        } else {
                            std::memcpy(prev_t.model_rows, inst.model_rows, sizeof(prev_t.model_rows));
                        }
                        pslot.last_seen_frame = cur_prev_tag;
                        pslot.generation = e.generation;
                        std::memcpy(pslot.model_rows, inst.model_rows, sizeof(inst.model_rows));
                    } else {
                        std::memcpy(prev_t.model_rows, inst.model_rows, sizeof(prev_t.model_rows));
                    }
                }

                const bool need_mdesc =
                    (active_custom_mat_id != 0u) || is_blend || vgeo_active || adv_lighting || rt_shadows_active;
                const GpuMeshDesc* mdesc = need_mdesc ? lookup_mesh_desc(gpu_mesh_id) : nullptr;

                if (active_custom_mat_id != 0u) {
                    if (mdesc && mdesc->index_count > 0) {
                        PendingDirectDraw pd{};
                        pd.inst = inst;
                        pd.prev_t = prev_t;
                        pd.draw.index_count = mdesc->index_count;
                        pd.draw.first_index = mdesc->index_offset;
                        pd.draw.vertex_offset = mdesc->vertex_offset;
                        pd.draw.custom_material_id = active_custom_mat_id;
                        pd.draw.cast_shadows = mr.cast_shadows;
                        pd.draw.world_sphere = transform_local_sphere(inst.model_rows, mdesc->sphere);
                        const Vec3 c(pd.draw.world_sphere.x, pd.draw.world_sphere.y, pd.draw.world_sphere.z);
                        pd.dist_sq = length_sq(c - gpu_cam_pos);
                        pd.cast_shadows = mr.cast_shadows;
                        if (custom_mat_blend) {
                            pending_transparent.push_back(pd);
                        } else {
                            pending_custom_opaque.push_back(pd);
                        }
                    }
                    continue;
                }

                if (is_blend) {
                    if (mdesc && mdesc->index_count > 0) {
                        PendingDirectDraw pt{};
                        pt.inst = inst;
                        pt.prev_t = prev_t;
                        pt.draw.index_count = mdesc->index_count;
                        pt.draw.first_index = mdesc->index_offset;
                        pt.draw.vertex_offset = mdesc->vertex_offset;
                        pt.draw.custom_material_id = 0u;
                        pt.draw.world_sphere = transform_local_sphere(inst.model_rows, mdesc->sphere);
                        const Vec3 c(pt.draw.world_sphere.x, pt.draw.world_sphere.y, pt.draw.world_sphere.z);
                        pt.dist_sq = length_sq(c - gpu_cam_pos);
                        pending_transparent.push_back(pt);
                    }
                    continue;
                }

                if (vgeo_active && !is_skinned_override && vgeo_renderer_.has_mesh(mr.mesh_asset_id)) {
                    PendingDirectDraw pv{};
                    pv.inst = inst;
                    pv.prev_t = prev_t;
                    pv.mesh_asset_id = mr.mesh_asset_id;
                    pv.cast_shadows = mr.cast_shadows;
                    if (mdesc && mdesc->index_count > 0) {
                        pv.draw.index_count = mdesc->index_count;
                        pv.draw.first_index = mdesc->index_offset;
                        pv.draw.vertex_offset = mdesc->vertex_offset;
                        pv.draw.cast_shadows = mr.cast_shadows;
                        pv.draw.world_sphere = transform_local_sphere(inst.model_rows, mdesc->sphere);
                    }
                    pending_vgeo.push_back(pv);
                    continue;
                }

                const uint32_t inst_idx = static_cast<uint32_t>(cpu_instances_.size());
                cpu_instances_.push_back(inst);
                if (track_prev_models) {
                    cpu_prev_instances_.push_back(prev_t);
                }

                if (adv_lighting && mr.cast_shadows && mdesc && mdesc->index_count > 0) {
                    DirectDrawItem sitem{};
                    sitem.inst_idx = inst_idx;
                    sitem.index_count = mdesc->index_count;
                    sitem.first_index = mdesc->index_offset;
                    sitem.vertex_offset = mdesc->vertex_offset;
                    sitem.world_sphere = transform_local_sphere(inst.model_rows, mdesc->sphere);
                    fr.submitted_shadow_draws.push_back(sitem);
                }
                if (rt_shadows_active && mdesc && mdesc->index_count > 0) {
                    DirectDrawItem pitem{};
                    pitem.inst_idx = inst_idx;
                    pitem.index_count = mdesc->index_count;
                    pitem.first_index = mdesc->index_offset;
                    pitem.vertex_offset = mdesc->vertex_offset;
                    pitem.world_sphere = transform_local_sphere(inst.model_rows, mdesc->sphere);
                    fr.submitted_prepass_draws.push_back(pitem);
                }

                if (has_meshlets_enabled && !is_skinned_override && gpu_mesh_id < cpu_mesh_lod_descs_.size()) {
                    const GpuMeshLodDesc& ldesc = cpu_mesh_lod_descs_[gpu_mesh_id];
                    uint32_t m_max = 1;
                    for (uint32_t l = 0; l < ldesc.lod_count; ++l) {
                        m_max = std::max(m_max, ldesc.lods[l].meshlet_count);
                    }
                    max_draw_cmds += m_max;
                } else {
                    max_draw_cmds += 1u;
                }
            }
        });

    const uint32_t opaque_count = static_cast<uint32_t>(cpu_instances_.size());
    uint32_t custom_draw_count = 0u;

    if (!pending_custom_opaque.empty()) {
        std::stable_sort(pending_custom_opaque.begin(), pending_custom_opaque.end(),
                         [](const PendingDirectDraw& a, const PendingDirectDraw& b) {
                             return a.draw.custom_material_id < b.draw.custom_material_id;
                         });
        fr.submitted_custom_opaque_draws.reserve(pending_custom_opaque.size());
        for (PendingDirectDraw& pd : pending_custom_opaque) {
            const uint32_t idx = static_cast<uint32_t>(cpu_instances_.size());
            cpu_instances_.push_back(pd.inst);
            if (track_prev_models) {
                cpu_prev_instances_.push_back(pd.prev_t);
            }
            pd.draw.inst_idx = idx;
            fr.submitted_custom_opaque_draws.push_back(pd.draw);
            ++custom_draw_count;
            if (adv_lighting && pd.cast_shadows) {
                DirectDrawItem sitem = pd.draw;
                sitem.custom_material_id = 0u;
                fr.submitted_shadow_draws.push_back(sitem);
            }
            if (rt_shadows_active) {
                DirectDrawItem pitem = pd.draw;
                pitem.custom_material_id = 0u;
                fr.submitted_prepass_draws.push_back(pitem);
            }
        }
    }

    if (!pending_vgeo.empty()) {
        cpu_vgeo_submitted_.reserve(pending_vgeo.size());
        fr.submitted_vgeo_shadow_draws.reserve(pending_vgeo.size());
        for (PendingDirectDraw& pv : pending_vgeo) {
            const uint32_t idx = static_cast<uint32_t>(cpu_instances_.size());
            cpu_instances_.push_back(pv.inst);
            if (track_prev_models) {
                cpu_prev_instances_.push_back(pv.prev_t);
            }
            cpu_vgeo_submitted_.push_back(VGeoSubmittedInstance{idx, pv.mesh_asset_id});
            if (rt_shadows_active && pv.draw.index_count > 0u) {
                DirectDrawItem pitem = pv.draw;
                pitem.inst_idx = idx;
                fr.submitted_prepass_draws.push_back(pitem);
            }
            if (pv.cast_shadows && pv.draw.index_count > 0u) {
                pv.draw.inst_idx = idx;
                fr.submitted_vgeo_shadow_draws.push_back(pv.draw);
                if (adv_lighting) {
                    fr.submitted_shadow_draws.push_back(pv.draw);
                }
            }
        }
    }

    if (!pending_transparent.empty()) {
        // Strict back-to-front painter's sort for alpha-blended geometry
        std::stable_sort(pending_transparent.begin(), pending_transparent.end(),
                         [](const PendingDirectDraw& a, const PendingDirectDraw& b) {
                             return a.dist_sq > b.dist_sq;
                         });
        fr.submitted_transparent_draws.reserve(pending_transparent.size());
        for (PendingDirectDraw& pt : pending_transparent) {
            const uint32_t idx = static_cast<uint32_t>(cpu_instances_.size());
            cpu_instances_.push_back(pt.inst);
            if (track_prev_models) {
                cpu_prev_instances_.push_back(pt.prev_t);
            }
            pt.draw.inst_idx = idx;
            if (pt.draw.custom_material_id != 0u) {
                ++custom_draw_count;
            }
            fr.submitted_transparent_draws.push_back(pt.draw);
        }
    }
    fr.submitted_custom_draws = custom_draw_count;

    const uint32_t inst_count = static_cast<uint32_t>(cpu_instances_.size());
    const uint32_t mat_count = static_cast<uint32_t>(cpu_materials_.size());
    const uint32_t prev_inst_req = track_prev_models ? inst_count : 64u;
    const uint32_t mat_param_slots_req = cpu_material_params_.empty()
        ? 64u
        : static_cast<uint32_t>(cpu_material_params_.size() / kRendererMaterialParamStride);

    if (auto st = ensure_frame_capacity(fr, inst_count, mat_count, std::max(max_draw_cmds, 1u),
                                        prev_inst_req, mat_param_slots_req); !st) {
        return std::unexpected(st.error());
    }

    // Build camera & directional light matrices (+ Halton(2,3) sub-pixel jitter for TAA / Temporal Upscaling)
    const bool upscale_active = nextgen_pbr && config_.enable_upscaling && upscaler_manager_.is_initialized();
    const bool legacy_taa_active = config_.enable_taa && !upscale_active;
    const bool apply_jitter = legacy_taa_active || (upscale_active && !config_.upscaler_bilinear_only);

    const float aspect = static_cast<float>(config_.width) / static_cast<float>(config_.height);
    const Mat4 view = camera_relative_active
        ? camera_relative_view_matrix(cam_fwd, cam_up)
        : Mat4::look_at(gpu_cam_pos, gpu_cam_pos + cam_fwd, cam_up);
    const Mat4 proj = Mat4::perspective_vk(radians(fov_deg), aspect, near_z, far_z);
    const Mat4 view_proj = proj * view;

    const bool camera_mode_switched = has_prev_frame_ && (prev_frame_was_camera_relative_ != camera_relative_active);
    const Mat4 effective_prev_view_proj = [&]() noexcept -> Mat4 {
        if (!has_prev_frame_ || camera_mode_switched) {
            return view_proj;
        }
        if (camera_relative_active) {
            const Vec3 prev_rel_cam = -cam_world_delta;
            return prev_proj_ * Mat4::look_at(prev_rel_cam, prev_rel_cam + prev_cam_fwd_, prev_cam_up_);
        }
        return prev_view_proj_;
    }();

    Float2 curr_jitter_px{0.0f, 0.0f};
    float jx = 0.0f;
    float jy = 0.0f;
    Mat4 jittered_proj = proj;
    if (apply_jitter) {
        const uint32_t phases = upscale_active ? upscale_jitter_phases_ : 16u;
        curr_jitter_px = compute_halton_jitter_pixels(static_cast<uint32_t>(frame_index_), phases);
        const Float2 ndc_j = jitter_pixels_to_ndc(curr_jitter_px, render_width_, render_height_);
        jx = ndc_j.x;
        jy = ndc_j.y;
        jittered_proj.cols[2].x += jx;
        jittered_proj.cols[2].y += jy;
    }
    const Mat4 jittered_view_proj = jittered_proj * view;
    const Frustum cam_frustum = Frustum::from_view_proj(view_proj);

    const Vec3 shadow_focus = gpu_cam_pos + cam_fwd * 12.0f;
    const Vec3 light_up = (std::abs(dot(sun_dir, Vec3(0.0f, 1.0f, 0.0f))) > 0.98f)
        ? Vec3(0.0f, 0.0f, 1.0f)
        : Vec3(0.0f, 1.0f, 0.0f);
    const float ext = config_.shadow_ortho_half_extent;
    const Mat4 light_view = camera_relative_active
        ? camera_relative_light_view_matrix(
              cam_world + WorldCoord3(cam_fwd * 12.0f), cam_world, sun_dir, 60.0f, light_up)
        : Mat4::look_at(shadow_focus - sun_dir * 60.0f, shadow_focus, light_up);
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
        (legacy_taa_active ? 64u : 0u) |
        (config_.enable_advanced_lighting ? 128u : 0u) |
        (rt_shadows_active ? 256u : 0u);

    GpuSceneUniforms ubo{};
    ubo.view = view;
    ubo.proj = proj;
    ubo.view_proj = view_proj;
    ubo.light_view_proj = light_view_proj;
    for (int i = 0; i < 6; ++i) {
        ubo.cam_frustum[i] = cam_frustum.planes[i];
        ubo.light_frustum[i] = light_frustum.planes[i];
    }
    ubo.camera_pos = Float4{gpu_cam_pos.x, gpu_cam_pos.y, gpu_cam_pos.z, config_.exposure};
    ubo.sun_dir = Float4{sun_dir.x, sun_dir.y, sun_dir.z, sun_intensity};
    ubo.sun_color = Float4{sun_color.x, sun_color.y, sun_color.z, config_.shadow_bias};
    ubo.ambient_color = Float4{effective_ambient.x, effective_ambient.y, effective_ambient.z, shader_time_sec_};
    ubo.instance_count = opaque_count;
    ubo.width = render_width_;
    ubo.height = render_height_;
    ubo.shadow_res = config_.shadow_map_size;
    ubo.inv_proj = proj.inverse();
    ubo.inv_view_proj = view_proj.inverse();
    ubo.prev_view_proj = effective_prev_view_proj;
    ubo.jittered_view_proj = jittered_view_proj;
    ubo.gi_origin = Float4{-32.0f, -4.0f, -32.0f, 2.0f};
    ubo.gi_extent = Float4{64.0f, 16.0f, 64.0f, static_cast<float>(frame_index_)};
    ubo.post_params = Float4{
        config_.enable_ssao ? 0.65f : 0.0f,
        config_.enable_bloom ? 0.12f : 0.0f,
        legacy_taa_active ? 0.85f : 0.0f,
        (config_.enable_ssr || config_.enable_gi) ? 0.75f : 0.0f
    };
    const bool hw_wireframe_active =
        (debug_view_mode_ == rhi::DebugViewMode::Wireframe) &&
        ((nextgen_pbr ? pbr_nextgen_wireframe_pipeline_ : pbr_wireframe_pipeline_) != VK_NULL_HANDLE);
    ubo.nextgen_flags = ng_mask | rhi::encode_debug_view_flags(debug_view_mode_, hw_wireframe_active);
    ubo.frame_index = static_cast<uint32_t>(frame_index_);
    ubo.jitter_x = jx;
    ubo.jitter_y = jy;
    last_cam_near_z_ = near_z;
    last_cam_far_z_ = far_z;

    // Populate Rank 11 Lighting UBO + Local Lights SSBO (+ Rank 30 automatic texture mip-LOD bias)
    GpuLightingUniforms lgt_ubo{};
    lgt_ubo.cluster_params = Float4{near_z, far_z, static_cast<float>(kClusterX), static_cast<float>(kClusterY)};
    lgt_ubo.cluster_z = kClusterZ;
    lgt_ubo.csm_shadow_res = config_.csm_shadow_map_size;
    lgt_ubo.atlas_shadow_res = kLocalShadowAtlasSize;
    lgt_ubo.tex_lod_bias = (upscale_active && !config_.upscaler_bilinear_only) ? upscale_mip_lod_bias_ : 0.0f;

    if (adv_lighting) {
        const CsmCascadeData csm = compute_csm_cascades(
            view, proj, near_z, far_z, sun_dir, config_.csm_shadow_map_size, 0.65f, std::min(far_z, 200.0f));
        for (uint32_t c = 0; c < kMaxCascades; ++c) {
            lgt_ubo.csm_view_proj[c] = csm.view_proj[c];
            fr.submitted_csm_vp[c] = csm.view_proj[c];
            fr.submitted_csm_frustums[c] = csm.frustums[c];
        }
        lgt_ubo.csm_splits = Float4{csm.splits[0], csm.splits[1], csm.splits[2], csm.splits[3]};
        fr.submitted_csm_active = sun_cast_shadows;
        lgt_ubo.csm_enabled = sun_cast_shadows ? 1u : 2u; // 2u = directional shadows explicitly disabled
        lgt_ubo.ibl_enabled = ibl_generated_ ? 1u : 0u;

        const uint32_t n_lights = static_cast<uint32_t>(std::min<size_t>(lighting_extract_.lights.size(), kMaxLights));
        lgt_ubo.light_count = n_lights;
        if (n_lights > 0) {
            std::memcpy(fr.light_buf.alloc.mapped, lighting_extract_.lights.data(), n_lights * sizeof(GpuLightData));
        }

        const uint32_t n_slots = static_cast<uint32_t>(
            std::min<size_t>(lighting_extract_.local_shadows.size(), kMaxLocalShadowSlots));
        lgt_ubo.local_shadow_count = n_slots;
        fr.submitted_local_shadows.assign(
            lighting_extract_.local_shadows.begin(),
            lighting_extract_.local_shadows.begin() + n_slots);
        for (uint32_t s = 0; s < n_slots; ++s) {
            lgt_ubo.local_shadow_vp[s] = fr.submitted_local_shadows[s].view_proj;
            lgt_ubo.local_shadow_uv[s] = fr.submitted_local_shadows[s].uv_rect;
        }

        const ecs::EnvironmentComponent& env = lighting_extract_.environment;
        lgt_ubo.fog_params = Float4{
            std::max(0.0f, env.fog_density),
            std::max(0.0f, env.fog_height_falloff),
            std::max(0.0f, env.fog_start),
            std::max(0.0f, env.ibl_intensity)
        };
        lgt_ubo.fog_color = Float4{env.fog_color.x, env.fog_color.y, env.fog_color.z, 0.95f};
    } else {
        fr.submitted_csm_active = false;
        fr.submitted_local_shadows.clear();
        lgt_ubo.csm_enabled = 0u;
        lgt_ubo.ibl_enabled = 0u;
        lgt_ubo.light_count = 0u;
        lgt_ubo.local_shadow_count = 0u;
        lgt_ubo.fog_params = Float4{0.0f, 0.15f, 0.0f, 0.0f};
    }
    std::memcpy(fr.lighting_ubo_buf.alloc.mapped, &lgt_ubo, sizeof(lgt_ubo));

    std::memcpy(fr.ubo_buf.alloc.mapped, &ubo, sizeof(ubo));
    if (inst_count > 0) {
        std::memcpy(fr.instance_buf.alloc.mapped, cpu_instances_.data(), inst_count * sizeof(GpuInstanceData));
        if (track_prev_models && !cpu_prev_instances_.empty()) {
            std::memcpy(fr.prev_instance_buf.alloc.mapped, cpu_prev_instances_.data(),
                        cpu_prev_instances_.size() * sizeof(GpuPrevTransform));
        }
    }
    if (mat_count > 0) {
        std::memcpy(fr.material_buf.alloc.mapped, cpu_materials_.data(), mat_count * sizeof(GpuMaterialData));
        if (fr.material_param_buf.alloc.mapped != nullptr && !cpu_material_params_.empty()) {
            const size_t max_vec4s = static_cast<size_t>(fr.material_param_capacity) * kRendererMaterialParamStride;
            const size_t copy_vec4s = std::min(cpu_material_params_.size(), max_vec4s);
            std::memcpy(fr.material_param_buf.alloc.mapped, cpu_material_params_.data(),
                        copy_vec4s * sizeof(Float4));
        }
    }

    fr.submitted_instances = inst_count;
    fr.submitted_opaque_instances = opaque_count;
    fr.submitted_nextgen_mask = ubo.nextgen_flags;
    fr.submitted_debug_view_mode = debug_view_mode_;
    fr.submitted_sun_cast_shadows = sun_cast_shadows;
    fr.submitted_light_vp = ubo.light_view_proj;
    fr.submitted_jittered_vp = ubo.jittered_view_proj;

    // Prepare Rank 32 Physical Sky-Atmosphere & Volumetric Clouds UBO
    if (atmo_active) {
        const float cam_jump_sq = camera_relative_active
            ? length_sq(cam_world_delta)
            : length_sq(cam_pos - prev_cam_pos_);
        const bool cam_cut = !has_prev_frame_ ||
                             camera_mode_switched ||
                             cam_jump_sq > 64.0f ||
                             dot(cam_fwd, prev_cam_fwd_) < 0.75f;
        AtmosphereFrameInput atmo_in{};
        atmo_in.view = view;
        atmo_in.proj = proj;
        atmo_in.view_proj = view_proj;
        atmo_in.jittered_view_proj = jittered_view_proj;
        atmo_in.prev_view_proj = effective_prev_view_proj;
        atmo_in.camera_pos = gpu_cam_pos;
        atmo_in.camera_fwd = cam_fwd;
        atmo_in.near_z = near_z;
        atmo_in.far_z = far_z;
        atmo_in.sun_light_dir = sun_dir;
        atmo_in.sun_color = base_sun_color;
        atmo_in.exposure = config_.exposure;
        atmo_in.time_sec = shader_time_sec_;
        atmo_in.frame_index = static_cast<uint32_t>(frame_index_);
        atmo_in.enable_atmosphere = atmo_enabled_in_scene;
        atmo_in.enable_clouds = clouds_enabled_in_scene;
        atmo_in.reset_history = cam_cut;
        atmo_in.debug_view_active = (debug_view_mode_ != rhi::DebugViewMode::Lit);
        atmo_in.atmo_params = atmo_params;
        atmo_in.cloud_params = cloud_params;
        atmo_in.sky_lighting = phys_sky;
        atmosphere_renderer_.prepare_frame(slot, atmo_in);
        const AtmosphereGpuStats& ast = atmosphere_renderer_.gpu_stats();
        last_stats_.atmosphere_active = ast.atmosphere_active;
        last_stats_.volumetric_clouds_active = ast.clouds_active;
    } else {
        last_stats_.atmosphere_active = false;
        last_stats_.volumetric_clouds_active = false;
    }

    // Prepare Rank 17 CDLOD Terrain quadtree selection & GPU chunk buffers for this frame
    if (terrain_renderer_.is_initialized()) {
        if (auto tst = terrain_renderer_.prepare_frame(
                world, slot, gpu_cam_pos, asset_to_bindless_slot_,
                camera_relative_active, cam_world, world_origin_.origin_world_m); !tst) {
            return std::unexpected(tst.error());
        }
    }

    // Prepare Rank 23 GPU instanced foliage layers & instances for compute frustum + distance culling
    if (foliage_renderer_.is_initialized()) {
        if (auto fst = foliage_renderer_.prepare_frame(
                world, slot, shader_time_sec_, asset_to_gpu_mesh_, cpu_mesh_descs_, asset_to_bindless_slot_,
                camera_relative_active, cam_world, world_origin_.origin_world_m); !fst) {
            return std::unexpected(fst.error());
        }
    }

    // Prepare Rank 15 GPU compute particle simulation + ribbon strip buffers for this frame
    if (particle_renderer_.is_initialized()) {
        const uint32_t p_steps = has_explicit_particle_step_ ? particle_step_ticks_ : 1u;
        const float p_dt = has_explicit_particle_step_ ? particle_step_dt_ : (1.0f / 60.0f);
        const Vec3 p_grav = has_explicit_particle_step_ ? particle_step_gravity_ : Vec3(0.0f, -9.81f, 0.0f);
        const particles::ParticleSystemCpu* ext_cpu = has_explicit_particle_step_ ? external_cpu_particles_ : nullptr;
        has_explicit_particle_step_ = false;
        external_cpu_particles_ = nullptr;

        bool pool_resized = false;
        if (auto pst = particle_renderer_.prepare_frame(
                world, slot, p_steps, p_dt, p_grav, gpu_cam_pos,
                config_.enable_particles, ext_cpu, asset_to_bindless_slot_, pool_resized,
                camera_relative_active, cam_world, world_origin_.origin_world_m); !pst) {
            return std::unexpected(pst.error());
        }
        if (pool_resized) {
            for (FrameResources& f_res : frames_) {
                if (f_res.rg_particle_pool.is_valid()) {
                    f_res.graph.set_imported_buffer(
                        f_res.rg_particle_pool,
                        particle_renderer_.pool_buffer(),
                        particle_renderer_.pool_buffer_size());
                }
            }
        }
    }

    // Prepare Rank 29 Hardware Ray Tracing BLAS/TLAS/Uniforms & Rank 26 DDGI (Voxel or RT-DDGI)
    const bool ddgi_active = nextgen_pbr && config_.enable_ddgi && ddgi_renderer_.is_initialized();
    const bool rt_gi_active = rt_active && ddgi_active && config_.rt_gi && rt_renderer_.has_ray_query();

    if (rt_active) {
        if (auto bst = rt_renderer_.sync_static_blases(vertex_buf_, index_buf_, cpu_mesh_descs_); !bst) {
            return std::unexpected(bst.error());
        }
        std::span<const GpuMeshDesc> skinned_descs{};
        if (fr.skinned_desc_staging_buf.alloc.mapped && active_skinning_desc_cursor_ > 0u) {
            skinned_descs = std::span<const GpuMeshDesc>(
                static_cast<const GpuMeshDesc*>(fr.skinned_desc_staging_buf.alloc.mapped),
                active_skinning_desc_cursor_);
        }
        const uint32_t skinned_base =
            static_cast<uint32_t>(cpu_mesh_descs_.size()) + slot * fr.skinned_desc_capacity;
        const uint32_t tlas_inst_limit =
            opaque_count + static_cast<uint32_t>(fr.submitted_custom_opaque_draws.size() + cpu_vgeo_submitted_.size());

        uint32_t primary_local_li = UINT32_MAX;
        if (adv_lighting) {
            for (uint32_t li = 0u; li < lgt_ubo.light_count; ++li) {
                const int sslot = static_cast<int>(std::floor(lighting_extract_.lights[li].area_right.w + 0.5f));
                if (sslot == 0) {
                    primary_local_li = li;
                    break;
                }
            }
        }
        const float sky_int = adv_lighting ? std::max(0.0f, lgt_ubo.fog_params.w) : 1.0f;
        const VkBuffer prev_desc_buf = rt_renderer_.rt_inst_desc_buffer(slot);
        if (auto rst = rt_renderer_.prepare_frame(
                slot,
                static_cast<uint32_t>(frame_index_),
                vertex_buf_,
                index_buf_,
                cpu_instances_,
                cpu_mesh_descs_,
                skinned_descs,
                skinned_base,
                tlas_inst_limit,
                rt_shadows_active,
                rt_refl_active,
                rt_gi_active,
                primary_local_li,
                sky_int); !rst) {
            return std::unexpected(rst.error());
        }
        if (fr.rg_rt_inst_descs.is_valid() && rt_renderer_.rt_inst_desc_buffer(slot) != prev_desc_buf) {
            fr.graph.set_imported_buffer(
                fr.rg_rt_inst_descs,
                rt_renderer_.rt_inst_desc_buffer(slot),
                rt_renderer_.rt_inst_desc_buffer_size(slot));
        }
        const RtGpuStats& rts = rt_renderer_.gpu_stats();
        last_stats_.rt_active = rts.active;
        last_stats_.rt_blas_count = rts.blas_count;
        last_stats_.rt_tlas_instances = rts.tlas_instances;
    } else {
        if (rt_renderer_.is_initialized()) {
            rt_renderer_.mark_inactive();
        }
        last_stats_.rt_active = false;
        last_stats_.rt_blas_count = 0u;
        last_stats_.rt_tlas_instances = 0u;
    }

    if (ddgi_active) {
        if (rt_gi_active) {
            ddgi_renderer_.prepare_frame_rt_only(
                slot, static_cast<uint32_t>(frame_index_), rt_renderer_.gpu_stats().tlas_instances);
        } else {
            std::span<const GpuMeshDesc> skinned_descs{};
            if (fr.skinned_desc_staging_buf.alloc.mapped && active_skinning_desc_cursor_ > 0u) {
                skinned_descs = std::span<const GpuMeshDesc>(
                    static_cast<const GpuMeshDesc*>(fr.skinned_desc_staging_buf.alloc.mapped),
                    active_skinning_desc_cursor_);
            }
            const uint32_t skinned_base =
                static_cast<uint32_t>(cpu_mesh_descs_.size()) + slot * fr.skinned_desc_capacity;
            if (auto dst = ddgi_renderer_.prepare_frame(
                    slot,
                    static_cast<uint32_t>(frame_index_),
                    cpu_instances_,
                    cpu_mesh_descs_,
                    skinned_descs,
                    skinned_base,
                    opaque_count,
                    static_cast<uint32_t>(fr.submitted_custom_opaque_draws.size() + cpu_vgeo_submitted_.size())); !dst) {
                return std::unexpected(dst.error());
            }
        }
    }

    // Prepare Rank 27 Virtualized Geometry instances & projected-error uniforms
    if (vgeo_active) {
        const float proj_scale_px = std::abs(proj.cols[1].y) * static_cast<float>(config_.height) * 0.5f;
        if (auto vst = vgeo_renderer_.prepare_frame(slot, cpu_vgeo_submitted_, proj_scale_px, near_z); !vst) {
            return std::unexpected(vst.error());
        }
    }

    // Prepare Rank 28 Virtual Texturing (decode previous feedback, LRU stream tiles, rebuild page table)
    if (vt_active) {
        if (auto vtst = vt_renderer_.process_feedback_and_prepare(slot, frame_index_); !vtst) {
            return std::unexpected(vtst.error());
        }
        const VtGpuStats& vts = vt_renderer_.gpu_stats();
        last_stats_.vt_resident_tiles = vts.resident_tiles;
        last_stats_.vt_streamed_tiles = vts.streamed_tiles_last_frame;
        last_stats_.vt_evicted_tiles = vts.evicted_tiles_last_frame;
    }

    // Prepare Rank 30 / Rank 14 Temporal Upscaling uniforms & camera-cut reset detection
    if (upscale_active) {
        CameraCutCheckInput cut_in{};
        cut_in.has_prev_frame = has_prev_frame_;
        cut_in.explicit_reset = upscale_reset_pending_ || cam_force_reset || camera_mode_switched;
        cut_in.prev_pos = camera_relative_active ? Vec3::zero() : prev_cam_pos_;
        cut_in.curr_pos = camera_relative_active ? cam_world_delta : cam_pos;
        cut_in.prev_fwd = prev_cam_fwd_;
        cut_in.curr_fwd = cam_fwd;
        cut_in.prev_fov_deg = prev_cam_fov_deg_;
        cut_in.curr_fov_deg = fov_deg;
        const bool cam_cut = detect_upscaler_camera_cut(cut_in);

        UpscalerDispatchDesc udisp{};
        udisp.frame_index = static_cast<uint32_t>(frame_index_);
        udisp.curr_jitter_px = curr_jitter_px;
        udisp.prev_jitter_px = prev_jitter_px_;
        udisp.sharpness = config_.upscaler_sharpness;
        udisp.near_z = near_z;
        udisp.far_z = far_z;
        udisp.fov_y_rad = fov_deg * (3.14159265358979323846f / 180.0f);
        udisp.delta_ms = 16.666666f;
        udisp.exposure = config_.exposure;
        udisp.reset_history = cam_cut;
        udisp.bilinear_only = config_.upscaler_bilinear_only;
        udisp.inv_view_proj = ubo.inv_view_proj;
        udisp.prev_view_proj = ubo.prev_view_proj;
        fr.submitted_upscale_dispatch = udisp;
        upscaler_manager_.prepare_frame(slot, fr.submitted_upscale_dispatch);
        const UpscalerStats& ust = upscaler_manager_.stats();
        last_stats_.upscale_active = ust.active;
        last_stats_.render_width = render_width_;
        last_stats_.render_height = render_height_;
        last_stats_.active_upscaler = ust.fallback_active ? UpscalerBackend::NativeTsr : ust.active_backend;
    } else {
        if (upscaler_manager_.is_initialized()) {
            upscaler_manager_.mark_inactive();
        }
        last_stats_.upscale_active = false;
        last_stats_.render_width = render_width_;
        last_stats_.render_height = render_height_;
        last_stats_.active_upscaler = UpscalerBackend::NativeTsr;
    }
    prev_jitter_px_ = curr_jitter_px;
    prev_cam_pos_ = cam_pos;
    prev_cam_fwd_ = cam_fwd;
    prev_cam_up_ = cam_up;
    prev_cam_fov_deg_ = fov_deg;
    prev_cam_world_ = cam_world;

    // Sync external layouts & stages into cached RenderGraph and execute with zero per-frame allocs
    fr.graph.reset_transient_states();
    fr.graph.set_image_state(fr.rg_shadow, shadow_state_);
    fr.graph.set_image_state(fr.rg_hdr, hdr_state_);
    fr.graph.set_image_state(fr.rg_depth, depth_state_);
    fr.graph.set_image_state(fr.rg_ldr, ldr_state_);
    fr.graph.set_image_state(fr.rg_reactive_mask, reactive_mask_state_);
    fr.graph.set_image_state(fr.rg_transparency_mask, transparency_mask_state_);
    fr.graph.set_image_state(fr.rg_exposure, exposure_state_);
    if (nextgen_pbr) {
        fr.graph.set_image_state(fr.rg_velocity, velocity_state_);
        fr.graph.set_image_state(fr.rg_normal_roughness, normal_roughness_state_);
        fr.graph.set_image_state(fr.rg_gi_probes, gi_probe_states_[slot]);
        fr.graph.set_image_state(fr.rg_taa_history_read, taa_history_states_[prev_slot]);
        fr.graph.set_image_state(fr.rg_taa_history_write, taa_history_states_[slot]);
        fr.graph.set_image_state(fr.rg_csm_shadow, csm_shadow_state_);
        fr.graph.set_image_state(fr.rg_local_shadow_atlas, local_shadow_atlas_state_);
        if (ddgi_active) {
            fr.graph.set_image_state(fr.rg_ddgi_irradiance, ddgi_irradiance_state_);
            fr.graph.set_image_state(fr.rg_ddgi_visibility, ddgi_visibility_state_);
            fr.graph.set_image_state(fr.rg_ddgi_probe_data, ddgi_probe_data_state_);
        }
        if (vgeo_active) {
            fr.graph.set_image_state(fr.rg_hiz, hiz_state_);
        }
        if (vt_active) {
            fr.graph.set_image_state(fr.rg_vt_atlas, vt_atlas_state_);
            fr.graph.set_image_state(fr.rg_vt_page_table, vt_page_table_state_);
            fr.graph.set_image_state(fr.rg_vt_feedback, vt_feedback_state_);
        }
    }

    struct FrameDebugGraphObserver final : public IRenderGraphObserver {
        struct PassObs {
            std::vector<core::FrameDebugBarrier> barriers;
            double cpu_submit_ms = 0.0;
        };
        std::vector<PassObs> passes;

        void on_pass_barriers(uint32_t exec_idx,
                              uint32_t /*decl_idx*/,
                              std::string_view /*pass_name*/,
                              const std::vector<core::FrameDebugBarrier>& barriers) override {
            if (exec_idx >= passes.size()) passes.resize(static_cast<size_t>(exec_idx) + 1u);
            passes[exec_idx].barriers = barriers;
        }

        void on_pass_executed(uint32_t exec_idx,
                              uint32_t /*decl_idx*/,
                              std::string_view /*pass_name*/,
                              double cpu_submit_ms) override {
            if (exec_idx >= passes.size()) passes.resize(static_cast<size_t>(exec_idx) + 1u);
            passes[exec_idx].cpu_submit_ms = cpu_submit_ms;
        }
    };

    const bool capture_this_frame = frame_debug_capture_armed_;
    FrameDebugGraphObserver rg_observer;
    last_upscale_record_status_ = {};
    {
        STRATUM_PROFILE_CAT("Renderer::GraphExecute", "render");
        fr.graph.execute(fr.cmd, vk, capture_this_frame ? &rg_observer : nullptr);
    }
    if (upscale_active) {
        const UpscalerStats& ust = upscaler_manager_.stats();
        last_stats_.upscale_active = ust.active;
        last_stats_.active_upscaler = ust.fallback_active ? UpscalerBackend::NativeTsr : ust.active_backend;
        if (!last_upscale_record_status_) {
            (void)vk.end_command_buffer(fr.cmd);
            return std::unexpected(last_upscale_record_status_.error());
        }
        // Only clear upscale_reset_pending_ after upscaling recorded cleanly this frame.
        upscale_reset_pending_ = false;
    }

    // Sync persistent layouts & barrier states after graph execution
    shadow_state_ = fr.graph.get_image_state(fr.rg_shadow);
    hdr_state_ = fr.graph.get_image_state(fr.rg_hdr);
    depth_state_ = fr.graph.get_image_state(fr.rg_depth);
    ldr_state_ = fr.graph.get_image_state(fr.rg_ldr);
    reactive_mask_state_ = fr.graph.get_image_state(fr.rg_reactive_mask);
    transparency_mask_state_ = fr.graph.get_image_state(fr.rg_transparency_mask);
    exposure_state_ = fr.graph.get_image_state(fr.rg_exposure);
    shadow_img_.layout = shadow_state_.layout;
    hdr_img_.layout = hdr_state_.layout;
    depth_img_.layout = depth_state_.layout;
    ldr_img_.layout = ldr_state_.layout;
    reactive_mask_img_.layout = reactive_mask_state_.layout;
    transparency_mask_img_.layout = transparency_mask_state_.layout;
    exposure_img_.layout = exposure_state_.layout;
    if (nextgen_pbr) {
        velocity_state_ = fr.graph.get_image_state(fr.rg_velocity);
        normal_roughness_state_ = fr.graph.get_image_state(fr.rg_normal_roughness);
        gi_probe_states_[slot] = fr.graph.get_image_state(fr.rg_gi_probes);
        taa_history_states_[prev_slot] = fr.graph.get_image_state(fr.rg_taa_history_read);
        taa_history_states_[slot] = fr.graph.get_image_state(fr.rg_taa_history_write);
        csm_shadow_state_ = fr.graph.get_image_state(fr.rg_csm_shadow);
        local_shadow_atlas_state_ = fr.graph.get_image_state(fr.rg_local_shadow_atlas);
        velocity_img_.layout = velocity_state_.layout;
        normal_roughness_img_.layout = normal_roughness_state_.layout;
        gi_probe_imgs_[slot].layout = gi_probe_states_[slot].layout;
        taa_history_imgs_[prev_slot].layout = taa_history_states_[prev_slot].layout;
        taa_history_imgs_[slot].layout = taa_history_states_[slot].layout;
        csm_shadow_img_.layout = csm_shadow_state_.layout;
        local_shadow_atlas_img_.layout = local_shadow_atlas_state_.layout;
        if (ddgi_active) {
            ddgi_irradiance_state_ = fr.graph.get_image_state(fr.rg_ddgi_irradiance);
            ddgi_visibility_state_ = fr.graph.get_image_state(fr.rg_ddgi_visibility);
            ddgi_probe_data_state_ = fr.graph.get_image_state(fr.rg_ddgi_probe_data);
        }
        if (vgeo_active) {
            hiz_state_ = fr.graph.get_image_state(fr.rg_hiz);
        }
        if (vt_active) {
            vt_atlas_state_ = fr.graph.get_image_state(fr.rg_vt_atlas);
            vt_page_table_state_ = fr.graph.get_image_state(fr.rg_vt_page_table);
            vt_feedback_state_ = fr.graph.get_image_state(fr.rg_vt_feedback);
        }
    }

    // M3 / Rank 9 / Rank 16 Debug Line & Overlay Hooks + Windowed Blit
    const bool has_queued_debug_lines =
        !queued_debug_depth_verts_.empty() || !queued_debug_xray_verts_.empty();
    if (config_.headless) {
        if (!overlay_callbacks_.empty() || has_queued_debug_lines) {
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

            // Always emit explicit depth barrier before debug lines / depth-tested overlays,
            // even when oldLayout == newLayout == DEPTH_ATTACHMENT_OPTIMAL (e.g. Base PBR),
            // so LATE_FRAGMENT_TESTS writes synchronize cleanly with EARLY_FRAGMENT_TESTS reads.
            if (has_queued_debug_lines || !overlay_callbacks_.empty() ||
                depth_state_.layout != VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
                bars[bar_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                bars[bar_cnt].srcStageMask = depth_state_.stage == 0
                    ? VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
                    : depth_state_.stage;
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
            fr.submitted_pass_ts_mask |= (1u << 15);
            write_timestamp(fr.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 30);
            if (has_queued_debug_lines) {
                (void)render_debug_lines(octx, queued_debug_depth_verts_, queued_debug_xray_verts_, slot);
                if (!overlay_callbacks_.empty()) {
                    VkMemoryBarrier2 mb{};
                    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                    mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                    mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                    mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                    mb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                    VkDependencyInfo dep_mid{};
                    dep_mid.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                    dep_mid.memoryBarrierCount = 1u;
                    dep_mid.pMemoryBarriers = &mb;
                    vk.cmd_pipeline_barrier2(fr.cmd, &dep_mid);
                }
            }
            for (const OverlayEntry& ov : overlay_callbacks_) {
                if (ov.cb) {
                    ov.cb(octx, ov.user_data);
                }
            }
            write_timestamp(fr.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fr.timestamp_pool, 31);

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

        if (!overlay_callbacks_.empty() || has_queued_debug_lines) {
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

            // Always emit explicit depth barrier before debug lines / depth-tested overlays,
            // even when oldLayout == newLayout == DEPTH_ATTACHMENT_OPTIMAL (e.g. Base PBR),
            // so LATE_FRAGMENT_TESTS writes synchronize cleanly with EARLY_FRAGMENT_TESTS reads.
            if (has_queued_debug_lines || !overlay_callbacks_.empty() ||
                depth_state_.layout != VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
                bars[bar_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                bars[bar_cnt].srcStageMask = depth_state_.stage == 0
                    ? VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
                    : depth_state_.stage;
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
            fr.submitted_pass_ts_mask |= (1u << 15);
            write_timestamp(fr.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fr.timestamp_pool, 30);
            if (has_queued_debug_lines) {
                (void)render_debug_lines(octx, queued_debug_depth_verts_, queued_debug_xray_verts_, slot);
                if (!overlay_callbacks_.empty()) {
                    VkMemoryBarrier2 mb{};
                    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                    mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                    mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                    mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                    mb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                    VkDependencyInfo dep_mid{};
                    dep_mid.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                    dep_mid.memoryBarrierCount = 1u;
                    dep_mid.pMemoryBarriers = &mb;
                    vk.cmd_pipeline_barrier2(fr.cmd, &dep_mid);
                }
            }
            for (const OverlayEntry& ov : overlay_callbacks_) {
                if (ov.cb) {
                    ov.cb(octx, ov.user_data);
                }
            }
            write_timestamp(fr.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fr.timestamp_pool, 31);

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

    if (foliage_renderer_.is_initialized()) {
        foliage_renderer_.record_count_readback(fr.cmd, slot);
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

    if (const VkResult rr = vk.reset_fences(dev, 1, &fr.in_flight_fence); rr != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "vkResetFences failed"));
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

    prev_proj_ = proj;
    prev_view_proj_ = view_proj;
    prev_frame_was_camera_relative_ = camera_relative_active;
    has_prev_frame_ = true;

    fr.query_submitted = true;
    last_submitted_slot_ = slot;
    ++frame_index_;

    const auto cpu_end = std::chrono::steady_clock::now();
    last_stats_.total_instances = inst_count;
    last_stats_.custom_material_draws = custom_draw_count;
    last_stats_.custom_material_pipelines = static_cast<uint32_t>(custom_material_pipelines_.size());
    last_stats_.cpu_record_ms = std::chrono::duration<float, std::milli>(cpu_end - cpu_start).count();
    hitch_tracker_.record_frame_ms(static_cast<double>(last_stats_.cpu_record_ms));
    {
        const rhi::PipelineCacheStats& pcs = ctx_.pipeline_cache_stats();
        const rhi::ShaderCacheStats scs = rhi::global_shader_cache().stats();
        last_stats_.pipeline_cache_warm = pcs.warm_loaded;
        last_stats_.pipeline_cache_bytes = std::max(pcs.loaded_bytes, pcs.live_bytes);
        last_stats_.shader_cache_hits = scs.hits;
        last_stats_.shader_cache_misses = scs.misses;
        last_stats_.streaming_gpu_upload_bytes = frame_streaming_upload_bytes_;
        last_stats_.streaming_pending_gpu_uploads = frame_streaming_pending_uploads_;
        last_stats_.streaming_mesh_compactions_total = mesh_compactions_total_;
    }
    if (ctx_.validation_required()) {
        if (auto vst = ctx_.check_validation_errors(); !vst) {
            return std::unexpected(vst.error());
        }
    }

    if (capture_this_frame) [[unlikely]] {
        frame_debug_capture_armed_ = false;
        core::FrameDebugCapture cap{};
        cap.frame_index = frame_index_;
        cap.cpu_frame_ms = static_cast<double>(last_stats_.cpu_record_ms);
        cap.backend = std::string(rhi::to_string(active_backend_));
        cap.gpu_name = std::string(ctx_.device_properties().deviceName);
        cap.width = config_.width;
        cap.height = config_.height;
        cap.render_width = render_width_;
        cap.render_height = render_height_;
        cap.pipeline_hitch = pipeline_hitch_stats();
        {
            const UpscalerStats& ust = upscaler_manager_.stats();
            cap.upscaler.enabled = config_.enable_upscaling;
            cap.upscaler.active = upscale_active && ust.active;
            cap.upscaler.requested_backend = config_.enable_upscaling
                ? std::string(upscaler_backend_name(config_.upscaler_backend))
                : std::string("off");
            cap.upscaler.active_backend = upscale_active
                ? (ust.fallback_active ? std::string("NativeTSR") : ust.active_backend_name)
                : std::string("none");
            cap.upscaler.quality = std::string(upscaler_quality_name(config_.upscaler_quality));
            cap.upscaler.render_width = render_width_;
            cap.upscaler.render_height = render_height_;
            cap.upscaler.display_width = config_.width;
            cap.upscaler.display_height = config_.height;
            cap.upscaler.dispatch_failures = ust.dispatch_failures;
            cap.upscaler.consecutive_failures = ust.consecutive_failures;
            cap.upscaler.recovery_fallbacks = ust.recovery_fallbacks;
            cap.upscaler.history_resets = ust.history_resets;
            cap.upscaler.circuit_breaker_threshold = ust.circuit_breaker_threshold;
            cap.upscaler.fallback_active = ust.fallback_active;
            cap.upscaler.circuit_breaker_tripped = ust.circuit_breaker_tripped;
            cap.upscaler.last_error_code = ust.last_error_code;
            cap.upscaler.last_error_message = ust.last_error_message;
            cap.upscaler.fallback_reason = ust.fallback_reason;
        }

        fr.graph.inspect_capture(cap, frame_debug_opts_.include_culled_passes, false);

        // Compute exact submitted triangle counts from cpu_instances_ + custom/transparent draws
        uint64_t opaque_tris = 0ULL;
        uint64_t shadow_tris = 0ULL;
        for (uint32_t i = 0u; i < opaque_count && i < cpu_instances_.size(); ++i) {
            const uint32_t mid = cpu_instances_[i].mesh_id;
            if (mid < cpu_mesh_descs_.size()) {
                const uint64_t tris = static_cast<uint64_t>(cpu_mesh_descs_[mid].index_count / 3u);
                opaque_tris += tris;
                if ((cpu_instances_[i].flags & 2u) != 0u) {
                    shadow_tris += tris;
                }
            }
        }
        uint64_t custom_opaque_tris = 0ULL;
        uint32_t distinct_custom_pipes = 0u;
        {
            std::unordered_set<uint64_t> seen_custom;
            for (const DirectDrawItem& item : fr.submitted_custom_opaque_draws) {
                custom_opaque_tris += static_cast<uint64_t>(item.index_count / 3u);
                if (seen_custom.insert(item.custom_material_id).second) {
                    ++distinct_custom_pipes;
                }
            }
        }
        uint64_t transparent_tris = 0ULL;
        for (const DirectDrawItem& item : fr.submitted_transparent_draws) {
            transparent_tris += static_cast<uint64_t>(item.index_count / 3u);
        }

        const uint32_t terrain_chunks = terrain_renderer_.is_initialized()
            ? terrain_renderer_.gpu_stats().active_chunks : 0u;
        const uint64_t terrain_tris = terrain_renderer_.is_initialized()
            ? static_cast<uint64_t>(terrain_renderer_.gpu_stats().total_triangles) : 0ULL;
        const uint32_t foliage_insts = foliage_renderer_.is_initialized()
            ? foliage_renderer_.gpu_stats().total_instances : 0u;
        const uint32_t particles_alive = particle_renderer_.is_initialized()
            ? particle_renderer_.gpu_stats().gpu_particles_alive : 0u;

        // Merge observer barriers, CPU submit times, and per-pass draw/dispatch/bind counts
        for (core::FrameDebugPass& p : cap.passes) {
            if (!p.culled && p.pass_index < rg_observer.passes.size()) {
                p.barriers = std::move(rg_observer.passes[p.pass_index].barriers);
                p.cpu_submit_ms = rg_observer.passes[p.pass_index].cpu_submit_ms;
            }
            if (p.culled) continue;

            if (p.name == "Cull") {
                if (opaque_count > 0u) {
                    p.pipeline_binds = 1u;
                    p.instances = opaque_count;
                    if (config_.enable_meshlets && meshlet_cull_pipeline_ != VK_NULL_HANDLE) {
                        p.meshlet_dispatches = (opaque_count + 63u) / 64u;
                    } else {
                        p.compute_dispatches = (opaque_count + 63u) / 64u;
                    }
                }
                if (foliage_insts > 0u) {
                    p.compute_dispatches += (foliage_insts + 63u) / 64u;
                    p.pipeline_binds += 1u;
                }
            } else if (p.name == "Shadow") {
                p.draw_calls = static_cast<uint32_t>(fr.submitted_shadow_draws.size()) +
                               (opaque_count > 0u ? 1u : 0u) + (terrain_chunks > 0u ? 1u : 0u);
                p.triangles = shadow_tris;
                p.instances = opaque_count;
                p.pipeline_binds = (opaque_count > 0u ? 1u : 0u) + (terrain_chunks > 0u ? 1u : 0u);
            } else if (p.name == "CsmShadow" || p.name == "CSM") {
                p.draw_calls = fr.submitted_csm_active ? kMaxCascades : 0u;
                p.triangles = fr.submitted_csm_active ? (shadow_tris * kMaxCascades) : 0ULL;
                p.instances = opaque_count;
                p.pipeline_binds = fr.submitted_csm_active ? 1u : 0u;
            } else if (p.name == "LocalShadowAtlas") {
                const uint32_t nslots = static_cast<uint32_t>(fr.submitted_local_shadows.size());
                p.draw_calls = nslots;
                p.triangles = shadow_tris * nslots;
                p.instances = opaque_count;
                p.pipeline_binds = nslots > 0u ? 1u : 0u;
            } else if (p.name == "PBR") {
                p.draw_calls = (opaque_count > 0u ? opaque_count : 0u) +
                               static_cast<uint32_t>(fr.submitted_custom_opaque_draws.size()) +
                               terrain_chunks + (foliage_insts > 0u ? 1u : 0u);
                p.triangles = opaque_tris + custom_opaque_tris + terrain_tris;
                p.instances = opaque_count + static_cast<uint32_t>(fr.submitted_custom_opaque_draws.size());
                p.pipeline_binds = (opaque_count > 0u ? 1u : 0u) + distinct_custom_pipes +
                                   (terrain_chunks > 0u ? 1u : 0u) + (foliage_insts > 0u ? 1u : 0u);
            } else if (p.name == "Transparent") {
                p.draw_calls = static_cast<uint32_t>(fr.submitted_transparent_draws.size());
                p.triangles = transparent_tris;
                p.instances = p.draw_calls;
                p.pipeline_binds = p.draw_calls > 0u ? 1u : 0u;
            } else if (p.name.starts_with("VGeoCull")) {
                p.compute_dispatches = std::max<uint32_t>(1u, static_cast<uint32_t>(cpu_vgeo_submitted_.size()));
                p.pipeline_binds = 1u;
            } else if (p.name.starts_with("VGeoDraw")) {
                const uint32_t vgeo_n = static_cast<uint32_t>(cpu_vgeo_submitted_.size());
                p.meshlet_dispatches = vgeo_n;
                p.draw_calls = vgeo_n;
                p.instances = vgeo_n;
                p.pipeline_binds = vgeo_n > 0u ? 1u : 0u;
            } else if (p.name == "Particles") {
                p.draw_calls = particles_alive > 0u ? 1u : 0u;
                p.triangles = static_cast<uint64_t>(particles_alive) * 2ULL;
                p.instances = particles_alive;
                p.pipeline_binds = particles_alive > 0u ? 1u : 0u;
            } else if (p.stage == "Compute") {
                p.compute_dispatches = 1u;
                p.pipeline_binds = 1u;
            } else if (p.stage == "RayTracing") {
                p.compute_dispatches = 1u;
                p.pipeline_binds = 1u;
            }
        }

        pending_capture_had_overlays_ = !overlay_callbacks_.empty() || has_queued_debug_lines;
        if (pending_capture_had_overlays_) {
            core::FrameDebugPass ovp{};
            ovp.pass_index = static_cast<uint32_t>(cap.passes.size());
            ovp.declaration_index = ovp.pass_index;
            ovp.name = "OverlayUI";
            ovp.stage = "Graphics";
            if (!cap.passes.empty()) {
                ovp.depends_on.push_back(static_cast<uint32_t>(cap.passes.size() - 1u));
            }
            ovp.reads = {"LDR", "Depth"};
            ovp.writes = {"LDR"};
            ovp.draw_calls = static_cast<uint32_t>(overlay_callbacks_.size()) + (has_queued_debug_lines ? 1u : 0u);
            ovp.pipeline_binds = ovp.draw_calls;
            ovp.barriers.push_back(core::FrameDebugBarrier{
                "LDR", true, "GENERAL", "COLOR_ATTACHMENT",
                "COMPUTE_SHADER", "COLOR_ATTACHMENT_OUT",
                "STORAGE_WRITE", "COLOR_READ|COLOR_WRITE"
            });
            cap.passes.push_back(std::move(ovp));
        }

        cap.recompute_totals();
        pending_frame_debug_capture_ = std::move(cap);
        has_pending_frame_debug_capture_ = true;
    }

    return last_stats_;
}

Status Renderer::flush_and_readback_stats(FrameStats& out_stats) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (alt_backend_) {
        const rhi::ShaderCacheStats scs = rhi::global_shader_cache().stats();
        last_stats_.pipeline_cache_warm = false;
        last_stats_.pipeline_cache_bytes = 0u;
        last_stats_.shader_cache_hits = scs.hits;
        last_stats_.shader_cache_misses = scs.misses;
        out_stats = last_stats_;
        return {};
    }
    if (frame_index_ == 0) {
        out_stats = FrameStats{};
        return {};
    }

    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();
    const uint32_t older_slot = (last_submitted_slot_ + 1u) % kMaxFramesInFlight;
    FrameResources& older_fr = frames_[older_slot];
    FrameResources& latest_fr = frames_[last_submitted_slot_];

    if (older_fr.query_submitted && !older_fr.timestamps_read_back) {
        if (const VkResult r = vk.wait_for_fences(dev, 1, &older_fr.in_flight_fence, VK_TRUE, UINT64_MAX);
            r != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkWaitForFences failed"));
        }
        readback_slot_timestamps(older_fr, true);
    }
    if (const VkResult r = vk.wait_for_fences(dev, 1, &latest_fr.in_flight_fence, VK_TRUE, UINT64_MAX);
        r != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "vkWaitForFences failed"));
    }

    // Both in-flight fences have now completed — drain any deferred GPU evictions immediately.
    if (pending_deferred_eviction_count() > 0u) {
        (void)flush_deferred_evictions(true);
    }

    if (latest_fr.query_submitted) {
        readback_slot_timestamps(latest_fr, true);
        last_stats_.total_instances = latest_fr.submitted_instances;
    }
    if (particle_renderer_.is_initialized()) {
        // After waiting on both in-flight fences, drain the earlier in-flight slot first so no
        // frame's sub-emit count is lost, then read back the latest submitted slot.
        particle_renderer_.readback_slot_stats(older_slot);
        particle_renderer_.readback_slot_stats(last_submitted_slot_);
    }
    if (foliage_renderer_.is_initialized()) {
        foliage_renderer_.readback_slot_stats(last_submitted_slot_);
    }
    if (vgeo_renderer_.is_initialized()) {
        vgeo_renderer_.readback_slot_stats(last_submitted_slot_);
        const VGeoGpuStats& vs = vgeo_renderer_.gpu_stats();
        last_stats_.vgeo_visible_clusters = vs.drawn_clusters;
        last_stats_.vgeo_culled_clusters = vs.hiz_occluded_clusters;
        last_stats_.vgeo_mesh_shader_active = vs.using_mesh_shaders;
    }
    if (vt_renderer_.is_initialized()) {
        vt_renderer_.readback_slot_feedback_stats(last_submitted_slot_);
        const VtGpuStats& vts = vt_renderer_.gpu_stats();
        last_stats_.vt_resident_tiles = vts.resident_tiles;
        last_stats_.vt_streamed_tiles = vts.streamed_tiles_last_frame;
        last_stats_.vt_evicted_tiles = vts.evicted_tiles_last_frame;
    }
    const bool nextgen_pbr_ready = uses_nextgen_pbr() && pbr_nextgen_pipeline_ != VK_NULL_HANDLE;
    if (nextgen_pbr_ready && rt_renderer_.is_initialized() && config_.enable_ray_tracing) {
        const RtGpuStats& rts = rt_renderer_.gpu_stats();
        last_stats_.rt_active = rts.active;
        last_stats_.rt_blas_count = rts.blas_count;
        last_stats_.rt_tlas_instances = rts.tlas_instances;
    } else {
        last_stats_.rt_active = false;
        last_stats_.rt_blas_count = 0u;
        last_stats_.rt_tlas_instances = 0u;
    }
    if (nextgen_pbr_ready && upscaler_manager_.is_initialized() && config_.enable_upscaling) {
        const UpscalerStats& ust = upscaler_manager_.stats();
        last_stats_.upscale_active = ust.active;
        last_stats_.render_width = render_width_;
        last_stats_.render_height = render_height_;
        last_stats_.active_upscaler = ust.fallback_active ? UpscalerBackend::NativeTsr : ust.active_backend;
    } else {
        last_stats_.upscale_active = false;
        last_stats_.render_width = render_width_;
        last_stats_.render_height = render_height_;
        last_stats_.active_upscaler = UpscalerBackend::NativeTsr;
    }

    if (atmosphere_renderer_.is_initialized() &&
        (config_.enable_atmosphere || config_.enable_volumetric_clouds)) {
        const AtmosphereGpuStats& ast = atmosphere_renderer_.gpu_stats();
        last_stats_.atmosphere_active = ast.atmosphere_active;
        last_stats_.volumetric_clouds_active = ast.clouds_active;
    } else {
        last_stats_.atmosphere_active = false;
        last_stats_.volumetric_clouds_active = false;
    }

    {
        ctx_.refresh_pipeline_cache_live_bytes();
        const rhi::PipelineCacheStats& pcs = ctx_.pipeline_cache_stats();
        const rhi::ShaderCacheStats scs = rhi::global_shader_cache().stats();
        last_stats_.pipeline_cache_warm = pcs.warm_loaded;
        last_stats_.pipeline_cache_bytes = std::max(pcs.loaded_bytes, pcs.live_bytes);
        last_stats_.shader_cache_hits = scs.hits;
        last_stats_.shader_cache_misses = scs.misses;
    }

    out_stats = last_stats_;
    if (ctx_.validation_required()) {
        if (auto vst = ctx_.check_validation_errors(); !vst) {
            return vst;
        }
    }
    return {};
}

Status Renderer::readback_ldr_rgba8(std::vector<uint8_t>& out_rgba8,
                                    uint32_t& out_width,
                                    uint32_t& out_height) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (alt_backend_) {
        return alt_backend_->readback_rgba8(out_rgba8, out_width, out_height);
    }
    if (!ldr_img_.is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer LDR image not valid"));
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

    out_width = w;
    out_height = h;
    out_rgba8.resize(static_cast<size_t>(byte_size));
    std::memcpy(out_rgba8.data(), staging.alloc.mapped, static_cast<size_t>(byte_size));
    ctx_.destroy_buffer(staging);
    return {};
}

Status Renderer::readback_hdr_rgba32f(std::vector<float>& out_rgba32f,
                                      uint32_t& out_width,
                                      uint32_t& out_height) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (alt_backend_) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "Raw HDR float readback is only supported on the Vulkan backend"));
    }
    if (!hdr_img_.is_valid() || hdr_img_.width == 0u || hdr_img_.height == 0u ||
        hdr_state_.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Renderer HDR image is not valid or has not been rendered"));
    }
    if (hdr_img_.format != VK_FORMAT_R16G16B16A16_SFLOAT) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "Renderer HDR image format is not VK_FORMAT_R16G16B16A16_SFLOAT"));
    }

    const auto& vk = ctx_.vk();
    vk.device_wait_idle(ctx_.device());

    const uint32_t w = hdr_img_.width;
    const uint32_t h = hdr_img_.height;
    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(w) * h * 8ULL; // RGBA16F

    auto staging_res = ctx_.create_buffer(
        byte_size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        core::GpuMemoryCategory::Staging);
    if (!staging_res) return std::unexpected(staging_res.error());
    rhi::GpuBuffer staging = *staging_res;
    if (!staging.alloc.mapped) {
        ctx_.destroy_buffer(staging);
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "Failed mapping staging buffer for HDR float readback"));
    }

    const VkImageLayout prev_layout = hdr_state_.layout;
    const VkPipelineStageFlags2 prev_stage = hdr_state_.stage;
    const VkAccessFlags2 prev_access = hdr_state_.access;
    const bool restore_layout =
        (prev_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
         prev_layout != VK_IMAGE_LAYOUT_UNDEFINED);

    Status st = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        if (prev_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier2 imb{};
            imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            imb.srcStageMask = prev_stage == 0ULL ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : prev_stage;
            imb.srcAccessMask = prev_stage == 0ULL ? 0ULL : prev_access;
            imb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            imb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            imb.oldLayout = prev_layout;
            imb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.image = hdr_img_.image;
            imb.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers = &imb;
            vk.cmd_pipeline_barrier2(cmd, &dep);
        }

        VkBufferImageCopy region{};
        region.imageSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        region.imageExtent = VkExtent3D{w, h, 1u};
        vk.cmd_copy_image_to_buffer(cmd, hdr_img_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    staging.buffer, 1u, &region);

        if (restore_layout) {
            VkImageMemoryBarrier2 post{};
            post.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            post.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            post.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            post.dstStageMask = prev_stage == 0ULL ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : prev_stage;
            post.dstAccessMask = prev_stage == 0ULL ? 0ULL : prev_access;
            post.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            post.newLayout = prev_layout;
            post.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post.image = hdr_img_.image;
            post.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers = &post;
            vk.cmd_pipeline_barrier2(cmd, &dep);
        }
    });

    if (!st) {
        ctx_.destroy_buffer(staging);
        return st;
    }

    if (restore_layout) {
        hdr_state_ = RenderGraph::RGImageState{
            prev_layout,
            prev_stage == 0ULL ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : prev_stage,
            prev_stage == 0ULL ? 0ULL : prev_access
        };
    } else {
        hdr_state_ = RenderGraph::RGImageState{
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT
        };
    }
    hdr_img_.layout = hdr_state_.layout;

    const auto decode_f16 = [](uint16_t raw) noexcept -> float {
        const uint32_t sign = static_cast<uint32_t>(raw >> 15u) << 31u;
        const uint32_t exp = (raw >> 10u) & 0x1Fu;
        uint32_t mant = raw & 0x3FFu;
        if (exp == 0u) {
            if (mant == 0u) {
                return std::bit_cast<float>(sign);
            }
            uint32_t f32_exp = 113u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1u;
                --f32_exp;
            }
            mant &= ~0x400u;
            return std::bit_cast<float>(sign | (f32_exp << 23u) | (mant << 13u));
        }
        if (exp == 31u) {
            return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13u));
        }
        return std::bit_cast<float>(sign | ((exp + 112u) << 23u) | (mant << 13u));
    };

    const size_t total_samples = static_cast<size_t>(w) * h * 4u;
    out_rgba32f.resize(total_samples);
    const auto* hptr = static_cast<const uint16_t*>(staging.alloc.mapped);
    for (size_t idx = 0u; idx < total_samples; ++idx) {
        out_rgba32f[idx] = decode_f16(hptr[idx]);
    }
    out_width = w;
    out_height = h;
    ctx_.destroy_buffer(staging);
    return {};
}

Status Renderer::readback_velocity_rg32f(std::vector<float>& out_rg32f,
                                         uint32_t& out_width,
                                         uint32_t& out_height) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (alt_backend_) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "Velocity buffer readback is only supported on the Vulkan backend"));
    }
    if (!velocity_img_.is_valid() || velocity_img_.width == 0u || velocity_img_.height == 0u ||
        velocity_state_.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Renderer velocity image is not valid or NextGen PBR was not rendered"));
    }
    if (velocity_img_.format != VK_FORMAT_R16G16_SFLOAT) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "Renderer velocity image format is not VK_FORMAT_R16G16_SFLOAT"));
    }

    const auto& vk = ctx_.vk();
    vk.device_wait_idle(ctx_.device());

    const uint32_t w = velocity_img_.width;
    const uint32_t h = velocity_img_.height;
    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(w) * h * 4ULL; // RG16F = 4 bytes/pixel

    auto staging_res = ctx_.create_buffer(
        byte_size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        core::GpuMemoryCategory::Staging);
    if (!staging_res) return std::unexpected(staging_res.error());
    rhi::GpuBuffer staging = *staging_res;
    if (!staging.alloc.mapped) {
        ctx_.destroy_buffer(staging);
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "Failed mapping staging buffer for velocity readback"));
    }

    const VkImageLayout prev_layout = velocity_state_.layout;
    const VkPipelineStageFlags2 prev_stage = velocity_state_.stage;
    const VkAccessFlags2 prev_access = velocity_state_.access;
    const bool restore_layout =
        (prev_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
         prev_layout != VK_IMAGE_LAYOUT_UNDEFINED);

    Status st = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        if (prev_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier2 imb{};
            imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            imb.srcStageMask = prev_stage == 0ULL ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : prev_stage;
            imb.srcAccessMask = prev_stage == 0ULL ? 0ULL : prev_access;
            imb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            imb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            imb.oldLayout = prev_layout;
            imb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.image = velocity_img_.image;
            imb.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers = &imb;
            vk.cmd_pipeline_barrier2(cmd, &dep);
        }

        VkBufferImageCopy region{};
        region.imageSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        region.imageExtent = VkExtent3D{w, h, 1u};
        vk.cmd_copy_image_to_buffer(cmd, velocity_img_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    staging.buffer, 1u, &region);

        if (restore_layout) {
            VkImageMemoryBarrier2 post{};
            post.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            post.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            post.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            post.dstStageMask = prev_stage == 0ULL ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : prev_stage;
            post.dstAccessMask = prev_stage == 0ULL ? 0ULL : prev_access;
            post.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            post.newLayout = prev_layout;
            post.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post.image = velocity_img_.image;
            post.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers = &post;
            vk.cmd_pipeline_barrier2(cmd, &dep);
        }
    });

    if (!st) {
        ctx_.destroy_buffer(staging);
        return st;
    }

    if (restore_layout) {
        velocity_state_ = RenderGraph::RGImageState{
            prev_layout,
            prev_stage == 0ULL ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : prev_stage,
            prev_stage == 0ULL ? 0ULL : prev_access
        };
    } else {
        velocity_state_ = RenderGraph::RGImageState{
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT
        };
    }
    velocity_img_.layout = velocity_state_.layout;

    const auto decode_f16 = [](uint16_t raw) noexcept -> float {
        const uint32_t sign = static_cast<uint32_t>(raw >> 15u) << 31u;
        const uint32_t exp = (raw >> 10u) & 0x1Fu;
        uint32_t mant = raw & 0x3FFu;
        if (exp == 0u) {
            if (mant == 0u) {
                return std::bit_cast<float>(sign);
            }
            uint32_t f32_exp = 113u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1u;
                --f32_exp;
            }
            mant &= 0x3FFu;
            return std::bit_cast<float>(sign | (f32_exp << 23u) | (mant << 13u));
        }
        if (exp == 31u) {
            return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13u));
        }
        return std::bit_cast<float>(sign | ((exp + 112u) << 23u) | (mant << 13u));
    };

    const size_t total_samples = static_cast<size_t>(w) * h * 2u;
    out_rg32f.resize(total_samples);
    const auto* hptr = static_cast<const uint16_t*>(staging.alloc.mapped);
    for (size_t idx = 0u; idx < total_samples; ++idx) {
        out_rg32f[idx] = decode_f16(hptr[idx]);
    }
    out_width = w;
    out_height = h;
    ctx_.destroy_buffer(staging);
    return {};
}

void Renderer::notify_world_origin_rebased(Vec3 local_shift) noexcept {
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }
    world_origin_.origin_world_m -= WorldCoord3(local_shift);
    if (!prev_frame_was_camera_relative_) {
        for (PrevEntityModelSlot& pslot : prev_entity_model_slots_) {
            if (pslot.last_seen_frame != 0u) {
                pslot.model_rows[3] += local_shift.x;
                pslot.model_rows[7] += local_shift.y;
                pslot.model_rows[11] += local_shift.z;
            }
        }
        prev_cam_pos_ += local_shift;
        if (has_prev_frame_) {
            prev_view_proj_ = prev_proj_ * Mat4::look_at(prev_cam_pos_, prev_cam_pos_ + prev_cam_fwd_, prev_cam_up_);
        }
    }
}

void Renderer::notify_world_origin_rebased(const WorldOriginRebaseEvent& ev) noexcept {
    const Vec3 local_shift = ev.local_shift;
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    world_origin_.origin_world_m = ev.new_origin_world_m;
    world_origin_.sector_x = ev.new_sector.x;
    world_origin_.sector_y = ev.new_sector.y;
    world_origin_.sector_z = ev.new_sector.z;
    world_origin_.rebase_count = ev.rebase_count;
    world_origin_.rebase_delta_world_m += ev.delta_world_m;
    world_origin_.last_rebase_delta_world_m = ev.delta_world_m;
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }
    if (!prev_frame_was_camera_relative_) {
        for (PrevEntityModelSlot& pslot : prev_entity_model_slots_) {
            if (pslot.last_seen_frame != 0u) {
                pslot.model_rows[3] += local_shift.x;
                pslot.model_rows[7] += local_shift.y;
                pslot.model_rows[11] += local_shift.z;
            }
        }
        prev_cam_pos_ += local_shift;
        if (has_prev_frame_) {
            prev_view_proj_ = prev_proj_ * Mat4::look_at(prev_cam_pos_, prev_cam_pos_ + prev_cam_fwd_, prev_cam_up_);
        }
    }
}

Status Renderer::dump_ppm(const std::filesystem::path& out_path) {
    if (alt_backend_) {
        return alt_backend_->dump_ppm(out_path);
    }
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
    if (alt_backend_) {
        rhi::VramStats vs{};
        const uint64_t bytes = alt_backend_->allocated_bytes();
        vs.tracked_used_bytes = bytes;
        vs.tracked_allocated_bytes = bytes;
        return vs;
    }
    return ctx_.allocator().query_vram_stats();
}

uint32_t Renderer::gpu_slab_count() const noexcept {
    if (alt_backend_ || !ctx_.is_initialized()) {
        return 0u;
    }
    return ctx_.allocator().slab_count();
}

double Renderer::gpu_fragmentation_pct() const noexcept {
    if (alt_backend_ || !ctx_.is_initialized()) {
        return 0.0;
    }
    return ctx_.allocator().overall_fragmentation_pct();
}

uint32_t Renderer::descriptor_pool_count() const noexcept {
    if (alt_backend_ || !initialized_) {
        return 0u;
    }
    uint32_t count = (desc_pool_ != VK_NULL_HANDLE) ? 1u : 0u;
    count += terrain_renderer_.descriptor_pool_count();
    if (particle_renderer_.is_initialized()) ++count;
    if (foliage_renderer_.is_initialized()) ++count;
    if (ddgi_renderer_.is_initialized()) ++count;
    if (vgeo_renderer_.is_initialized()) ++count;
    if (vt_renderer_.is_initialized()) ++count;
    if (rt_renderer_.is_initialized()) ++count;
    if (upscaler_manager_.is_initialized()) ++count;
    if (cloth_hair_renderer_.is_initialized()) ++count;
    if (atmosphere_renderer_.is_initialized()) ++count;
    return count;
}

Status Renderer::ensure_custom_error_fallback_pipelines() {
    if (custom_error_opaque_pipeline_ != VK_NULL_HANDLE &&
        custom_error_blend_pipeline_ != VK_NULL_HANDLE) {
        return {};
    }
    if (!initialized_ || !ctx_.is_initialized() || pbr_nextgen_pipe_layout_ == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Renderer pipelines not ready for error fallback"));
    }

    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();

    auto build_fb = [&](bool blend, VkPipeline& dst_pipe) -> Status {
        if (dst_pipe != VK_NULL_HANDLE) {
            return {};
        }
        VkShaderModule vert_mod = create_shader_module_named(
            "pbr_custom.vert.spv", shaders::pbr_custom_vert_spv, shaders::pbr_custom_vert_spv_size);
        VkShaderModule frag_mod = blend
            ? create_shader_module_named("pbr_error_fallback_blend.frag.spv",
                                         shaders::pbr_error_fallback_blend_frag_spv,
                                         shaders::pbr_error_fallback_blend_frag_spv_size)
            : create_shader_module_named("pbr_error_fallback.frag.spv",
                                         shaders::pbr_error_fallback_frag_spv,
                                         shaders::pbr_error_fallback_frag_spv_size);
        if (vert_mod == VK_NULL_HANDLE || frag_mod == VK_NULL_HANDLE) {
            if (vert_mod != VK_NULL_HANDLE) vk.destroy_shader_module(dev, vert_mod, nullptr);
            if (frag_mod != VK_NULL_HANDLE) vk.destroy_shader_module(dev, frag_mod, nullptr);
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create fallback error shader modules"));
        }

        const VkPipelineShaderStageCreateInfo stages[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag_mod, "main", nullptr},
        };
        const VkVertexInputBindingDescription vbind{0, sizeof(assets::PackedVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        const VkVertexInputAttributeDescription pbr_attrs[] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32_UINT, 12},
            {2, 0, VK_FORMAT_R32_UINT, 16},
            {3, 0, VK_FORMAT_R32_UINT, 20},
        };
        VkPipelineVertexInputStateCreateInfo visci{};
        visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        visci.vertexBindingDescriptionCount = 1;
        visci.pVertexBindingDescriptions = &vbind;
        visci.vertexAttributeDescriptionCount = 4;
        visci.pVertexAttributeDescriptions = pbr_attrs;

        VkPipelineInputAssemblyStateCreateInfo iasci{};
        iasci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        iasci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vsci{};
        vsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vsci.viewportCount = 1;
        vsci.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rsci{};
        rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rsci.polygonMode = VK_POLYGON_MODE_FILL;
        rsci.cullMode = blend ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
        rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rsci.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo msci{};
        msci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo dssci{};
        dssci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        dssci.depthTestEnable = VK_TRUE;
        dssci.depthWriteEnable = blend ? VK_FALSE : VK_TRUE;
        dssci.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendAttachmentState cbas[4]{};
        if (blend) {
            cbas[0].blendEnable = VK_FALSE;
            cbas[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                     VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            for (int i = 1; i < 3; ++i) {
                if (ctx_.has_independent_blend()) {
                    cbas[i].blendEnable = VK_TRUE;
                    cbas[i].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                    cbas[i].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                    cbas[i].colorBlendOp = VK_BLEND_OP_MAX;
                    cbas[i].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                    cbas[i].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                    cbas[i].alphaBlendOp = VK_BLEND_OP_MAX;
                    cbas[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
                } else {
                    cbas[i] = cbas[0];
                }
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                cbas[i].blendEnable = VK_FALSE;
                cbas[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            }
        }
        VkPipelineColorBlendStateCreateInfo cbsci{};
        cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbsci.attachmentCount = blend ? 3u : 4u;
        cbsci.pAttachments = cbas;

        const VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dsci{};
        dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dsci.dynamicStateCount = 2;
        dsci.pDynamicStates = dyn_states;

        const VkFormat opaque_color_fmts[4] = {
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R16G16_SFLOAT,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R8_UNORM,
        };
        const VkFormat blend_color_fmts[3] = {
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R8_UNORM,
            VK_FORMAT_R8_UNORM,
        };
        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = blend ? 3u : 4u;
        prci.pColorAttachmentFormats = blend ? blend_color_fmts : opaque_color_fmts;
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

        const VkResult r = vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &dst_pipe);
        vk.destroy_shader_module(dev, frag_mod, nullptr);
        vk.destroy_shader_module(dev, vert_mod, nullptr);
        if (r != VK_SUCCESS || dst_pipe == VK_NULL_HANDLE) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create error fallback material pipeline"));
        }
        return {};
    };

    if (auto st = build_fb(false, custom_error_opaque_pipeline_); !st) return st;
    if (auto st = build_fb(true, custom_error_blend_pipeline_); !st) return st;
    return {};
}

Status Renderer::register_custom_material_fallback(uint64_t material_id, bool alpha_blend) {
    if (alt_backend_) {
        (void)material_id;
        (void)alpha_blend;
        return {};
    }
    if (!initialized_ || !ctx_.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (material_id == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Custom material_id must be non-zero"));
    }
    const bool was_empty = custom_material_pipelines_.empty();
    if (!nextgen_targets_ready_) {
        if (ctx_.vk().device_wait_idle) {
            ctx_.vk().device_wait_idle(ctx_.device());
        }
        if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
            return st;
        }
        for (FrameResources& fr : frames_) {
            write_frame_descriptors(fr);
            fr.graph_signature = 0u;
        }
    }
    if (auto st = ensure_custom_error_fallback_pipelines(); !st) {
        return st;
    }

    VkPipeline fb_pipe = alpha_blend ? custom_error_blend_pipeline_ : custom_error_opaque_pipeline_;
    const std::span<const uint32_t> fb_words = alpha_blend
        ? std::span<const uint32_t>(shaders::pbr_error_fallback_blend_frag_spv,
                                    shaders::pbr_error_fallback_blend_frag_spv_size / sizeof(uint32_t))
        : std::span<const uint32_t>(shaders::pbr_error_fallback_frag_spv,
                                    shaders::pbr_error_fallback_frag_spv_size / sizeof(uint32_t));
    rhi::ShaderComplexityStats fb_cpx{};
    if (auto c = rhi::analyze_spirv_complexity(fb_words); c) {
        fb_cpx = *c;
    }

    auto it = custom_material_pipelines_.find(material_id);
    if (it != custom_material_pipelines_.end()) {
        if (is_owned_custom_pipeline(it->second)) {
            defer_destroy_pipeline(it->second.pipeline);
        }
        it->second.pipeline = fb_pipe;
        it->second.spv_hash = 0u;
        it->second.content_hash = 0u;
        it->second.alpha_blend = alpha_blend;
        it->second.is_fallback = true;
        it->second.is_pbr_fallback = false;
        it->second.is_compiling = false;
        it->second.complexity = fb_cpx;
        it->second.parameter_slots.clear();
    } else {
        CustomMaterialPipelineEntry e{};
        e.pipeline = fb_pipe;
        e.spv_hash = 0u;
        e.content_hash = 0u;
        e.alpha_blend = alpha_blend;
        e.is_fallback = true;
        e.is_pbr_fallback = false;
        e.is_compiling = false;
        e.complexity = fb_cpx;
        custom_material_pipelines_.emplace(material_id, std::move(e));
    }

    if (was_empty && !config_.enable_advanced_lighting) {
        for (FrameResources& fr : frames_) {
            fr.graph_signature = 0u;
        }
    }
    return {};
}

Status Renderer::register_custom_material_spv(uint64_t material_id,
                                              std::span<const uint32_t> spv_words,
                                              bool alpha_blend,
                                              std::span<const CustomMaterialParamSlot> param_slots) {
    if (alt_backend_) {
        // Custom SPIR-V Vulkan material pipelines gracefully fall back to standard PBR on non-Vulkan backends.
        (void)material_id;
        (void)spv_words;
        (void)alpha_blend;
        (void)param_slots;
        return {};
    }
    if (!initialized_ || !ctx_.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (material_id == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Custom material_id must be non-zero"));
    }
    if (spv_words.size() < 5u || spv_words[0] != 0x07230203u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid SPIR-V bytecode for custom material"));
    }
    if (pbr_nextgen_pipe_layout_ == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Next-Gen PBR pipeline layout missing"));
    }

    const auto sync_t0 = std::chrono::steady_clock::now();

    rhi::ShaderComplexityStats cpx{};
    if (auto c = rhi::analyze_spirv_complexity(spv_words); c) {
        cpx = *c;
    }

    const uint64_t spv_hash = hash_bytes(spv_words.data(), spv_words.size() * sizeof(uint32_t));
    if (auto it = custom_material_pipelines_.find(material_id); it != custom_material_pipelines_.end()) {
        if (!it->second.is_fallback && !it->second.is_pbr_fallback &&
            it->second.spv_hash == spv_hash &&
            it->second.alpha_blend == alpha_blend && it->second.pipeline != VK_NULL_HANDLE) {
            it->second.is_compiling = false;
            it->second.complexity = cpx;
            it->second.parameter_slots.assign(param_slots.begin(), param_slots.end());
            return {};
        }
    }

    (void)prewarm_queue_.cancel_material(material_id);
    pending_custom_material_sources_.erase(material_id);

    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();
    const bool was_empty = custom_material_pipelines_.empty();

    if (!nextgen_targets_ready_) {
        if (vk.device_wait_idle) {
            vk.device_wait_idle(dev);
        }
        if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
            return st;
        }
        for (FrameResources& fr : frames_) {
            write_frame_descriptors(fr);
            fr.graph_signature = 0u;
        }
    }

    VkShaderModule vert_mod = create_shader_module_named(
        "pbr_custom.vert.spv", shaders::pbr_custom_vert_spv, shaders::pbr_custom_vert_spv_size);
    if (vert_mod == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create custom material vertex shader module"));
    }
    VkShaderModule frag_mod = create_shader_module(
        spv_words.data(), spv_words.size() * sizeof(uint32_t));
    if (frag_mod == VK_NULL_HANDLE) {
        vk.destroy_shader_module(dev, vert_mod, nullptr);
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create custom material fragment shader module"));
    }

    const VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag_mod, "main", nullptr},
    };

    const VkVertexInputBindingDescription vbind{0, sizeof(assets::PackedVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription pbr_attrs[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32_UINT, 12},
        {2, 0, VK_FORMAT_R32_UINT, 16},
        {3, 0, VK_FORMAT_R32_UINT, 20},
    };
    VkPipelineVertexInputStateCreateInfo visci{};
    visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    visci.vertexBindingDescriptionCount = 1;
    visci.pVertexBindingDescriptions = &vbind;
    visci.vertexAttributeDescriptionCount = 4;
    visci.pVertexAttributeDescriptions = pbr_attrs;

    VkPipelineInputAssemblyStateCreateInfo iasci{};
    iasci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    iasci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vsci.viewportCount = 1;
    vsci.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rsci{};
    rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rsci.polygonMode = VK_POLYGON_MODE_FILL;
    rsci.cullMode = alpha_blend ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
    rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rsci.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo msci{};
    msci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo dssci{};
    dssci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    dssci.depthTestEnable = VK_TRUE;
    dssci.depthWriteEnable = alpha_blend ? VK_FALSE : VK_TRUE;
    dssci.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState cbas[4]{};
    if (alpha_blend) {
        cbas[0].blendEnable = VK_TRUE;
        cbas[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cbas[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbas[0].colorBlendOp = VK_BLEND_OP_ADD;
        cbas[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbas[0].alphaBlendOp = VK_BLEND_OP_ADD;
        cbas[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        for (int i = 1; i < 3; ++i) {
            if (ctx_.has_independent_blend()) {
                cbas[i].blendEnable = VK_TRUE;
                cbas[i].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[i].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[i].colorBlendOp = VK_BLEND_OP_MAX;
                cbas[i].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[i].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                cbas[i].alphaBlendOp = VK_BLEND_OP_MAX;
                cbas[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
            } else {
                cbas[i] = cbas[0];
            }
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            cbas[i].blendEnable = VK_FALSE;
            cbas[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                     VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        }
    }

    VkPipelineColorBlendStateCreateInfo cbsci{};
    cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbsci.attachmentCount = alpha_blend ? 3u : 4u;
    cbsci.pAttachments = cbas;

    const VkDynamicState dyn_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };
    VkPipelineDynamicStateCreateInfo dsci{};
    dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsci.dynamicStateCount = 2;
    dsci.pDynamicStates = dyn_states;

    const VkFormat opaque_color_fmts[4] = {
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R16G16_SFLOAT,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R8_UNORM,
    };
    const VkFormat blend_color_fmts[3] = {
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R8_UNORM,
        VK_FORMAT_R8_UNORM,
    };
    VkPipelineRenderingCreateInfo prci{};
    prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount = alpha_blend ? 3u : 4u;
    prci.pColorAttachmentFormats = alpha_blend ? blend_color_fmts : opaque_color_fmts;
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

    VkPipeline new_pipe = VK_NULL_HANDLE;
    const VkResult res = vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1, &gpci, nullptr, &new_pipe);
    vk.destroy_shader_module(dev, frag_mod, nullptr);
    vk.destroy_shader_module(dev, vert_mod, nullptr);
    if (res != VK_SUCCESS || new_pipe == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create custom material graphics pipeline"));
    }
    ctx_.refresh_pipeline_cache_live_bytes();

    const auto sync_t1 = std::chrono::steady_clock::now();
    const double sync_compile_ms =
        std::chrono::duration<double, std::milli>(sync_t1 - sync_t0).count();
    hitch_tracker_.record_main_thread_compile(sync_compile_ms, frame_index_ > 0ULL);

    auto it = custom_material_pipelines_.find(material_id);
    if (it != custom_material_pipelines_.end()) {
        if (is_owned_custom_pipeline(it->second)) {
            defer_destroy_pipeline(it->second.pipeline);
        }
        it->second.pipeline = new_pipe;
        it->second.spv_hash = spv_hash;
        it->second.content_hash = spv_hash;
        it->second.alpha_blend = alpha_blend;
        it->second.is_fallback = false;
        it->second.is_pbr_fallback = false;
        it->second.is_compiling = false;
        it->second.complexity = cpx;
        it->second.parameter_slots.assign(param_slots.begin(), param_slots.end());
    } else {
        CustomMaterialPipelineEntry entry{};
        entry.pipeline = new_pipe;
        entry.spv_hash = spv_hash;
        entry.content_hash = spv_hash;
        entry.alpha_blend = alpha_blend;
        entry.is_fallback = false;
        entry.is_pbr_fallback = false;
        entry.is_compiling = false;
        entry.complexity = cpx;
        entry.parameter_slots.assign(param_slots.begin(), param_slots.end());
        custom_material_pipelines_.emplace(material_id, std::move(entry));
    }

    if (was_empty && !config_.enable_advanced_lighting) {
        for (FrameResources& fr : frames_) {
            fr.graph_signature = 0u;
        }
    }
    if (ctx_.validation_required()) {
        if (auto vst = ctx_.check_validation_errors(); !vst) {
            return vst;
        }
    }
    return {};
}

void Renderer::defer_destroy_pipeline(VkPipeline pipe) noexcept {
    if (pipe == VK_NULL_HANDLE) {
        return;
    }
    if (pipe == pbr_nextgen_pipeline_ ||
        pipe == pbr_custom_debug_pipeline_ ||
        pipe == pbr_transparent_pipeline_ ||
        pipe == custom_error_opaque_pipeline_ ||
        pipe == custom_error_blend_pipeline_) {
        return;
    }
    deferred_pipeline_evictions_.push_back(DeferredPipelineEviction{
        pipe,
        frame_index_ + static_cast<uint64_t>(kMaxFramesInFlight)
    });
}

void Renderer::init_prewarm_subsystem() {
    prewarm_queue_.shutdown();
    pending_custom_material_sources_.clear();
    cached_custom_vert_spv_.clear();
    core_cache_hits_ = 0ULL;
    core_cache_misses_ = 0ULL;
    core_cache_invalidations_ = 0ULL;
    core_cache_quarantined_ = 0ULL;
    fallback_draws_while_compiling_ = 0ULL;
    promoted_pipelines_ = 0ULL;
    deferred_pipelines_destroyed_ = 0ULL;

    hitch_tracker_.set_hitch_threshold_ms(config_.hitch_threshold_ms);
    hitch_tracker_.reset();

    // Cache pbr_custom.vert.spv bytes ONCE on the main thread so background workers never
    // access resolved_shader_dir_ or mutate external_shaders_loaded_.
    if (!resolved_shader_dir_.empty()) {
        const std::filesystem::path candidate = resolved_shader_dir_ / "pbr_custom.vert.spv";
        std::error_code ec;
        if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
            if (auto loaded = rhi::load_spirv_binary(candidate); loaded.has_value()) {
                cached_custom_vert_spv_ = std::move(*loaded);
            }
        }
    }
    if (cached_custom_vert_spv_.empty()) {
        const size_t word_count = shaders::pbr_custom_vert_spv_size / sizeof(uint32_t);
        cached_custom_vert_spv_.assign(shaders::pbr_custom_vert_spv,
                                       shaders::pbr_custom_vert_spv + word_count);
    }

    const std::filesystem::path base_cache_dir = config_.enable_pipeline_cache
        ? (!config_.pipeline_cache_dir.empty() ? config_.pipeline_cache_dir : rhi::resolve_default_cache_dir())
        : std::filesystem::path{};

    rhi::PersistentPrewarmCacheConfig pcfg{};
    pcfg.enable_disk_persistence = config_.enable_pipeline_cache && !base_cache_dir.empty();
    pcfg.cache_dir = pcfg.enable_disk_persistence ? (base_cache_dir / "prewarm") : std::filesystem::path{};
    pcfg.quarantine_corrupt_entries = true;
    prewarm_cache_.clear(false);
    prewarm_cache_.reset_stats();
    prewarm_cache_.configure(std::move(pcfg));

    if (config_.enable_pipeline_cache) {
        const rhi::PipelineCacheStats& pcs = ctx_.pipeline_cache_stats();
        if (pcs.warm_loaded) {
            core_cache_hits_ = 1ULL;
        } else {
            core_cache_misses_ = 1ULL;
        }
        if (pcs.corrupt_or_mismatched_rebuilt) {
            core_cache_invalidations_ = 1ULL;
        }
        core_cache_quarantined_ = pcs.quarantined_files;
    }

    if (config_.enable_async_pipeline_prewarm) {
        rhi::PipelinePrewarmQueueConfig qcfg{};
        qcfg.worker_threads = std::clamp(config_.prewarm_worker_threads, 1u, 4u);
        qcfg.max_queued_jobs = 512u;
        prewarm_queue_.start(qcfg);
    }
}

void Renderer::dispatch_encountered_material_sources(const ecs::World& world) {
    if (pending_custom_material_sources_.empty() || alt_backend_ || !ctx_.is_initialized()) {
        return;
    }

    std::vector<uint64_t> encountered_ids;
    world.each<ecs::MaterialComponent>(
        [&](ecs::Entity, const ecs::MaterialComponent& mc) {
            if (mc.custom_material_id == 0ULL) {
                return;
            }
            if (pending_custom_material_sources_.contains(mc.custom_material_id)) {
                if (std::find(encountered_ids.begin(), encountered_ids.end(), mc.custom_material_id) ==
                    encountered_ids.end()) {
                    encountered_ids.push_back(mc.custom_material_id);
                }
            }
        });

    for (uint64_t mid : encountered_ids) {
        auto it = pending_custom_material_sources_.find(mid);
        if (it == pending_custom_material_sources_.end()) {
            continue;
        }
        CustomMaterialSourceDesc desc = std::move(it->second);
        pending_custom_material_sources_.erase(it);
        (void)submit_custom_material_async(std::move(desc), rhi::PrewarmPriority::High);
    }
}

Status Renderer::register_custom_material_source(CustomMaterialSourceDesc desc) {
    if (desc.material_id == 0ULL) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Custom material_id must be non-zero"));
    }
    if (desc.spv_words.empty() && !desc.spv_compiler_fn) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "CustomMaterialSourceDesc requires either spv_words or spv_compiler_fn"));
    }
    if (desc.content_hash == 0ULL && !desc.spv_words.empty()) {
        desc.content_hash = hash_bytes(desc.spv_words.data(), desc.spv_words.size() * sizeof(uint32_t));
    }
    if (desc.material_graph_hash == 0ULL) {
        desc.material_graph_hash = desc.material_id;
    }
    const uint64_t mid = desc.material_id;
    pending_custom_material_sources_.insert_or_assign(mid, std::move(desc));
    return {};
}

Result<rhi::PrewarmSubmitResult> Renderer::submit_custom_material_async(
    CustomMaterialSourceDesc desc,
    rhi::PrewarmPriority priority) {
    if (alt_backend_) {
        rhi::PrewarmSubmitResult noop{};
        noop.accepted = true;
        return noop;
    }
    if (!initialized_ || !ctx_.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (desc.material_id == 0ULL) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Custom material_id must be non-zero"));
    }
    if (desc.spv_words.empty() && !desc.spv_compiler_fn) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "CustomMaterialSourceDesc requires either spv_words or spv_compiler_fn"));
    }
    if (pbr_nextgen_pipe_layout_ == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Next-Gen PBR pipeline layout missing"));
    }

    if (desc.content_hash == 0ULL && !desc.spv_words.empty()) {
        desc.content_hash = hash_bytes(desc.spv_words.data(), desc.spv_words.size() * sizeof(uint32_t));
    }
    if (desc.material_graph_hash == 0ULL) {
        desc.material_graph_hash = desc.material_id;
    }

    // Fast-path dedup: already compiled with identical content hash and blend state.
    if (auto it = custom_material_pipelines_.find(desc.material_id); it != custom_material_pipelines_.end()) {
        if (is_owned_custom_pipeline(it->second) &&
            !it->second.is_compiling &&
            it->second.content_hash == desc.content_hash &&
            it->second.alpha_blend == desc.alpha_blend) {
            it->second.parameter_slots = desc.parameter_slots;
            rhi::PrewarmSubmitResult dedup{};
            dedup.accepted = true;
            dedup.deduplicated = true;
            dedup.material_generation = it->second.generation;
            return dedup;
        }
    }

    // Ensure NextGen targets exist if this is a baseline-PBR renderer receiving its very first custom material.
    const bool was_empty = custom_material_pipelines_.empty();
    if (!nextgen_targets_ready_) {
        if (ctx_.vk().device_wait_idle) {
            ctx_.vk().device_wait_idle(ctx_.device());
        }
        if (auto st = ensure_nextgen_targets(render_width_, render_height_); !st) {
            return std::unexpected(st.error());
        }
        for (FrameResources& fr : frames_) {
            write_frame_descriptors(fr);
            fr.graph_signature = 0u;
        }
    }

    if (!prewarm_queue_.is_running()) {
        rhi::PipelinePrewarmQueueConfig qcfg{};
        qcfg.worker_threads = std::clamp(config_.prewarm_worker_threads, 1u, 4u);
        qcfg.max_queued_jobs = 512u;
        prewarm_queue_.start(qcfg);
    }

    const uint64_t pstate_hash = rhi::compute_pipeline_state_hash(
        desc.alpha_blend,
        bindless_textures_active(),
        true,
        desc.alpha_blend ? 3u : 4u);
    const rhi::PrewarmCacheKey cache_key = rhi::make_prewarm_cache_key(
        desc.content_hash,
        desc.material_graph_hash,
        pstate_hash,
        ctx_.pipeline_cache_device_key());

    uint64_t dedup_h = kFnv1a64OffsetBasis;
    dedup_h = hash_combine(dedup_h, desc.content_hash);
    dedup_h = hash_combine(dedup_h, desc.material_graph_hash);
    dedup_h = hash_combine(dedup_h, pstate_hash);

    // Preserve a copy of parameter slots for fallback/placeholder state so we only mutate
    // custom_material_pipelines_ AFTER prewarm_queue_.submit() succeeds (no stuck is_compiling
    // entry if the queue is full!).
    std::vector<CustomMaterialParamSlot> placeholder_param_slots = desc.parameter_slots;

    // Immutable captures only: worker thread never touches Renderer mutable state.
    const rhi::VkDispatchTable* vk_ptr = &ctx_.vk();
    const VkDevice dev = ctx_.device();
    const VkPipelineLayout pipe_layout = pbr_nextgen_pipe_layout_;
    const bool has_indep_blend = ctx_.has_independent_blend();
    const std::vector<uint32_t> vert_spv = cached_custom_vert_spv_;
    rhi::PersistentPrewarmCache* cache_ptr = &prewarm_cache_;
    const bool cache_enabled = config_.enable_pipeline_cache;

    rhi::PrewarmJobRequest req{};
    req.material_id = desc.material_id;
    req.dedup_hash = dedup_h;
    req.priority = priority;
    req.alpha_blend = desc.alpha_blend;
    req.debug_name = desc.debug_name;
    req.compile_fn = [vk_ptr,
                      dev,
                      pipe_layout,
                      has_indep_blend,
                      vert_spv,
                      cache_ptr,
                      cache_enabled,
                      cache_key,
                      alpha_blend = desc.alpha_blend,
                      content_hash = desc.content_hash,
                      param_slots = std::move(desc.parameter_slots),
                      provided_spv = std::move(desc.spv_words),
                      compiler_fn = std::move(desc.spv_compiler_fn)](
                         const std::atomic<bool>& cancelled) mutable -> Result<rhi::PrewarmJobArtifact> {
        if (cancelled.load(std::memory_order_acquire)) {
            return std::unexpected(make_error(ErrorCode::Internal, "Prewarm job cancelled"));
        }

        std::vector<uint32_t> frag_spv;
        std::vector<uint8_t> seed_pso_blob;
        bool cache_hit = false;
        bool cache_invalidated = false;
        bool cache_quarantined = false;

        if (cache_enabled && cache_ptr != nullptr) {
            rhi::PrewarmCacheLoadResult lres = cache_ptr->lookup(cache_key);
            if (lres.ok() && !lres.entry.spv_words.empty()) {
                frag_spv = std::move(lres.entry.spv_words);
                seed_pso_blob = std::move(lres.entry.pso_blob);
                cache_hit = true;
            } else if (lres.status != rhi::PrewarmCacheStatus::Missing) {
                cache_invalidated = true;
                cache_quarantined = lres.quarantined;
            }
        }

        if (frag_spv.empty()) {
            if (!provided_spv.empty()) {
                frag_spv = std::move(provided_spv);
            } else if (compiler_fn) {
                auto cres = compiler_fn(cancelled);
                if (!cres) {
                    return std::unexpected(cres.error());
                }
                frag_spv = std::move(*cres);
            }
        }

        if (cancelled.load(std::memory_order_acquire)) {
            return std::unexpected(make_error(ErrorCode::Internal, "Prewarm job cancelled after SPIR-V compile"));
        }
        if (frag_spv.size() < 5u || frag_spv[0] != 0x07230203u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid custom material SPIR-V bytecode"));
        }

        VkPipeline new_pipe = VK_NULL_HANDLE;
        VkPipelineCache local_cache = VK_NULL_HANDLE;
        std::vector<uint8_t> out_pso_blob;
        bool seed_rejected = false;
        if (auto pst = compile_custom_material_vk_pipeline(
                *vk_ptr, dev, pipe_layout, has_indep_blend,
                vert_spv, frag_spv, alpha_blend, seed_pso_blob,
                new_pipe, local_cache, out_pso_blob, seed_rejected);
            !pst) {
            return std::unexpected(pst.error());
        }

        auto payload = std::make_shared<VulkanPrewarmPayload>();
        payload->vk = vk_ptr;
        payload->device = dev;
        payload->pipeline = new_pipe;
        payload->local_cache = local_cache;
        payload->spv_hash = hash_bytes(frag_spv.data(), frag_spv.size() * sizeof(uint32_t));
        payload->content_hash = content_hash;
        if (auto cpx = rhi::analyze_spirv_complexity(frag_spv); cpx) {
            payload->complexity = *cpx;
        }
        payload->parameter_slots = std::move(param_slots);

        if (seed_rejected) {
            cache_invalidated = true;
        }
        if (cache_enabled && cache_ptr != nullptr && (!cache_hit || seed_rejected || seed_pso_blob.empty())) {
            rhi::PrewarmCacheEntry entry{};
            entry.spv_words = frag_spv;
            entry.pso_blob = out_pso_blob;
            entry.flags = alpha_blend ? 1u : 0u;
            (void)cache_ptr->store(cache_key, entry);
        }

        rhi::PrewarmJobArtifact artifact{};
        artifact.spv_words = std::move(frag_spv);
        artifact.pso_blob = std::move(out_pso_blob);
        artifact.cache_hit = cache_hit;
        artifact.cache_invalidated = cache_invalidated;
        artifact.cache_quarantined = cache_quarantined;
        artifact.backend_object = std::move(payload);
        return artifact;
    };

    rhi::PrewarmSubmitResult sub = prewarm_queue_.submit(std::move(req));
    if (!sub.accepted) {
        return std::unexpected(make_error(ErrorCode::OutOfMemory, "Pipeline prewarm queue is full or stopped"));
    }

    // Install pre-warmed standard PBR fallback only after submit succeeds so a full queue never
    // leaves custom_material_pipelines_ stuck in is_compiling=true. Keep alpha_blend strictly
    // aligned with the chosen fallback pipeline's color-attachment layout!
    VkPipeline pbr_fb_pipe = desc.alpha_blend ? pbr_transparent_pipeline_ : pbr_custom_debug_pipeline_;
    bool fb_alpha_blend = desc.alpha_blend;
    if (pbr_fb_pipe == VK_NULL_HANDLE) {
        pbr_fb_pipe = (pbr_custom_debug_pipeline_ != VK_NULL_HANDLE)
            ? pbr_custom_debug_pipeline_
            : pbr_nextgen_pipeline_;
        fb_alpha_blend = false;
    }

    auto existing_it = custom_material_pipelines_.find(desc.material_id);
    if (existing_it == custom_material_pipelines_.end()) {
        CustomMaterialPipelineEntry placeholder{};
        placeholder.pipeline = pbr_fb_pipe;
        placeholder.spv_hash = 0ULL;
        placeholder.content_hash = desc.content_hash;
        placeholder.generation = sub.material_generation;
        placeholder.alpha_blend = fb_alpha_blend;
        placeholder.is_fallback = false;
        placeholder.is_pbr_fallback = true;
        placeholder.is_compiling = true;
        placeholder.complexity.normalized_heat = baseline_pbr_complexity_heat_;
        placeholder.parameter_slots = std::move(placeholder_param_slots);
        custom_material_pipelines_.emplace(desc.material_id, std::move(placeholder));
        if (was_empty && !config_.enable_advanced_lighting) {
            for (FrameResources& fr : frames_) {
                fr.graph_signature = 0u;
            }
        }
    } else {
        existing_it->second.is_compiling = true;
        existing_it->second.generation = sub.material_generation;
        if (existing_it->second.is_fallback) {
            existing_it->second.pipeline = pbr_fb_pipe;
            existing_it->second.is_fallback = false;
            existing_it->second.is_pbr_fallback = true;
            existing_it->second.alpha_blend = fb_alpha_blend;
        }
        existing_it->second.parameter_slots = std::move(placeholder_param_slots);
    }
    return sub;
}

uint32_t Renderer::poll_async_pipeline_promotions() {
    if (!initialized_ || alt_backend_ || !ctx_.is_initialized()) {
        return 0u;
    }

    std::vector<rhi::PrewarmCompletedJob> batch;
    if (prewarm_queue_.poll_completed(batch) == 0u) {
        return 0u;
    }

    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();
    uint32_t promoted_now = 0u;
    bool merged_any_cache = false;

    for (rhi::PrewarmCompletedJob& job : batch) {
        if (job.cancelled || job.superseded) {
            continue;
        }
        const uint64_t latest_gen = prewarm_queue_.latest_material_generation(job.material_id);
        if (latest_gen > job.material_generation) {
            continue;
        }

        auto entry_it = custom_material_pipelines_.find(job.material_id);
        if (!job.result.has_value()) {
            core::log_warn("Render", "Async custom material prewarm failed for '{}' (id={}): {}",
                           job.debug_name, job.material_id, job.result.error().message);
            if (entry_it != custom_material_pipelines_.end() &&
                entry_it->second.generation <= job.material_generation) {
                entry_it->second.is_compiling = false;
            }
            continue;
        }

        auto payload = std::static_pointer_cast<VulkanPrewarmPayload>(job.result->backend_object);
        if (!payload || payload->pipeline == VK_NULL_HANDLE) {
            if (entry_it != custom_material_pipelines_.end()) {
                entry_it->second.is_compiling = false;
            }
            continue;
        }

        if (payload->local_cache != VK_NULL_HANDLE) {
            if (ctx_.pipeline_cache() != VK_NULL_HANDLE && vk.merge_pipeline_caches) {
                (void)vk.merge_pipeline_caches(dev, ctx_.pipeline_cache(), 1u, &payload->local_cache);
                merged_any_cache = true;
            }
            if (vk.destroy_pipeline_cache) {
                vk.destroy_pipeline_cache(dev, payload->local_cache, nullptr);
            }
            payload->local_cache = VK_NULL_HANDLE;
        }

        VkPipeline promoted_pipe = std::exchange(payload->pipeline, VK_NULL_HANDLE);
        const bool was_empty = custom_material_pipelines_.empty();

        if (entry_it != custom_material_pipelines_.end()) {
            if (is_owned_custom_pipeline(entry_it->second) && entry_it->second.pipeline != promoted_pipe) {
                defer_destroy_pipeline(entry_it->second.pipeline);
            }
            entry_it->second.pipeline = promoted_pipe;
            entry_it->second.spv_hash = payload->spv_hash;
            entry_it->second.content_hash = payload->content_hash;
            entry_it->second.generation = job.material_generation;
            entry_it->second.alpha_blend = job.alpha_blend;
            entry_it->second.is_fallback = false;
            entry_it->second.is_pbr_fallback = false;
            entry_it->second.is_compiling = false;
            entry_it->second.complexity = payload->complexity;
            entry_it->second.parameter_slots = std::move(payload->parameter_slots);
        } else {
            CustomMaterialPipelineEntry entry{};
            entry.pipeline = promoted_pipe;
            entry.spv_hash = payload->spv_hash;
            entry.content_hash = payload->content_hash;
            entry.generation = job.material_generation;
            entry.alpha_blend = job.alpha_blend;
            entry.is_fallback = false;
            entry.is_pbr_fallback = false;
            entry.is_compiling = false;
            entry.complexity = payload->complexity;
            entry.parameter_slots = std::move(payload->parameter_slots);
            custom_material_pipelines_.emplace(job.material_id, std::move(entry));
        }

        if (was_empty && !config_.enable_advanced_lighting) {
            for (FrameResources& fr : frames_) {
                fr.graph_signature = 0u;
            }
        }
        ++promoted_pipelines_;
        ++promoted_now;
    }

    if (merged_any_cache) {
        ctx_.refresh_pipeline_cache_live_bytes();
    }
    return promoted_now;
}

bool Renderer::wait_for_prewarm(uint32_t timeout_ms) {
    if (!initialized_ || alt_backend_) {
        return true;
    }
    const bool idle = prewarm_queue_.wait_idle(timeout_ms);
    (void)poll_async_pipeline_promotions();
    return idle;
}

size_t Renderer::prewarm_pending_count() const noexcept {
    if (!initialized_ || alt_backend_) {
        return 0u;
    }
    return prewarm_queue_.pending_count() + prewarm_queue_.completed_count();
}

rhi::PipelineHitchStats Renderer::pipeline_hitch_stats() const {
    rhi::PipelineHitchStats stats{};
    hitch_tracker_.populate_stats(stats);

    const rhi::PrewarmCacheStats pcs = prewarm_cache_.stats();
    const rhi::PrewarmQueueStats pqs = prewarm_queue_.stats();

    stats.cache_hits = core_cache_hits_ + pcs.hits;
    stats.cache_misses = core_cache_misses_ + pcs.misses;
    stats.cache_invalidations = core_cache_invalidations_ + pcs.invalidations;
    stats.cache_quarantined = core_cache_quarantined_ + pcs.quarantined;

    stats.async_jobs_submitted = pqs.submitted;
    stats.async_jobs_completed = pqs.completed;
    stats.async_jobs_failed = pqs.failed;
    stats.async_jobs_deduped = pqs.deduped;
    stats.async_jobs_cancelled = pqs.cancelled;
    stats.async_jobs_pending = pqs.pending + pqs.in_flight;
    stats.total_bg_compile_ms = pqs.total_bg_compile_ms;

    stats.fallback_draws_while_compiling = fallback_draws_while_compiling_;
    stats.promoted_pipelines = promoted_pipelines_;
    stats.deferred_pipelines_destroyed = deferred_pipelines_destroyed_;
    return stats;
}

void Renderer::set_hitch_threshold_ms(double threshold_ms) noexcept {
    config_.hitch_threshold_ms = threshold_ms;
    hitch_tracker_.set_hitch_threshold_ms(threshold_ms);
}

void Renderer::reset_hitch_stats() noexcept {
    hitch_tracker_.reset();
    prewarm_cache_.reset_stats();
    prewarm_queue_.reset_stats();
    core_cache_hits_ = 0ULL;
    core_cache_misses_ = 0ULL;
    core_cache_invalidations_ = 0ULL;
    core_cache_quarantined_ = 0ULL;
    fallback_draws_while_compiling_ = 0ULL;
    promoted_pipelines_ = 0ULL;
    deferred_pipelines_destroyed_ = 0ULL;
}

std::filesystem::path Renderer::prewarm_cache_dir() const {
    return prewarm_cache_.config().cache_dir;
}

void Renderer::unregister_custom_material(uint64_t material_id) noexcept {
    (void)prewarm_queue_.cancel_material(material_id);
    pending_custom_material_sources_.erase(material_id);
    auto it = custom_material_pipelines_.find(material_id);
    if (it == custom_material_pipelines_.end()) {
        return;
    }
    if (ctx_.is_initialized() && is_owned_custom_pipeline(it->second)) {
        defer_destroy_pipeline(it->second.pipeline);
    }
    custom_material_pipelines_.erase(it);
    if (custom_material_pipelines_.empty() && !config_.enable_advanced_lighting) {
        for (FrameResources& fr : frames_) {
            fr.graph_signature = 0u;
        }
    }
}

void Renderer::prune_custom_materials(std::span<const uint64_t> keep_ids) noexcept {
    if (custom_material_pipelines_.empty() && pending_custom_material_sources_.empty()) {
        return;
    }
    std::vector<uint64_t> to_remove;
    for (const auto& [mid, entry] : custom_material_pipelines_) {
        (void)entry;
        if (std::find(keep_ids.begin(), keep_ids.end(), mid) == keep_ids.end()) {
            to_remove.push_back(mid);
        }
    }
    for (const auto& [mid, src] : pending_custom_material_sources_) {
        (void)src;
        if (std::find(keep_ids.begin(), keep_ids.end(), mid) == keep_ids.end() &&
            std::find(to_remove.begin(), to_remove.end(), mid) == to_remove.end()) {
            to_remove.push_back(mid);
        }
    }
    if (to_remove.empty()) {
        return;
    }
    for (uint64_t mid : to_remove) {
        (void)prewarm_queue_.cancel_material(mid);
        pending_custom_material_sources_.erase(mid);
        auto it = custom_material_pipelines_.find(mid);
        if (it != custom_material_pipelines_.end()) {
            if (ctx_.is_initialized() && is_owned_custom_pipeline(it->second)) {
                defer_destroy_pipeline(it->second.pipeline);
            }
            custom_material_pipelines_.erase(it);
        }
    }
    if (custom_material_pipelines_.empty() && !config_.enable_advanced_lighting) {
        for (FrameResources& fr : frames_) {
            fr.graph_signature = 0u;
        }
    }
}

void Renderer::clear_custom_materials() noexcept {
    prewarm_queue_.cancel_all();
    pending_custom_material_sources_.clear();
    if (custom_material_pipelines_.empty()) {
        return;
    }
    if (ctx_.is_initialized()) {
        for (auto& [mid, entry] : custom_material_pipelines_) {
            (void)mid;
            if (is_owned_custom_pipeline(entry)) {
                defer_destroy_pipeline(entry.pipeline);
            }
        }
    }
    custom_material_pipelines_.clear();
    if (!config_.enable_advanced_lighting) {
        for (FrameResources& fr : frames_) {
            fr.graph_signature = 0u;
        }
    }
}

void Renderer::shutdown() noexcept {
    job_system_ = nullptr; // its owner may destroy it next
    // Join all background prewarm worker threads & destroy any unconsumed worker payloads
    // FIRST while VkDevice / VkPipelineLayout / VkPipelineCache are still alive!
    prewarm_queue_.shutdown();
    pending_custom_material_sources_.clear();
    cached_custom_vert_spv_.clear();
    prewarm_cache_.clear(false);
    hitch_tracker_.reset();
    core_cache_hits_ = 0ULL;
    core_cache_misses_ = 0ULL;
    core_cache_invalidations_ = 0ULL;
    core_cache_quarantined_ = 0ULL;
    fallback_draws_while_compiling_ = 0ULL;
    promoted_pipelines_ = 0ULL;
    deferred_pipelines_destroyed_ = 0ULL;

    if (alt_backend_) {
        alt_backend_->shutdown();
        alt_backend_.reset();
    }
    active_backend_ = rhi::RhiBackendKind::Vulkan;

    if (ctx_.is_initialized() && ctx_.vk().device_wait_idle) {
        ctx_.vk().device_wait_idle(ctx_.device());
    }

    atmosphere_renderer_.shutdown();
    cloth_hair_renderer_.shutdown();
    upscaler_manager_.shutdown();
    rt_renderer_.shutdown();
    vt_renderer_.shutdown();
    vgeo_renderer_.shutdown();
    ddgi_renderer_.shutdown();
    foliage_renderer_.shutdown();
    terrain_renderer_.shutdown();
    particle_renderer_.shutdown();
    destroy_frame_resources();
    destroy_pipelines();

    if (ctx_.is_initialized()) {
        ctx_.destroy_buffer(vertex_buf_);
        ++vertex_buf_generation_;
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
        destroy_samp(ibl_sampler_);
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
    cpu_mesh_vertex_counts_.clear();
    cpu_mesh_lod_descs_.clear();
    cpu_meshlets_.clear();
    frame_debug_capture_armed_ = false;
    has_pending_frame_debug_capture_ = false;
    pending_frame_debug_capture_ = core::FrameDebugCapture{};
    pending_capture_had_overlays_ = false;
    std::memset(last_tracked_pass_ms_, 0, sizeof(last_tracked_pass_ms_));
    cpu_instances_.clear();
    cpu_prev_instances_.clear();
    cpu_materials_.clear();
    lighting_extract_.lights.clear();
    lighting_extract_.local_shadows.clear();
    lighting_extract_.has_environment = false;
    prev_entity_model_slots_.clear();
    prev_model_tracking_frame_ = 1u;
    prev_proj_ = Mat4::identity();
    prev_view_proj_ = Mat4::identity();
    prev_cam_pos_ = Vec3::zero();
    prev_cam_fwd_ = Vec3(0.0f, 0.0f, -1.0f);
    prev_cam_up_ = Vec3(0.0f, 1.0f, 0.0f);
    prev_cam_world_ = WorldCoord3::zero();
    prev_frame_was_camera_relative_ = false;
    world_origin_ = WorldOriginState{};
    synced_mesh_registry_id_ = 0u;
    synced_mesh_revision_ = 0u;
    synced_meshlets_enabled_ = false;
    synced_vgeo_enabled_ = false;
    synced_tex_registry_id_ = 0u;
    synced_tex_revision_ = 0u;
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
    resolved_shader_dir_.clear();
    resolved_shader_source_ = rhi::ShaderSearchSource::None;
    external_shaders_loaded_ = 0u;
    queued_debug_depth_verts_.clear();
    queued_debug_xray_verts_.clear();
    debug_view_mode_ = rhi::DebugViewMode::Lit;
    swapchain_color_space_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    swapchain_hdr_supported_ = false;
    swapchain_hdr_active_ = false;
    swapchain_hdr_path_ = "headless_offscreen_ldr";
    hdr_status_reason_.clear();
    vt_fallback_active_ = false;
    vt_status_reason_.clear();
    rt_fallback_active_ = false;
    rt_status_reason_.clear();
    clear_overlay_callbacks();
    initialized_ = false;
}

rhi::HardwareFeatureReport Renderer::hardware_feature_report() const {
    if (!initialized_ || active_backend_ != rhi::RhiBackendKind::Vulkan || !ctx_.is_initialized()) {
        const std::string_view bname = initialized_ ? rhi::to_string(active_backend_) : std::string_view("uninitialized");
        return rhi::make_non_vulkan_feature_report(
            bname,
            initialized_
                ? std::format("Active RHI backend is '{}' (non-Vulkan)", bname)
                : "Renderer is not initialized");
    }

    rhi::HardwareFeatureReport rep{};
    rep.backend = "vulkan";
    rep.vulkan_active = true;
    rep.selected_device = ctx_.device_summary();
    rep.enumerated_devices = ctx_.enumerated_devices();
    rep.validation_layer_available = ctx_.validation_layer_available();
    rep.sync_validation_available = ctx_.sync_validation_available();

    const bool vt_initialized = config_.enable_virtual_texturing && vt_renderer_.is_initialized();
    const VtGpuStats& vt_stats = vt_renderer_.gpu_stats();
    rep.sparse_probe_verified = vt_initialized && vt_stats.sparse_hardware_verified;
    rep.vt_active_mode = vt_initialized
        ? "physical_tile_atlas"
        : (vt_fallback_active_ ? "standard_pbr_fallback" : "inactive");

    rep.upscaler_requested = std::string(upscaler_backend_name(config_.upscaler_backend));
    rep.upscaler_quality = std::string(upscaler_quality_name(config_.upscaler_quality));
    rep.upscaler_render_width = render_width_;
    rep.upscaler_render_height = render_height_;
    rep.upscaler_display_width = config_.width;
    rep.upscaler_display_height = config_.height;
    rep.upscaler_mip_lod_bias = upscaling_active() ? upscale_mip_lod_bias_ : 0.0f;
    rep.upscaler_jitter_phase_count = upscaling_active()
        ? compute_jitter_phase_count(render_width_, config_.width)
        : 0u;

    const bool upscaler_on = upscaling_active();
    const UpscalerStats* us_ptr = upscaler_on ? &upscaler_manager_.stats() : nullptr;
    if (us_ptr != nullptr) {
        rep.upscaler_active = us_ptr->fallback_active ? std::string("NativeTSR") : us_ptr->active_backend_name;
        rep.upscaler_ngx_detected = us_ptr->ngx_runtime_detected;
        rep.upscaler_dlss_supported = us_ptr->ngx_dlss_supported;
        rep.upscaler_fsr_detected = us_ptr->fsr_runtime_detected;
        rep.upscaler_fsr_supported = us_ptr->fsr_supported;
        rep.upscaler_xess_detected = us_ptr->xess_runtime_detected;
        rep.upscaler_xess_supported = us_ptr->xess_supported;
        rep.upscaler_telemetry.dispatch_failures = us_ptr->dispatch_failures;
        rep.upscaler_telemetry.consecutive_failures = us_ptr->consecutive_failures;
        rep.upscaler_telemetry.recovery_fallbacks = us_ptr->recovery_fallbacks;
        rep.upscaler_telemetry.history_resets = us_ptr->history_resets;
        rep.upscaler_telemetry.circuit_breaker_threshold = us_ptr->circuit_breaker_threshold;
        rep.upscaler_telemetry.fallback_active = us_ptr->fallback_active;
        rep.upscaler_telemetry.circuit_breaker_tripped = us_ptr->circuit_breaker_tripped;
        rep.upscaler_telemetry.last_error_code = us_ptr->last_error_code;
        rep.upscaler_telemetry.last_error_message = us_ptr->last_error_message;
        rep.upscaler_telemetry.fallback_reason = us_ptr->fallback_reason;
    } else {
        rep.upscaler_active = "none";
        rep.upscaler_telemetry.circuit_breaker_threshold = std::max(config_.upscaler_circuit_breaker_threshold, 1u);
    }

    // Populate per-backend upscaler status table (all 4 backends: dlss, fsr, xess, native_tsr)
    rep.upscalers.clear();
    rep.upscalers.reserve(4u);
    {
        auto fill_common = [&](rhi::UpscalerBackendReport& ur) {
            ur.render_width = rep.upscaler_render_width;
            ur.render_height = rep.upscaler_render_height;
            ur.display_width = rep.upscaler_display_width;
            ur.display_height = rep.upscaler_display_height;
            ur.mip_lod_bias = rep.upscaler_mip_lod_bias;
            ur.jitter_phase_count = rep.upscaler_jitter_phase_count;
        };

        // 1. NVIDIA DLSS (NGX)
        {
            rhi::UpscalerBackendReport ur{};
            ur.name = "dlss";
            fill_common(ur);
            ur.requested = config_.enable_upscaling &&
                           (config_.upscaler_backend == UpscalerBackend::Dlss ||
                            config_.upscaler_backend == UpscalerBackend::Auto);
            if (us_ptr != nullptr) {
                ur.runtime_library_found = us_ptr->ngx_runtime_detected;
                ur.sdk_payload_present = us_ptr->ngx_sdk_payload_present;
                ur.hardware_supported = us_ptr->ngx_dlss_supported;
                ur.active = (us_ptr->active_backend == UpscalerBackend::Dlss) && !us_ptr->fallback_active;
                ur.fallback_active = ((config_.upscaler_backend == UpscalerBackend::Dlss) ||
                                      (config_.upscaler_backend == UpscalerBackend::Auto &&
                                       us_ptr->dispatch_failures > 0ULL &&
                                       us_ptr->last_failed_backend == UpscalerBackend::Dlss)) &&
                                     us_ptr->fallback_active;
                ur.active_path = ur.active ? "dlss_ngx"
                                           : (ur.fallback_active
                                                  ? (us_ptr->circuit_breaker_tripped
                                                         ? "native_tsr_circuit_breaker_fallback"
                                                         : "native_tsr_fallback")
                                                  : "inactive");
                ur.reason = !us_ptr->dlss_reason.empty()
                    ? us_ptr->dlss_reason
                    : (ur.active ? "NVIDIA DLSS Super Resolution active"
                                 : "NVIDIA DLSS inactive (not probed or unavailable)");
            } else {
                ur.active_path = "inactive";
                ur.reason = "Upscaling disabled in renderer config (run probe to inspect DLSS runtime)";
            }
            rep.upscalers.push_back(std::move(ur));
        }
        // 2. AMD FidelityFX FSR 2/3
        {
            rhi::UpscalerBackendReport ur{};
            ur.name = "fsr";
            fill_common(ur);
            ur.requested = config_.enable_upscaling &&
                           (config_.upscaler_backend == UpscalerBackend::Fsr ||
                            config_.upscaler_backend == UpscalerBackend::Auto);
            if (us_ptr != nullptr) {
                ur.runtime_library_found = us_ptr->fsr_runtime_detected;
                ur.sdk_payload_present = us_ptr->fsr_sdk_payload_present;
                ur.hardware_supported = us_ptr->fsr_supported;
                ur.active = (us_ptr->active_backend == UpscalerBackend::Fsr) && !us_ptr->fallback_active;
                ur.fallback_active = ((config_.upscaler_backend == UpscalerBackend::Fsr) ||
                                      (config_.upscaler_backend == UpscalerBackend::Auto &&
                                       us_ptr->dispatch_failures > 0ULL &&
                                       us_ptr->last_failed_backend == UpscalerBackend::Fsr)) &&
                                     us_ptr->fallback_active;
                ur.active_path = ur.active ? "fsr_ffx"
                                           : (ur.fallback_active
                                                  ? (us_ptr->circuit_breaker_tripped
                                                         ? "native_tsr_circuit_breaker_fallback"
                                                         : "native_tsr_fallback")
                                                  : "inactive");
                ur.reason = !us_ptr->fsr_reason.empty()
                    ? us_ptr->fsr_reason
                    : (ur.active ? "AMD FidelityFX FSR active"
                                 : "AMD FidelityFX FSR inactive (not probed or unavailable)");
            } else {
                ur.active_path = "inactive";
                ur.reason = "Upscaling disabled in renderer config (run probe to inspect FSR runtime)";
            }
            rep.upscalers.push_back(std::move(ur));
        }
        // 3. Intel XeSS
        {
            rhi::UpscalerBackendReport ur{};
            ur.name = "xess";
            fill_common(ur);
            ur.requested = config_.enable_upscaling &&
                           (config_.upscaler_backend == UpscalerBackend::Xess ||
                            config_.upscaler_backend == UpscalerBackend::Auto);
            if (us_ptr != nullptr) {
                ur.runtime_library_found = us_ptr->xess_runtime_detected;
                ur.sdk_payload_present = us_ptr->xess_sdk_payload_present;
                ur.hardware_supported = us_ptr->xess_supported;
                ur.active = (us_ptr->active_backend == UpscalerBackend::Xess) && !us_ptr->fallback_active;
                ur.fallback_active = ((config_.upscaler_backend == UpscalerBackend::Xess) ||
                                      (config_.upscaler_backend == UpscalerBackend::Auto &&
                                       us_ptr->dispatch_failures > 0ULL &&
                                       us_ptr->last_failed_backend == UpscalerBackend::Xess)) &&
                                     us_ptr->fallback_active;
                ur.active_path = ur.active ? "xess_vk"
                                           : (ur.fallback_active
                                                  ? (us_ptr->circuit_breaker_tripped
                                                         ? "native_tsr_circuit_breaker_fallback"
                                                         : "native_tsr_fallback")
                                                  : "inactive");
                ur.reason = !us_ptr->xess_reason.empty()
                    ? us_ptr->xess_reason
                    : (ur.active ? "Intel XeSS active"
                                 : "Intel XeSS inactive (not probed or unavailable)");
            } else {
                ur.active_path = "inactive";
                ur.reason = "Upscaling disabled in renderer config (run probe to inspect XeSS runtime)";
            }
            rep.upscalers.push_back(std::move(ur));
        }
        // 4. Built-in NativeTSR + RCAS
        {
            rhi::UpscalerBackendReport ur{};
            ur.name = "native_tsr";
            fill_common(ur);
            ur.runtime_library_found = true;
            ur.sdk_payload_present = true;
            ur.hardware_supported = true;
            ur.requested = config_.enable_upscaling &&
                           (config_.upscaler_backend == UpscalerBackend::NativeTsr ||
                            config_.upscaler_backend == UpscalerBackend::Auto);
            ur.active = (us_ptr != nullptr &&
                         (us_ptr->active_backend == UpscalerBackend::NativeTsr || us_ptr->fallback_active));
            ur.fallback_active = (us_ptr != nullptr && ur.active && us_ptr->fallback_active);
            ur.active_path = ur.active
                ? (ur.fallback_active
                       ? (us_ptr->circuit_breaker_tripped ? "native_tsr_circuit_breaker_fallback" : "native_tsr_fallback")
                       : "native_tsr_rcas")
                : "ready";
            ur.reason = ur.active
                ? (ur.fallback_active
                       ? (!us_ptr->fallback_reason.empty()
                              ? us_ptr->fallback_reason
                              : "Built-in NativeTSR + RCAS active as clean fallback with reactive/transparency masks")
                       : "Built-in NativeTSR + RCAS Vulkan 1.3 compute upscaler active")
                : "Built-in NativeTSR + RCAS Vulkan 1.3 compute upscaler ready";
            rep.upscalers.push_back(std::move(ur));
        }
    }

    rep.features.reserve(13u);

    // 1. mesh_shader (VK_EXT_mesh_shader vs compute+indirect fallback in VirtualGeometryRenderer)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureMeshShader);
        e.hardware_supported = ctx_.has_mesh_shader();
        e.requested = config_.enable_virtual_geometry && config_.prefer_mesh_shaders;
        const bool vgeo_on = config_.enable_virtual_geometry && vgeo_renderer_.is_initialized();
        e.active = vgeo_on && vgeo_renderer_.mesh_shader_active();
        e.fallback_active = vgeo_on && !e.active;
        if (e.active) {
            e.active_path = "vk_ext_mesh_shader";
            e.reason = "VK_EXT_mesh_shader task+mesh pipeline active for VirtualGeometryRenderer";
        } else if (e.fallback_active) {
            e.active_path = "compute_indirect_fallback";
            if (!config_.prefer_mesh_shaders) {
                e.reason = "Mesh shaders disabled by config (prefer_mesh_shaders=false); using compute+indirect fallback";
            } else if (ctx_.mesh_shader_errata_disabled()) {
                e.reason = "VK_EXT_mesh_shader disabled by AMD RADV GFX10.3 iGPU errata (set STRATUM_ALLOW_RADV_IGPU_MESH_SHADER=1 to override); using compute+indirect fallback";
            } else {
                e.reason = "VK_EXT_mesh_shader unsupported on device; using compute+indirect fallback";
            }
        } else {
            e.active_path = "inactive";
            if (e.hardware_supported) {
                e.reason = "Supported on hardware; virtual geometry not enabled";
            } else if (ctx_.mesh_shader_errata_disabled()) {
                e.reason = "VK_EXT_mesh_shader disabled by AMD RADV GFX10.3 iGPU errata (set STRATUM_ALLOW_RADV_IGPU_MESH_SHADER=1 to override)";
            } else {
                e.reason = "VK_EXT_mesh_shader unsupported on device";
            }
        }
        rep.features.push_back(std::move(e));
    }

    // 2. ray_query (VK_KHR_acceleration_structure + VK_KHR_ray_query for RT shadows & RT GI)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureRayQuery);
        e.hardware_supported = ctx_.has_acceleration_structure() && ctx_.has_ray_query();
        const bool rq_shadows_req = config_.enable_ray_tracing && config_.rt_shadows;
        const bool rq_gi_req = config_.enable_ray_tracing && config_.rt_gi;
        e.requested = rq_shadows_req || rq_gi_req;
        const bool rt_on = ray_tracing_active();
        const bool ddgi_on = uses_nextgen_pbr() && pbr_nextgen_pipeline_ != VK_NULL_HANDLE &&
                             config_.enable_ddgi && ddgi_renderer_.is_initialized();
        const bool rt_shadows_active = rt_on && config_.rt_shadows && rt_renderer_.has_ray_query();
        const bool rt_gi_active = rt_on && ddgi_on && config_.rt_gi && rt_renderer_.has_ray_query();
        e.active = rt_shadows_active || rt_gi_active;
        e.fallback_active = e.requested && !e.active;
        if (e.active) {
            e.active_path = "vk_khr_ray_query";
            if (rt_shadows_active && rt_gi_active) {
                e.reason = "VK_KHR_ray_query active for hardware RT shadows and RT GI";
            } else if (rt_shadows_active) {
                e.reason = "VK_KHR_ray_query active for hardware RT shadows";
            } else {
                e.reason = "VK_KHR_ray_query active for hardware RT GI";
            }
        } else if (e.fallback_active) {
            e.active_path = "csm_ddgi_fallback";
            if (rt_fallback_active_ && !rt_status_reason_.empty()) {
                e.reason = rt_status_reason_;
            } else if (!e.hardware_supported) {
                e.reason = "VK_KHR_ray_query unavailable; falling back to CSM/Voxel-DDGI";
            } else if (rq_gi_req && !rq_shadows_req && !ddgi_on) {
                e.reason = "RT GI requested without DDGI probe volume active; falling back to non-RT lighting";
            } else if (!uses_nextgen_pbr()) {
                e.reason = "RT shadows/GI requested on baseline PBR path; falling back to CSM";
            } else {
                e.reason = "VK_KHR_ray_query pass inactive; falling back to CSM/Voxel-DDGI";
            }
        } else {
            e.active_path = "inactive";
            e.reason = e.hardware_supported
                ? "Supported on hardware; RT shadows/GI ray-query passes not requested"
                : "VK_KHR_acceleration_structure / VK_KHR_ray_query unsupported on device";
        }
        rep.features.push_back(std::move(e));
    }

    // 3. rt_pipeline (VK_KHR_ray_tracing_pipeline + aligned SBT for RT reflections)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureRtPipeline);
        e.hardware_supported = ctx_.has_acceleration_structure() && ctx_.has_ray_tracing_pipeline();
        e.requested = config_.enable_ray_tracing && config_.rt_reflections;
        const bool rt_on = ray_tracing_active();
        e.active = e.requested && rt_on && rt_renderer_.has_ray_tracing_pipeline();
        e.fallback_active = e.requested && !e.active;
        if (e.active) {
            e.active_path = "vk_khr_ray_tracing_pipeline_sbt";
            e.reason = "VK_KHR_ray_tracing_pipeline + aligned SBT active for RT reflections";
        } else if (e.fallback_active) {
            e.active_path = "ssr_ibl_fallback";
            if (rt_fallback_active_ && !rt_status_reason_.empty()) {
                e.reason = rt_status_reason_;
            } else if (!e.hardware_supported) {
                e.reason = "VK_KHR_ray_tracing_pipeline unavailable; falling back to SSR/IBL";
            } else if (!uses_nextgen_pbr()) {
                e.reason = "RT reflections requested on baseline PBR path; falling back to SSR/IBL";
            } else {
                e.reason = "VK_KHR_ray_tracing_pipeline inactive; falling back to SSR/IBL";
            }
        } else {
            e.active_path = "inactive";
            e.reason = e.hardware_supported
                ? "Supported on hardware; RT reflections not requested"
                : "VK_KHR_ray_tracing_pipeline unsupported on device";
        }
        rep.features.push_back(std::move(e));
    }

    // 4. sparse_residency_2d (honestly distinguishing sparse_probe_verified vs live physical_tile_atlas!)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureSparseResidency2D);
        e.hardware_supported = ctx_.has_sparse_binding() && ctx_.has_sparse_residency_image2d();
        e.requested = config_.enable_virtual_texturing;
        // Live VirtualTextureRenderer always uses a standard non-sparse 2D physical_tile_atlas image;
        // hardware sparse residency is verified via vkQueueBindSparse on a probe image.
        e.active = false;
        e.fallback_active = config_.enable_virtual_texturing && (vt_initialized || vt_fallback_active_);
        if (vt_initialized) {
            e.active_path = "physical_tile_atlas";
            e.reason = std::format(
                "sparse_binding={}, sparse_residency_2d={}, sparse_probe_verified={}; live VT active_mode=physical_tile_atlas (non-sparse 2D atlas)",
                ctx_.has_sparse_binding() ? "true" : "false",
                ctx_.has_sparse_residency_image2d() ? "true" : "false",
                rep.sparse_probe_verified ? "true" : "false");
        } else if (vt_fallback_active_) {
            e.active_path = "standard_pbr_fallback";
            e.reason = !vt_status_reason_.empty()
                ? vt_status_reason_
                : "Virtual texturing fell back to standard PBR texture sampling";
        } else {
            e.active_path = "inactive";
            e.reason = e.hardware_supported
                ? "sparseBinding + sparseResidencyImage2D supported on hardware; virtual texturing not enabled"
                : std::format("sparseBinding={}, sparseResidencyImage2D={} on device",
                              ctx_.has_sparse_binding() ? "true" : "false",
                              ctx_.has_sparse_residency_image2d() ? "true" : "false");
        }
        rep.features.push_back(std::move(e));
    }

    // 5. fragment_stores (fragmentStoresAndAtomics required for VT feedback image writes)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureFragmentStores);
        e.hardware_supported = ctx_.has_fragment_stores_and_atomics();
        e.requested = config_.enable_virtual_texturing;
        e.active = vt_initialized && ctx_.has_fragment_stores_and_atomics();
        e.fallback_active = config_.enable_virtual_texturing && !e.active;
        if (e.active) {
            e.active_path = "vt_feedback_storage_image";
            e.reason = "fragmentStoresAndAtomics active for 1/4-res VT feedback storage image writes";
        } else if (e.fallback_active) {
            e.active_path = "standard_pbr_fallback";
            e.reason = !vt_status_reason_.empty()
                ? vt_status_reason_
                : "fragmentStoresAndAtomics unavailable; falling back to standard PBR sampling";
        } else {
            e.active_path = "inactive";
            e.reason = e.hardware_supported
                ? "Supported on hardware; virtual texturing not enabled"
                : "fragmentStoresAndAtomics unsupported on device";
        }
        rep.features.push_back(std::move(e));
    }

    // 6. descriptor_indexing (1024-slot bindless vs 64-slot non-bindless fallback)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureDescriptorIndexing);
        e.hardware_supported = ctx_.has_bindless_textures();
        e.requested = uses_nextgen_pbr() || config_.enable_bindless_textures;
        e.active = e.requested && ctx_.has_bindless_textures();
        e.fallback_active = e.requested && !ctx_.has_bindless_textures();
        if (e.active) {
            e.active_path = "bindless_1024_update_after_bind";
            e.reason = std::format("Vulkan 1.2 descriptorIndexing bindless active ({} slots)", max_tex_slots_);
        } else if (e.fallback_active) {
            e.active_path = "fixed_64_slot_fallback";
            e.reason = std::format("Bindless descriptor indexing unavailable; using {}-slot fallback shaders",
                                   max_tex_slots_);
        } else {
            e.active_path = "baseline_descriptor_set";
            e.reason = e.hardware_supported
                ? "Bindless descriptor indexing supported on hardware; baseline PBR path active"
                : "Bindless descriptor indexing unsupported on device";
        }
        rep.features.push_back(std::move(e));
    }

    // 7. timeline_semaphore (Vulkan 1.2 timelineSemaphore probed & enabled on VkDevice)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureTimelineSemaphore);
        e.hardware_supported = ctx_.has_timeline_semaphore();
        e.requested = false;
        e.active = false;
        e.fallback_active = false;
        e.active_path = "binary_semaphore_fence";
        e.reason = e.hardware_supported
            ? "Vulkan 1.2 timelineSemaphore enabled on VkDevice; frame pacing currently uses binary semaphores + fences"
            : "Vulkan 1.2 timelineSemaphore unsupported on device; using binary semaphores + fences";
        rep.features.push_back(std::move(e));
    }

    // 8. timestamps (queue family timestampValidBits > 0 + timestampPeriod > 0)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureTimestamps);
        e.hardware_supported = ctx_.has_timestamps();
        e.requested = true;
        e.active = ctx_.has_timestamps() && frames_[0].timestamp_pool != VK_NULL_HANDLE;
        e.fallback_active = !e.active;
        if (e.active) {
            e.active_path = "vk_query_pool_timestamp";
            e.reason = std::format("GPU timestamp queries active (timestampValidBits={}, period={:.2f} ns)",
                                   ctx_.timestamp_valid_bits(),
                                   static_cast<double>(ctx_.timestamp_period_ns()));
        } else {
            e.active_path = "cpu_timing_fallback";
            e.reason = std::format("GPU timestamps disabled safely (timestampValidBits={}, period={:.2f} ns)",
                                   ctx_.timestamp_valid_bits(),
                                   static_cast<double>(ctx_.timestamp_period_ns()));
        }
        rep.features.push_back(std::move(e));
    }

    // 9. dynamic_rendering_sync2 (mandatory Vulkan 1.3 core baseline)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureDynamicRenderingSync2);
        e.hardware_supported = true;
        e.requested = true;
        e.active = true;
        e.fallback_active = false;
        e.active_path = "vk13_dynamic_rendering_sync2";
        e.reason = "Vulkan 1.3 core dynamicRendering + synchronization2 active across all passes";
        rep.features.push_back(std::move(e));
    }

    // 10. hdr_swapchain (VK_EXT_swapchain_colorspace + HDR10 ST2084 / scRGB vs SDR / headless)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureHdrSwapchain);
        const bool has_surface = (surface_ != VK_NULL_HANDLE);
        e.hardware_supported = has_surface
            ? swapchain_hdr_supported_
            : ctx_.instance_has_swapchain_colorspace();
        e.requested = config_.enable_hdr_swapchain;
        e.active = has_surface && swapchain_hdr_active_;
        e.fallback_active = config_.enable_hdr_swapchain && !e.active;
        if (has_surface) {
            e.active_path = swapchain_hdr_path_;
            e.reason = !hdr_status_reason_.empty()
                ? hdr_status_reason_
                : (e.active ? "HDR swapchain active" : "SDR sRGB swapchain active");
        } else {
            e.active_path = "headless_offscreen_ldr";
            e.reason = std::format(
                "Headless offscreen mode (no swapchain surface); VK_EXT_swapchain_colorspace instance extension {}",
                ctx_.instance_has_swapchain_colorspace() ? "available" : "unavailable");
        }
        rep.features.push_back(std::move(e));
    }

    // 11. upscaler (DLSS-NGX vs FSR vs XeSS vs Plugin vs NativeTSR fallback)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureUpscaler);
        e.requested = config_.enable_upscaling;
        if (upscaler_on) {
            const UpscalerStats& us = upscaler_manager_.stats();
            if (config_.upscaler_backend == UpscalerBackend::Dlss) {
                e.hardware_supported = us.ngx_dlss_supported;
            } else if (config_.upscaler_backend == UpscalerBackend::Fsr) {
                e.hardware_supported = us.fsr_supported;
            } else if (config_.upscaler_backend == UpscalerBackend::Xess) {
                e.hardware_supported = us.xess_supported;
            } else if (config_.upscaler_backend == UpscalerBackend::Plugin) {
                e.hardware_supported = us.plugin_provider_active;
            } else {
                e.hardware_supported = true;
            }
            e.fallback_active = us.fallback_active;
            e.active = !us.fallback_active;
            e.active_path = us.fallback_active
                ? (us.circuit_breaker_tripped ? "native_tsr_circuit_breaker_fallback" : "native_tsr_fallback")
                : us.active_backend_name;
            e.reason = (us.fallback_active && !us.fallback_reason.empty())
                ? us.fallback_reason
                : (!us.probe_detail.empty()
                       ? us.probe_detail
                       : std::format("Upscaler active: {}", us.active_backend_name));
        } else if (e.requested) {
            e.hardware_supported = true;
            e.active = false;
            e.fallback_active = true;
            e.active_path = "native_resolution_fallback";
            e.reason = !uses_nextgen_pbr()
                ? "Temporal upscaling requested but inactive on baseline PBR path; rendering at native resolution"
                : "Temporal upscaling requested but upscaler pipeline inactive; rendering at native resolution";
        } else {
            e.hardware_supported = true;
            e.active = false;
            e.fallback_active = false;
            e.active_path = "inactive";
            e.reason = "Temporal upscaling disabled in config (NativeTSR compute available)";
        }
        rep.features.push_back(std::move(e));
    }

    // 12. pipeline_cache (warm / cold / disabled / uncached_fallback)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeaturePipelineCache);
        e.hardware_supported = true;
        e.requested = config_.enable_pipeline_cache;
        const rhi::PipelineCacheStats& pcs = ctx_.pipeline_cache_stats();
        const bool cache_valid = config_.enable_pipeline_cache && (ctx_.pipeline_cache() != VK_NULL_HANDLE);
        e.active = cache_valid;
        e.fallback_active = config_.enable_pipeline_cache && !cache_valid;
        if (!config_.enable_pipeline_cache) {
            e.active_path = "disabled";
            e.reason = "Persistent VkPipelineCache disabled in config";
        } else if (!cache_valid) {
            e.active_path = "uncached_fallback";
            e.reason = "VkPipelineCache creation failed; compiling pipelines uncached";
        } else if (pcs.warm_loaded) {
            e.active_path = "warm";
            e.reason = std::format("Warm STPC pipeline cache loaded ({} bytes loaded, {} bytes live)",
                                   pcs.loaded_bytes, pcs.live_bytes);
        } else {
            e.active_path = "cold";
            e.reason = pcs.corrupt_or_mismatched_rebuilt
                ? std::format("Rebuilt cold STPC pipeline cache after mismatch/corruption ({} bytes live)", pcs.live_bytes)
                : std::format("Cold STPC pipeline cache initialized ({} bytes live)", pcs.live_bytes);
        }
        rep.features.push_back(std::move(e));
    }

    // 13. sync_validation (VK_LAYER_KHRONOS_validation + VK_EXT_validation_features)
    {
        rhi::FeatureStatusEntry e{};
        e.name = std::string(rhi::kFeatureSyncValidation);
        e.hardware_supported = ctx_.sync_validation_available();
        e.requested = ctx_.sync_validation_requested();
        e.active = ctx_.sync_validation_enabled();
        e.fallback_active = e.requested && !e.active;
        if (e.active) {
            e.active_path = "khronos_sync_validation";
        } else if (ctx_.validation_enabled()) {
            e.active_path = "vvl_without_syncval";
        } else {
            e.active_path = "disabled";
        }
        e.reason = ctx_.sync_validation_reason();
        rep.features.push_back(std::move(e));
    }

    {
        const rhi::RhiBackendInfo wgpu_info = rhi::probe_webgpu_backend();
        rep.webgpu_compiled_in = wgpu_info.compiled_in;
        rep.webgpu_runtime_available = wgpu_info.runtime_available;
        rep.webgpu_detail = wgpu_info.detail;
    }

    return rep;
}

void Renderer::set_debug_lines(std::span<const rhi::DebugLineVertex> depth_verts,
                               std::span<const rhi::DebugLineVertex> xray_verts) {
    queued_debug_depth_verts_.assign(depth_verts.begin(), depth_verts.end());
    queued_debug_xray_verts_.assign(xray_verts.begin(), xray_verts.end());
}

Status Renderer::ensure_debug_line_pipelines(VkFormat color_format, VkFormat depth_format) {
    if (!ctx_.is_initialized() || debug_line_pipe_layout_ == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized for debug lines"));
    }
    const bool need_xray = (debug_line_xray_pipeline_ == VK_NULL_HANDLE || debug_line_color_fmt_ != color_format);
    const bool need_depth = (depth_format != VK_FORMAT_UNDEFINED) &&
                            (debug_line_depth_pipeline_ == VK_NULL_HANDLE ||
                             debug_line_color_fmt_ != color_format ||
                             debug_line_depth_fmt_ != depth_format);
    if (!need_xray && !need_depth) {
        return {};
    }

    const auto& vk = ctx_.vk();
    VkDevice dev = ctx_.device();

    VkShaderModule vert_mod = create_shader_module_named(
        "debug_line.vert.spv", shaders::debug_line_vert_spv, shaders::debug_line_vert_spv_size);
    VkShaderModule frag_mod = create_shader_module_named(
        "debug_line.frag.spv", shaders::debug_line_frag_spv, shaders::debug_line_frag_spv_size);
    if (!vert_mod || !frag_mod) {
        if (vert_mod) vk.destroy_shader_module(dev, vert_mod, nullptr);
        if (frag_mod) vk.destroy_shader_module(dev, frag_mod, nullptr);
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create debug_line shader modules"));
    }

    const VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag_mod, "main", nullptr},
    };

    const VkVertexInputBindingDescription vbind{0u, sizeof(rhi::DebugLineVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription vattrs[2] = {
        {0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, 0u},
        {1u, 0u, VK_FORMAT_R32_UINT, 12u},
    };
    VkPipelineVertexInputStateCreateInfo visci{};
    visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    visci.vertexBindingDescriptionCount = 1u;
    visci.pVertexBindingDescriptions = &vbind;
    visci.vertexAttributeDescriptionCount = 2u;
    visci.pVertexAttributeDescriptions = vattrs;

    VkPipelineInputAssemblyStateCreateInfo iasci{};
    iasci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    iasci.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;

    VkPipelineViewportStateCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vsci.viewportCount = 1u;
    vsci.scissorCount = 1u;

    VkPipelineRasterizationStateCreateInfo rsci{};
    rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rsci.polygonMode = VK_POLYGON_MODE_FILL;
    rsci.cullMode = VK_CULL_MODE_NONE;
    rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rsci.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo msci{};
    msci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo cbsci{};
    cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbsci.attachmentCount = 1u;
    cbsci.pAttachments = &cba;

    const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsci{};
    dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsci.dynamicStateCount = 2u;
    dsci.pDynamicStates = dyn_states;

    auto cleanup = [&]() noexcept {
        vk.destroy_shader_module(dev, vert_mod, nullptr);
        vk.destroy_shader_module(dev, frag_mod, nullptr);
    };

    if (need_xray) {
        if (debug_line_xray_pipeline_ != VK_NULL_HANDLE) {
            vk.device_wait_idle(dev);
            vk.destroy_pipeline(dev, debug_line_xray_pipeline_, nullptr);
            debug_line_xray_pipeline_ = VK_NULL_HANDLE;
        }
        VkPipelineDepthStencilStateCreateInfo dssci{};
        dssci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        dssci.depthTestEnable = VK_FALSE;
        dssci.depthWriteEnable = VK_FALSE;

        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 1u;
        prci.pColorAttachmentFormats = &color_format;
        prci.depthAttachmentFormat = VK_FORMAT_UNDEFINED;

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
        gpci.layout = debug_line_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1u, &gpci, nullptr, &debug_line_xray_pipeline_) != VK_SUCCESS) {
            cleanup();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create debug_line X-ray pipeline"));
        }
        debug_line_color_fmt_ = color_format;
    }

    if (need_depth) {
        if (debug_line_depth_pipeline_ != VK_NULL_HANDLE) {
            vk.device_wait_idle(dev);
            vk.destroy_pipeline(dev, debug_line_depth_pipeline_, nullptr);
            debug_line_depth_pipeline_ = VK_NULL_HANDLE;
        }
        VkPipelineDepthStencilStateCreateInfo dssci{};
        dssci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        dssci.depthTestEnable = VK_TRUE;
        dssci.depthWriteEnable = VK_FALSE;
        dssci.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 1u;
        prci.pColorAttachmentFormats = &color_format;
        prci.depthAttachmentFormat = depth_format;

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
        gpci.layout = debug_line_pipe_layout_;

        if (vk.create_graphics_pipelines(dev, ctx_.pipeline_cache(), 1u, &gpci, nullptr, &debug_line_depth_pipeline_) != VK_SUCCESS) {
            cleanup();
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create debug_line depth pipeline"));
        }
        debug_line_color_fmt_ = color_format;
        debug_line_depth_fmt_ = depth_format;
    }

    cleanup();
    return {};
}

Status Renderer::ensure_debug_line_buffer(FrameResources& fr, size_t min_vertices) {
    if (min_vertices <= fr.debug_line_vtx_capacity && fr.debug_line_vtx_buf.is_valid()) {
        return {};
    }
    const size_t new_cap = std::max<size_t>(min_vertices, std::max<size_t>(4096u, fr.debug_line_vtx_capacity * 2u));
    if (fr.debug_line_vtx_buf.is_valid()) {
        ctx_.destroy_buffer(fr.debug_line_vtx_buf);
    }
    auto res = ctx_.create_buffer(
        static_cast<VkDeviceSize>(new_cap) * sizeof(rhi::DebugLineVertex),
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!res) {
        fr.debug_line_vtx_capacity = 0u;
        return std::unexpected(res.error());
    }
    fr.debug_line_vtx_buf = *res;
    fr.debug_line_vtx_capacity = new_cap;
    return {};
}

Status Renderer::render_debug_lines(const OverlayRenderContext& ctx,
                                    std::span<const rhi::DebugLineVertex> depth_verts,
                                    std::span<const rhi::DebugLineVertex> xray_verts,
                                    uint32_t frame_slot) {
    if (!initialized_ || !ctx_.is_initialized() || ctx.cmd == VK_NULL_HANDLE ||
        ctx.target_view == VK_NULL_HANDLE || ctx.width == 0u || ctx.height == 0u) {
        return {};
    }
    const size_t depth_count = depth_verts.size() & ~size_t{1u};
    const size_t xray_count = xray_verts.size() & ~size_t{1u};
    const size_t total_verts = depth_count + xray_count;
    if (total_verts == 0u) {
        return {};
    }

    const bool depth_dims_match =
        (ctx.depth_view != VK_NULL_HANDLE && ctx.depth_format != VK_FORMAT_UNDEFINED &&
         depth_img_.width == ctx.width && depth_img_.height == ctx.height);

    if (auto st = ensure_debug_line_pipelines(ctx.color_format, depth_dims_match ? ctx.depth_format : VK_FORMAT_UNDEFINED); !st) {
        return st;
    }

    FrameResources& fr = frames_[frame_slot % kMaxFramesInFlight];
    if (auto st = ensure_debug_line_buffer(fr, total_verts); !st) {
        return st;
    }

    auto* dst = static_cast<rhi::DebugLineVertex*>(fr.debug_line_vtx_buf.alloc.mapped);
    if (depth_count > 0u) {
        std::memcpy(dst, depth_verts.data(), depth_count * sizeof(rhi::DebugLineVertex));
    }
    if (xray_count > 0u) {
        std::memcpy(dst + depth_count, xray_verts.data(), xray_count * sizeof(rhi::DebugLineVertex));
    }

    const auto& vk = ctx_.vk();
    const VkViewport vp{0.0f, 0.0f, static_cast<float>(ctx.width), static_cast<float>(ctx.height), 0.0f, 1.0f};
    const VkRect2D sc{{0, 0}, {ctx.width, ctx.height}};
    const VkDeviceSize zero_off = 0u;

    auto record_bucket = [&](VkPipeline pipe, bool attach_depth, uint32_t first_vert, uint32_t vert_count) {
        if (pipe == VK_NULL_HANDLE || vert_count == 0u) {
            return;
        }
        VkRenderingAttachmentInfo color_att{};
        color_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color_att.imageView = ctx.target_view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingAttachmentInfo depth_att{};
        if (attach_depth) {
            depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depth_att.imageView = ctx.depth_view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        }

        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = VkRect2D{{0, 0}, {ctx.width, ctx.height}};
        ri.layerCount = 1u;
        ri.colorAttachmentCount = 1u;
        ri.pColorAttachments = &color_att;
        ri.pDepthAttachment = attach_depth ? &depth_att : nullptr;

        vk.cmd_begin_rendering(ctx.cmd, &ri);
        vk.cmd_bind_pipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vk.cmd_set_viewport(ctx.cmd, 0u, 1u, &vp);
        vk.cmd_set_scissor(ctx.cmd, 0u, 1u, &sc);
        vk.cmd_push_constants(ctx.cmd, debug_line_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT,
                              0u, sizeof(Mat4), &ctx.view_proj);
        vk.cmd_bind_vertex_buffers(ctx.cmd, 0u, 1u, &fr.debug_line_vtx_buf.buffer, &zero_off);
        vk.cmd_draw(ctx.cmd, vert_count, 1u, first_vert, 0u);
        vk.cmd_end_rendering(ctx.cmd);
    };

    bool drew_depth = false;
    if (depth_count > 0u) {
        if (depth_dims_match && debug_line_depth_pipeline_ != VK_NULL_HANDLE) {
            record_bucket(debug_line_depth_pipeline_, true, 0u, static_cast<uint32_t>(depth_count));
        } else {
            record_bucket(debug_line_xray_pipeline_, false, 0u, static_cast<uint32_t>(depth_count));
        }
        drew_depth = true;
    }

    if (xray_count > 0u) {
        if (drew_depth) {
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            mb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers = &mb;
            vk.cmd_pipeline_barrier2(ctx.cmd, &dep);
        }
        record_bucket(debug_line_xray_pipeline_, false,
                      static_cast<uint32_t>(depth_count), static_cast<uint32_t>(xray_count));
    }

    return {};
}

namespace {

float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15u) << 31u;
    uint32_t exp = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        while ((mant & 0x400u) == 0u) {
            mant <<= 1u;
            --exp;
        }
        ++exp;
        mant &= ~0x400u;
    } else if (exp == 31u) {
        const uint32_t bits = sign | 0x7F800000u | (mant << 13u);
        return std::bit_cast<float>(bits);
    }
    const uint32_t bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    return std::bit_cast<float>(bits);
}

uint8_t linear_to_srgb_u8(float c) noexcept {
    if (!std::isfinite(c) || c <= 0.0f) return 0u;
    const float tm = c / (1.0f + c);
    const float s = std::pow(std::clamp(tm, 0.0f, 1.0f), 1.0f / 2.2f);
    return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0L, 255L));
}

void downsample_rgba8_box(const std::vector<uint8_t>& src,
                          uint32_t sw,
                          uint32_t sh,
                          uint32_t max_dim,
                          std::vector<uint8_t>& dst,
                          uint32_t& dw,
                          uint32_t& dh) {
    if (max_dim == 0u || (sw <= max_dim && sh <= max_dim)) {
        dw = sw;
        dh = sh;
        dst = src;
        return;
    }
    if (sw >= sh) {
        dw = max_dim;
        dh = std::max(1u, static_cast<uint32_t>(
            (static_cast<uint64_t>(sh) * max_dim + sw / 2u) / sw));
    } else {
        dh = max_dim;
        dw = std::max(1u, static_cast<uint32_t>(
            (static_cast<uint64_t>(sw) * max_dim + sh / 2u) / sh));
    }
    dst.resize(static_cast<size_t>(dw) * dh * 4u);
    for (uint32_t y = 0u; y < dh; ++y) {
        const uint32_t sy0 = static_cast<uint32_t>((static_cast<uint64_t>(y) * sh) / dh);
        const uint32_t sy1 = std::max(sy0 + 1u, static_cast<uint32_t>((static_cast<uint64_t>(y + 1u) * sh) / dh));
        for (uint32_t x = 0u; x < dw; ++x) {
            const uint32_t sx0 = static_cast<uint32_t>((static_cast<uint64_t>(x) * sw) / dw);
            const uint32_t sx1 = std::max(sx0 + 1u, static_cast<uint32_t>((static_cast<uint64_t>(x + 1u) * sw) / dw));
            uint32_t sum[4]{0u, 0u, 0u, 0u};
            uint32_t cnt = 0u;
            for (uint32_t sy = sy0; sy < sy1 && sy < sh; ++sy) {
                for (uint32_t sx = sx0; sx < sx1 && sx < sw; ++sx) {
                    const size_t idx = (static_cast<size_t>(sy) * sw + sx) * 4u;
                    sum[0] += src[idx + 0u];
                    sum[1] += src[idx + 1u];
                    sum[2] += src[idx + 2u];
                    sum[3] += src[idx + 3u];
                    ++cnt;
                }
            }
            const size_t didx = (static_cast<size_t>(y) * dw + x) * 4u;
            const uint32_t d = std::max(1u, cnt);
            dst[didx + 0u] = static_cast<uint8_t>(sum[0] / d);
            dst[didx + 1u] = static_cast<uint8_t>(sum[1] / d);
            dst[didx + 2u] = static_cast<uint8_t>(sum[2] / d);
            dst[didx + 3u] = static_cast<uint8_t>(sum[3] / d);
        }
    }
}

std::string sanitize_pass_filename(std::string_view name) {
    std::string out;
    out.reserve(name.size());
    for (char c : name) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? std::string("pass") : out;
}

} // namespace

core::MemoryDebugSnapshot Renderer::capture_memory_snapshot(const assets::AssetRegistry* assets,
                                                            std::string_view label) const {
    core::MemoryDebugSnapshot snap = core::capture_cpu_memory_snapshot(label, frame_index_);
    if (initialized_ && !alt_backend_ && ctx_.is_initialized()) {
        const rhi::VramStats vs = ctx_.allocator().query_vram_stats();
        snap.gpu_available = true;
        snap.gpu_name = std::string(ctx_.device_properties().deviceName);
        snap.gpu_tracked_used_bytes = vs.tracked_used_bytes;
        snap.gpu_tracked_peak_bytes = vs.tracked_peak_bytes;
        snap.gpu_tracked_allocated_bytes = vs.tracked_allocated_bytes;
        snap.gpu_driver_usage_bytes = vs.driver_usage_bytes;
        snap.gpu_driver_budget_bytes = vs.driver_budget_bytes;
        snap.gpu_overall_fragmentation_pct = ctx_.allocator().overall_fragmentation_pct();
        snap.gpu_categories = ctx_.allocator().category_snapshots();
        snap.gpu_slabs = ctx_.allocator().slab_snapshots();
    } else if (initialized_ && alt_backend_) {
        snap.gpu_available = (active_backend_ != rhi::RhiBackendKind::Software);
        snap.gpu_name = alt_backend_->capabilities().device_name;
    }
    if (assets != nullptr) {
        snap.residency = assets->residency_manager().debug_memory_info(32u);
    }
    return snap;
}

void Renderer::request_frame_debug_capture(const core::FrameDebugCaptureOptions& opts) {
    frame_debug_opts_ = opts;
    frame_debug_capture_armed_ = true;
    has_pending_frame_debug_capture_ = false;
}

Status Renderer::readback_attachment_preview_rgba8(std::string_view attachment_name,
                                                   uint32_t max_dim,
                                                   std::vector<uint8_t>& out_rgba8,
                                                   uint32_t& out_width,
                                                   uint32_t& out_height) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (alt_backend_) {
        std::vector<uint8_t> raw;
        uint32_t rw = 0u, rh = 0u;
        if (auto st = alt_backend_->readback_rgba8(raw, rw, rh); !st) {
            return st;
        }
        downsample_rgba8_box(raw, rw, rh, max_dim, out_rgba8, out_width, out_height);
        return {};
    }

    enum class TargetKind : uint8_t { Ldr, Hdr, Depth, Shadow, NormalRoughness, Velocity, ReactiveMask, TransparencyMask };
    TargetKind kind = TargetKind::Ldr;
    rhi::GpuImage* img = &ldr_img_;
    RenderGraph::RGImageState* state = &ldr_state_;

    if (attachment_name == "LDR" || attachment_name == "Tonemap" || attachment_name == "OverlayUI") {
        kind = TargetKind::Ldr;
        img = &ldr_img_;
        state = &ldr_state_;
    } else if (attachment_name == "HDR" || attachment_name == "PBR" || attachment_name == "Transparent") {
        kind = TargetKind::Hdr;
        img = &hdr_img_;
        state = &hdr_state_;
    } else if (attachment_name == "Depth") {
        kind = TargetKind::Depth;
        img = &depth_img_;
        state = &depth_state_;
    } else if (attachment_name == "Shadow") {
        kind = TargetKind::Shadow;
        img = &shadow_img_;
        state = &shadow_state_;
    } else if (attachment_name == "NormalRoughness") {
        kind = TargetKind::NormalRoughness;
        img = &normal_roughness_img_;
        state = &normal_roughness_state_;
    } else if (attachment_name == "Velocity") {
        kind = TargetKind::Velocity;
        img = &velocity_img_;
        state = &velocity_state_;
    } else if (attachment_name == "ReactiveMask") {
        kind = TargetKind::ReactiveMask;
        img = &reactive_mask_img_;
        state = &reactive_mask_state_;
    } else if (attachment_name == "TransparencyMask") {
        kind = TargetKind::TransparencyMask;
        img = &transparency_mask_img_;
        state = &transparency_mask_state_;
    } else {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "Unsupported preview attachment: " + std::string(attachment_name)));
    }

    if (!img->is_valid() || state->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Attachment not available for preview: " + std::string(attachment_name)));
    }

    if (kind == TargetKind::Ldr) {
        std::vector<uint8_t> raw;
        uint32_t rw = 0u, rh = 0u;
        if (auto st = readback_ldr_rgba8(raw, rw, rh); !st) {
            return st;
        }
        downsample_rgba8_box(raw, rw, rh, max_dim, out_rgba8, out_width, out_height);
        return {};
    }

    const auto& vk = ctx_.vk();
    vk.device_wait_idle(ctx_.device());

    const uint32_t w = img->width;
    const uint32_t h = img->height;
    const bool is_depth = (kind == TargetKind::Depth || kind == TargetKind::Shadow);
    const bool is_r8_mask = (kind == TargetKind::ReactiveMask || kind == TargetKind::TransparencyMask);
    const bool is_rg16f = (kind == TargetKind::Velocity);
    const VkDeviceSize bpp = is_r8_mask ? 1ULL : ((is_depth || is_rg16f) ? 4ULL : 8ULL); // R8=1B, D32F/RG16F=4B, RGBA16F=8B
    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(w) * h * bpp;

    auto staging_res = ctx_.create_buffer(
        byte_size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        core::GpuMemoryCategory::Staging);
    if (!staging_res) return std::unexpected(staging_res.error());
    rhi::GpuBuffer staging = *staging_res;

    const VkImageLayout prev_layout = state->layout;
    const VkPipelineStageFlags2 prev_stage = state->stage;
    const VkAccessFlags2 prev_access = state->access;
    const VkImageAspectFlags aspect = is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    const bool should_restore_layout =
        (prev_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
         prev_layout != VK_IMAGE_LAYOUT_UNDEFINED);

    Status st = ctx_.immediate_submit([&](VkCommandBuffer cmd) {
        if (prev_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier2 imb{};
            imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            imb.srcStageMask = prev_stage == 0ULL ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : prev_stage;
            imb.srcAccessMask = prev_stage == 0ULL ? 0ULL : prev_access;
            imb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            imb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            imb.oldLayout = prev_layout;
            imb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imb.image = img->image;
            imb.subresourceRange = VkImageSubresourceRange{aspect, 0u, 1u, 0u, 1u};

            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers = &imb;
            vk.cmd_pipeline_barrier2(cmd, &dep);
        }

        VkBufferImageCopy region{};
        region.imageSubresource = VkImageSubresourceLayers{aspect, 0u, 0u, 1u};
        region.imageExtent = VkExtent3D{w, h, 1u};
        vk.cmd_copy_image_to_buffer(cmd, img->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    staging.buffer, 1u, &region);

        if (should_restore_layout) {
            VkImageMemoryBarrier2 post{};
            post.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            post.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            post.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            post.dstStageMask = prev_stage == 0ULL ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : prev_stage;
            post.dstAccessMask = prev_stage == 0ULL ? 0ULL : prev_access;
            post.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            post.newLayout = prev_layout;
            post.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post.image = img->image;
            post.subresourceRange = VkImageSubresourceRange{aspect, 0u, 1u, 0u, 1u};

            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers = &post;
            vk.cmd_pipeline_barrier2(cmd, &dep);
        }
    });

    if (!st) {
        ctx_.destroy_buffer(staging);
        return st;
    }

    if (should_restore_layout) {
        *state = RenderGraph::RGImageState{
            prev_layout,
            prev_stage == 0ULL ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : prev_stage,
            prev_stage == 0ULL ? 0ULL : prev_access
        };
    } else {
        *state = RenderGraph::RGImageState{
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT
        };
    }
    img->layout = state->layout;

    const size_t pixel_count = static_cast<size_t>(w) * h;
    std::vector<uint8_t> raw_rgba(pixel_count * 4u, 255u);

    if (is_r8_mask) {
        const uint8_t* mptr = static_cast<const uint8_t*>(staging.alloc.mapped);
        for (size_t i = 0u; i < pixel_count; ++i) {
            const float v = static_cast<float>(mptr[i]) / 255.0f;
            const size_t o = i * 4u;
            if (kind == TargetKind::ReactiveMask) {
                raw_rgba[o + 0u] = static_cast<uint8_t>(std::clamp(std::lround((0.04f + 0.96f * v) * 255.0f), 0L, 255L));
                raw_rgba[o + 1u] = static_cast<uint8_t>(std::clamp(std::lround((0.06f + 0.54f * v * (1.0f - 0.5f * v)) * 255.0f), 0L, 255L));
                raw_rgba[o + 2u] = static_cast<uint8_t>(std::clamp(std::lround((0.10f + 0.65f * (1.0f - v) * v) * 255.0f), 0L, 255L));
            } else {
                raw_rgba[o + 0u] = static_cast<uint8_t>(std::clamp(std::lround((0.05f + 0.90f * v) * 255.0f), 0L, 255L));
                raw_rgba[o + 1u] = static_cast<uint8_t>(std::clamp(std::lround((0.04f + 0.22f * v) * 255.0f), 0L, 255L));
                raw_rgba[o + 2u] = static_cast<uint8_t>(std::clamp(std::lround((0.08f + 0.85f * v) * 255.0f), 0L, 255L));
            }
            raw_rgba[o + 3u] = 255u;
        }
    } else if (is_rg16f) {
        const uint16_t* vptr = static_cast<const uint16_t*>(staging.alloc.mapped);
        auto vel_to_u8 = [](float v) noexcept -> uint8_t {
            if (!std::isfinite(v)) return 128u;
            return static_cast<uint8_t>(std::clamp(std::lround(128.0f + std::clamp(v, -1.0f, 1.0f) * 127.0f), 0L, 255L));
        };
        for (size_t i = 0u; i < pixel_count; ++i) {
            const float vx = half_to_float(vptr[i * 2u + 0u]);
            const float vy = half_to_float(vptr[i * 2u + 1u]);
            const float mag = std::isfinite(vx) && std::isfinite(vy) ? std::sqrt(vx * vx + vy * vy) : 0.0f;
            const size_t o = i * 4u;
            raw_rgba[o + 0u] = vel_to_u8(vx);
            raw_rgba[o + 1u] = vel_to_u8(vy);
            raw_rgba[o + 2u] = static_cast<uint8_t>(std::clamp(std::lround(std::clamp(mag, 0.0f, 1.0f) * 255.0f), 0L, 255L));
            raw_rgba[o + 3u] = 255u;
        }
    } else if (is_depth) {
        const float* dptr = static_cast<const float*>(staging.alloc.mapped);
        float min_d = 1.0f;
        float max_d = 0.0f;
        bool has_geo = false;
        for (size_t i = 0u; i < pixel_count; ++i) {
            const float d = dptr[i];
            if (std::isfinite(d) && d < 0.99995f) {
                min_d = std::min(min_d, d);
                max_d = std::max(max_d, d);
                has_geo = true;
            }
        }
        const float inv_span = (has_geo && max_d > min_d + 1e-6f) ? (1.0f / (max_d - min_d)) : 1.0f;
        for (size_t i = 0u; i < pixel_count; ++i) {
            const float d = dptr[i];
            uint8_t v = 16u;
            if (std::isfinite(d) && d < 0.99995f) {
                const float norm = has_geo ? std::clamp(1.0f - (d - min_d) * inv_span, 0.0f, 1.0f)
                                           : std::clamp(1.0f - d, 0.0f, 1.0f);
                v = static_cast<uint8_t>(std::clamp(std::lround((0.18f + 0.82f * norm) * 255.0f), 0L, 255L));
            }
            const size_t o = i * 4u;
            if (kind == TargetKind::Shadow) {
                raw_rgba[o + 0u] = v;
                raw_rgba[o + 1u] = static_cast<uint8_t>((static_cast<uint32_t>(v) * 235u) / 255u);
                raw_rgba[o + 2u] = static_cast<uint8_t>((static_cast<uint32_t>(v) * 195u) / 255u);
            } else {
                raw_rgba[o + 0u] = static_cast<uint8_t>((static_cast<uint32_t>(v) * 200u) / 255u);
                raw_rgba[o + 1u] = static_cast<uint8_t>((static_cast<uint32_t>(v) * 235u) / 255u);
                raw_rgba[o + 2u] = v;
            }
            raw_rgba[o + 3u] = 255u;
        }
    } else {
        const uint16_t* hptr = static_cast<const uint16_t*>(staging.alloc.mapped);
        for (size_t i = 0u; i < pixel_count; ++i) {
            const float r = half_to_float(hptr[i * 4u + 0u]);
            const float g = half_to_float(hptr[i * 4u + 1u]);
            const float b = half_to_float(hptr[i * 4u + 2u]);
            const size_t o = i * 4u;
            if (kind == TargetKind::NormalRoughness) {
                auto unit_to_u8 = [](float v) noexcept -> uint8_t {
                    if (!std::isfinite(v)) return 0u;
                    return static_cast<uint8_t>(std::clamp(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f), 0L, 255L));
                };
                raw_rgba[o + 0u] = unit_to_u8(r);
                raw_rgba[o + 1u] = unit_to_u8(g);
                raw_rgba[o + 2u] = unit_to_u8(b);
            } else {
                raw_rgba[o + 0u] = linear_to_srgb_u8(r * config_.exposure);
                raw_rgba[o + 1u] = linear_to_srgb_u8(g * config_.exposure);
                raw_rgba[o + 2u] = linear_to_srgb_u8(b * config_.exposure);
            }
            raw_rgba[o + 3u] = 255u;
        }
    }

    ctx_.destroy_buffer(staging);
    downsample_rgba8_box(raw_rgba, w, h, max_dim, out_rgba8, out_width, out_height);
    return {};
}

Status Renderer::finalize_frame_debug_capture(core::FrameDebugCapture& out,
                                              const assets::AssetRegistry* assets) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Renderer not initialized"));
    }
    if (!has_pending_frame_debug_capture_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "No captured frame debug data pending; arm request_frame_debug_capture() before render_world()"));
    }

    FrameStats flushed{};
    if (auto st = flush_and_readback_stats(flushed); !st) {
        return st;
    }

    out = std::move(pending_frame_debug_capture_);
    has_pending_frame_debug_capture_ = false;

    if (!alt_backend_) {
        out.gpu_frame_ms = static_cast<double>(flushed.total_gpu_ms);
        double pass_gpu_sum = 0.0;

        auto lookup_gpu_ms = [&](std::string_view pass_name) noexcept -> double {
            if (pass_name == "Cull") return static_cast<double>(last_tracked_pass_ms_[0]);
            if (pass_name == "Shadow") return static_cast<double>(last_tracked_pass_ms_[1]);
            if (pass_name == "PBR") return static_cast<double>(last_tracked_pass_ms_[2]);
            if (pass_name == "Tonemap") return static_cast<double>(last_tracked_pass_ms_[3]);
            if (pass_name == "GiProbe") return static_cast<double>(last_tracked_pass_ms_[4]);
            if (pass_name == "SSAO" || pass_name == "Ssao") return static_cast<double>(last_tracked_pass_ms_[5]);
            if (pass_name == "BloomDown0") return static_cast<double>(last_tracked_pass_ms_[6]);
            if (pass_name == "TAA" || pass_name == "Taa") return static_cast<double>(last_tracked_pass_ms_[7]);
            if (pass_name == "LightCluster") return static_cast<double>(last_tracked_pass_ms_[8]);
            if (pass_name == "CsmShadow" || pass_name == "CSM") return static_cast<double>(last_tracked_pass_ms_[9]);
            if (pass_name == "LocalShadowAtlas") return static_cast<double>(last_tracked_pass_ms_[10]);
            if (pass_name == "Transparent") return static_cast<double>(last_tracked_pass_ms_[11]);
            if (pass_name == "ParticleSim") return static_cast<double>(last_tracked_pass_ms_[12]);
            if (pass_name == "Particles") return static_cast<double>(last_tracked_pass_ms_[13]);
            if (pass_name == "SSR" || pass_name == "Ssr") return static_cast<double>(last_tracked_pass_ms_[14]);
            if (pass_name == "OverlayUI") return static_cast<double>(last_tracked_pass_ms_[15]);
            if (pass_name == "DDGI" || pass_name.starts_with("Ddgi")) return static_cast<double>(last_tracked_pass_ms_[16]);
            if (pass_name == "VGeoCullPhase1") return static_cast<double>(last_tracked_pass_ms_[17]);
            if (pass_name == "VGeoDrawPhase1") return static_cast<double>(last_tracked_pass_ms_[18]);
            if (pass_name == "VtPrepare") return static_cast<double>(last_tracked_pass_ms_[19]);
            if (pass_name == "VtFeedbackResolve" || pass_name == "VtResolve") return static_cast<double>(last_tracked_pass_ms_[20]);
            if (pass_name == "RtAccelBuild") return static_cast<double>(last_tracked_pass_ms_[21]);
            if (pass_name == "RtShadows") return static_cast<double>(last_tracked_pass_ms_[22]);
            if (pass_name == "RtReflections") return static_cast<double>(last_tracked_pass_ms_[23]);
            if (pass_name == "TemporalUpscale") return static_cast<double>(last_tracked_pass_ms_[24]);
            if (pass_name.starts_with("ClothHair")) return static_cast<double>(last_tracked_pass_ms_[25]);
            if (pass_name == "AtmoClouds" || pass_name.starts_with("Atmo")) return static_cast<double>(last_tracked_pass_ms_[26]);
            return 0.0;
        };

        for (core::FrameDebugPass& p : out.passes) {
            if (p.culled) continue;
            p.gpu_ms = lookup_gpu_ms(p.name);
            pass_gpu_sum += p.gpu_ms;
            if (p.name == "PBR" && flushed.main_visible_draws > 0u) {
                p.draw_calls = std::max(p.draw_calls, flushed.main_visible_draws + flushed.custom_material_draws);
            } else if (p.name == "Shadow" && flushed.shadow_visible_draws > 0u) {
                p.draw_calls = std::max(p.draw_calls, flushed.shadow_visible_draws);
            } else if (p.name == "VGeoDrawPhase1" && flushed.vgeo_visible_clusters > 0u) {
                p.meshlet_dispatches = flushed.vgeo_visible_clusters;
            }
        }
        if (out.gpu_frame_ms <= 0.0 && pass_gpu_sum > 0.0) {
            out.gpu_frame_ms = pass_gpu_sum;
        }
    }

    // Optional intermediate pass preview PNG export
    if (frame_debug_opts_.capture_pass_previews && !frame_debug_opts_.pass_preview_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(frame_debug_opts_.pass_preview_dir, ec);

        auto want_preview = [&](std::string_view pass_name) -> std::string_view {
            if (!frame_debug_opts_.preview_passes.empty()) {
                for (const std::string& req : frame_debug_opts_.preview_passes) {
                    if (req == pass_name) {
                        if (pass_name == "Shadow") return "Shadow";
                        if (pass_name == "PBR" || pass_name == "OpenGL_PBR" || pass_name == "Software_PBR") {
                            return alt_backend_ ? "LDR" : "HDR";
                        }
                        if (pass_name == "Tonemap" || pass_name == "OverlayUI") return "LDR";
                        if (pass_name == "Depth") return "Depth";
                        if (pass_name == "NormalRoughness") return "NormalRoughness";
                    }
                }
                return {};
            }
            if (pass_name == "Shadow" && !alt_backend_) return "Shadow";
            if (pass_name == "PBR") return "HDR";
            if (pass_name == "Tonemap" || pass_name == "OpenGL_PBR" || pass_name == "Software_PBR") return "LDR";
            return {};
        };

        auto export_attachment_png = [&](std::string_view att_name) {
            std::vector<uint8_t> rgba8;
            uint32_t pw = 0u, ph = 0u;
            if (auto rst = readback_attachment_preview_rgba8(att_name, frame_debug_opts_.preview_max_dim, rgba8, pw, ph); rst) {
                const std::filesystem::path png_path =
                    frame_debug_opts_.pass_preview_dir /
                    ("attachment_" + sanitize_pass_filename(att_name) + ".png");
                assets::TextureData tex{};
                tex.width = pw;
                tex.height = ph;
                tex.mip_levels = 1u;
                tex.srgb = true;
                tex.format = assets::TextureFormat::RGBA8;
                tex.rgba8 = std::move(rgba8);
                if (auto sst = assets::save_png(png_path, tex); sst) {
                    // Attach to the owning RenderGraph pass when it does not yet have a preview path
                    const std::string_view owner_pass =
                        (att_name == "LDR") ? std::string_view("Tonemap")
                        : ((att_name == "Shadow") ? std::string_view("Shadow") : std::string_view("PBR"));
                    for (core::FrameDebugPass& p : out.passes) {
                        if (!p.culled && p.name == owner_pass && p.preview_png_path.empty()) {
                            p.preview_png_path = png_path.generic_string();
                            p.preview_width = pw;
                            p.preview_height = ph;
                            break;
                        }
                    }
                }
            }
        };

        std::unordered_set<std::string> exported_pass_names;
        for (core::FrameDebugPass& p : out.passes) {
            if (p.culled) continue;
            const std::string_view att = want_preview(p.name);
            if (att.empty()) continue;

            std::vector<uint8_t> rgba8;
            uint32_t pw = 0u, ph = 0u;
            if (auto rst = readback_attachment_preview_rgba8(att, frame_debug_opts_.preview_max_dim, rgba8, pw, ph); rst) {
                const std::filesystem::path png_path =
                    frame_debug_opts_.pass_preview_dir /
                    (std::format("pass_{:02}_{}.png", p.pass_index, sanitize_pass_filename(p.name)));
                assets::TextureData tex{};
                tex.width = pw;
                tex.height = ph;
                tex.mip_levels = 1u;
                tex.srgb = true;
                tex.format = assets::TextureFormat::RGBA8;
                tex.rgba8 = std::move(rgba8);
                if (auto sst = assets::save_png(png_path, tex); sst) {
                    p.preview_png_path = png_path.generic_string();
                    p.preview_width = pw;
                    p.preview_height = ph;
                    exported_pass_names.insert(p.name);
                }
            }
        }

        // Handle direct attachment-name requests in preview_passes (e.g. "Depth", "NormalRoughness", "HDR", "LDR", "Shadow")
        if (!frame_debug_opts_.preview_passes.empty()) {
            std::unordered_set<std::string> exported_atts;
            for (const std::string& req : frame_debug_opts_.preview_passes) {
                const bool is_att = (req == "LDR" || req == "HDR" || req == "Depth" ||
                                     req == "Shadow" || req == "NormalRoughness");
                if (!is_att || exported_atts.contains(req)) continue;
                if (req == "Shadow" && exported_pass_names.contains("Shadow")) continue;
                if (alt_backend_ && req != "LDR") continue;
                exported_atts.insert(req);
                export_attachment_png(req);
            }
        } else if (!alt_backend_ && depth_img_.is_valid() && depth_state_.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            // Also save a dedicated Depth preview PNG on Vulkan when default preview list is used
            export_attachment_png("Depth");
        }
    }

    if (frame_debug_opts_.include_memory_snapshot) {
        out.memory = capture_memory_snapshot(assets, "frame_capture");
    }

    if (!alt_backend_ && upscaler_manager_.is_initialized()) {
        const UpscalerStats& ust = upscaler_manager_.stats();
        out.upscaler.enabled = config_.enable_upscaling;
        out.upscaler.active = upscaling_active() && ust.active;
        out.upscaler.requested_backend = config_.enable_upscaling
            ? std::string(upscaler_backend_name(config_.upscaler_backend))
            : std::string("off");
        out.upscaler.active_backend = upscaling_active()
            ? (ust.fallback_active ? std::string("NativeTSR") : ust.active_backend_name)
            : std::string("none");
        out.upscaler.quality = std::string(upscaler_quality_name(config_.upscaler_quality));
        out.upscaler.render_width = render_width_;
        out.upscaler.render_height = render_height_;
        out.upscaler.display_width = config_.width;
        out.upscaler.display_height = config_.height;
        out.upscaler.dispatch_failures = ust.dispatch_failures;
        out.upscaler.consecutive_failures = ust.consecutive_failures;
        out.upscaler.recovery_fallbacks = ust.recovery_fallbacks;
        out.upscaler.history_resets = ust.history_resets;
        out.upscaler.circuit_breaker_threshold = ust.circuit_breaker_threshold;
        out.upscaler.fallback_active = ust.fallback_active;
        out.upscaler.circuit_breaker_tripped = ust.circuit_breaker_tripped;
        out.upscaler.last_error_code = ust.last_error_code;
        out.upscaler.last_error_message = ust.last_error_message;
        out.upscaler.fallback_reason = ust.fallback_reason;
    }

    out.pipeline_hitch = pipeline_hitch_stats();
    out.recompute_totals();
    return {};
}

} // namespace stratum::render
