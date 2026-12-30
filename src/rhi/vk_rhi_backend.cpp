#include "stratum/rhi/vk_rhi_backend.hpp"
#if defined(STRATUM_ENABLE_OPENGL)
#include "stratum/rhi/gl_rhi_backend.hpp"
#endif
#include "stratum/render/upscaler.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/rhi/wgpu_rhi_backend.hpp"

#include <chrono>
#include <cstring>
#include <format>

namespace stratum::rhi {

namespace {

std::unique_ptr<IRhiDevice> create_vk_device() {
    return std::make_unique<VkRhiBackend>();
}

#if defined(STRATUM_ENABLE_OPENGL)
std::unique_ptr<IRhiDevice> create_gl_device() {
    return std::make_unique<GlRhiBackend>();
}
#else
RhiBackendInfo probe_opengl_disabled() {
    RhiBackendInfo info{};
    info.kind = RhiBackendKind::OpenGL;
    info.name = "opengl";
    info.compiled_in = false;
    info.runtime_available = false;
    info.caps.backend = RhiBackendKind::OpenGL;
    info.detail = "OpenGL backend disabled at build time (-DSTRATUM_ENABLE_OPENGL=OFF)";
    return info;
}
#endif

struct GpuBackendAutoRegistrar {
    GpuBackendAutoRegistrar() noexcept {
        register_gpu_rhi_backends();
    }
};

// Registers Vulkan & OpenGL into stratum_rhi_core's registry whenever stratum_render is linked.
const GpuBackendAutoRegistrar g_gpu_rhi_registrar{};

} // namespace

void register_gpu_rhi_backends() noexcept {
    register_rhi_backend(RhiBackendKind::Vulkan, &create_vk_device,
                         static_cast<RhiBackendProbeFn>(&probe_vulkan_backend));
#if defined(STRATUM_ENABLE_OPENGL)
    register_rhi_backend(RhiBackendKind::OpenGL, &create_gl_device, &probe_opengl_backend);
#else
    register_rhi_backend(RhiBackendKind::OpenGL, nullptr, &probe_opengl_disabled);
#endif
}

VkRhiBackend::~VkRhiBackend() {
    shutdown();
}

Status VkRhiBackend::init(const RhiDeviceConfig& config) {
    shutdown();
    config_ = config;
    renderer_ = std::make_unique<render::Renderer>();

    render::RendererConfig rcfg{};
    rcfg.backend = RhiBackendKind::Vulkan;
    rcfg.headless = config.headless;
    rcfg.width = config.width;
    rcfg.height = config.height;
    rcfg.enable_validation = config.enable_validation;
    rcfg.device_selection = config.device_selection;
    rcfg.shadow_map_size = config.shadow_map_size;
    rcfg.exposure = config.exposure;
    rcfg.shadow_ortho_half_extent = config.shadow_ortho_half_extent;
    rcfg.shadow_bias = config.shadow_bias;
    rcfg.ambient_color = config.ambient_color;
    rcfg.window = config.window;

    if (auto st = renderer_->init(rcfg); !st) {
        shutdown();
        return st;
    }

    const VkContext& ctx = renderer_->context();
    const VkPhysicalDeviceProperties& props = ctx.device_properties();
    const VulkanDeviceSummary summary = ctx.device_summary();
    caps_.backend = RhiBackendKind::Vulkan;
    caps_.device_name = props.deviceName;
    caps_.api_version = std::format("Vulkan {}", summary.api_version);
    caps_.driver_info = summary.driver_info.empty()
        ? summary.driver_name
        : std::format("{} ({})", summary.driver_name, summary.driver_info);
    caps_.hardware_accelerated = summary.hardware_accelerated;
    caps_.supports_compute = true;
    caps_.supports_mesh_shaders = ctx.has_mesh_shader();
    caps_.supports_ray_tracing = ctx.has_ray_query() || ctx.has_ray_tracing_pipeline();
    caps_.supports_bindless = ctx.has_bindless_textures();
    caps_.supports_headless = true;
    caps_.supports_shadows = true;
    caps_.supports_textures = true;
    caps_.max_texture_dim = props.limits.maxImageDimension2D;
    caps_.dedicated_vram_bytes = ctx.dedicated_vram_bytes();
    return {};
}

void VkRhiBackend::shutdown() noexcept {
    if (renderer_) {
        renderer_->shutdown();
        renderer_.reset();
    }
}

bool VkRhiBackend::is_initialized() const noexcept {
    return renderer_ && renderer_->is_initialized();
}

Status VkRhiBackend::resize(uint32_t width, uint32_t height) {
    if (!is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "VkRhiBackend not initialized"));
    }
    if (width == config_.width && height == config_.height) {
        return {};
    }
    config_.width = width;
    config_.height = height;
    return init(config_);
}

Result<RhiFrameStats> VkRhiBackend::render_world(
    const ecs::World& world,
    const assets::AssetRegistry& assets) {
    if (!is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "VkRhiBackend not initialized"));
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto res = renderer_->render_world(world, assets);
    if (!res) {
        return std::unexpected(res.error());
    }
    const auto t1 = std::chrono::steady_clock::now();
    RhiFrameStats out{};
    out.active_backend = RhiBackendKind::Vulkan;
    out.total_instances = res->total_instances;
    out.visible_draws = res->main_visible_draws;
    out.shadow_draws = res->shadow_visible_draws;
    out.cpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    out.gpu_ms = res->total_gpu_ms;
    out.tracked_memory_bytes = renderer_->vram_stats().tracked_allocated_bytes;
    return out;
}

Status VkRhiBackend::readback_rgba8(
    std::vector<uint8_t>& out_rgba8,
    uint32_t& out_width,
    uint32_t& out_height) {
    if (!is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "VkRhiBackend not initialized"));
    }
    return renderer_->readback_ldr_rgba8(out_rgba8, out_width, out_height);
}

Status VkRhiBackend::dump_ppm(const std::filesystem::path& out_path) {
    if (!is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "VkRhiBackend not initialized"));
    }
    return renderer_->dump_ppm(out_path);
}

uint64_t VkRhiBackend::allocated_bytes() const noexcept {
    if (!is_initialized()) return 0u;
    return renderer_->vram_stats().tracked_allocated_bytes;
}

RhiBackendInfo probe_vulkan_backend() {
    return probe_vulkan_backend(VkDeviceSelection{});
}

RhiBackendInfo probe_vulkan_backend(const VkDeviceSelection& selection) {
    RhiBackendInfo info{};
    info.kind = RhiBackendKind::Vulkan;
    info.name = "vulkan";
    info.compiled_in = true;
    info.caps.backend = RhiBackendKind::Vulkan;

    VkContext ctx{};
    VkContextConfig cfg{};
    cfg.app_name = "StratumProbe";
    cfg.enable_validation = false;
    cfg.enable_surface = false;
    cfg.enable_pipeline_cache = false;
    cfg.device_selection = selection;
    cfg.initial_slab_bytes = 1024ULL * 1024ULL;
    cfg.slab_bytes = 1024ULL * 1024ULL;

    if (auto st = ctx.init_instance(cfg); !st) {
        info.runtime_available = false;
        info.detail = st.error().message;
        return info;
    }
    if (auto st = ctx.init_device(VK_NULL_HANDLE); !st) {
        ctx.shutdown();
        info.runtime_available = false;
        info.detail = st.error().message;
        return info;
    }

    const VkPhysicalDeviceProperties& props = ctx.device_properties();
    const VulkanDeviceSummary summary = ctx.device_summary();
    info.runtime_available = true;
    info.caps.device_name = summary.device_name;
    info.caps.api_version = std::format("Vulkan {}", summary.api_version);
    info.caps.driver_info = summary.driver_info.empty()
        ? summary.driver_name
        : std::format("{} ({})", summary.driver_name, summary.driver_info);
    info.caps.hardware_accelerated = summary.hardware_accelerated;
    info.caps.supports_compute = true;
    info.caps.supports_mesh_shaders = ctx.has_mesh_shader();
    info.caps.supports_ray_tracing = ctx.has_ray_query() || ctx.has_ray_tracing_pipeline();
    info.caps.supports_bindless = ctx.has_bindless_textures();
    info.caps.supports_headless = true;
    info.caps.supports_shadows = true;
    info.caps.supports_textures = true;
    info.caps.max_texture_dim = props.limits.maxImageDimension2D;
    info.caps.dedicated_vram_bytes = ctx.dedicated_vram_bytes();
    const double vram_mib = static_cast<double>(info.caps.dedicated_vram_bytes) / (1024.0 * 1024.0);
    info.detail = std::format("{} ({}, {}, {:.0f} MiB VRAM, RT={}, MeshShader={}, Bindless={})",
                              info.caps.device_name,
                              info.caps.api_version,
                              info.caps.driver_info,
                              vram_mib,
                              info.caps.supports_ray_tracing ? "yes" : "no",
                              info.caps.supports_mesh_shaders ? "yes" : "no",
                              info.caps.supports_bindless ? "yes" : "no");
    ctx.shutdown();
    return info;
}

Result<HardwareFeatureReport> probe_vulkan_hardware_feature_report(
    const VkDeviceSelection& selection,
    bool probe_upscalers) {
    render::Renderer renderer{};
    render::RendererConfig rcfg{};
    rcfg.backend = RhiBackendKind::Vulkan;
    rcfg.headless = true;
    rcfg.width = 64u;
    rcfg.height = 64u;
    rcfg.enable_validation = false;
    // Strictly read-only probe: never create or mutate .stpc cache files in STRATUM_CACHE_DIR.
    rcfg.enable_pipeline_cache = false;
    rcfg.device_selection = selection;

    if (auto st = renderer.init(rcfg); !st) {
        return std::unexpected(st.error());
    }

    HardwareFeatureReport report = renderer.hardware_feature_report();
    {
        const RhiBackendInfo wgpu_info = probe_webgpu_backend();
        report.webgpu_compiled_in = wgpu_info.compiled_in;
        report.webgpu_runtime_available = wgpu_info.runtime_available;
        report.webgpu_detail = wgpu_info.detail;
    }

    // Populate read-only pipeline cache state from existing on-disk cache directory.
    {
        const CacheDirectorySummary cds = inspect_cache_directory();
        for (FeatureStatusEntry& e : report.features) {
            if (e.name == kFeaturePipelineCache) {
                e.hardware_supported = true;
                e.requested = false;
                e.active = false;
                e.fallback_active = false;
                e.active_path = cds.pipeline_cache_warm ? "warm" : "cold";
                e.reason = cds.pipeline_cache_warm
                    ? std::format("Read-only probe: warm cache present ({} files, {} bytes)",
                                  cds.pipeline_cache_files, cds.pipeline_cache_bytes)
                    : "Read-only probe: cache directory cold (0 pipeline cache files)";
                break;
            }
        }
    }

    if (probe_upscalers && renderer.context().is_initialized()) {
        render::UpscalerCreateDesc udesc{};
        udesc.render_width = 64u;
        udesc.render_height = 64u;
        udesc.display_width = 64u;
        udesc.display_height = 64u;
        udesc.quality = render::UpscalerQuality::Quality;

        auto update_entry = [&](std::string_view name,
                                bool lib_found,
                                bool sdk_payload,
                                bool hw_supported,
                                std::string_view reason) {
            for (UpscalerBackendReport& ur : report.upscalers) {
                if (ur.name == name) {
                    ur.runtime_library_found = lib_found;
                    ur.sdk_payload_present = sdk_payload;
                    ur.hardware_supported = hw_supported;
                    ur.active = false;
                    ur.fallback_active = false;
                    ur.active_path = hw_supported ? "ready" : "unavailable";
                    if (!reason.empty()) {
                        ur.reason = std::string(reason);
                    }
                    return;
                }
            }
        };

        std::string probe_notes;
        if (auto dlss = render::create_dlss_ngx_upscaler()) {
            (void)dlss->init(renderer.context(), udesc);
            report.upscaler_ngx_detected = dlss->runtime_detected();
            report.upscaler_dlss_supported = dlss->hardware_supported();
            update_entry("dlss",
                         dlss->runtime_detected(),
                         dlss->sdk_payload_present(),
                         dlss->hardware_supported(),
                         dlss->probe_detail());
            if (!dlss->probe_detail().empty()) {
                probe_notes += "DLSS: " + std::string(dlss->probe_detail());
            }
            dlss->shutdown();
        }
        if (auto fsr = render::create_fsr_dynamic_upscaler()) {
            (void)fsr->init(renderer.context(), udesc);
            report.upscaler_fsr_detected = fsr->runtime_detected();
            report.upscaler_fsr_supported = fsr->hardware_supported();
            update_entry("fsr",
                         fsr->runtime_detected(),
                         fsr->sdk_payload_present(),
                         fsr->hardware_supported(),
                         fsr->probe_detail());
            if (!fsr->probe_detail().empty()) {
                if (!probe_notes.empty()) probe_notes += "; ";
                probe_notes += "FSR: " + std::string(fsr->probe_detail());
            }
            fsr->shutdown();
        }
        if (auto xess = render::create_xess_dynamic_upscaler()) {
            (void)xess->init(renderer.context(), udesc);
            report.upscaler_xess_detected = xess->runtime_detected();
            report.upscaler_xess_supported = xess->hardware_supported();
            update_entry("xess",
                         xess->runtime_detected(),
                         xess->sdk_payload_present(),
                         xess->hardware_supported(),
                         xess->probe_detail());
            if (!xess->probe_detail().empty()) {
                if (!probe_notes.empty()) probe_notes += "; ";
                probe_notes += "XeSS: " + std::string(xess->probe_detail());
            }
            xess->shutdown();
        }
        update_entry("native_tsr", true, true, true,
                     "Built-in NativeTSR + RCAS Vulkan 1.3 compute upscaler ready");

        for (FeatureStatusEntry& e : report.features) {
            if (e.name == kFeatureUpscaler && !probe_notes.empty()) {
                e.reason = std::format("Upscaling inactive in probe; NativeTSR compute ready ({})", probe_notes);
                break;
            }
        }
    }

    renderer.shutdown();
    return report;
}

} // namespace stratum::rhi
