#include "stratum/rhi/vk_rhi_backend.hpp"
#if defined(STRATUM_ENABLE_OPENGL)
#include "stratum/rhi/gl_rhi_backend.hpp"
#endif
#include "stratum/rhi/vk_device.hpp"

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
    register_rhi_backend(RhiBackendKind::Vulkan, &create_vk_device, &probe_vulkan_backend);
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
    caps_.backend = RhiBackendKind::Vulkan;
    caps_.device_name = props.deviceName;
    caps_.api_version = std::format("Vulkan {}.{}.{}",
                                    (props.apiVersion >> 22u) & 0x7Fu,
                                    (props.apiVersion >> 12u) & 0x3FFu,
                                    props.apiVersion & 0xFFFu);
    caps_.driver_info = std::format("Vendor 0x{:04X} Driver 0x{:X}", props.vendorID, props.driverVersion);
    caps_.hardware_accelerated = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                                  props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
    caps_.supports_compute = true;
    caps_.supports_mesh_shaders = ctx.has_mesh_shader();
    caps_.supports_ray_tracing = ctx.has_ray_query() || ctx.has_ray_tracing_pipeline();
    caps_.supports_bindless = ctx.has_bindless_textures();
    caps_.supports_headless = true;
    caps_.supports_shadows = true;
    caps_.supports_textures = true;
    caps_.max_texture_dim = props.limits.maxImageDimension2D;
    caps_.dedicated_vram_bytes = ctx.allocator().query_vram_stats().tracked_allocated_bytes;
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
    info.runtime_available = true;
    info.caps.device_name = props.deviceName;
    info.caps.api_version = std::format("Vulkan {}.{}.{}",
                                        (props.apiVersion >> 22u) & 0x7Fu,
                                        (props.apiVersion >> 12u) & 0x3FFu,
                                        props.apiVersion & 0xFFFu);
    info.caps.driver_info = std::format("Vendor 0x{:04X} Driver 0x{:X}", props.vendorID, props.driverVersion);
    info.caps.hardware_accelerated = true;
    info.caps.supports_compute = true;
    info.caps.supports_mesh_shaders = ctx.has_mesh_shader();
    info.caps.supports_ray_tracing = ctx.has_ray_query() || ctx.has_ray_tracing_pipeline();
    info.caps.supports_bindless = ctx.has_bindless_textures();
    info.caps.supports_headless = true;
    info.caps.supports_shadows = true;
    info.caps.supports_textures = true;
    info.caps.max_texture_dim = props.limits.maxImageDimension2D;
    info.detail = std::format("{} ({}, RT={}, MeshShader={}, Bindless={})",
                              info.caps.device_name,
                              info.caps.api_version,
                              info.caps.supports_ray_tracing ? "yes" : "no",
                              info.caps.supports_mesh_shaders ? "yes" : "no",
                              info.caps.supports_bindless ? "yes" : "no");
    ctx.shutdown();
    return info;
}

} // namespace stratum::rhi
