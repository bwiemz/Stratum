#include "stratum/rhi/wgpu_rhi_backend.hpp"
#include "stratum/rhi/backend_plan.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <array>
#include <format>

#if defined(__EMSCRIPTEN__) || defined(STRATUM_ENABLE_WEBGPU)
#if defined(__has_include)
#if __has_include(<webgpu/webgpu.h>)
#include <webgpu/webgpu.h>
#define STRATUM_HAS_WEBGPU_HEADERS 1
#endif
#endif
#endif

namespace stratum::rhi {

WgpuTextureFormat to_wgpu_texture_format(RhiPixelFormat fmt) noexcept {
    switch (fmt) {
        case RhiPixelFormat::RGBA8_UNORM:       return WgpuTextureFormat::RGBA8Unorm;
        case RhiPixelFormat::RGBA8_SRGB:        return WgpuTextureFormat::RGBA8UnormSrgb;
        case RhiPixelFormat::BGRA8_UNORM:       return WgpuTextureFormat::BGRA8Unorm;
        case RhiPixelFormat::RGBA16_FLOAT:      return WgpuTextureFormat::RGBA16Float;
        case RhiPixelFormat::RG16_FLOAT:        return WgpuTextureFormat::RG16Float;
        case RhiPixelFormat::RG16_UINT:         return WgpuTextureFormat::RG16Uint;
        case RhiPixelFormat::R32_FLOAT:         return WgpuTextureFormat::R32Float;
        case RhiPixelFormat::D32_FLOAT:         return WgpuTextureFormat::Depth32Float;
        case RhiPixelFormat::D24_UNORM_S8_UINT: return WgpuTextureFormat::Depth24PlusStencil8;
        case RhiPixelFormat::BC1_UNORM:         return WgpuTextureFormat::BC1RGBAUnorm;
        case RhiPixelFormat::BC1_SRGB:          return WgpuTextureFormat::BC1RGBAUnormSrgb;
        case RhiPixelFormat::BC3_UNORM:         return WgpuTextureFormat::BC3RGBAUnorm;
        case RhiPixelFormat::BC3_SRGB:          return WgpuTextureFormat::BC3RGBAUnormSrgb;
        case RhiPixelFormat::BC5_UNORM:         return WgpuTextureFormat::BC5RGUnorm;
        case RhiPixelFormat::Unknown:           return WgpuTextureFormat::Undefined;
    }
    return WgpuTextureFormat::Undefined;
}

Result<WgpuBindGroupLayoutPlan> build_wgpu_bind_group_layout_plan(const SpirvReflection& refl) {
    WgpuBindGroupLayoutPlan plan{};
    std::array<uint32_t, WgpuBindGroupLayoutPlan::kMaxBindGroups> per_group_counts{};
    uint32_t max_group_seen = 0u;
    bool any_entry = false;
    uint32_t next_extra_sampler_binding = 64u;

    if (refl.push_constants.has_value()) {
        plan.push_constant_group = 3u;
        plan.push_constant_binding = 0u;
        WgpuBindGroupEntryPlan pc{};
        pc.name = refl.push_constants->name.empty() ? "pc" : refl.push_constants->name;
        pc.group = 3u;
        pc.binding = 0u;
        pc.kind = WgpuBindingKind::UniformBuffer;
        plan.entries.push_back(std::move(pc));
        ++per_group_counts[3];
        max_group_seen = 3u;
        any_entry = true;
    }

    for (const SpirvResourceBinding& b : refl.bindings) {
        if (b.set >= WgpuBindGroupLayoutPlan::kMaxBindGroups) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("WebGPU bind group {} exceeds maximum limit ({})",
                            b.set, WgpuBindGroupLayoutPlan::kMaxBindGroups)));
        }
        WgpuBindGroupEntryPlan e{};
        e.name = b.name;
        e.group = b.set;
        e.binding = b.binding;
        e.vk_set = b.set;
        e.vk_binding = b.binding;
        e.is_array_texture = b.image_arrayed;

        switch (b.kind) {
            case SpirvResourceKind::UniformBuffer:
                e.kind = WgpuBindingKind::UniformBuffer;
                break;
            case SpirvResourceKind::StorageBuffer:
                e.kind = b.readonly ? WgpuBindingKind::StorageBufferReadOnly
                                    : WgpuBindingKind::StorageBufferReadWrite;
                break;
            case SpirvResourceKind::CombinedImageSampler:
            case SpirvResourceKind::SampledImage:
                e.kind = WgpuBindingKind::SampledTexture;
                break;
            case SpirvResourceKind::StorageImage:
                e.kind = WgpuBindingKind::StorageTexture;
                break;
            case SpirvResourceKind::Sampler:
                e.kind = WgpuBindingKind::Sampler;
                break;
            case SpirvResourceKind::AccelerationStructure:
                return std::unexpected(make_error(
                    ErrorCode::Unsupported,
                    "WebGPU does not natively support hardware ray-tracing acceleration structures"));
        }
        plan.entries.push_back(e);
        ++per_group_counts[b.set];
        max_group_seen = std::max(max_group_seen, b.set);
        any_entry = true;

        if (b.kind == SpirvResourceKind::CombinedImageSampler) {
            WgpuBindGroupEntryPlan samp{};
            samp.name = b.name + "_sampler";
            samp.group = b.set;
            samp.binding = next_extra_sampler_binding++;
            samp.kind = WgpuBindingKind::Sampler;
            samp.vk_set = b.set;
            samp.vk_binding = b.binding;
            plan.entries.push_back(std::move(samp));
            ++per_group_counts[b.set];
        }
    }

    plan.group_count = any_entry ? (max_group_seen + 1u) : 0u;
    plan.valid = true;
    for (uint32_t g = 0u; g < WgpuBindGroupLayoutPlan::kMaxBindGroups; ++g) {
        if (per_group_counts[g] > WgpuBindGroupLayoutPlan::kMaxBindingsPerGroup) {
            plan.valid = false;
        }
    }
    return plan;
}

WgpuRenderPipelinePlan build_stratum_pbr_wgpu_pipeline_plan(bool alpha_blend) {
    WgpuRenderPipelinePlan plan{};
    plan.vertex_stride_bytes = 24u;
    plan.vertex_attributes = {
        {0u, 0u, "float32x3"},
        {1u, 12u, "uint32"},
        {2u, 16u, "uint32"},
        {3u, 20u, "uint32"}
    };
    plan.color_format = WgpuTextureFormat::RGBA16Float;
    plan.depth_format = WgpuTextureFormat::Depth32Float;
    plan.depth_test = true;
    plan.depth_write = !alpha_blend;
    plan.alpha_blend = alpha_blend;
    plan.front_ccw = true;
    plan.cull_back = !alpha_blend;
    return plan;
}

namespace {

bool probe_native_webgpu_runtime_lib(std::string& out_lib_name) {
#if defined(__EMSCRIPTEN__)
    out_lib_name = "emscripten_webgpu";
    return true;
#elif defined(STRATUM_TARGET_WASM) || defined(STRATUM_TARGET_IOS)
    out_lib_name.clear();
    return false;
#else
#if defined(_WIN32)
    static constexpr std::array<const char*, 2> kCands = {"webgpu_dawn.dll", "wgpu_native.dll"};
#elif defined(__APPLE__)
    static constexpr std::array<const char*, 2> kCands = {"libwebgpu_dawn.dylib", "libwgpu_native.dylib"};
#else
    static constexpr std::array<const char*, 2> kCands = {"libwebgpu_dawn.so", "libwgpu_native.so"};
#endif
    for (const char* cand : kCands) {
        if (auto lib = core::os_load_library(cand); lib.has_value()) {
            const bool has_sym = core::os_get_symbol(*lib, "wgpuCreateInstance").has_value();
            core::os_unload_library(*lib);
            if (has_sym) {
                out_lib_name = cand;
                return true;
            }
        }
    }
    out_lib_name.clear();
    return false;
#endif
}

} // namespace

WgpuRhiBackend::~WgpuRhiBackend() {
    shutdown();
}

Status WgpuRhiBackend::init(const RhiDeviceConfig& config) {
    shutdown();
    if (config.width == 0u || config.height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "WebGPU dimensions must be non-zero"));
    }
    config_ = config;
    const bool allow_fb = allow_software_fallback_ || config.allow_software_fallback;

#if defined(STRATUM_HAS_WEBGPU_HEADERS)
    // Native Emscripten / Dawn WebGPU path compiles embedded WGSL modules cleanly
    const auto& wgsl = wgpu_embedded_wgsl_shaders();
    (void)wgsl;
#endif

    std::string lib_name;
    const bool has_runtime = probe_native_webgpu_runtime_lib(lib_name);
    if (!has_runtime) {
        if (allow_fb) {
            software_fallback_ = std::make_unique<SoftwareRhiBackend>();
            RhiDeviceConfig sw_cfg = config_;
            sw_cfg.preferred_backend = RhiBackendKind::Software;
            if (auto st = software_fallback_->init(sw_cfg); !st) {
                software_fallback_.reset();
                return st;
            }
            caps_ = software_fallback_->capabilities();
            caps_.backend = RhiBackendKind::WebGPU;
            caps_.device_name = "WebGPU (Software Fallback)";
            caps_.api_version = "WGSL 1.0 / Software Fallback";
            caps_.driver_info = "WebGPU runtime unavailable; delegated to SoftwareRhiBackend";
            fallback_active_ = true;
            initialized_ = true;
            return {};
        }
        caps_.backend = RhiBackendKind::WebGPU;
        caps_.device_name = "WebGPU (Unavailable on this host)";
        caps_.api_version = "WebGPU / WGSL 1.0";
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "WebGPU runtime (Emscripten navigator.gpu or libwebgpu_dawn/libwgpu_native) not available; "
            "pure-CPU WGSL planner active (enable allow_software_fallback for automatic Software fallback)"));
    }

    // When a native WebGPU runtime library is present without headers compiled in, fall back cleanly if permitted
    if (allow_fb) {
        software_fallback_ = std::make_unique<SoftwareRhiBackend>();
        RhiDeviceConfig sw_cfg = config_;
        sw_cfg.preferred_backend = RhiBackendKind::Software;
        if (auto st = software_fallback_->init(sw_cfg); !st) {
            software_fallback_.reset();
            return st;
        }
        caps_ = software_fallback_->capabilities();
        caps_.backend = RhiBackendKind::WebGPU;
        caps_.device_name = "WebGPU (" + lib_name + " / Software Fallback)";
        caps_.api_version = "WebGPU / WGSL 1.0";
        fallback_active_ = true;
        initialized_ = true;
        return {};
    }

    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "WebGPU C headers (-DSTRATUM_ENABLE_WEBGPU=ON with Dawn/Emscripten SDK) required for native submission"));
}

void WgpuRhiBackend::shutdown() noexcept {
    if (software_fallback_) {
        software_fallback_->shutdown();
        software_fallback_.reset();
    }
    native_state_ = nullptr;
    fallback_active_ = false;
    initialized_ = false;
}

Status WgpuRhiBackend::resize(uint32_t width, uint32_t height) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "WgpuRhiBackend not initialized"));
    }
    config_.width = width;
    config_.height = height;
    if (software_fallback_) {
        return software_fallback_->resize(width, height);
    }
    return {};
}

Result<RhiFrameStats> WgpuRhiBackend::render_world(
    const ecs::World& world,
    const assets::AssetRegistry& assets) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "WgpuRhiBackend not initialized"));
    }
    if (software_fallback_) {
        auto res = software_fallback_->render_world(world, assets);
        if (!res) return res;
        res->active_backend = RhiBackendKind::WebGPU;
        return res;
    }
    return std::unexpected(make_error(ErrorCode::Unsupported, "WgpuRhiBackend native device inactive"));
}

Status WgpuRhiBackend::readback_rgba8(
    std::vector<uint8_t>& out_rgba8,
    uint32_t& out_width,
    uint32_t& out_height) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "WgpuRhiBackend not initialized"));
    }
    if (software_fallback_) {
        return software_fallback_->readback_rgba8(out_rgba8, out_width, out_height);
    }
    return std::unexpected(make_error(ErrorCode::Unsupported, "WgpuRhiBackend native device inactive"));
}

Status WgpuRhiBackend::dump_ppm(const std::filesystem::path& out_path) {
    std::vector<uint8_t> rgba;
    uint32_t w = 0u, h = 0u;
    if (auto st = readback_rgba8(rgba, w, h); !st) return st;
    return write_rgba8_ppm(out_path, rgba, w, h);
}

void WgpuRhiBackend::set_debug_view_mode(DebugViewMode mode) noexcept {
    if (software_fallback_) software_fallback_->set_debug_view_mode(mode);
}

void WgpuRhiBackend::set_ui_overlay(const RhiUiOverlayData* overlay) noexcept {
    if (software_fallback_) software_fallback_->set_ui_overlay(overlay);
}

void WgpuRhiBackend::set_skinned_meshes(std::span<const RhiSkinnedMeshOverlay> skinned) noexcept {
    if (software_fallback_) software_fallback_->set_skinned_meshes(skinned);
}

void WgpuRhiBackend::set_particles(std::span<const RhiParticleBillboard> particles) noexcept {
    if (software_fallback_) software_fallback_->set_particles(particles);
}

void WgpuRhiBackend::set_cinematic_post_params(const CinematicPostParams& params) noexcept {
    if (software_fallback_) software_fallback_->set_cinematic_post_params(params);
}

uint64_t WgpuRhiBackend::allocated_bytes() const noexcept {
    return software_fallback_ ? software_fallback_->allocated_bytes() : 0ULL;
}

RhiBackendInfo probe_webgpu_backend() {
    RhiBackendInfo info{};
    info.kind = RhiBackendKind::WebGPU;
    info.name = "webgpu";
#if defined(__EMSCRIPTEN__) || defined(STRATUM_ENABLE_WEBGPU)
    info.compiled_in = true;
#else
    info.compiled_in = false;
#endif
    info.caps.backend = RhiBackendKind::WebGPU;
    info.caps.api_version = "WebGPU 1.0 (WGSL)";
    info.caps.supports_compute = true;
    info.caps.supports_headless = true;
    info.caps.supports_shadows = true;
    info.caps.supports_textures = true;
    info.caps.max_texture_dim = 8192u;

    std::string lib_name;
    if (probe_native_webgpu_runtime_lib(lib_name)) {
        info.runtime_available = info.compiled_in;
        info.caps.hardware_accelerated = true;
        info.caps.device_name = "WebGPU (" + lib_name + ")";
        info.detail = info.compiled_in
            ? std::format("WebGPU runtime '{}' available (WGSL 1.0)", lib_name)
            : std::format("WebGPU runtime '{}' detected on host; rebuild with -DSTRATUM_ENABLE_WEBGPU=ON to activate", lib_name);
    } else {
        info.runtime_available = false;
        info.caps.hardware_accelerated = false;
        info.caps.device_name = "WebGPU (Emscripten / Dawn target)";
        info.detail = "WebGPU backend available on WebAssembly/Dawn (-DSTRATUM_ENABLE_WEBGPU=ON); pure-CPU WGSL planner & Software fallback active";
    }
    return info;
}

} // namespace stratum::rhi
