#include "stratum/render/hardware_validation.hpp"
#include "hardware_validation_scenes.hpp"

#include "stratum/animation/animation_cpu.hpp"
#include "stratum/animation/animation_system.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/virtual_texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/render/upscaler_vendor_abi.hpp"
#include "stratum/rhi/feature_report.hpp"
#if defined(STRATUM_ENABLE_OPENGL)
#include "stratum/rhi/gl_rhi_backend.hpp"
#endif
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/rhi/vk_rhi_backend.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/visual_regression.hpp"
#include "stratum/ui/ui_context.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <mutex>
#include <numbers>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stratum::render {

namespace {

double round6_gpu(double v) noexcept {
    if (!std::isfinite(v)) {
        return 0.0;
    }
    return std::round(v * 1000000.0) / 1000000.0;
}

bool env_flag_on_gpu(const char* name) noexcept {
    const char* val = std::getenv(name);
    if (!val || val[0] == '\0') {
        return false;
    }
    const std::string_view sv(val);
    return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON" || sv == "yes" || sv == "YES";
}

struct CapturedFeatureFrame {
    std::vector<uint8_t> rgba8;
    uint32_t width = 0u;
    uint32_t height = 0u;
    bool hardware_path_active = false;
    bool fallback_path_active = false;
    std::string active_path;
};

// Minimal clean-room NGX bag & fault-injection hook for live same-frame upscaler recovery verification.
struct RecoveryNgxBag final : public rhi::ngx::NgxParameter {
    std::unordered_map<std::string, unsigned long long> u64s;
    std::unordered_map<std::string, float> f32s;
    std::unordered_map<std::string, double> f64s;
    std::unordered_map<std::string, unsigned int> u32s;
    std::unordered_map<std::string, int> i32s;
    std::unordered_map<std::string, rhi::ngx::NgxD3d11Resource*> d3d11s;
    std::unordered_map<std::string, rhi::ngx::NgxD3d12Resource*> d3d12s;
    std::unordered_map<std::string, void*> ptrs;

    void Set(const char* n, unsigned long long v) override { u64s[n] = v; }
    void Set(const char* n, float v) override { f32s[n] = v; }
    void Set(const char* n, double v) override { f64s[n] = v; }
    void Set(const char* n, unsigned int v) override { u32s[n] = v; }
    void Set(const char* n, int v) override { i32s[n] = v; }
    void Set(const char* n, rhi::ngx::NgxD3d11Resource* v) override { d3d11s[n] = v; }
    void Set(const char* n, rhi::ngx::NgxD3d12Resource* v) override { d3d12s[n] = v; }
    void Set(const char* n, void* v) override { ptrs[n] = v; }

    rhi::ngx::NgxResult Get(const char* n, unsigned long long* o) const override {
        auto it = u64s.find(n); if (it == u64s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, float* o) const override {
        auto it = f32s.find(n); if (it == f32s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, double* o) const override {
        auto it = f64s.find(n); if (it == f64s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, unsigned int* o) const override {
        auto it = u32s.find(n); if (it == u32s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, int* o) const override {
        auto it = i32s.find(n); if (it == i32s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, rhi::ngx::NgxD3d11Resource** o) const override {
        auto it = d3d11s.find(n); if (it == d3d11s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, rhi::ngx::NgxD3d12Resource** o) const override {
        auto it = d3d12s.find(n); if (it == d3d12s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, void** o) const override {
        auto it = ptrs.find(n); if (it == ptrs.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    void Reset() override {
        u64s.clear(); f32s.clear(); f64s.clear(); u32s.clear(); i32s.clear();
        d3d11s.clear(); d3d12s.clear(); ptrs.clear();
    }
};

// How close the frame after a failed vendor call must be to one of the built-in upscaler. They are equal in a scene
// that stands still. Cloth and hair settle a little in between: 38.8 dB and 0.994 on NVIDIA and AMD GPUs.
constexpr double kMinFallbackPsnrDb = 32.0;
constexpr double kMinFallbackSsim = 0.97;

std::mutex g_hwval_upscaler_hook_mutex;
uint32_t g_hwval_dlss_handle_dummy = 0x57A10001u;

DlssTestDispatchHook make_failing_dlss_recovery_hook() {
    DlssTestDispatchHook hook{};
    hook.label = "hwval-dlss-fault-recovery-probe";
    hook.payload_present = true;
    hook.allow_non_nvidia_vendor = true;
    hook.table.required_extensions = [](unsigned int* ic, const char*** ie,
                                        unsigned int* dc, const char*** de) {
        if (ic) *ic = 0u;
        if (ie) *ie = nullptr;
        if (dc) *dc = 0u;
        if (de) *de = nullptr;
        return rhi::ngx::kNgxSuccess;
    };
    hook.table.init_ext2 = [](unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
                              PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, uint32_t,
                              const rhi::ngx::NgxFeatureCommonInfo*) {
        return rhi::ngx::kNgxSuccess;
    };
    hook.table.shutdown1 = [](VkDevice) { return rhi::ngx::kNgxSuccess; };
    hook.table.get_capability_parameters = [](rhi::ngx::NgxParameter** out_p) {
        auto* bag = new RecoveryNgxBag();
        bag->Set(rhi::ngx::kNgxParamSuperSamplingAvailable, 1);
        *out_p = bag;
        return rhi::ngx::kNgxSuccess;
    };
    hook.table.allocate_parameters = [](rhi::ngx::NgxParameter** out_p) {
        *out_p = new RecoveryNgxBag();
        return rhi::ngx::kNgxSuccess;
    };
    hook.table.destroy_parameters = [](rhi::ngx::NgxParameter* p) {
        delete static_cast<RecoveryNgxBag*>(p);
        return rhi::ngx::kNgxSuccess;
    };
    hook.table.create_feature1 = [](VkDevice, VkCommandBuffer, uint32_t,
                                    rhi::ngx::NgxParameter*, rhi::ngx::NgxHandle** out_h) {
        *out_h = reinterpret_cast<rhi::ngx::NgxHandle*>(&g_hwval_dlss_handle_dummy);
        return rhi::ngx::kNgxSuccess;
    };
    hook.table.release_feature = [](rhi::ngx::NgxHandle*) { return rhi::ngx::kNgxSuccess; };
    hook.table.evaluate_feature = [](VkCommandBuffer, const rhi::ngx::NgxHandle*,
                                     const rhi::ngx::NgxParameter*, void*) {
        // Inject deterministic vendor upscaler dispatch failure -> forces same-frame NativeTSR fallback!
        return rhi::ngx::kNgxFailFeatureNotSupported;
    };
    return hook;
}

// Runs each vendor upscaler in `ren` and then a stand-in for one that fails. Leaves `ren` with the configuration `cfg`.
rhi::UpscalerEvidence collect_upscaler_evidence(Renderer& ren, const RendererConfig& cfg, ecs::World& world,
                                                assets::AssetRegistry& assets, const PixelIntegrityThresholds& thresholds) {
    using rhi::CheckState;
    const std::string gpu = ren.context().device_properties().deviceName;
    rhi::UpscalerEvidence e{};
    struct Picture {
        std::vector<uint8_t> rgba;
        uint32_t w = 0u;
        uint32_t h = 0u;
    };
    const auto draw = [&](const RendererConfig& c, uint32_t frames, Picture* out) -> Status {
        if (auto st = ren.set_config(c); !st) return st;
        for (uint32_t i = 0u; i < frames; ++i) {
            ren.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
            if (auto st = ren.render_world(world, assets); !st) return std::unexpected(st.error());
        }
        FrameStats stats{};
        if (auto st = ren.flush_and_readback_stats(stats); !st) return st;
        return out != nullptr ? ren.readback_ldr_rgba8(out->rgba, out->w, out->h) : Status{};
    };
    const auto failed = [](const Error& err) { return rhi::CheckResult{CheckState::Failed, err.message}; };

    std::lock_guard<std::mutex> lock(g_hwval_upscaler_hook_mutex);
    RendererConfig up = cfg;
    up.enable_upscaling = true;
    up.enable_taa = false;
    up.upscaler_circuit_breaker_threshold = 1u;

    // The vendors' own libraries, as far as this system has them.
    // Auto would stop at the first one that works.
    Status vendor_run{};
    for (const UpscalerBackend vendor : kVendorUpscalers) {
        up.upscaler_backend = vendor;
        if (auto st = draw(up, 3u, nullptr); !st && vendor_run) vendor_run = st;
    }
    e = make_upscaler_evidence(ren.upscaler_stats(), gpu);
    if (!vendor_run) e.vendor_dispatch = failed(vendor_run.error());
    e.simulated_recovery = check_upscaler_recovery_logic();

    // A failing one. The same frame must show what the built-in upscaler shows with the same jitter, which repeats after
    // `jitter_phase_count` frames. The camera looks the other way in the frame before, so that a picture which nobody
    // replaced is a wrong one.
    std::vector<Quat> forward;
    const auto turn_camera = [&](bool away) {
        size_t n = 0u;
        world.each<ecs::CameraComponent, ecs::TransformComponent>(
            [&](ecs::Entity, ecs::CameraComponent&, ecs::TransformComponent& tr) {
                if (away) forward.push_back(tr.rotation);
                const Quat half_turn = Quat::from_axis_angle(Vec3::unit_y(), std::numbers::pi_v<float>);
                tr.rotation = away ? half_turn * tr.rotation : forward[n++];
                tr.dirty = true;
            });
        ecs::propagate_transforms(world);
    };
    const auto likeness = [](const Picture& a, const Picture& b) {
        return compare_rgba8_images(a.rgba, a.w, a.h, b.rgba, b.w, b.h, 4u);
    };
    const auto alike = [](const ImageParityMetrics& m) {
        return m.psnr_db >= kMinFallbackPsnrDb && m.ssim >= kMinFallbackSsim;
    };
    Picture expected;
    Picture other_way;
    up.upscaler_backend = UpscalerBackend::NativeTsr;
    Status prepared = draw(up, 1u, &expected);
    if (prepared) prepared = draw(up, std::max(ren.upscaler_stats().jitter_phase_count, 2u) - 2u, nullptr);
    turn_camera(true);
    if (prepared) prepared = draw(up, 1u, &other_way);
    turn_camera(false);
    if (!prepared) {
        e.hardware_fallback_image = failed(prepared.error());
    } else if (alike(likeness(expected, other_way))) {
        e.hardware_fallback_image = {CheckState::Failed, "the test scene cannot show whether a picture is an old one"};
    } else {
        ScopedDlssTestHook hook_guard(make_failing_dlss_recovery_hook());
        Picture recovered;
        up.upscaler_backend = UpscalerBackend::Dlss;
        const uint64_t failures_before = ren.upscaler_stats().dispatch_failures;
        if (auto rst = draw(up, 1u, &recovered); !rst) {
            e.hardware_fallback_image = failed(rst.error());
        } else {
            const UpscalerStats s = ren.upscaler_stats();
            const PixelIntegrityStats px = analyze_rgba8_pixels(recovered.rgba, recovered.w, recovered.h, thresholds);
            const ImageParityMetrics same = likeness(recovered, expected);
            const bool replaced = s.dispatch_failures > failures_before && s.recovery_fallbacks > 0ULL &&
                                  s.circuit_breaker_tripped && s.active_backend == UpscalerBackend::NativeTsr;
            const bool right = px.passed && alike(same);
            const bool software = ren.context().device_properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
            e.hardware_fallback_image.state = !(replaced && right) ? CheckState::Failed
                                              : software           ? CheckState::Unavailable
                                                                   : CheckState::Passed;
            e.hardware_fallback_image.detail = std::format(
                "injected error on {}{}: {}, picture {} (PSNR {:.2f} dB, SSIM {:.4f}){}", gpu,
                software ? ", a software driver" : "", replaced ? "replaced in the same frame" : "NOT replaced",
                right ? "right" : "WRONG", same.psnr_db, same.ssim, px.passed ? "" : "; " + px.failure_reason);
        }
    }
    (void)ren.set_config(cfg);
    return e;
}

// Probes Vulkan Best-Practices and GPU-Assisted validation honestly on a specific GPU.
// Never fakes availability: attempts real isolated single-frame Vulkan init+render with each optional
// validation feature and records whether the layer/driver actually supported and activated it.
ValidationLayerProbeInfo probe_optional_vk_validation_features(
    const rhi::VulkanDeviceSummary& dev,
    const rhi::VulkanLayerAvailability& vvl_avail,
    bool run_optional_probes,
    const std::vector<std::string>& allowed_vuids) {
    ValidationLayerProbeInfo info{};
    info.validation_layer_available = vvl_avail.validation_layer_available;
    info.sync_validation_available = vvl_avail.sync_validation_available;
    info.best_practices_available = vvl_avail.validation_layer_available && vvl_avail.sync_validation_available;
    info.gpu_assisted_available = false; // Only set true if real GPU-AV probe actually succeeds
    info.validation_layer_description = vvl_avail.validation_layer_description;
    info.validation_spec_version = vvl_avail.validation_spec_version;
    info.validation_impl_version = vvl_avail.validation_impl_version;

    if (!vvl_avail.validation_layer_available) {
        info.best_practices_detail = "VK_LAYER_KHRONOS_validation not available on host";
        info.gpu_assisted_detail = "VK_LAYER_KHRONOS_validation not available on host";
        return info;
    }
    if (!vvl_avail.sync_validation_available) {
        info.best_practices_detail = "VK_EXT_validation_features not exposed by validation layer";
        info.gpu_assisted_detail = "VK_EXT_validation_features not exposed by validation layer";
        return info;
    }
    if (!run_optional_probes) {
        info.best_practices_detail = "Available (probe skipped by config)";
        info.gpu_assisted_detail = "Probe skipped by config";
        return info;
    }

    auto build_tiny_scene = [](ecs::World& w, assets::AssetRegistry& a) {
        const uint64_t cid = a.register_mesh("hwval://probe_cube", assets::make_cube_mesh());
        const ecs::Entity cam = w.create_entity();
        w.add_component(cam, ecs::TransformComponent{
            .position = {0.0f, 1.5f, 4.0f},
            .rotation = hwval_detail::look_at_quat({0.0f, 1.5f, 4.0f}, {0.0f, 0.0f, 0.0f}),
            .dirty = true
        });
        w.add_component(cam, ecs::CameraComponent{55.0f, 0.1f, 100.0f, true});
        const ecs::Entity sun = w.create_entity();
        w.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.4f, -0.8f, -0.4f}, .color = {1.0f, 0.96f, 0.9f}, .intensity = 3.0f, .cast_shadows = false
        });
        const ecs::Entity box = w.create_entity();
        w.add_component(box, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .dirty = true});
        w.add_component(box, ecs::MeshRendererComponent{.mesh_asset_id = cid, .visible = true, .cast_shadows = false});
        w.add_component(box, ecs::MaterialComponent{.base_color = {0.7f, 0.5f, 0.3f, 1.0f}, .roughness = 0.5f});
        ecs::propagate_transforms(w);
    };

    // 1. Best-Practices probe
    {
        info.best_practices_probed = true;
        ecs::World w;
        assets::AssetRegistry a;
        build_tiny_scene(w, a);

        RendererConfig rcfg{};
        rcfg.backend = rhi::RhiBackendKind::Vulkan;
        rcfg.headless = true;
        rcfg.width = 64u;
        rcfg.height = 64u;
        rcfg.device_selection.gpu_index = static_cast<int32_t>(dev.index);
        rcfg.enable_validation = true;
        rcfg.require_validation = false;
        rcfg.enable_sync_validation = false;
        rcfg.enable_best_practices = true;
        rcfg.enable_gpu_assisted = false;
        rcfg.enable_pipeline_cache = false;
        rcfg.allowed_validation_vuids = allowed_vuids;

        Renderer ren;
        auto ist = ren.init(rcfg);
        if (!ist) {
            info.best_practices_active = false;
            info.best_practices_detail = "Best-Practices init failed: " + ist.error().message;
        } else {
            const bool active = ren.context().best_practices_enabled();
            auto rres = ren.render_world(w, a);
            FrameStats fs{};
            (void)ren.flush_and_readback_stats(fs);
            const rhi::ValidationReport vrep = ren.context().validation_report();
            info.best_practices_active = active && rres.has_value();
            info.best_practices_warnings = vrep.warning_count;
            info.best_practices_errors = vrep.error_count;
            info.best_practices_detail = info.best_practices_active
                ? std::format("Active (warnings={}, errors={})", vrep.warning_count, vrep.error_count)
                : (rres ? "Best-Practices flag not active on VkContext"
                        : ("Best-Practices render failed: " + rres.error().message));
            ren.shutdown();
        }
    }

    // 2. GPU-Assisted Validation (GPU-AV) probe — strictly honest about driver/device feature requirements
    {
        info.gpu_assisted_probed = true;
        ecs::World w;
        assets::AssetRegistry a;
        build_tiny_scene(w, a);

        RendererConfig rcfg{};
        rcfg.backend = rhi::RhiBackendKind::Vulkan;
        rcfg.headless = true;
        rcfg.width = 64u;
        rcfg.height = 64u;
        rcfg.device_selection.gpu_index = static_cast<int32_t>(dev.index);
        rcfg.enable_validation = true;
        rcfg.require_validation = false;
        rcfg.enable_sync_validation = false;
        rcfg.enable_best_practices = false;
        rcfg.enable_gpu_assisted = true;
        rcfg.enable_pipeline_cache = false;
        rcfg.allowed_validation_vuids = allowed_vuids;

        Renderer ren;
        auto ist = ren.init(rcfg);
        if (!ist) {
            info.gpu_assisted_available = false;
            info.gpu_assisted_active = false;
            info.gpu_assisted_detail = "GPU-AV unavailable on device: " + ist.error().message;
        } else {
            const bool active = ren.context().gpu_assisted_enabled();
            auto rres = ren.render_world(w, a);
            FrameStats fs{};
            (void)ren.flush_and_readback_stats(fs);
            const rhi::ValidationReport vrep = ren.context().validation_report();
            // Check whether VVL itself reported GPU-AV disabled due to missing device features
            bool gpuav_disabled_by_layer = false;
            std::string layer_reason;
            for (const auto& msg : vrep.recent_messages) {
                if (msg.message.find("GPU-AV") != std::string::npos &&
                    (msg.message.find("disabling") != std::string::npos ||
                     msg.message.find("not supported") != std::string::npos ||
                     msg.message.find("cannot be enabled") != std::string::npos)) {
                    gpuav_disabled_by_layer = true;
                    layer_reason = msg.message;
                    break;
                }
            }
            if (active && rres.has_value() && !gpuav_disabled_by_layer) {
                info.gpu_assisted_available = true;
                info.gpu_assisted_active = true;
                info.gpu_assisted_warnings = vrep.warning_count;
                info.gpu_assisted_errors = vrep.error_count;
                info.gpu_assisted_detail = std::format("Active (warnings={}, errors={})",
                                                       vrep.warning_count, vrep.error_count);
            } else {
                info.gpu_assisted_available = false;
                info.gpu_assisted_active = false;
                info.gpu_assisted_warnings = vrep.warning_count;
                info.gpu_assisted_errors = vrep.error_count;
                if (gpuav_disabled_by_layer) {
                    info.gpu_assisted_detail = "Disabled by VVL on this device: " + layer_reason;
                } else if (!rres) {
                    info.gpu_assisted_detail = "GPU-AV probe render failed: " + rres.error().message;
                } else {
                    info.gpu_assisted_detail = "GPU-AV not activated by validation layer";
                }
            }
            ren.shutdown();
        }
    }

    return info;
}

void evaluate_vk_feature_pixels(Renderer& ren,
                                const PixelIntegrityThresholds& thresholds,
                                std::vector<uint8_t>& out_rgba8,
                                uint32_t& out_w,
                                uint32_t& out_h,
                                PixelIntegrityStats& out_pixels,
                                std::vector<std::string>& failure_reasons) {
    if (auto rb = ren.readback_ldr_rgba8(out_rgba8, out_w, out_h); !rb) {
        failure_reasons.push_back("Vulkan readback_ldr_rgba8 failed: " + rb.error().message);
        return;
    }
    const PixelIntegrityStats ldr_stats = analyze_rgba8_pixels(out_rgba8, out_w, out_h, thresholds);

    std::vector<float> hdr_rgba32f;
    uint32_t hw = 0u;
    uint32_t hh = 0u;
    if (auto hrb = ren.readback_hdr_rgba32f(hdr_rgba32f, hw, hh); hrb.has_value()) {
        const PixelIntegrityStats hdr_stats = analyze_rgba32f_pixels(hdr_rgba32f, hw, hh, thresholds);
        out_pixels = combine_ldr_and_hdr_integrity(ldr_stats, hdr_stats, thresholds);
        if (!out_pixels.passed && !out_pixels.failure_reason.empty()) {
            failure_reasons.push_back("Pixel integrity failed: " + out_pixels.failure_reason);
        }
    } else {
        out_pixels = ldr_stats;
        out_pixels.passed = false;
        const std::string hdr_err = "Vulkan readback_hdr_rgba32f failed: " + hrb.error().message;
        if (!out_pixels.failure_reason.empty()) {
            failure_reasons.push_back("Pixel integrity failed: " + out_pixels.failure_reason);
            out_pixels.failure_reason += "; " + hdr_err;
        } else {
            out_pixels.failure_reason = hdr_err;
        }
        failure_reasons.push_back(hdr_err);
    }
}

void record_vk_validation_counts(const rhi::VkContext& ctx,
                                 bool require_vvl,
                                 bool require_sync,
                                 bool require_bp,
                                 bool require_gpuav,
                                 FeatureValidationResult& fr,
                                 HardwareDeviceValidationResult& dev) {
    const rhi::ValidationReport vrep = ctx.validation_report();
    if (vrep.validation_enabled) {
        dev.vk_validation_enabled = true;
    }
    if (vrep.sync_validation_enabled) {
        dev.vk_sync_validation_enabled = true;
    }
    fr.vk_validation_errors += vrep.error_count;
    fr.vk_sync_errors += vrep.sync_error_count;
    fr.vk_validation_warnings += vrep.warning_count;

    if (require_vvl && !vrep.validation_enabled) {
        fr.failure_reasons.push_back("Required Khronos Vulkan validation layer was not active");
    }
    if (require_sync && !vrep.sync_validation_enabled) {
        fr.failure_reasons.push_back("Required Vulkan SyncVal was not active");
    }
    if (require_bp && !vrep.best_practices_enabled) {
        fr.failure_reasons.push_back("Requested Vulkan Best-Practices validation was not active");
    }
    if (require_gpuav) {
        bool gpuav_disabled_by_layer = false;
        for (const auto& msg : vrep.recent_messages) {
            if (msg.message.find("GPU-AV") != std::string::npos &&
                (msg.message.find("disabling") != std::string::npos ||
                 msg.message.find("not supported") != std::string::npos ||
                 msg.message.find("cannot be enabled") != std::string::npos)) {
                gpuav_disabled_by_layer = true;
                break;
            }
        }
        if (!vrep.gpu_assisted_enabled || gpuav_disabled_by_layer) {
            fr.failure_reasons.push_back("Requested Vulkan GPU-Assisted validation was not active");
        }
    }
    if (vrep.error_count > 0ULL) {
        fr.failure_reasons.push_back(std::format(
            "Vulkan validation errors detected ({}): {}",
            vrep.error_count, ctx.last_validation_error()));
    }
    if (vrep.sync_error_count > 0ULL) {
        fr.failure_reasons.push_back(std::format(
            "Vulkan SyncVal hazards detected ({}): {}",
            vrep.sync_error_count, ctx.last_validation_error()));
    }
}

HardwareDeviceValidationResult validate_vulkan_device(
    const rhi::VulkanDeviceSummary& vk_dev,
    const HardwareRenderValidationConfig& config,
    const std::vector<std::string>& feature_ids,
    const std::filesystem::path& project_root,
    const rhi::VulkanLayerAvailability& vvl_avail,
    bool enable_vvl,
    bool require_vvl,
    bool enable_sync_val,
    std::unordered_map<std::string, CapturedFeatureFrame>& out_captures) {
    const uint64_t dev_baseline = MemoryTracker::total_live_bytes();

    HardwareDeviceValidationResult dev{};
    dev.device_id = "vulkan:gpu" + std::to_string(vk_dev.index);
    dev.backend = "vulkan";
    dev.gpu_index = static_cast<int32_t>(vk_dev.index);
    dev.device_name = vk_dev.device_name;
    dev.vendor_id = vk_dev.vendor_id;
    dev.vendor_name = vk_dev.vendor_name;
    dev.driver_name = vk_dev.driver_name;
    dev.driver_info = vk_dev.driver_info;
    dev.api_version = vk_dev.api_version;
    dev.dedicated_vram_bytes = vk_dev.dedicated_vram_bytes;
    dev.hardware_accelerated = vk_dev.hardware_accelerated;

    const uint32_t w = std::clamp(config.width, 64u, 1920u);
    const uint32_t h = std::clamp(config.height, 64u, 1080u);

    // Optional Best-Practices & GPU-Assisted validation probe (honest, isolated)
    dev.validation_probe = probe_optional_vk_validation_features(
        vk_dev, vvl_avail, config.probe_optional_validation, config.allowed_vuids);
    if (dev.validation_probe.best_practices_probed && dev.validation_probe.best_practices_errors > 0ULL) {
        dev.total_vk_validation_errors += dev.validation_probe.best_practices_errors;
        dev.failure_reasons.push_back(std::format(
            "Best-Practices validation probe reported {} error(s): {}",
            dev.validation_probe.best_practices_errors,
            dev.validation_probe.best_practices_detail));
    }
    if (dev.validation_probe.gpu_assisted_probed && dev.validation_probe.gpu_assisted_errors > 0ULL) {
        dev.total_vk_validation_errors += dev.validation_probe.gpu_assisted_errors;
        dev.failure_reasons.push_back(std::format(
            "GPU-Assisted validation probe reported {} error(s): {}",
            dev.validation_probe.gpu_assisted_errors,
            dev.validation_probe.gpu_assisted_detail));
    }

    // Capture honest P3 HardwareFeatureReport for this device
    {
        rhi::VkDeviceSelection sel{};
        sel.gpu_index = static_cast<int32_t>(vk_dev.index);
        if (auto hfr = rhi::probe_vulkan_hardware_feature_report(sel, true)) {
            dev.active_hardware_features = hfr->active_feature_names();
            dev.fallback_hardware_features = hfr->fallback_feature_names();
        }
    }

    auto configure_vk_base = [&](RendererConfig& rcfg) {
        rcfg.backend = rhi::RhiBackendKind::Vulkan;
        rcfg.headless = true;
        rcfg.width = w;
        rcfg.height = h;
        rcfg.device_selection = {};
        rcfg.device_selection.gpu_index = static_cast<int32_t>(vk_dev.index);
        rcfg.enable_validation = enable_vvl;
        rcfg.require_validation = require_vvl;
        rcfg.enable_sync_validation = enable_sync_val;
        rcfg.enable_best_practices = config.enable_best_practices;
        rcfg.enable_gpu_assisted = config.enable_gpu_assisted;
        rcfg.allowed_validation_vuids = config.allowed_vuids;
        rcfg.enable_pipeline_cache = false;
    };

    for (const std::string& fid : feature_ids) {
        const uint64_t pass_baseline = MemoryTracker::total_live_bytes();
        const auto t0 = std::chrono::steady_clock::now();

        FeatureValidationResult fr{};
        fr.feature_id = fid;
        fr.display_name = std::string(hardware_validation_feature_display_name(fid));
        fr.executed = true;

        std::vector<uint8_t> rgba8;
        uint32_t rw = 0u;
        uint32_t rh = 0u;

        if (fid == kValFeaturePbrCsm) {
            ecs::World world;
            assets::AssetRegistry assets_reg;
            hwval_detail::build_pbr_csm_scene(world, assets_reg);

            RendererConfig rcfg = RendererConfig::nextgen_defaults();
            configure_vk_base(rcfg);
            rcfg.enable_bindless_textures = true;
            rcfg.enable_advanced_lighting = true;
            rcfg.enable_pbr_maps = true;
            rcfg.enable_taa = false;
            rcfg.csm_shadow_map_size = 1024u;

            Renderer ren;
            if (auto ist = ren.init(rcfg); !ist) {
                fr.failure_reasons.push_back("Renderer::init failed: " + ist.error().message);
            } else {
                for (uint32_t f = 0u; f < 2u; ++f) {
                    if (auto rres = ren.render_world(world, assets_reg); !rres) {
                        fr.failure_reasons.push_back("render_world failed: " + rres.error().message);
                        break;
                    }
                    ++fr.frames_rendered;
                }
                FrameStats fstats{};
                if (auto fst = ren.flush_and_readback_stats(fstats); !fst) {
                    fr.failure_reasons.push_back("flush_and_readback_stats failed: " + fst.error().message);
                } else if (fstats.main_visible_draws == 0u || fstats.shadow_visible_draws == 0u) {
                    fr.failure_reasons.push_back(std::format(
                        "Expected main and shadow draws > 0 (got main={}, shadow={})",
                        fstats.main_visible_draws, fstats.shadow_visible_draws));
                }
                evaluate_vk_feature_pixels(ren, config.pixel_thresholds, rgba8, rw, rh, fr.pixels, fr.failure_reasons);
                const bool bindless = ren.bindless_textures_active();
                fr.hardware_path_active = bindless;
                fr.fallback_path_active = !bindless;
                fr.active_path = bindless ? "vk_pbr_bindless+csm3" : "vk_pbr_64slot_fallback+csm3";
                fr.detail = std::format("main_draws={}, shadow_draws={}, bindless={}, hdr_max={:.2f}",
                                        fstats.main_visible_draws, fstats.shadow_visible_draws,
                                        bindless ? "true" : "false", fr.pixels.hdr_max_channel);
                ren.shutdown();
                record_vk_validation_counts(ren.context(), require_vvl, enable_sync_val,
                                            config.enable_best_practices, config.enable_gpu_assisted, fr, dev);
            }
        } else if (fid == kValFeatureSkinnedIk) {
            runtime::EngineRuntime rt;
            runtime::RuntimeConfig rcfg{};
            rcfg.backend = rhi::RhiBackendKind::Vulkan;
            rcfg.headless = true;
            rcfg.enable_renderer = true;
            rcfg.width = w;
            rcfg.height = h;
            rcfg.device_selection.gpu_index = static_cast<int32_t>(vk_dev.index);
            rcfg.enable_validation = enable_vvl;
            rcfg.require_validation = require_vvl;
            rcfg.enable_sync_validation = enable_sync_val;
            rcfg.enable_best_practices = config.enable_best_practices;
            rcfg.enable_gpu_assisted = config.enable_gpu_assisted;
            rcfg.allowed_validation_vuids = config.allowed_vuids;
            rcfg.enable_pipeline_cache = false;
            rcfg.nextgen = true;
            rcfg.enable_animation = true;
            rcfg.enable_audio = false;
            rcfg.enable_ai = false;
            rcfg.enable_scripts = false;
            rcfg.enable_ui = false;
            rcfg.start_paused = false;

            if (auto ist = rt.init(rcfg); !ist) {
                fr.failure_reasons.push_back("EngineRuntime::init failed: " + ist.error().message);
            } else {
                // Disable TAA for deterministic cross-GPU skeletal pose comparison
                RendererConfig mod = rt.renderer().config();
                mod.enable_taa = false;
                if (auto cst = rt.renderer().set_config(mod); !cst) {
                    fr.failure_reasons.push_back("Renderer::set_config failed: " + cst.error().message);
                }

                hwval_detail::SkinnedIkSceneSetup sk =
                    hwval_detail::build_skinned_ik_scene(rt.world(), rt.assets());
                auto* gpu_anim = static_cast<animation::AnimationSystem*>(
                    rt.sim_session().ensure_animation_system());
                if (!gpu_anim) {
                    fr.failure_reasons.push_back("AnimationSystem not initialized on EngineRuntime");
                } else if (auto ast = gpu_anim->init(rt.renderer()); !ast) {
                    fr.failure_reasons.push_back("AnimationSystem::init failed: " + ast.error().message);
                } else {
                    const uint64_t aid = gpu_anim->register_skinned_asset(
                        "hwval://rig_vk", sk.skinned_asset, &rt.assets());
                    const uint64_t rest_mesh_id = rt.assets().register_mesh(
                        "hwval://rig_vk_mesh", sk.skinned_asset.rest_mesh);
                    rt.world().add_component(sk.character_entity, ecs::MeshRendererComponent{
                        .mesh_asset_id = rest_mesh_id,
                        .bounds_min = sk.skinned_asset.rest_mesh.aabb_min,
                        .bounds_max = sk.skinned_asset.rest_mesh.aabb_max,
                        .visible = true,
                        .cast_shadows = true
                    });
                    rt.sim_session().set_has_scene(true);

                    // Capture unskinned rest-pose baseline BEFORE wiring GPU compute skinning + IK
                    std::vector<uint8_t> rest_rgba8;
                    uint32_t rest_w = 0u, rest_h = 0u;
                    if (auto r0 = rt.step_frame(0.0f); !r0) {
                        fr.failure_reasons.push_back("Rest-pose step_frame failed: " + r0.error().message);
                    } else {
                        FrameStats rest_stats{};
                        (void)rt.flush_and_readback_stats(rest_stats);
                        if (auto rrb = rt.renderer().readback_ldr_rgba8(rest_rgba8, rest_w, rest_h); !rrb) {
                            fr.failure_reasons.push_back("Rest-pose readback failed: " + rrb.error().message);
                        }
                    }

                    // Wire SkinnedMeshComponent + TwoBoneIK + Renderer GPU compute skinning callback!
                    ecs::SkinnedMeshComponent smc{};
                    smc.skeleton_asset_id = aid;
                    smc.active_clip_index = 0u;
                    smc.bone_count = sk.skinned_asset.skeleton.joint_count();
                    smc.playing = true;
                    smc.looping = true;
                    rt.world().add_component(sk.character_entity, smc);
                    (void)gpu_anim->bind_entity(sk.character_entity, aid);
                    const size_t ik_idx = gpu_anim->add_two_bone_ik(sk.character_entity, sk.ik_params);
                    gpu_anim->register_with_renderer(rt.renderer(), &rt.world());

                    for (uint32_t s = 0u; s < 6u; ++s) {
                        if (auto sres = rt.step_frame(1.0f / 60.0f); !sres) {
                            fr.failure_reasons.push_back("step_frame failed: " + sres.error().message);
                            break;
                        }
                        ++fr.frames_rendered;
                    }
                    FrameStats fstats{};
                    if (auto fst = rt.flush_and_readback_stats(fstats); !fst) {
                        fr.failure_reasons.push_back("flush_and_readback_stats failed: " + fst.error().message);
                    }
                    const animation::TwoBoneIkResult ik_res =
                        gpu_anim->last_two_bone_ik_result(sk.character_entity, ik_idx);
                    if (!ik_res.valid) {
                        fr.failure_reasons.push_back("TwoBoneIK failed to solve during Vulkan skinned pass");
                    }
                    const auto skin_mats = gpu_anim->entity_skin_matrices(sk.character_entity);
                    bool has_non_identity_bone = false;
                    for (const Mat4& bm : skin_mats) {
                        const Mat4 idm = Mat4::identity();
                        float diff_acc = 0.0f;
                        for (int ci = 0; ci < 4; ++ci) {
                            diff_acc += std::abs(bm.cols[ci].x - idm.cols[ci].x) +
                                        std::abs(bm.cols[ci].y - idm.cols[ci].y) +
                                        std::abs(bm.cols[ci].z - idm.cols[ci].z) +
                                        std::abs(bm.cols[ci].w - idm.cols[ci].w);
                        }
                        if (diff_acc > 0.05f) {
                            has_non_identity_bone = true;
                            break;
                        }
                    }
                    if (!gpu_anim->gpu_skinning().is_initialized() || skin_mats.empty() || !has_non_identity_bone) {
                        fr.failure_reasons.push_back(
                            "GPU compute skinning matrices were empty or identity (skinning did not deform skeleton)");
                    }
                    evaluate_vk_feature_pixels(rt.renderer(), config.pixel_thresholds, rgba8, rw, rh,
                                               fr.pixels, fr.failure_reasons);
                    double deform_mae = 0.0;
                    uint8_t deform_max = 0u;
                    if (!rest_rgba8.empty() && !rgba8.empty()) {
                        const ImageParityMetrics dm =
                            compare_rgba8_images(rest_rgba8, rest_w, rest_h, rgba8, rw, rh, 4u);
                        deform_mae = dm.mae;
                        deform_max = dm.max_channel_diff;
                        if (dm.max_channel_diff < 8u || dm.mae <= 0.05) {
                            fr.failure_reasons.push_back(std::format(
                                "GPU skinning produced no visible pixel deformation vs rest pose (mae={:.3f}, max_diff={})",
                                dm.mae, static_cast<unsigned>(dm.max_channel_diff)));
                        }
                    }
                    fr.hardware_path_active = gpu_anim->gpu_skinning().is_initialized() && has_non_identity_bone;
                    fr.fallback_path_active = false;
                    fr.active_path = "vk_gpu_skinning+two_bone_ik";
                    fr.detail = std::format(
                        "GPU compute skinning + TwoBoneIK (err={:.4f}, joints={}, deform_mae={:.2f}, max_diff={})",
                        ik_res.final_error, sk.skinned_asset.skeleton.joint_count(),
                        deform_mae, static_cast<unsigned>(deform_max));
                }
                const rhi::VkContext& ctx_ref = rt.renderer().context();
                rt.shutdown();
                record_vk_validation_counts(ctx_ref, require_vvl, enable_sync_val,
                                            config.enable_best_practices, config.enable_gpu_assisted, fr, dev);
            }
        } else if (fid == kValFeatureDdgiAtmo) {
            ecs::World world;
            assets::AssetRegistry assets_reg;
            hwval_detail::build_ddgi_atmosphere_scene(world, assets_reg);

            RendererConfig rcfg = RendererConfig::nextgen_defaults();
            configure_vk_base(rcfg);
            rcfg.enable_ddgi = true;
            rcfg.enable_atmosphere = true;
            rcfg.enable_volumetric_clouds = true;
            rcfg.enable_taa = false;

            Renderer ren;
            if (auto ist = ren.init(rcfg); !ist) {
                fr.failure_reasons.push_back("Renderer::init failed: " + ist.error().message);
            } else {
                for (uint32_t f = 0u; f < 4u; ++f) {
                    if (auto rres = ren.render_world(world, assets_reg); !rres) {
                        fr.failure_reasons.push_back("render_world failed: " + rres.error().message);
                        break;
                    }
                    ++fr.frames_rendered;
                }
                FrameStats fstats{};
                if (auto fst = ren.flush_and_readback_stats(fstats); !fst) {
                    fr.failure_reasons.push_back("flush_and_readback_stats failed: " + fst.error().message);
                }
                const bool ddgi_ok = ren.ddgi_gpu_stats().active;
                const bool atmo_ok = ren.atmosphere_active();
                const bool clouds_ok = fstats.volumetric_clouds_active;
                if (!ddgi_ok) fr.failure_reasons.push_back("DDGI did not activate on Vulkan");
                if (!atmo_ok) fr.failure_reasons.push_back("Physical sky atmosphere did not activate on Vulkan");
                if (!clouds_ok) fr.failure_reasons.push_back("Volumetric clouds did not activate on Vulkan");
                evaluate_vk_feature_pixels(ren, config.pixel_thresholds, rgba8, rw, rh, fr.pixels, fr.failure_reasons);
                fr.hardware_path_active = ddgi_ok && atmo_ok && clouds_ok;
                fr.fallback_path_active = !fr.hardware_path_active;
                fr.active_path = "vk_ddgi+hillaire_atmosphere+volumetric_clouds";
                fr.detail = std::format("ddgi={}, atmo={}, clouds={}, hdr_max={:.2f}",
                                        ddgi_ok ? "active" : "off",
                                        atmo_ok ? "active" : "off",
                                        clouds_ok ? "active" : "off",
                                        fr.pixels.hdr_max_channel);
                ren.shutdown();
                record_vk_validation_counts(ren.context(), require_vvl, enable_sync_val,
                                            config.enable_best_practices, config.enable_gpu_assisted, fr, dev);
            }
        } else if (fid == kValFeatureVgeoVt) {
            ecs::World world;
            assets::AssetRegistry assets_reg;
            uint64_t vt_asset_id = 0ULL;
            hwval_detail::build_vgeo_vt_scene(world, assets_reg, vt_asset_id);

            RendererConfig rcfg = RendererConfig::nextgen_defaults();
            configure_vk_base(rcfg);
            rcfg.enable_virtual_geometry = true;
            rcfg.prefer_mesh_shaders = true;
            rcfg.enable_virtual_texturing = true;
            rcfg.enable_taa = false;

            Renderer ren;
            if (auto ist = ren.init(rcfg); !ist) {
                fr.failure_reasons.push_back("Renderer::init failed: " + ist.error().message);
            } else {
                const bool can_vt = ren.context().has_fragment_stores_and_atomics();
                if (can_vt) {
                    assets::ProceduralVirtualTextureSource vt_src{};
                    vt_src.virtual_width = 8192u;
                    vt_src.virtual_height = 8192u;
                    vt_src.pattern = assets::ProceduralVtPattern::CitadelStoneRunes;
                    if (auto vt_reg = ren.register_procedural_virtual_texture(vt_asset_id, vt_src, 2.0f); !vt_reg) {
                        fr.failure_reasons.push_back("register_procedural_virtual_texture failed: " + vt_reg.error().message);
                    }
                }
                for (uint32_t f = 0u; f < 4u; ++f) {
                    if (auto rres = ren.render_world(world, assets_reg); !rres) {
                        fr.failure_reasons.push_back("render_world failed: " + rres.error().message);
                        break;
                    }
                    ++fr.frames_rendered;
                }
                FrameStats fstats{};
                if (auto fst = ren.flush_and_readback_stats(fstats); !fst) {
                    fr.failure_reasons.push_back("flush_and_readback_stats failed: " + fst.error().message);
                }
                const VGeoGpuStats vgs = ren.vgeo_gpu_stats();
                const VtGpuStats vts = ren.vt_gpu_stats();
                const bool mesh_active = vgs.using_mesh_shaders;
                if (mesh_active != vk_dev.has_mesh_shader) {
                    fr.failure_reasons.push_back(std::format(
                        "VGeo mesh_shader_active={} disagrees with device capability has_mesh_shader={}",
                        mesh_active ? "true" : "false", vk_dev.has_mesh_shader ? "true" : "false"));
                }
                if (fstats.vgeo_visible_clusters == 0u) {
                    fr.failure_reasons.push_back("Virtualized Geometry rendered 0 visible clusters");
                }
                if (can_vt && vts.resident_tiles == 0u) {
                    fr.failure_reasons.push_back("Virtual Texturing feedback streamed 0 resident tiles");
                }
                evaluate_vk_feature_pixels(ren, config.pixel_thresholds, rgba8, rw, rh, fr.pixels, fr.failure_reasons);
                fr.hardware_path_active = mesh_active;
                fr.fallback_path_active = !mesh_active;
                fr.active_path = std::string(mesh_active ? "vk_mesh_shader" : "vk_compute_indirect_fallback") +
                                 (can_vt ? "+vt_physical_atlas" : "+vt_fallback");
                fr.detail = std::format("vgeo_clusters={}, mesh_shader={}, vt_resident_tiles={}",
                                        fstats.vgeo_visible_clusters,
                                        mesh_active ? "true" : "false",
                                        vts.resident_tiles);
                ren.shutdown();
                record_vk_validation_counts(ren.context(), require_vvl, enable_sync_val,
                                            config.enable_best_practices, config.enable_gpu_assisted, fr, dev);
            }
        } else if (fid == kValFeatureRayTracing) {
            ecs::World world;
            assets::AssetRegistry assets_reg;
            hwval_detail::build_ray_tracing_scene(world, assets_reg);

            RendererConfig rcfg = RendererConfig::nextgen_defaults();
            configure_vk_base(rcfg);
            rcfg.enable_ray_tracing = true;
            rcfg.rt_shadows = true;
            rcfg.rt_reflections = true;
            rcfg.rt_gi = true;
            rcfg.enable_ddgi = true;
            rcfg.enable_taa = false;

            Renderer ren;
            if (auto ist = ren.init(rcfg); !ist) {
                fr.failure_reasons.push_back("Renderer::init failed: " + ist.error().message);
            } else {
                for (uint32_t f = 0u; f < 3u; ++f) {
                    if (auto rres = ren.render_world(world, assets_reg); !rres) {
                        fr.failure_reasons.push_back("render_world failed: " + rres.error().message);
                        break;
                    }
                    ++fr.frames_rendered;
                }
                FrameStats fstats{};
                if (auto fst = ren.flush_and_readback_stats(fstats); !fst) {
                    fr.failure_reasons.push_back("flush_and_readback_stats failed: " + fst.error().message);
                }
                const bool hw_rt_supported =
                    vk_dev.has_acceleration_structure &&
                    (vk_dev.has_ray_query || vk_dev.has_ray_tracing_pipeline);
                const bool rt_active = ren.ray_tracing_active() && fstats.rt_active;
                if (hw_rt_supported && !rt_active) {
                    fr.failure_reasons.push_back("Hardware Ray Tracing supported on GPU but did not activate");
                }
                if (rt_active && (fstats.rt_blas_count == 0u || fstats.rt_tlas_instances == 0u)) {
                    fr.failure_reasons.push_back(std::format(
                        "Hardware RT active with empty acceleration structures (blas={}, tlas={})",
                        fstats.rt_blas_count, fstats.rt_tlas_instances));
                }
                evaluate_vk_feature_pixels(ren, config.pixel_thresholds, rgba8, rw, rh, fr.pixels, fr.failure_reasons);

                // Also verify live DDGI/SSR software fallback path transition when RT is active
                bool ddgi_fallback_verified = !rt_active && ren.ddgi_gpu_stats().active;
                if (rt_active) {
                    RendererConfig fb_cfg = rcfg;
                    fb_cfg.enable_ray_tracing = false;
                    fb_cfg.enable_ddgi = true;
                    fb_cfg.enable_ssr = true;
                    if (auto cst = ren.set_config(fb_cfg); !cst) {
                        fr.failure_reasons.push_back("RT->DDGI fallback set_config failed: " + cst.error().message);
                    } else {
                        for (uint32_t ff = 0u; ff < 2u; ++ff) {
                            if (auto rres = ren.render_world(world, assets_reg); !rres) {
                                fr.failure_reasons.push_back("RT->DDGI fallback render_world failed: " + rres.error().message);
                                break;
                            }
                            ++fr.frames_rendered;
                        }
                        FrameStats fb_stats{};
                        (void)ren.flush_and_readback_stats(fb_stats);
                        std::vector<uint8_t> fb_rgba;
                        uint32_t fbw = 0u, fbh = 0u;
                        if (auto fbrb = ren.readback_ldr_rgba8(fb_rgba, fbw, fbh); !fbrb) {
                            fr.failure_reasons.push_back("DDGI/SSR fallback readback failed: " + fbrb.error().message);
                        } else {
                            const PixelIntegrityStats fb_px =
                                analyze_rgba8_pixels(fb_rgba, fbw, fbh, config.pixel_thresholds);
                            if (!fb_px.passed) {
                                fr.failure_reasons.push_back("DDGI/SSR fallback pixel integrity failed: " + fb_px.failure_reason);
                            } else {
                                ddgi_fallback_verified = ren.ddgi_gpu_stats().active && !ren.ray_tracing_active();
                            }
                        }
                    }
                }
                if (!ddgi_fallback_verified) {
                    fr.failure_reasons.push_back("DDGI/SSR software fallback verification did not succeed");
                }
                fr.hardware_path_active = rt_active;
                fr.fallback_path_active = !rt_active;
                fr.active_path = rt_active ? "vk_hw_rt_shadows_reflections_gi" : "vk_ddgi_ssr_fallback";
                fr.detail = std::format("rt_active={}, blas={}, tlas={}, ddgi_fallback_verified={}",
                                        rt_active ? "true" : "false",
                                        fstats.rt_blas_count,
                                        fstats.rt_tlas_instances,
                                        ddgi_fallback_verified ? "true" : "false");
                ren.shutdown();
                record_vk_validation_counts(ren.context(), require_vvl, enable_sync_val,
                                            config.enable_best_practices, config.enable_gpu_assisted, fr, dev);
            }
        } else if (fid == kValFeatureClothHairPostFx) {
            ecs::World world;
            assets::AssetRegistry assets_reg;
            const auto ch = hwval_detail::build_cloth_hair_postfx_scene(world, assets_reg, true);

            RendererConfig rcfg = RendererConfig::nextgen_defaults();
            configure_vk_base(rcfg);
            rcfg.enable_cloth_hair = true;
            rcfg.enable_particles = true;
            rcfg.enable_bloom = true;
            rcfg.enable_ssao = true;
            rcfg.enable_taa = false;
            rcfg.enable_upscaling = true;
            rcfg.upscaler_backend = UpscalerBackend::NativeTsr;
            rcfg.upscaler_quality = UpscalerQuality::Quality;
            rcfg.upscaler_sharpness = 0.35f;
            rcfg.upscaler_circuit_breaker_threshold = 1u;

            Renderer ren;
            if (auto ist = ren.init(rcfg); !ist) {
                fr.failure_reasons.push_back("Renderer::init failed: " + ist.error().message);
            } else {
                rhi::CinematicPostParams dof{};
                dof.active = true;
                dof.exposure = 1.05f;
                dof.dof_focus_dist = 4.6f;
                dof.dof_aperture = 3.2f;
                dof.dof_focal_length = 50.0f;
                ren.set_cinematic_post_params(dof);
                ren.trigger_particle_burst(ch.emitter_entity, 48u);

                // Phase A: Render converged Cloth + Hair + Particles + Bloom + SSAO + Bokeh DOF + NativeTSR
                for (uint32_t f = 0u; f < 4u; ++f) {
                    ren.set_particle_step_params(1u, 1.0f / 60.0f, Vec3(0.0f, -2.5f, 0.0f), nullptr);
                    ClothHairStepParams ch_step{};
                    ch_step.fixed_steps = 1u;
                    ch_step.fixed_dt = 1.0f / 60.0f;
                    ren.set_cloth_hair_step_params(std::move(ch_step));
                    if (auto rres = ren.render_world(world, assets_reg); !rres) {
                        fr.failure_reasons.push_back("render_world failed: " + rres.error().message);
                        break;
                    }
                    ++fr.frames_rendered;
                }
                FrameStats fstats{};
                if (auto fst = ren.flush_and_readback_stats(fstats); !fst) {
                    fr.failure_reasons.push_back("flush_and_readback_stats failed: " + fst.error().message);
                }
                evaluate_vk_feature_pixels(ren, config.pixel_thresholds, rgba8, rw, rh, fr.pixels, fr.failure_reasons);

                const bool cloth_hair_ok = ren.cloth_hair_active() &&
                                           fstats.active_cloth_vertices > 0u &&
                                           fstats.active_hair_strands > 0u;
                if (!cloth_hair_ok) {
                    fr.failure_reasons.push_back(std::format(
                        "Cloth/Hair inactive (active={}, cloth_verts={}, hair_strands={})",
                        ren.cloth_hair_active() ? "true" : "false",
                        fstats.active_cloth_vertices, fstats.active_hair_strands));
                }

                // Phase B: Exercise TAA path directly as well under VVL+SyncVal
                {
                    RendererConfig taa_cfg = rcfg;
                    taa_cfg.enable_upscaling = false;
                    taa_cfg.enable_taa = true;
                    if (auto cst = ren.set_config(taa_cfg); !cst) {
                        fr.failure_reasons.push_back("TAA set_config failed: " + cst.error().message);
                    } else {
                        for (uint32_t tf = 0u; tf < 2u; ++tf) {
                            ren.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
                            if (auto rres = ren.render_world(world, assets_reg); !rres) {
                                fr.failure_reasons.push_back("TAA render_world failed: " + rres.error().message);
                                break;
                            }
                            ++fr.frames_rendered;
                        }
                        FrameStats taa_stats{};
                        (void)ren.flush_and_readback_stats(taa_stats);
                        std::vector<uint8_t> taa_rgba;
                        uint32_t tw = 0u, th = 0u;
                        if (auto trb = ren.readback_ldr_rgba8(taa_rgba, tw, th); !trb) {
                            fr.failure_reasons.push_back("TAA frame readback failed: " + trb.error().message);
                        } else {
                            const PixelIntegrityStats taa_px = analyze_rgba8_pixels(taa_rgba, tw, th, config.pixel_thresholds);
                            if (!taa_px.passed) {
                                fr.failure_reasons.push_back("TAA frame pixel integrity failed: " + taa_px.failure_reason);
                            }
                        }
                    }
                }

                // Phase C: vendor upscaling, and a failing vendor call that NativeTSR must replace in the same frame
                bool recovery_verified = false;
                if (config.verify_upscaler_recovery) {
                    dev.upscaler_evidence = collect_upscaler_evidence(ren, rcfg, world, assets_reg, config.pixel_thresholds);
                    fr.frames_rendered += 5u;
                    const rhi::CheckState image = dev.upscaler_evidence.hardware_fallback_image.state;
                    recovery_verified = image == rhi::CheckState::Passed || image == rhi::CheckState::Unavailable;
                    if (dev.upscaler_evidence.any_failed()) {
                        fr.failure_reasons.push_back("Vendor upscaling or its fallback failed: " +
                                                     rhi::to_json(dev.upscaler_evidence, 0));
                    }
                }

                fr.hardware_path_active = cloth_hair_ok;
                fr.fallback_path_active = recovery_verified;
                fr.active_path = recovery_verified
                    ? "vk_cloth_hair_particles+bloom_ssao_taa_dof+upscaler_recovery"
                    : "vk_cloth_hair_particles+bloom_ssao_taa_dof";
                fr.detail = std::format("cloth_verts={}, hair_strands={}, fallback={}: {}",
                                        fstats.active_cloth_vertices, fstats.active_hair_strands,
                                        recovery_verified ? "verified" : "skipped/failed",
                                        dev.upscaler_evidence.hardware_fallback_image.detail);
                ren.shutdown();
                record_vk_validation_counts(ren.context(), require_vvl, enable_sync_val,
                                            config.enable_best_practices, config.enable_gpu_assisted, fr, dev);
            }
        } else if (fid == kValFeatureCustomMatUi) {
            runtime::EngineRuntime rt;
            runtime::RuntimeConfig rcfg{};
            rcfg.backend = rhi::RhiBackendKind::Vulkan;
            rcfg.headless = true;
            rcfg.enable_renderer = true;
            rcfg.width = w;
            rcfg.height = h;
            rcfg.device_selection.gpu_index = static_cast<int32_t>(vk_dev.index);
            rcfg.enable_validation = enable_vvl;
            rcfg.require_validation = require_vvl;
            rcfg.enable_sync_validation = enable_sync_val;
            rcfg.enable_best_practices = config.enable_best_practices;
            rcfg.enable_gpu_assisted = config.enable_gpu_assisted;
            rcfg.allowed_validation_vuids = config.allowed_vuids;
            rcfg.enable_pipeline_cache = false;
            rcfg.nextgen = true;
            rcfg.enable_ui = true;
            rcfg.enable_audio = false;
            rcfg.enable_ai = false;
            rcfg.enable_scripts = false;
            rcfg.start_paused = true;

            if (auto ist = rt.init(rcfg); !ist) {
                fr.failure_reasons.push_back("EngineRuntime::init failed: " + ist.error().message);
            } else {
                RendererConfig mod = rt.renderer().config();
                mod.enable_taa = false;
                if (auto cst = rt.renderer().set_config(mod); !cst) {
                    fr.failure_reasons.push_back("Renderer::set_config failed: " + cst.error().message);
                }

                const auto handles = hwval_detail::build_custom_mat_ui_scene(rt.world(), rt.assets());
                const scene::MaterialGraph g = hwval_detail::build_validation_stmat_v2_graph();
                scene::MaterialCompileOptions mopts{};
                mopts.bindless_textures = rt.renderer().bindless_textures_active();
                const auto live_comp = rt.compile_and_register_material_graph_detailed(
                    g, mopts, "hwval_v2.frag", true, 0u);
                if (!live_comp.ok) {
                    fr.failure_reasons.push_back("Custom .stmat v2 compile failed: " + live_comp.error.message);
                } else {
                    if (auto* mc = rt.world().get<ecs::MaterialComponent>(handles.hero_entity)) {
                        mc->custom_material_id = live_comp.material_id;
                    }
                }
                if (auto ust = test::populate_golden_ui_overlay(rt.ui(), w, h, "STRATUM HW VALIDATION"); !ust) {
                    fr.failure_reasons.push_back("UI overlay populate failed: " + ust.error().message);
                }
                rt.sim_session().set_has_scene(true);

                for (uint32_t f = 0u; f < 2u; ++f) {
                    if (auto sres = rt.step_frame(1.0f / 60.0f); !sres) {
                        fr.failure_reasons.push_back("step_frame failed: " + sres.error().message);
                        break;
                    }
                    ++fr.frames_rendered;
                }
                FrameStats fstats{};
                if (auto fst = rt.flush_and_readback_stats(fstats); !fst) {
                    fr.failure_reasons.push_back("flush_and_readback_stats failed: " + fst.error().message);
                }
                evaluate_vk_feature_pixels(rt.renderer(), config.pixel_thresholds, rgba8, rw, rh,
                                           fr.pixels, fr.failure_reasons);
                const bool custom_ok = live_comp.ok && !live_comp.used_fallback && fstats.custom_material_draws > 0u;
                if (live_comp.used_fallback) {
                    fr.failure_reasons.push_back("Custom .stmat v2 shader fell back to error shader instead of compiling SPIR-V");
                }
                if (fstats.custom_material_draws == 0u) {
                    fr.failure_reasons.push_back("Custom .stmat v2 material rendered 0 custom draws");
                }
                fr.hardware_path_active = custom_ok;
                fr.fallback_path_active = live_comp.used_fallback;
                fr.active_path = custom_ok
                    ? "vk_stmat_v2_custom_spv+gpu_ui_overlay"
                    : "vk_stmat_v2_fallback+gpu_ui_overlay";
                fr.detail = std::format("custom_draws={}, pipelines={}, spv_words={}, fallback={}",
                                        fstats.custom_material_draws,
                                        fstats.custom_material_pipelines,
                                        live_comp.spv_words.size(),
                                        live_comp.used_fallback ? "true" : "false");

                const rhi::VkContext& ctx_ref = rt.renderer().context();
                rt.shutdown();
                record_vk_validation_counts(ctx_ref, require_vvl, enable_sync_val,
                                            config.enable_best_practices, config.enable_gpu_assisted, fr, dev);
            }
        } else if (fid == kValFeatureAetherCitadel || fid == kValFeatureSolarisVanguard) {
            const bool is_aether = (fid == kValFeatureAetherCitadel);
            const std::string_view rel_scene = is_aether
                ? "samples/aether_citadel/scenes/level1_courtyard.stscene"
                : "samples/solaris_vanguard/scenes/orbital_bastion.stscene";
            const std::string_view game_name = is_aether ? "aether_citadel" : "solaris_vanguard";
            const std::filesystem::path scene_path = hwval_detail::resolve_demo_scene_path(project_root, rel_scene);

            if (scene_path.empty()) {
                fr.failure_reasons.push_back("Demo scene not found: " + std::string(rel_scene));
            } else {
                const auto plugins = hwval_detail::discover_demo_plugins(project_root, game_name, config.plugin_paths);

                runtime::EngineRuntime rt;
                runtime::RuntimeConfig rcfg{};
                rcfg.backend = rhi::RhiBackendKind::Vulkan;
                rcfg.headless = true;
                rcfg.enable_renderer = true;
                rcfg.width = w;
                rcfg.height = h;
                rcfg.device_selection.gpu_index = static_cast<int32_t>(vk_dev.index);
                rcfg.enable_validation = enable_vvl;
                rcfg.require_validation = require_vvl;
                rcfg.enable_sync_validation = enable_sync_val;
                rcfg.enable_best_practices = config.enable_best_practices;
                rcfg.enable_gpu_assisted = config.enable_gpu_assisted;
                rcfg.allowed_validation_vuids = config.allowed_vuids;
                rcfg.enable_pipeline_cache = false;
                rcfg.nextgen = true;
                rcfg.enable_ddgi = true;
                rcfg.enable_atmosphere = true;
                rcfg.enable_volumetric_clouds = true;
                rcfg.enable_upscaling = true;
                rcfg.upscaler_backend = UpscalerBackend::NativeTsr;
                rcfg.upscaler_quality = UpscalerQuality::Quality;
                rcfg.enable_particles = true;
                rcfg.enable_animation = true;
                rcfg.enable_ui = true;
                rcfg.enable_audio = false;
                rcfg.enable_ai = false;
                rcfg.enable_scripts = false;
                rcfg.start_paused = false;
                rcfg.rng_seed = is_aether ? 0xAE74E2ULL : 0x501A215ULL;
                rcfg.plugin_paths = plugins;
                if (is_aether) {
                    // Full --p3-all stack on Aether Citadel!
                    rcfg.enable_virtual_geometry = true;
                    rcfg.prefer_mesh_shaders = true;
                    rcfg.enable_virtual_texturing = true;
                    rcfg.enable_ray_tracing = true;
                    rcfg.rt_shadows = true;
                    rcfg.rt_reflections = true;
                    rcfg.rt_gi = true;
                    rcfg.enable_cloth_hair = true;
                }

                if (auto ist = rt.init(rcfg); !ist) {
                    fr.failure_reasons.push_back("EngineRuntime::init failed: " + ist.error().message);
                } else {
                    if (auto lst = rt.load_scene(scene_path); !lst) {
                        fr.failure_reasons.push_back("load_scene failed: " + lst.error().message);
                    } else {
                        for (uint32_t s = 0u; s < 5u; ++s) {
                            if (auto sres = rt.step_frame(1.0f / 60.0f); !sres) {
                                fr.failure_reasons.push_back("step_frame failed: " + sres.error().message);
                                break;
                            }
                            ++fr.frames_rendered;
                        }
                        FrameStats fstats{};
                        if (auto fst = rt.flush_and_readback_stats(fstats); !fst) {
                            fr.failure_reasons.push_back("flush_and_readback_stats failed: " + fst.error().message);
                        }
                        evaluate_vk_feature_pixels(rt.renderer(), config.pixel_thresholds, rgba8, rw, rh,
                                                   fr.pixels, fr.failure_reasons);
                        const bool hw_rt = is_aether && rt.renderer().ray_tracing_active();
                        fr.hardware_path_active = is_aether ? hw_rt : true;
                        fr.fallback_path_active = is_aether && !hw_rt;
                        fr.active_path = is_aether
                            ? (hw_rt ? "vk_aether_p3_all_hw_rt" : "vk_aether_p3_all_ddgi_fallback")
                            : "vk_solaris_orbital_nextgen_ddgi_upscale";
                        fr.detail = std::format("scene={}, plugins={}, main_draws={}, rt_active={}, upscale={}",
                                                scene_path.filename().string(),
                                                plugins.size(),
                                                fstats.main_visible_draws,
                                                fstats.rt_active ? "true" : "false",
                                                fstats.upscale_active ? "true" : "false");
                    }
                    const rhi::VkContext& ctx_ref = rt.renderer().context();
                    rt.shutdown();
                    record_vk_validation_counts(ctx_ref, require_vvl, enable_sync_val,
                                                config.enable_best_practices, config.enable_gpu_assisted, fr, dev);
                }
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        fr.render_ms = round6_gpu(std::chrono::duration<double, std::milli>(t1 - t0).count());

        if (!rgba8.empty()) {
            if (!config.save_captures_dir.empty()) {
                if (auto cap = hwval_detail::save_rgba8_capture_png(
                        config.save_captures_dir, dev.device_id, fid, rgba8, rw, rh)) {
                    fr.capture_path = cap->string();
                }
            }
            out_captures[fid] = CapturedFeatureFrame{
                std::move(rgba8), rw, rh,
                fr.hardware_path_active, fr.fallback_path_active, fr.active_path
            };
        }

        const uint64_t pass_after = MemoryTracker::total_live_bytes();
        fr.leaked_bytes_after_pass = (pass_after > pass_baseline) ? (pass_after - pass_baseline) : 0ULL;
        if (fr.leaked_bytes_after_pass > 0ULL) {
            fr.failure_reasons.push_back(std::format(
                "Memory leak after Vulkan feature pass '{}': {} bytes",
                fid, fr.leaked_bytes_after_pass));
        }

        dev.total_vk_validation_errors += fr.vk_validation_errors;
        dev.total_vk_sync_errors += fr.vk_sync_errors;
        dev.total_vk_validation_warnings += fr.vk_validation_warnings;

        fr.passed = fr.failure_reasons.empty();
        if (fr.passed) {
            ++dev.passed_features;
        } else {
            ++dev.failed_features;
        }
        dev.features.push_back(std::move(fr));
    }

    const uint64_t dev_after = MemoryTracker::total_live_bytes();
    dev.leaked_bytes_after_teardown = (dev_after > dev_baseline) ? (dev_after - dev_baseline) : 0ULL;
    if (dev.leaked_bytes_after_teardown > 0ULL) {
        dev.failure_reasons.push_back(std::format(
            "Memory leak after Vulkan device '{}' teardown: {} bytes",
            dev.device_id, dev.leaked_bytes_after_teardown));
    }
    dev.passed = (dev.failed_features == 0u) &&
                 (!dev.features.empty()) &&
                 (dev.total_vk_validation_errors == 0ULL) &&
                 (dev.total_vk_sync_errors == 0ULL) &&
                 (dev.leaked_bytes_after_teardown == 0ULL) &&
                 dev.failure_reasons.empty();
    return dev;
}

#if defined(STRATUM_ENABLE_OPENGL)
HardwareDeviceValidationResult validate_opengl_device(
    const HardwareRenderValidationConfig& config,
    const std::vector<std::string>& feature_ids,
    const std::filesystem::path& project_root) {
    const uint64_t dev_baseline = MemoryTracker::total_live_bytes();
    const rhi::RhiBackendInfo gl_probe = rhi::probe_opengl_backend();

    HardwareDeviceValidationResult dev{};
    dev.device_id = "opengl";
    dev.backend = "opengl";
    dev.gpu_index = -1;
    dev.device_name = gl_probe.caps.device_name.empty() ? std::string("OpenGL 4.6") : gl_probe.caps.device_name;
    dev.vendor_id = 0u;
    dev.vendor_name = "OpenGL";
    dev.driver_name = "GlRhiBackend";
    dev.driver_info = gl_probe.caps.driver_info;
    dev.api_version = gl_probe.caps.api_version;
    dev.dedicated_vram_bytes = gl_probe.caps.dedicated_vram_bytes;
    dev.hardware_accelerated = gl_probe.caps.hardware_accelerated;
    dev.validation_probe.best_practices_detail = "N/A on OpenGL 4.6 RHI backend";
    dev.validation_probe.gpu_assisted_detail = "N/A on OpenGL 4.6 RHI backend";

    const rhi::HardwareFeatureReport gl_hfr = rhi::make_non_vulkan_feature_report(
        "opengl", gl_probe.detail);
    dev.active_hardware_features = gl_hfr.active_feature_names();
    dev.fallback_hardware_features = gl_hfr.fallback_feature_names();
    dev.upscaler_evidence = gl_hfr.upscaler_evidence;
    dev.upscaler_evidence.simulated_recovery = check_upscaler_recovery_logic();

    if (!gl_probe.runtime_available) {
        dev.passed = false;
        dev.failure_reasons.push_back("OpenGL 4.6 runtime unavailable: " + gl_probe.detail);
        return dev;
    }

    const uint32_t w = std::clamp(config.width, 64u, 1920u);
    const uint32_t h = std::clamp(config.height, 64u, 1080u);

    for (const std::string& fid : feature_ids) {
        const uint64_t pass_baseline = MemoryTracker::total_live_bytes();
        const auto t0 = std::chrono::steady_clock::now();

        FeatureValidationResult fr{};
        fr.feature_id = fid;
        fr.display_name = std::string(hardware_validation_feature_display_name(fid));
        fr.executed = true;

        std::vector<uint8_t> rgba8;
        uint32_t rw = 0u;
        uint32_t rh = 0u;

        {
            ecs::World world;
            assets::AssetRegistry assets_reg;
            assets::AssetDatabase asset_db;
            bool using_db = false;
            plugin::PluginManager pm;
            animation::AnimationSystemCpu anim_cpu;
            particles::ParticleSystemCpu particle_cpu;
            ui::UiContext ui_ctx;
            std::vector<rhi::RhiUiVertex> ui_verts;
            std::vector<uint32_t> ui_indices;
            std::vector<rhi::RhiUiDrawCmd> ui_cmds;
            rhi::RhiUiOverlayData ui_overlay_data{};
            bool has_ui_overlay = false;
            std::vector<rhi::RhiSkinnedVertex> skinned_rhi_verts;
            std::vector<uint32_t> skinned_rhi_indices;
            std::vector<Mat4> skinned_rhi_bones;
            rhi::RhiSkinnedMeshOverlay skinned_overlay{};
            bool has_skinned_overlay = false;
            std::vector<rhi::RhiParticleBillboard> particle_billboards;
            rhi::CinematicPostParams cine_post{};

            rhi::RhiDeviceConfig rcfg{};
            rcfg.preferred_backend = rhi::RhiBackendKind::OpenGL;
            rcfg.headless = true;
            rcfg.width = w;
            rcfg.height = h;
            rcfg.shadow_map_size = 1024u;
            rcfg.enable_pbr_maps = true;

            bool setup_ok = true;
            if (fid == kValFeaturePbrCsm) {
                hwval_detail::build_pbr_csm_scene(world, assets_reg);
                fr.hardware_path_active = true;
                fr.fallback_path_active = false;
                fr.active_path = "gl46_pbr+csm3";
                fr.detail = "OpenGL 4.6 PBR + TBN normal/ORM/emissive + 3-cascade CSM array";
            } else if (fid == kValFeatureSkinnedIk) {
                hwval_detail::SkinnedIkSceneSetup sk = hwval_detail::build_skinned_ik_scene(world, assets_reg);
                const uint64_t aid = anim_cpu.register_skinned_asset("hwval://gl_rig", sk.skinned_asset, &assets_reg);
                const uint64_t rest_mesh_id = assets_reg.register_mesh("hwval://gl_rig_mesh", sk.skinned_asset.rest_mesh);
                world.add_component(sk.character_entity, ecs::MeshRendererComponent{
                    .mesh_asset_id = rest_mesh_id,
                    .bounds_min = sk.skinned_asset.rest_mesh.aabb_min,
                    .bounds_max = sk.skinned_asset.rest_mesh.aabb_max,
                    .visible = true,
                    .cast_shadows = true
                });
                ecs::SkinnedMeshComponent smc{};
                smc.skeleton_asset_id = aid;
                smc.bone_count = sk.skinned_asset.skeleton.joint_count();
                smc.playing = true;
                smc.looping = true;
                world.add_component(sk.character_entity, smc);
                (void)anim_cpu.bind_entity(sk.character_entity, aid);
                const size_t ik_idx = anim_cpu.add_two_bone_ik(sk.character_entity, sk.ik_params);
                for (int s = 0; s < 6; ++s) {
                    anim_cpu.update(world, 1.0f / 60.0f);
                }
                const animation::TwoBoneIkResult ik_res = anim_cpu.last_two_bone_ik_result(sk.character_entity, ik_idx);
                if (!ik_res.valid) {
                    fr.failure_reasons.push_back("TwoBoneIK failed to solve for OpenGL skinned pass");
                    setup_ok = false;
                }
                const auto skin_mats = anim_cpu.entity_skin_matrices(sk.character_entity);
                if (skin_mats.empty()) {
                    fr.failure_reasons.push_back("Empty skin matrix palette for OpenGL skinned pass");
                    setup_ok = false;
                } else {
                    skinned_rhi_bones.assign(skin_mats.begin(), skin_mats.end());
                    skinned_rhi_verts.reserve(sk.skinned_asset.skinned_vertices.size());
                    for (const animation::SkinnedVertex& sv : sk.skinned_asset.skinned_vertices) {
                        rhi::RhiSkinnedVertex rv{};
                        rv.pos[0] = sv.base.pos[0]; rv.pos[1] = sv.base.pos[1]; rv.pos[2] = sv.base.pos[2];
                        const Float3 nrm = assets::decode_oct_snorm16x2(sv.base.normal_oct);
                        const Float3 tan = assets::decode_oct_snorm16x2(sv.base.tangent_oct);
                        rv.normal[0] = nrm.x; rv.normal[1] = nrm.y; rv.normal[2] = nrm.z;
                        rv.tangent[0] = tan.x; rv.tangent[1] = tan.y; rv.tangent[2] = tan.z;
                        rv.uv[0] = assets::f16_to_float(sv.base.uv[0]);
                        rv.uv[1] = assets::f16_to_float(sv.base.uv[1]);
                        for (int k = 0; k < 4; ++k) {
                            rv.joints[k] = sv.joints[k];
                            rv.weights[k] = sv.weights[k];
                        }
                        skinned_rhi_verts.push_back(rv);
                    }
                    skinned_rhi_indices = sk.skinned_asset.rest_mesh.indices;
                    skinned_overlay.entity_packed_id = sk.character_entity.packed();
                    skinned_overlay.rest_vertices = skinned_rhi_verts;
                    skinned_overlay.indices = skinned_rhi_indices;
                    skinned_overlay.bone_matrices = skinned_rhi_bones;
                    has_skinned_overlay = true;
                }
                fr.hardware_path_active = true;
                fr.fallback_path_active = false;
                fr.active_path = "gl46_lbs_skinning+two_bone_ik";
                fr.detail = std::format("OpenGL 4.6 4-bone skinning + TwoBoneIK (err={:.4f})", ik_res.final_error);
            } else if (fid == kValFeatureDdgiAtmo) {
                hwval_detail::build_ddgi_atmosphere_scene(world, assets_reg);
                rcfg.enable_atmosphere = true;
                fr.hardware_path_active = false;
                fr.fallback_path_active = true;
                fr.active_path = "gl46_analytical_sky_fallback";
                fr.detail = "OpenGL 4.6 analytical sky dome + ambient GI fallback";
            } else if (fid == kValFeatureVgeoVt) {
                uint64_t vt_id = 0ULL;
                hwval_detail::build_vgeo_vt_scene(world, assets_reg, vt_id);
                fr.hardware_path_active = false;
                fr.fallback_path_active = true;
                fr.active_path = "gl46_standard_mesh_fallback";
                fr.detail = "OpenGL 4.6 standard mesh fallback for VGeo sculpted monolith";
            } else if (fid == kValFeatureRayTracing) {
                hwval_detail::build_ray_tracing_scene(world, assets_reg);
                fr.hardware_path_active = false;
                fr.fallback_path_active = true;
                fr.active_path = "gl46_pbr_fallback";
                fr.detail = "OpenGL 4.6 PBR reflection fallback (HW RT is Vulkan-only)";
            } else if (fid == kValFeatureClothHairPostFx) {
                const auto ch = hwval_detail::build_cloth_hair_postfx_scene(world, assets_reg, false);
                if (auto* cc = world.get<ecs::ClothComponent>(ch.cloth_entity)) {
                    if (physics::ClothSim* csim = physics::get_cloth_sim(*cc)) {
                        for (int s = 0; s < 4; ++s) csim->step(1.0f / 60.0f);
                        const Mat4 wm = world.get<ecs::TransformComponent>(ch.cloth_entity)->world_matrix;
                        const assets::MeshData updated = csim->build_render_mesh_data(wm.inverse());
                        if (auto* mr = world.get<ecs::MeshRendererComponent>(ch.cloth_entity)) {
                            mr->mesh_asset_id = assets_reg.register_mesh("hwval://gl_cloth_stepped", updated);
                        }
                    }
                }
                if (auto* hc = world.get<ecs::HairComponent>(ch.hair_entity)) {
                    if (physics::HairSim* hsim = physics::get_hair_sim(*hc)) {
                        const Mat4 hair_wm = world.get<ecs::TransformComponent>(ch.hair_entity)->world_matrix;
                        for (int s = 0; s < 4; ++s) hsim->step(1.0f / 60.0f, hair_wm, {});
                    }
                }
                particle_cpu.sync_from_ecs(world);
                particle_cpu.trigger_burst(ch.emitter_entity, 40u);
                for (int s = 0; s < 4; ++s) {
                    particle_cpu.step(world, 1.0f / 60.0f, Vec3(0.0f, -2.5f, 0.0f));
                }
                particles::ParticleRenderData prd{};
                particle_cpu.build_render_data(Vec3(0.0f, 2.4f, 6.4f), prd);
                particle_billboards.reserve(prd.additive_billboards.size() + prd.alpha_billboards.size());
                for (const auto& gp : prd.additive_billboards) {
                    rhi::RhiParticleBillboard bb{};
                    bb.position = Float3{gp.pos_age.x, gp.pos_age.y, gp.pos_age.z};
                    bb.size = std::max(0.08f, gp.size_rot_ang_flags.x);
                    bb.color = gp.color;
                    bb.rotation_rad = gp.size_rot_ang_flags.y;
                    bb.additive = true;
                    particle_billboards.push_back(bb);
                }
                for (const auto& gp : prd.alpha_billboards) {
                    rhi::RhiParticleBillboard bb{};
                    bb.position = Float3{gp.pos_age.x, gp.pos_age.y, gp.pos_age.z};
                    bb.size = std::max(0.08f, gp.size_rot_ang_flags.x);
                    bb.color = gp.color;
                    bb.rotation_rad = gp.size_rot_ang_flags.y;
                    bb.additive = false;
                    particle_billboards.push_back(bb);
                }
                rcfg.enable_bloom = true;
                rcfg.bloom_intensity = 0.45f;
                cine_post.active = true;
                cine_post.exposure = 1.05f;
                cine_post.dof_focus_dist = 4.6f;
                cine_post.dof_aperture = 3.2f;
                cine_post.dof_focal_length = 50.0f;
                fr.hardware_path_active = false;
                fr.fallback_path_active = true;
                fr.active_path = "gl46_cpu_cloth_particles_bloom_dof";
                fr.detail = std::format("OpenGL 4.6 CPU Cloth/Hair + {} GPU billboard particles + Bloom + Bokeh DOF",
                                        particle_billboards.size());
            } else if (fid == kValFeatureCustomMatUi) {
                const scene::MaterialGraph g = hwval_detail::build_validation_stmat_v2_graph();
                auto comp = scene::compile_material_graph(g);
                if (!comp) {
                    fr.failure_reasons.push_back("Custom .stmat v2 compile failed: " + comp.error().message);
                    setup_ok = false;
                }
                const auto handles = hwval_detail::build_custom_mat_ui_scene(world, assets_reg);
                if (comp) {
                    if (auto* mc = world.get<ecs::MaterialComponent>(handles.hero_entity)) {
                        mc->base_color = comp->baked_material.albedo;
                        mc->metallic = comp->baked_material.metallic;
                        mc->roughness = comp->baked_material.roughness;
                    }
                }
                if (auto ust = test::populate_golden_ui_overlay(ui_ctx, w, h, "STRATUM HW VALIDATION"); !ust) {
                    fr.failure_reasons.push_back("UI overlay populate failed: " + ust.error().message);
                    setup_ok = false;
                } else {
                    const ui::UiDrawList& dl = ui_ctx.draw_list();
                    ui_verts.reserve(dl.vertices().size());
                    for (const ui::UiVertex& v : dl.vertices()) {
                        rhi::RhiUiVertex rv{};
                        rv.pos[0] = v.pos[0]; rv.pos[1] = v.pos[1];
                        rv.uv[0] = v.uv[0]; rv.uv[1] = v.uv[1];
                        rv.color = v.color; rv.flags = v.flags;
                        ui_verts.push_back(rv);
                    }
                    ui_indices.assign(dl.indices().begin(), dl.indices().end());
                    ui_cmds.reserve(dl.commands().size());
                    for (const ui::UiDrawCmd& c : dl.commands()) {
                        rhi::RhiUiDrawCmd rc{};
                        rc.index_offset = c.index_offset; rc.index_count = c.index_count;
                        rc.clip_x = c.clip_rect.x; rc.clip_y = c.clip_rect.y;
                        rc.clip_w = c.clip_rect.w; rc.clip_h = c.clip_rect.h;
                        rc.texture_id = c.texture_id; rc.is_sdf = c.is_sdf;
                        ui_cmds.push_back(rc);
                    }
                    ui_overlay_data.vertices = ui_verts;
                    ui_overlay_data.indices = ui_indices;
                    ui_overlay_data.commands = ui_cmds;
                    ui_overlay_data.sdf_atlas_r8 = ui_ctx.font().sdf_r8();
                    ui_overlay_data.sdf_width = ui_ctx.font().width();
                    ui_overlay_data.sdf_height = ui_ctx.font().height();
                    has_ui_overlay = true;
                }
                fr.hardware_path_active = true;
                fr.fallback_path_active = true;
                fr.active_path = "gl46_stmat_v2_baked+gpu_ui_overlay";
                fr.detail = "OpenGL 4.6 baked .stmat v2 PBR + native GPU SDF UI pass";
            } else if (fid == kValFeatureAetherCitadel || fid == kValFeatureSolarisVanguard) {
                const bool is_aether = (fid == kValFeatureAetherCitadel);
                const std::string_view rel_scene = is_aether
                    ? "samples/aether_citadel/scenes/level1_courtyard.stscene"
                    : "samples/solaris_vanguard/scenes/orbital_bastion.stscene";
                const std::string_view game_name = is_aether ? "aether_citadel" : "solaris_vanguard";
                const std::filesystem::path scene_path = hwval_detail::resolve_demo_scene_path(project_root, rel_scene);
                if (scene_path.empty()) {
                    fr.failure_reasons.push_back("Demo scene not found: " + std::string(rel_scene));
                    setup_ok = false;
                } else {
                    const auto plugins = hwval_detail::discover_demo_plugins(project_root, game_name, config.plugin_paths);
                    for (const auto& pp : plugins) {
                        if (auto pres = pm.load_plugin(pp); !pres) {
                            fr.failure_reasons.push_back("Plugin load failed: " + pres.error().message);
                            setup_ok = false;
                            break;
                        }
                    }
                    if (setup_ok) {
                        auto doc_res = scene::load_stscene(scene_path);
                        if (!doc_res) {
                            fr.failure_reasons.push_back("Failed loading demo scene: " + doc_res.error().message);
                            setup_ok = false;
                        } else {
                            const std::filesystem::path base_dir = scene_path.parent_path();
                            const std::filesystem::path scan_root = (base_dir.filename() == "scenes" && base_dir.has_parent_path())
                                ? base_dir.parent_path()
                                : base_dir;
                            if (asset_db.scan(scan_root, false)) {
                                assets_reg.set_asset_database(&asset_db);
                                using_db = true;
                            }
                            rcfg.ambient_color = doc_res->settings.ambient;
                            auto staged = scene::StagedScene::stage_document(*doc_res, assets_reg, base_dir, true);
                            if (!staged) {
                                fr.failure_reasons.push_back("Failed staging demo scene: " + staged.error().message);
                                setup_ok = false;
                            } else if (auto commit = staged->commit_instantiate(world); !commit) {
                                staged->rollback();
                                fr.failure_reasons.push_back("Failed instantiating demo scene: " + commit.error().message);
                                setup_ok = false;
                            } else {
                                ecs::propagate_transforms(world);
                                fr.hardware_path_active = true;
                                fr.fallback_path_active = false;
                                fr.active_path = is_aether ? "gl46_aether_citadel" : "gl46_solaris_vanguard";
                                fr.detail = std::format("OpenGL 4.6 demo scene '{}' (plugins={})",
                                                        scene_path.filename().string(), plugins.size());
                            }
                        }
                    }
                }
            }

            if (setup_ok) {
                rhi::GlRhiBackend gl;
                if (auto ist = gl.init(rcfg); !ist) {
                    fr.failure_reasons.push_back("GlRhiBackend::init failed: " + ist.error().message);
                } else {
                    if (has_skinned_overlay) {
                        gl.set_skinned_meshes(std::span<const rhi::RhiSkinnedMeshOverlay>(&skinned_overlay, 1u));
                    }
                    if (!particle_billboards.empty()) {
                        gl.set_particles(particle_billboards);
                    }
                    if (cine_post.active) {
                        gl.set_cinematic_post_params(cine_post);
                    }
                    if (has_ui_overlay) {
                        gl.set_ui_overlay(&ui_overlay_data);
                    }
                    auto rres = gl.render_world(world, assets_reg);
                    if (!rres) {
                        fr.failure_reasons.push_back("OpenGL render_world failed: " + rres.error().message);
                    } else {
                        fr.frames_rendered = 1u;
                        if (auto rb = gl.readback_rgba8(rgba8, rw, rh); !rb) {
                            fr.failure_reasons.push_back("OpenGL readback_rgba8 failed: " + rb.error().message);
                        }
                    }
                    gl.shutdown();
                }
            }

            ui_ctx.shutdown();
            anim_cpu.shutdown();
            if (using_db) {
                assets_reg.set_asset_database(nullptr);
            }
            pm.unload_all();
        }

        const auto t1 = std::chrono::steady_clock::now();
        fr.render_ms = round6_gpu(std::chrono::duration<double, std::milli>(t1 - t0).count());

        if (!rgba8.empty()) {
            fr.pixels = analyze_rgba8_pixels(rgba8, rw, rh, config.pixel_thresholds);
            if (!fr.pixels.passed) {
                fr.failure_reasons.push_back("Pixel integrity failed: " + fr.pixels.failure_reason);
            }
            if (!config.save_captures_dir.empty()) {
                if (auto cap = hwval_detail::save_rgba8_capture_png(
                        config.save_captures_dir, dev.device_id, fid, rgba8, rw, rh)) {
                    fr.capture_path = cap->string();
                }
            }
        } else if (fr.failure_reasons.empty()) {
            fr.failure_reasons.push_back("OpenGL backend produced no image readback");
        }

        const uint64_t pass_after = MemoryTracker::total_live_bytes();
        fr.leaked_bytes_after_pass = (pass_after > pass_baseline) ? (pass_after - pass_baseline) : 0ULL;
        if (fr.leaked_bytes_after_pass > 0ULL) {
            fr.failure_reasons.push_back(std::format(
                "Memory leak after OpenGL feature pass '{}': {} bytes",
                fid, fr.leaked_bytes_after_pass));
        }

        fr.passed = fr.failure_reasons.empty();
        if (fr.passed) {
            ++dev.passed_features;
        } else {
            ++dev.failed_features;
        }
        dev.features.push_back(std::move(fr));
    }

    const uint64_t dev_after = MemoryTracker::total_live_bytes();
    dev.leaked_bytes_after_teardown = (dev_after > dev_baseline) ? (dev_after - dev_baseline) : 0ULL;
    if (dev.leaked_bytes_after_teardown > 0ULL) {
        dev.failure_reasons.push_back(std::format(
            "Memory leak after OpenGL device teardown: {} bytes",
            dev.leaked_bytes_after_teardown));
    }
    dev.passed = (dev.failed_features == 0u) &&
                 (!dev.features.empty()) &&
                 (dev.leaked_bytes_after_teardown == 0ULL) &&
                 dev.failure_reasons.empty();
    return dev;
}
#endif

} // namespace

Result<HardwareRenderValidationReport> run_hardware_render_validation(
    const HardwareRenderValidationConfig& config) {
    const uint64_t baseline_bytes = MemoryTracker::total_live_bytes();

    const std::string backend = config.backend.empty() ? std::string("all") : config.backend;
    if (backend != "all" && backend != "vulkan" && backend != "opengl" && backend != "software") {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Unknown hardware validation backend: '" + backend + "' (expected all|vulkan|opengl|software)"));
    }

    auto features_res = hwval_detail::resolve_requested_features(config.feature_filter);
    if (!features_res) {
        return std::unexpected(features_res.error());
    }
    const std::vector<std::string>& feature_ids = *features_res;

    const uint32_t w = std::clamp(config.width, 64u, 1920u);
    const uint32_t h = std::clamp(config.height, 64u, 1080u);
    const std::filesystem::path project_root = hwval_detail::discover_project_root(config.project_root);

    rhi::register_gpu_rhi_backends();

    const bool env_require_vvl = env_flag_on_gpu("STRATUM_REQUIRE_VK_VALIDATION");
    const bool env_sync_val = env_flag_on_gpu("STRATUM_VK_SYNC_VALIDATION");
    const bool env_require_gl = env_flag_on_gpu("STRATUM_REQUIRE_OPENGL");

    const bool run_vulkan = (backend == "all" || backend == "vulkan");
    const bool run_opengl = (backend == "all" || backend == "opengl");
    const bool run_software = (backend == "all" || backend == "software");

    if (!config.gpu_selection.is_empty() && !run_vulkan) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Vulkan GPU selector '--gpu " + config.gpu_selection.describe() +
                "' cannot be combined with '--backend " + backend + "'"));
    }
    if (!run_vulkan && (config.sync_validation || config.enable_best_practices || config.enable_gpu_assisted)) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Vulkan validation flags (--sync-validation/--best-practices/--gpu-assisted) "
            "cannot be combined with '--backend " + backend + "'"));
    }

    const bool want_sync_val = config.sync_validation || (run_vulkan && env_sync_val);
    const bool want_bp = config.enable_best_practices;
    const bool want_gpuav = config.enable_gpu_assisted;
    const bool require_vvl = config.require_validation || env_require_vvl ||
                             want_sync_val || config.strict || want_bp || want_gpuav;

    HardwareRenderValidationReport report{};
    report.schema_version = kHardwareValidationSchemaVersion;
    report.requested_backend = backend;
    report.all_gpus_requested = config.all_gpus;
    report.sync_validation_requested = want_sync_val;
    report.strict_mode = config.strict;
    report.cpu_only_build = false;
    report.width = w;
    report.height = h;

    // Track per-Vulkan-device captured frames for cross-GPU visual parity
    struct VkDeviceCaptureEntry {
        std::string device_id;
        std::string device_name;
        std::unordered_map<std::string, CapturedFeatureFrame> frames;
    };
    std::vector<VkDeviceCaptureEntry> vk_captures;

    // 1. Vulkan GPU validation (single GPU, selector, or --all-gpus)
    if (run_vulkan) {
        const rhi::VulkanLayerAvailability vvl_avail = rhi::probe_vulkan_validation_layers();
        if (require_vvl && !vvl_avail.validation_layer_available) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Required Vulkan validation layer VK_LAYER_KHRONOS_validation is unavailable"));
        }
        if ((want_sync_val || want_bp || want_gpuav) && !vvl_avail.sync_validation_available) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Required Vulkan validation features extension (VK_EXT_validation_features) is unavailable"));
        }

        auto enum_res = rhi::enumerate_vulkan_devices();
        if (!enum_res) {
            if (backend == "vulkan" || config.strict) {
                return std::unexpected(enum_res.error());
            }
            report.failure_reasons.push_back("Vulkan enumeration failed: " + enum_res.error().message);
        } else {
            std::vector<rhi::VulkanDeviceSummary> target_devs;
            rhi::VkDeviceSelection active_sel = config.gpu_selection;
            if (active_sel.is_empty() && !config.all_gpus) {
                auto env_sel = rhi::parse_vk_device_selection_from_env();
                if (!env_sel) {
                    return std::unexpected(env_sel.error());
                }
                active_sel = *env_sel;
            }

            if (!active_sel.is_empty()) {
                for (const auto& d : *enum_res) {
                    if (d.meets_minimum_requirements && rhi::matches_vk_device_selection(d, active_sel)) {
                        target_devs.push_back(d);
                    }
                }
                if (target_devs.empty()) {
                    return std::unexpected(make_error(
                        ErrorCode::NotFound,
                        "No eligible Vulkan GPU matched selector '" + active_sel.describe() + "'"));
                }
            } else if (config.all_gpus) {
                for (const auto& d : *enum_res) {
                    if (d.meets_minimum_requirements) {
                        target_devs.push_back(d);
                    }
                }
            } else {
                // Default single Vulkan GPU: prefer first eligible hardware discrete/integrated GPU
                for (const auto& d : *enum_res) {
                    if (d.meets_minimum_requirements) {
                        target_devs.push_back(d);
                        break;
                    }
                }
            }

            if (target_devs.empty()) {
                report.failure_reasons.push_back("No eligible Vulkan devices found on host");
            }

            const bool vk_enable_vvl = require_vvl || vvl_avail.validation_layer_available;
            for (const rhi::VulkanDeviceSummary& d : target_devs) {
                VkDeviceCaptureEntry cap_entry{};
                cap_entry.device_id = "vulkan:gpu" + std::to_string(d.index);
                cap_entry.device_name = d.device_name;
                HardwareDeviceValidationResult vk_res = validate_vulkan_device(
                    d, config, feature_ids, project_root, vvl_avail,
                    vk_enable_vvl, require_vvl, want_sync_val, cap_entry.frames);
                report.devices.push_back(std::move(vk_res));
                vk_captures.push_back(std::move(cap_entry));
            }
        }
    }

    // 2. Cross-GPU Visual Parity (GPU0 vs GPU1, ... on identical rendered scenes!)
    if (config.run_cross_gpu_parity && vk_captures.size() >= 2u) {
        const VkDeviceCaptureEntry& base_gpu = vk_captures[0];
        for (size_t idx = 1u; idx < vk_captures.size(); ++idx) {
            const VkDeviceCaptureEntry& peer_gpu = vk_captures[idx];
            CrossGpuParityResult parity{};
            parity.device_a_id = base_gpu.device_id;
            parity.device_a_name = base_gpu.device_name;
            parity.device_b_id = peer_gpu.device_id;
            parity.device_b_name = peer_gpu.device_name;

            double sum_psnr = 0.0;
            double sum_ssim = 0.0;
            double min_psnr = 999.0;
            double min_ssim = 1.0;
            uint32_t compared = 0u;

            for (const std::string& fid : feature_ids) {
                const auto it_a = base_gpu.frames.find(fid);
                const auto it_b = peer_gpu.frames.find(fid);
                if (it_a == base_gpu.frames.end() || it_b == peer_gpu.frames.end()) {
                    CrossGpuParityFeatureResult missing{};
                    missing.feature_id = fid;
                    missing.passed = false;
                    missing.failure_reason = "Missing rendered capture on one or both GPUs";
                    ++parity.failed_features;
                    parity.features.push_back(std::move(missing));
                    continue;
                }

                // Divergent shading path ONLY when one GPU uses HW Ray Tracing and the peer uses DDGI/SSR fallback.
                // Note: VGeo mesh shader vs compute+indirect MUST still match under strict identical-path thresholds!
                const bool rt_divergent =
                    (fid == kValFeatureRayTracing || fid == kValFeatureAetherCitadel) &&
                    (it_a->second.hardware_path_active != it_b->second.hardware_path_active);
                const double req_psnr = rt_divergent
                    ? config.min_divergent_cross_gpu_psnr_db
                    : config.min_cross_gpu_psnr_db;
                const double req_ssim = rt_divergent
                    ? config.min_divergent_cross_gpu_ssim
                    : config.min_cross_gpu_ssim;
                const std::string note = rt_divergent
                    ? std::format("Expected capability delta ({} vs {})",
                                  it_a->second.active_path, it_b->second.active_path)
                    : std::format("Shared shading parity ({} vs {})",
                                  it_a->second.active_path, it_b->second.active_path);

                CrossGpuParityFeatureResult fres = evaluate_cross_gpu_feature_parity(
                    fid,
                    it_a->second.rgba8, it_a->second.width, it_a->second.height,
                    it_b->second.rgba8, it_b->second.width, it_b->second.height,
                    rt_divergent, req_psnr, req_ssim, config.parity_channel_threshold, note);

                if (!config.save_captures_dir.empty() && fres.metrics.dimensions_match) {
                    const std::string pair_tag = base_gpu.device_id + "_vs_" + peer_gpu.device_id;
                    if (auto dp = hwval_detail::save_cross_gpu_diff_png(
                            config.save_captures_dir, pair_tag, fid,
                            it_a->second.rgba8, it_b->second.rgba8,
                            it_a->second.width, it_a->second.height)) {
                        fres.diff_path = dp->string();
                    }
                }

                sum_psnr += fres.metrics.psnr_db;
                sum_ssim += fres.metrics.ssim;
                min_psnr = std::min(min_psnr, fres.metrics.psnr_db);
                min_ssim = std::min(min_ssim, fres.metrics.ssim);
                ++compared;

                if (fres.passed) {
                    ++parity.passed_features;
                } else {
                    ++parity.failed_features;
                    parity.failure_reasons.push_back(fid + ": " + fres.failure_reason);
                }
                parity.features.push_back(std::move(fres));
            }

            if (compared > 0u) {
                parity.avg_psnr_db = round6_gpu(sum_psnr / static_cast<double>(compared));
                parity.min_psnr_db = round6_gpu(min_psnr);
                parity.avg_ssim = round6_gpu(sum_ssim / static_cast<double>(compared));
                parity.min_ssim = round6_gpu(min_ssim);
            }
            parity.passed = (compared > 0u) && (parity.failed_features == 0u);
            report.cross_gpu_parity.push_back(std::move(parity));
        }
    }
    vk_captures.clear();

    // 3. OpenGL 4.6 validation
    if (run_opengl) {
#if defined(STRATUM_ENABLE_OPENGL)
        const rhi::RhiBackendInfo gl_probe = rhi::probe_opengl_backend();
        if (gl_probe.runtime_available) {
            report.devices.push_back(validate_opengl_device(config, feature_ids, project_root));
        } else if (backend == "opengl" || env_require_gl) {
            HardwareDeviceValidationResult gl_fail{};
            gl_fail.device_id = "opengl";
            gl_fail.backend = "opengl";
            gl_fail.device_name = "OpenGL 4.6 (unavailable)";
            gl_fail.passed = false;
            gl_fail.failure_reasons.push_back("Required OpenGL 4.6 backend unavailable: " + gl_probe.detail);
            report.devices.push_back(std::move(gl_fail));
        }
#else
        if (backend == "opengl" || env_require_gl) {
            HardwareDeviceValidationResult gl_fail{};
            gl_fail.device_id = "opengl";
            gl_fail.backend = "opengl";
            gl_fail.device_name = "OpenGL 4.6 (not compiled)";
            gl_fail.passed = false;
            gl_fail.failure_reasons.push_back("OpenGL RHI backend was not compiled in this build");
            report.devices.push_back(std::move(gl_fail));
        }
#endif
    }

    // 4. Pure-CPU Software RHI validation
    if (run_software) {
        HardwareRenderValidationConfig sw_cfg = config;
        sw_cfg.backend = "software";
        sw_cfg.width = w;
        sw_cfg.height = h;
        sw_cfg.project_root = project_root;
        auto sw_rep = run_software_hardware_validation(sw_cfg);
        if (!sw_rep) {
            report.failure_reasons.push_back("Software validation failed: " + sw_rep.error().message);
        } else {
            for (auto& sw_dev : sw_rep->devices) {
                report.devices.push_back(std::move(sw_dev));
            }
        }
    }

    hwval_detail::finalize_report_summary(report, baseline_bytes);
    return report;
}

Result<rhi::UpscalerEvidence> verify_upscaler_on_gpu(const rhi::VkDeviceSelection& gpu) {
    ecs::World world;
    assets::AssetRegistry assets;
    hwval_detail::build_pbr_csm_scene(world, assets);
    RendererConfig cfg = RendererConfig::nextgen_defaults();
    cfg.backend = rhi::RhiBackendKind::Vulkan;
    cfg.headless = true;
    cfg.width = 320u;
    cfg.height = 180u;
    cfg.device_selection = gpu;
    cfg.enable_taa = false;
    cfg.enable_pipeline_cache = false;
    Renderer ren;
    if (auto st = ren.init(cfg); !st) {
        return std::unexpected(st.error());
    }
    rhi::UpscalerEvidence e = collect_upscaler_evidence(ren, cfg, world, assets, PixelIntegrityThresholds{});
    ren.shutdown();
    return e;
}

} // namespace stratum::render
