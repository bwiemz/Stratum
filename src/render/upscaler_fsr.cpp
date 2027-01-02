#include "stratum/render/upscaler.hpp"

#include "stratum/core/os.hpp"
#include "stratum/rhi/ffx_fsr_abi.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <string>

namespace stratum::render {

namespace {

// Clean-room AMD FidelityFX FSR 2 / FSR 3 dynamic Vulkan runtime bridge.
// Dynamically loads STRATUM_FSR_LIBRARY or libffx_fsr3_x64.so / libffx_fsr2_api_vk_x64.so
// / DLL equivalents, marshals all inputs (color, depth, MVs, reactive, transparency,
// exposure, jitter, near/far/fov, delta_ms, pre_exposure, sharpness, reset) via
// FsrFfxAbiSession, supports an in-process mock/ABI dispatch hook, and cleanly falls
// back to NativeTsrUpscaler when no FidelityFX runtime library is installed.
class FsrDynamicUpscaler final : public ITemporalUpscaler {
public:
    FsrDynamicUpscaler() = default;
    ~FsrDynamicUpscaler() override { shutdown(); }

    [[nodiscard]] UpscalerBackend backend() const noexcept override { return UpscalerBackend::Fsr; }
    [[nodiscard]] std::string_view name() const noexcept override { return "FSR-Dynamic"; }
    [[nodiscard]] bool is_initialized() const noexcept override { return initialized_; }
    [[nodiscard]] bool runtime_detected() const noexcept override { return runtime_detected_; }
    [[nodiscard]] bool sdk_payload_present() const noexcept override { return payload_present_; }
    [[nodiscard]] bool hardware_supported() const noexcept override { return fsr_supported_; }
    [[nodiscard]] std::string_view probe_detail() const noexcept override { return detail_; }
    [[nodiscard]] bool is_vendor_library() const noexcept override { return !stand_in_; }
    [[nodiscard]] bool is_test_stand_in() const noexcept override { return stand_in_; }
    [[nodiscard]] bool vendor_start_failed() const noexcept override { return session_.start_failed(); }

    void probe_availability(rhi::VkContext& ctx) override {
        (void)ctx;
        runtime_detected_ = false;
        payload_present_ = false;
        fsr_supported_ = false;
        detail_.clear();

        FsrTestDispatchHook test_hook{};
        if (get_fsr_test_dispatch_hook(test_hook)) {
            const std::string label = test_hook.label.empty() ? std::string("mock-ffx-fsr3") : test_hook.label;
            runtime_detected_ = test_hook.table.has_core_entry_points();
            payload_present_ = runtime_detected_;
            fsr_supported_ = runtime_detected_;
            detail_ = runtime_detected_
                ? std::format("{} ({}) ready", label, test_hook.table.is_fsr3 ? "FSR3" : "FSR2")
                : std::format("{} missing FidelityFX FSR3/FSR2 entry points", label);
            return;
        }

        void* lib_handle = nullptr;
        std::string loaded_name;
        if (const char* override_lib = std::getenv("STRATUM_FSR_LIBRARY");
            override_lib && override_lib[0] != '\0') {
            if (auto lib = core::os_load_library(override_lib); lib.has_value()) {
                lib_handle = *lib;
                loaded_name = override_lib;
            } else {
                detail_ = std::format("STRATUM_FSR_LIBRARY='{}' failed to load", override_lib);
                return;
            }
        } else {
#if defined(_WIN32)
            static constexpr std::array<const char*, 4> kFsrLibCandidates = {
                "ffx_fsr3_x64.dll",
                "ffx_fsr3upscaler_x64.dll",
                "ffx_fsr2_api_vk_x64.dll",
                "amd_fidelityfx_vk.dll"
            };
#else
            static constexpr std::array<const char*, 6> kFsrLibCandidates = {
                "libffx_fsr3_x64.so",
                "libffx_fsr3upscaler_vk.so",
                "libffx_fsr3upscaler_vk.so.1",
                "libffx_fsr2_api_vk_x64.so",
                "libffx_fsr2_api_vk.so",
                "libamd_fidelityfx_vk.so"
            };
#endif
            if (const char* sdk_dir = std::getenv("STRATUM_UPSCALER_SDK_DIR");
                sdk_dir && sdk_dir[0] != '\0') {
                for (const char* cand : kFsrLibCandidates) {
                    const std::filesystem::path full = std::filesystem::path(sdk_dir) / cand;
                    if (auto lib = core::os_load_library(full.string()); lib.has_value()) {
                        lib_handle = *lib;
                        loaded_name = full.string();
                        break;
                    }
                }
            }
            if (!lib_handle) {
                for (const char* cand : kFsrLibCandidates) {
                    if (auto lib = core::os_load_library(cand); lib.has_value()) {
                        lib_handle = *lib;
                        loaded_name = cand;
                        break;
                    }
                }
            }
        }

        if (!lib_handle) {
            detail_ = "AMD FidelityFX FSR 2/3 runtime library (libffx_fsr3_x64.so / libffx_fsr2_api_vk_x64.so) not installed";
            return;
        }

        rhi::ffx::FfxFsrDispatchTable tbl{};
        auto load_sym = [&]<typename Fn>(const char* sym, Fn& out_fn) {
            if (auto r = core::os_get_symbol(lib_handle, sym); r.has_value()) {
                out_fn = reinterpret_cast<Fn>(*r);
            }
        };
        load_sym("ffxGetScratchMemorySizeVK", tbl.get_scratch_memory_size_vk);
        load_sym("ffxGetInterfaceVK", tbl.get_interface_vk);
        load_sym("ffxGetResourceVK", tbl.get_resource_vk);
        load_sym("ffxFsr3UpscalerContextCreate", tbl.context_create);
        load_sym("ffxFsr3UpscalerContextDispatch", tbl.context_dispatch);
        load_sym("ffxFsr3UpscalerContextDestroy", tbl.context_destroy);
        if (tbl.has_core_entry_points()) {
            tbl.is_fsr3 = true;
        } else {
            tbl = {};
            load_sym("ffxFsr2GetScratchMemorySizeVK", tbl.get_scratch_memory_size_vk);
            load_sym("ffxFsr2GetInterfaceVK", tbl.get_interface_vk);
            load_sym("ffxGetTextureResourceVK", tbl.get_resource_vk);
            load_sym("ffxFsr2ContextCreate", tbl.context_create);
            load_sym("ffxFsr2ContextDispatch", tbl.context_dispatch);
            load_sym("ffxFsr2ContextDestroy", tbl.context_destroy);
            tbl.is_fsr3 = false;
        }

        runtime_detected_ = tbl.has_core_entry_points();
        payload_present_ = runtime_detected_;
        fsr_supported_ = runtime_detected_;
        detail_ = runtime_detected_
            ? std::format("{} ({}) ready", loaded_name, tbl.is_fsr3 ? "FSR3" : "FSR2")
            : std::format("{} loaded but missing FidelityFX FSR3/FSR2 entry points", loaded_name);
        core::os_unload_library(lib_handle);
    }

    [[nodiscard]] Status init(rhi::VkContext& ctx, const UpscalerCreateDesc& desc) override {
        shutdown();
        ctx_ = &ctx;
        desc_ = desc;
        cached_views_.fill(UpscalerPassViews{});

        FsrTestDispatchHook test_hook{};
        const bool use_hook = get_fsr_test_dispatch_hook(test_hook);
        stand_in_ = use_hook;

        rhi::ffx::FfxFsrDispatchTable tbl{};
        std::string loaded_name;

        if (use_hook) {
            tbl = test_hook.table;
            loaded_name = test_hook.label.empty() ? std::string("mock-ffx-fsr3") : test_hook.label;
            runtime_detected_ = tbl.has_core_entry_points();
            payload_present_ = runtime_detected_;
        } else {
            if (const char* override_lib = std::getenv("STRATUM_FSR_LIBRARY");
                override_lib && override_lib[0] != '\0') {
                if (auto lib = core::os_load_library(override_lib); lib.has_value()) {
                    fsr_lib_ = *lib;
                    loaded_name = override_lib;
                } else {
                    runtime_detected_ = false;
                    payload_present_ = false;
                    fsr_supported_ = false;
                    detail_ = std::format("STRATUM_FSR_LIBRARY='{}' failed to load", override_lib);
                    return std::unexpected(make_error(ErrorCode::NotFound, detail_));
                }
            } else {
#if defined(_WIN32)
                static constexpr std::array<const char*, 4> kFsrLibCandidates = {
                    "ffx_fsr3_x64.dll",
                    "ffx_fsr3upscaler_x64.dll",
                    "ffx_fsr2_api_vk_x64.dll",
                    "amd_fidelityfx_vk.dll"
                };
#else
                static constexpr std::array<const char*, 6> kFsrLibCandidates = {
                    "libffx_fsr3_x64.so",
                    "libffx_fsr3upscaler_vk.so",
                    "libffx_fsr3upscaler_vk.so.1",
                    "libffx_fsr2_api_vk_x64.so",
                    "libffx_fsr2_api_vk.so",
                    "libamd_fidelityfx_vk.so"
                };
#endif
                if (const char* sdk_dir = std::getenv("STRATUM_UPSCALER_SDK_DIR");
                    sdk_dir && sdk_dir[0] != '\0') {
                    for (const char* cand : kFsrLibCandidates) {
                        const std::filesystem::path full = std::filesystem::path(sdk_dir) / cand;
                        if (auto lib = core::os_load_library(full.string()); lib.has_value()) {
                            fsr_lib_ = *lib;
                            loaded_name = full.string();
                            break;
                        }
                    }
                }
                if (!fsr_lib_) {
                    for (const char* cand : kFsrLibCandidates) {
                        if (auto lib = core::os_load_library(cand); lib.has_value()) {
                            fsr_lib_ = *lib;
                            loaded_name = cand;
                            break;
                        }
                    }
                }
            }

            if (!fsr_lib_) {
                runtime_detected_ = false;
                payload_present_ = false;
                fsr_supported_ = false;
                detail_ = "AMD FidelityFX FSR 2/3 runtime library (libffx_fsr3_x64.so / libffx_fsr2_api_vk_x64.so) not installed";
                return std::unexpected(make_error(ErrorCode::NotFound, detail_));
            }

            auto load_sym = [&]<typename Fn>(const char* sym, Fn& out_fn) {
                if (auto r = core::os_get_symbol(fsr_lib_, sym); r.has_value()) {
                    out_fn = reinterpret_cast<Fn>(*r);
                }
            };

            // Try FSR 3 Upscaler symbols first
            load_sym("ffxGetScratchMemorySizeVK", tbl.get_scratch_memory_size_vk);
            load_sym("ffxGetInterfaceVK", tbl.get_interface_vk);
            load_sym("ffxGetResourceVK", tbl.get_resource_vk);
            load_sym("ffxFsr3UpscalerContextCreate", tbl.context_create);
            load_sym("ffxFsr3UpscalerContextDispatch", tbl.context_dispatch);
            load_sym("ffxFsr3UpscalerContextDestroy", tbl.context_destroy);
            load_sym("ffxFsr3UpscalerContextGenerateReactiveMask", tbl.generate_reactive_mask);
            if (tbl.has_core_entry_points()) {
                tbl.is_fsr3 = true;
            } else {
                // Fall back to FSR 2 Vulkan C ABI symbols
                tbl = {};
                load_sym("ffxFsr2GetScratchMemorySizeVK", tbl.get_scratch_memory_size_vk);
                load_sym("ffxFsr2GetInterfaceVK", tbl.get_interface_vk);
                load_sym("ffxGetTextureResourceVK", tbl.get_resource_vk);
                load_sym("ffxFsr2ContextCreate", tbl.context_create);
                load_sym("ffxFsr2ContextDispatch", tbl.context_dispatch);
                load_sym("ffxFsr2ContextDestroy", tbl.context_destroy);
                tbl.is_fsr3 = false;
            }

            runtime_detected_ = tbl.has_core_entry_points();
            payload_present_ = runtime_detected_;
        }

        if (!runtime_detected_) {
            fsr_supported_ = false;
            detail_ = std::format("{} loaded but missing FidelityFX FSR3/FSR2 entry points", loaded_name);
            shutdown();
            return std::unexpected(make_error(ErrorCode::PluginError, detail_));
        }

        Status st = session_.init(tbl, build_create_params(ctx, desc), loaded_name);
        fsr_supported_ = session_.hardware_supported();
        initialized_ = st.has_value() && session_.is_initialized();
        detail_ = std::string(session_.detail());
        if (!initialized_) {
            session_.shutdown();
            if (fsr_lib_) {
                core::os_unload_library(fsr_lib_);
                fsr_lib_ = nullptr;
            }
            return st;
        }
        return {};
    }

    [[nodiscard]] Status resize(const UpscalerCreateDesc& desc) override {
        if (!ctx_ || !initialized_) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "FsrDynamicUpscaler not initialized"));
        }
        desc_ = desc;
        cached_views_.fill(UpscalerPassViews{});
        if (ctx_->is_initialized()) {
            ctx_->vk().device_wait_idle(ctx_->device());
        }
        Status st = session_.resize(build_create_params(*ctx_, desc));
        detail_ = std::string(session_.detail());
        if (!st) {
            initialized_ = false;
        }
        return st;
    }

    void update_pass_views(uint32_t slot, const UpscalerPassViews& views) override {
        if (slot < cached_views_.size()) {
            cached_views_[slot] = views;
        }
    }

    void prepare_frame(uint32_t slot, const UpscalerDispatchDesc& desc) override {
        (void)slot;
        (void)desc;
    }

    [[nodiscard]] Status record_upscale(VkCommandBuffer cmd, uint32_t slot, const UpscalerDispatchDesc& desc) override {
        if (!initialized_) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "FsrDynamicUpscaler not initialized"));
        }
        if (cmd == VK_NULL_HANDLE) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "FsrDynamicUpscaler received null command buffer"));
        }
        const UpscalerPassViews& v =
            (desc.views.curr_hdr_view != VK_NULL_HANDLE)
                ? desc.views
                : cached_views_[slot % cached_views_.size()];

        VendorUpscalerEvalParams ep{};
        ep.cmd = cmd;
        ep.render_width = desc_.render_width;
        ep.render_height = desc_.render_height;
        ep.display_width = desc_.display_width;
        ep.display_height = desc_.display_height;
        ep.color_image = v.curr_hdr_image;
        ep.color_view = v.curr_hdr_view;
        ep.depth_image = v.depth_image;
        ep.depth_view = v.depth_view;
        ep.velocity_image = v.velocity_image;
        ep.velocity_view = v.velocity_view;
        ep.reactive_image = v.reactive_image;
        ep.reactive_view = v.reactive_view;
        ep.transparency_image = v.transparency_image;
        ep.transparency_view = v.transparency_view;
        ep.exposure_image = v.exposure_image;
        ep.exposure_view = v.exposure_view;
        ep.output_image = v.out_upscaled_image;
        ep.output_view = v.out_upscaled_view;
        ep.curr_jitter_px = desc.curr_jitter_px;
        ep.sharpness = desc.sharpness;
        ep.pre_exposure = desc.exposure;
        ep.near_z = desc.near_z;
        ep.far_z = desc.far_z;
        ep.fov_y_rad = desc.fov_y_rad;
        ep.delta_ms = desc.delta_ms;
        ep.frame_index = desc.frame_index;
        ep.reset_history = desc.reset_history;
        Status st = session_.evaluate(ep);
        if (!st) {
            detail_ = st.error().message;
            return st;
        }
        detail_ = std::string(session_.detail());
        return {};
    }

    void shutdown() noexcept override {
        if (ctx_ && ctx_->is_initialized() && initialized_) {
            ctx_->vk().device_wait_idle(ctx_->device());
        }
        session_.shutdown();
        initialized_ = false;
        if (fsr_lib_) {
            core::os_unload_library(fsr_lib_);
            fsr_lib_ = nullptr;
        }
        ctx_ = nullptr;
    }

private:
    VendorUpscalerCreateParams build_create_params(rhi::VkContext& ctx, const UpscalerCreateDesc& desc) {
        VendorUpscalerCreateParams vp{};
        vp.instance = ctx.instance();
        vp.physical_device = ctx.physical_device();
        vp.device = ctx.device();
        vp.get_instance_proc_addr = ctx.vk().get_instance_proc_addr;
        vp.get_device_proc_addr = ctx.vk().get_device_proc_addr;
        vp.pipeline_cache = ctx.pipeline_cache();
        vp.vendor_id = ctx.device_properties().vendorID;
        vp.device_name = ctx.device_properties().deviceName;
        vp.render_width = desc.render_width;
        vp.render_height = desc.render_height;
        vp.display_width = desc.display_width;
        vp.display_height = desc.display_height;
        vp.quality = desc.quality;
        vp.sharpness = desc.sharpness;
        return vp;
    }

    rhi::VkContext* ctx_ = nullptr;
    UpscalerCreateDesc desc_{};
    std::array<UpscalerPassViews, 2> cached_views_{};
    void* fsr_lib_ = nullptr;
    FsrFfxAbiSession session_{};
    bool runtime_detected_ = false;
    bool stand_in_ = false;
    bool payload_present_ = false;
    bool fsr_supported_ = false;
    bool initialized_ = false;
    std::string detail_;
};

} // namespace

std::unique_ptr<ITemporalUpscaler> create_fsr_dynamic_upscaler() {
    return std::make_unique<FsrDynamicUpscaler>();
}

} // namespace stratum::render
