#include "stratum/render/upscaler.hpp"

#include "stratum/core/os.hpp"
#include "stratum/rhi/xess_abi.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <string>

namespace stratum::render {

namespace {

// Clean-room Intel XeSS dynamic Vulkan runtime bridge.
// Dynamically loads STRATUM_XESS_LIBRARY or libxess.so / libxess.so.1 / libxess.dll,
// resolves xessVKCreateContext / xessVKInit / xessVKExecute / xessGetOptimalInputResolution
// / xessDestroyContext, marshals color, depth, motion vectors, responsive/reactive mask,
// exposure, jitter, and reset through XessVkAbiSession, supports an in-process mock/ABI
// dispatch hook, and cleanly falls back to NativeTsrUpscaler when unavailable.
class XessDynamicUpscaler final : public ITemporalUpscaler {
public:
    XessDynamicUpscaler() = default;
    ~XessDynamicUpscaler() override { shutdown(); }

    [[nodiscard]] UpscalerBackend backend() const noexcept override { return UpscalerBackend::Xess; }
    [[nodiscard]] std::string_view name() const noexcept override { return "XeSS-Dynamic"; }
    [[nodiscard]] bool is_initialized() const noexcept override { return initialized_; }
    [[nodiscard]] bool runtime_detected() const noexcept override { return runtime_detected_; }
    [[nodiscard]] bool sdk_payload_present() const noexcept override { return payload_present_; }
    [[nodiscard]] bool hardware_supported() const noexcept override { return xess_supported_; }
    [[nodiscard]] std::string_view probe_detail() const noexcept override { return detail_; }
    [[nodiscard]] bool is_vendor_library() const noexcept override { return !stand_in_; }
    [[nodiscard]] bool is_test_stand_in() const noexcept override { return stand_in_; }
    [[nodiscard]] bool vendor_start_failed() const noexcept override { return session_.start_failed(); }

    void probe_availability(rhi::VkContext& ctx) override {
        (void)ctx;
        runtime_detected_ = false;
        payload_present_ = false;
        xess_supported_ = false;
        detail_.clear();

        XessTestDispatchHook test_hook{};
        if (get_xess_test_dispatch_hook(test_hook)) {
            const std::string label = test_hook.label.empty() ? std::string("mock-intel-xess") : test_hook.label;
            runtime_detected_ = test_hook.table.has_core_entry_points();
            payload_present_ = runtime_detected_;
            xess_supported_ = runtime_detected_;
            detail_ = runtime_detected_
                ? std::format("{} ready", label)
                : std::format("{} missing required xessVK* entry points", label);
            return;
        }

        void* lib_handle = nullptr;
        std::string loaded_name;
        if (const char* override_lib = std::getenv("STRATUM_XESS_LIBRARY");
            override_lib && override_lib[0] != '\0') {
            if (auto lib = core::os_load_library(override_lib); lib.has_value()) {
                lib_handle = *lib;
                loaded_name = override_lib;
            } else {
                detail_ = std::format("STRATUM_XESS_LIBRARY='{}' failed to load", override_lib);
                return;
            }
        } else {
#if defined(_WIN32)
            static constexpr std::array<const char*, 2> kXessLibCandidates = {
                "libxess.dll",
                "xess.dll"
            };
#else
            static constexpr std::array<const char*, 3> kXessLibCandidates = {
                "libxess.so",
                "libxess.so.1",
                "libxess_vk.so"
            };
#endif
            if (const char* sdk_dir = std::getenv("STRATUM_UPSCALER_SDK_DIR");
                sdk_dir && sdk_dir[0] != '\0') {
                for (const char* cand : kXessLibCandidates) {
                    const std::filesystem::path full = std::filesystem::path(sdk_dir) / cand;
                    if (auto lib = core::os_load_library(full.string()); lib.has_value()) {
                        lib_handle = *lib;
                        loaded_name = full.string();
                        break;
                    }
                }
            }
            if (!lib_handle) {
                for (const char* cand : kXessLibCandidates) {
                    if (auto lib = core::os_load_library(cand); lib.has_value()) {
                        lib_handle = *lib;
                        loaded_name = cand;
                        break;
                    }
                }
            }
        }

        if (!lib_handle) {
            detail_ = "Intel XeSS Vulkan runtime library (libxess.so / libxess.dll) not installed";
            return;
        }

        rhi::xess::XessVulkanDispatchTable tbl{};
        auto load_sym = [&]<typename Fn>(const char* sym, Fn& out_fn) {
            if (auto r = core::os_get_symbol(lib_handle, sym); r.has_value()) {
                out_fn = reinterpret_cast<Fn>(*r);
            }
        };
        load_sym("xessVKCreateContext", tbl.create_context);
        load_sym("xessVKInit", tbl.init);
        load_sym("xessVKExecute", tbl.execute);
        load_sym("xessDestroyContext", tbl.destroy_context);

        runtime_detected_ = tbl.has_core_entry_points();
        payload_present_ = runtime_detected_;
        xess_supported_ = runtime_detected_;
        detail_ = runtime_detected_
            ? std::format("{} ready", loaded_name)
            : std::format("{} loaded but missing required xessVK* entry points", loaded_name);
        core::os_unload_library(lib_handle);
    }

    [[nodiscard]] Status init(rhi::VkContext& ctx, const UpscalerCreateDesc& desc) override {
        shutdown();
        ctx_ = &ctx;
        desc_ = desc;
        cached_views_.fill(UpscalerPassViews{});

        XessTestDispatchHook test_hook{};
        const bool use_hook = get_xess_test_dispatch_hook(test_hook);
        stand_in_ = use_hook;

        rhi::xess::XessVulkanDispatchTable tbl{};
        std::string loaded_name;

        if (use_hook) {
            tbl = test_hook.table;
            loaded_name = test_hook.label.empty() ? std::string("mock-intel-xess") : test_hook.label;
            runtime_detected_ = tbl.has_core_entry_points();
            payload_present_ = runtime_detected_;
        } else {
            if (const char* override_lib = std::getenv("STRATUM_XESS_LIBRARY");
                override_lib && override_lib[0] != '\0') {
                if (auto lib = core::os_load_library(override_lib); lib.has_value()) {
                    xess_lib_ = *lib;
                    loaded_name = override_lib;
                } else {
                    runtime_detected_ = false;
                    payload_present_ = false;
                    xess_supported_ = false;
                    detail_ = std::format("STRATUM_XESS_LIBRARY='{}' failed to load", override_lib);
                    return std::unexpected(make_error(ErrorCode::NotFound, detail_));
                }
            } else {
#if defined(_WIN32)
                static constexpr std::array<const char*, 2> kXessLibCandidates = {
                    "libxess.dll",
                    "xess.dll"
                };
#else
                static constexpr std::array<const char*, 3> kXessLibCandidates = {
                    "libxess.so",
                    "libxess.so.1",
                    "libxess_vk.so"
                };
#endif
                if (const char* sdk_dir = std::getenv("STRATUM_UPSCALER_SDK_DIR");
                    sdk_dir && sdk_dir[0] != '\0') {
                    for (const char* cand : kXessLibCandidates) {
                        const std::filesystem::path full = std::filesystem::path(sdk_dir) / cand;
                        if (auto lib = core::os_load_library(full.string()); lib.has_value()) {
                            xess_lib_ = *lib;
                            loaded_name = full.string();
                            break;
                        }
                    }
                }
                if (!xess_lib_) {
                    for (const char* cand : kXessLibCandidates) {
                        if (auto lib = core::os_load_library(cand); lib.has_value()) {
                            xess_lib_ = *lib;
                            loaded_name = cand;
                            break;
                        }
                    }
                }
            }

            if (!xess_lib_) {
                runtime_detected_ = false;
                payload_present_ = false;
                xess_supported_ = false;
                detail_ = "Intel XeSS Vulkan runtime library (libxess.so / libxess.dll) not installed";
                return std::unexpected(make_error(ErrorCode::NotFound, detail_));
            }

            auto load_sym = [&]<typename Fn>(const char* sym, Fn& out_fn) {
                if (auto r = core::os_get_symbol(xess_lib_, sym); r.has_value()) {
                    out_fn = reinterpret_cast<Fn>(*r);
                }
            };
            load_sym("xessGetVersion", tbl.get_version);
            load_sym("xessGetOptimalInputResolution", tbl.get_optimal_input_resolution);
            load_sym("xessVKGetRequiredInstanceExtensions", tbl.get_required_instance_extensions);
            load_sym("xessVKGetRequiredDeviceExtensions", tbl.get_required_device_extensions);
            load_sym("xessVKCreateContext", tbl.create_context);
            load_sym("xessVKInit", tbl.init);
            load_sym("xessVKExecute", tbl.execute);
            load_sym("xessDestroyContext", tbl.destroy_context);
            load_sym("xessSetJitterScale", tbl.set_jitter_scale);
            load_sym("xessSetVelocityScale", tbl.set_velocity_scale);

            runtime_detected_ = tbl.has_core_entry_points();
            payload_present_ = runtime_detected_;
        }

        if (!runtime_detected_) {
            xess_supported_ = false;
            detail_ = std::format("{} loaded but missing required xessVK* entry points", loaded_name);
            shutdown();
            return std::unexpected(make_error(ErrorCode::PluginError, detail_));
        }

        Status st = session_.init(tbl, build_create_params(ctx, desc), loaded_name);
        xess_supported_ = session_.hardware_supported();
        initialized_ = st.has_value() && session_.is_initialized();
        detail_ = std::string(session_.detail());
        if (!initialized_) {
            session_.shutdown();
            if (xess_lib_) {
                core::os_unload_library(xess_lib_);
                xess_lib_ = nullptr;
            }
            return st;
        }
        return {};
    }

    [[nodiscard]] Status resize(const UpscalerCreateDesc& desc) override {
        if (!ctx_ || !initialized_) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "XessDynamicUpscaler not initialized"));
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
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "XessDynamicUpscaler not initialized"));
        }
        if (cmd == VK_NULL_HANDLE) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "XessDynamicUpscaler received null command buffer"));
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
        if (xess_lib_) {
            core::os_unload_library(xess_lib_);
            xess_lib_ = nullptr;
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
        vp.has_device_extension = [&ctx](const char* ext) {
            return ctx.has_device_extension(ext);
        };
        return vp;
    }

    rhi::VkContext* ctx_ = nullptr;
    UpscalerCreateDesc desc_{};
    std::array<UpscalerPassViews, 2> cached_views_{};
    void* xess_lib_ = nullptr;
    XessVkAbiSession session_{};
    bool runtime_detected_ = false;
    bool stand_in_ = false;
    bool payload_present_ = false;
    bool xess_supported_ = false;
    bool initialized_ = false;
    std::string detail_;
};

} // namespace

std::unique_ptr<ITemporalUpscaler> create_xess_dynamic_upscaler() {
    return std::make_unique<XessDynamicUpscaler>();
}

} // namespace stratum::render
