#include "stratum/render/upscaler.hpp"

#include "stratum/core/log.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/ngx_abi.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <mutex>
#include <string>
#include <vector>

namespace stratum::render {

namespace {

// Process-lifetime cache for system libnvidia-ngx.so.1 / _nvngx.dll.
// NVIDIA's Vulkan ICD (libnvidia-glcore) retains driver-side state once NGX
// loads on a process; keeping the system library refcounted avoids unmapping
// driver hooks before VkDevice/VkInstance teardown. Explicit STRATUM_DLSS_LIBRARY
// overrides are loaded/unloaded per-instance so tests stay 100% leak-free.
struct CachedNgxLibrary {
    void* handle = nullptr;
    const char* name = nullptr;
};

CachedNgxLibrary acquire_system_ngx_library() {
    static std::mutex s_mutex;
    static bool s_probed = false;
    static CachedNgxLibrary s_cached{};

    std::lock_guard<std::mutex> lock(s_mutex);
    if (s_probed) {
        return s_cached;
    }
    s_probed = true;
#if defined(_WIN32)
    static constexpr std::array<const char*, 2> kNgxLibCandidates = {
        "nvngx_dlss.dll",
        "_nvngx.dll"
    };
#else
    static constexpr std::array<const char*, 2> kNgxLibCandidates = {
        "libnvidia-ngx.so.1",
        "libnvidia-ngx.so"
    };
#endif
    for (const char* cand : kNgxLibCandidates) {
        if (auto lib = core::os_load_library(cand); lib.has_value()) {
            s_cached.handle = *lib;
            s_cached.name = cand;
            break;
        }
    }
    return s_cached;
}

std::vector<std::string> gather_sdk_search_dirs() {
    std::vector<std::string> dirs;
    if (const char* sdk_dir = std::getenv("STRATUM_UPSCALER_SDK_DIR"); sdk_dir && sdk_dir[0] != '\0') {
        dirs.emplace_back(sdk_dir);
    }
    const std::filesystem::path exe = core::os_executable_path();
    if (!exe.empty() && exe.has_parent_path()) {
        dirs.push_back(exe.parent_path().string());
    }
    return dirs;
}

bool probe_dlss_sr_payload(const std::vector<std::string>& search_dirs) {
#if defined(_WIN32)
    static constexpr std::array<const char*, 1> kPayloadNames = {
        "nvngx_dlss.dll"
    };
#else
    static constexpr std::array<const char*, 2> kPayloadNames = {
        "nvngx_dlss.so",
        "libnvidia-ngx-dlss.so"
    };
#endif
    std::error_code ec;
    for (const std::string& dir : search_dirs) {
        for (const char* pname : kPayloadNames) {
            const std::filesystem::path candidate = std::filesystem::path(dir) / pname;
            if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
                return true;
            }
        }
    }
    for (const char* pname : kPayloadNames) {
        if (auto pl = core::os_load_library(pname); pl.has_value()) {
            core::os_unload_library(*pl);
            return true;
        }
    }
    return false;
}

// Clean-room NVIDIA NGX / DLSS Super Resolution dynamic runtime bridge.
// Dynamically loads STRATUM_DLSS_LIBRARY or libnvidia-ngx.so.1 / nvngx_dlss.dll,
// verifies extensions & ASan-safe pre-init payload presence, marshals all DLSS-SR
// creation/eval resources (color, depth, motion vectors, reactive mask, transparency
// mask, exposure, jitter, MV scale, sharpness, reset) through DlssNgxAbiSession,
// and cleanly falls back to NativeTsrUpscaler when unavailable.
class DlssNgxUpscaler final : public ITemporalUpscaler {
public:
    DlssNgxUpscaler() = default;
    ~DlssNgxUpscaler() override { shutdown(); }

    [[nodiscard]] UpscalerBackend backend() const noexcept override { return UpscalerBackend::Dlss; }
    [[nodiscard]] std::string_view name() const noexcept override { return "DLSS-NGX"; }
    [[nodiscard]] bool is_initialized() const noexcept override { return initialized_; }
    [[nodiscard]] bool runtime_detected() const noexcept override { return runtime_detected_; }
    [[nodiscard]] bool sdk_payload_present() const noexcept override { return payload_present_; }
    [[nodiscard]] bool hardware_supported() const noexcept override { return dlss_supported_; }
    [[nodiscard]] std::string_view probe_detail() const noexcept override { return detail_; }
    [[nodiscard]] bool is_vendor_library() const noexcept override { return !stand_in_; }
    [[nodiscard]] bool is_test_stand_in() const noexcept override { return stand_in_; }
    [[nodiscard]] bool vendor_start_failed() const noexcept override { return session_.start_failed(); }

    void probe_availability(rhi::VkContext& ctx) override {
        runtime_detected_ = false;
        payload_present_ = false;
        dlss_supported_ = false;
        detail_.clear();

        DlssTestDispatchHook test_hook{};
        const bool use_hook = get_dlss_test_dispatch_hook(test_hook);

        rhi::ngx::NgxVulkanDispatchTable tbl{};
        std::string loaded_label;
        bool require_nvidia = true;
        void* temp_override_lib = nullptr;

        if (use_hook) {
            tbl = test_hook.table;
            loaded_label = test_hook.label.empty() ? std::string("mock-dlss-ngx") : test_hook.label;
            runtime_detected_ = tbl.has_core_entry_points();
            payload_present_ = test_hook.payload_present;
            require_nvidia = !test_hook.allow_non_nvidia_vendor;
        } else {
            void* lib_handle = nullptr;
            if (const char* override_lib = std::getenv("STRATUM_DLSS_LIBRARY");
                override_lib && override_lib[0] != '\0') {
                if (auto lib = core::os_load_library(override_lib); lib.has_value()) {
                    temp_override_lib = *lib;
                    lib_handle = *lib;
                    loaded_label = override_lib;
                    payload_present_ = true;
                    require_nvidia = false;
                } else {
                    detail_ = std::format("STRATUM_DLSS_LIBRARY='{}' failed to load", override_lib);
                    return;
                }
            } else {
                const CachedNgxLibrary cached = acquire_system_ngx_library();
                lib_handle = cached.handle;
                if (cached.name) {
                    loaded_label = cached.name;
                }
            }

            if (!lib_handle) {
                detail_ = "NGX runtime library (libnvidia-ngx.so.1 / nvngx_dlss.dll) not present on host";
                return;
            }

            auto load_sym = [&]<typename Fn>(const char* sym, Fn& out_fn) {
                if (auto r = core::os_get_symbol(lib_handle, sym); r.has_value()) {
                    out_fn = reinterpret_cast<Fn>(*r);
                }
            };
            load_sym("NVSDK_NGX_VULKAN_RequiredExtensions", tbl.required_extensions);
            load_sym("NVSDK_NGX_VULKAN_Init", tbl.init);
            load_sym("NVSDK_NGX_VULKAN_Init_Ext2", tbl.init_ext2);
            load_sym("NVSDK_NGX_VULKAN_Shutdown", tbl.shutdown);
            load_sym("NVSDK_NGX_VULKAN_Shutdown1", tbl.shutdown1);
            load_sym("NVSDK_NGX_VULKAN_GetCapabilityParameters", tbl.get_capability_parameters);
            load_sym("NVSDK_NGX_VULKAN_AllocateParameters", tbl.allocate_parameters);
            load_sym("NVSDK_NGX_VULKAN_DestroyParameters", tbl.destroy_parameters);
            load_sym("NVSDK_NGX_VULKAN_CreateFeature1", tbl.create_feature1);
            load_sym("NVSDK_NGX_VULKAN_ReleaseFeature", tbl.release_feature);
            load_sym("NVSDK_NGX_VULKAN_EvaluateFeature", tbl.evaluate_feature);

            runtime_detected_ = tbl.has_core_entry_points();
            if (!temp_override_lib) {
                payload_present_ = probe_dlss_sr_payload(gather_sdk_search_dirs());
            }
        }

        if (!runtime_detected_) {
            detail_ = std::format("{} loaded but missing required NVSDK_NGX_VULKAN_* exports", loaded_label);
            if (temp_override_lib) core::os_unload_library(temp_override_lib);
            return;
        }

        unsigned int inst_ext_cnt = 0u;
        const char** inst_exts = nullptr;
        unsigned int dev_ext_cnt = 0u;
        const char** dev_exts = nullptr;
        const rhi::ngx::NgxResult ext_rc = tbl.required_extensions(
            &inst_ext_cnt, &inst_exts, &dev_ext_cnt, &dev_exts);

        const uint32_t vendor_id = ctx.device_properties().vendorID;
        const char* dev_name = ctx.device_properties().deviceName;
        if (require_nvidia && vendor_id != rhi::ngx::kNgxVendorIdNvidia) {
            detail_ = std::format("{} detected (req_exts={}/{}); active GPU vendor 0x{:04X} is non-NVIDIA",
                                  loaded_label, inst_ext_cnt, dev_ext_cnt, vendor_id);
        } else if (ext_rc != rhi::ngx::kNgxSuccess) {
            detail_ = std::format("{} NVSDK_NGX_VULKAN_RequiredExtensions failed (0x{:X})", loaded_label, ext_rc);
        } else {
            bool ext_ok = true;
            if (dev_exts != nullptr) {
                for (unsigned int i = 0u; i < dev_ext_cnt; ++i) {
                    if (dev_exts[i] != nullptr && !ctx.has_device_extension(dev_exts[i])) {
                        detail_ = std::format("{} requires unenabled Vulkan device extension '{}'",
                                              loaded_label, dev_exts[i]);
                        ext_ok = false;
                        break;
                    }
                }
            }
            if (ext_ok) {
                if (!payload_present_) {
                    detail_ = std::format(
                        "{} live-probed on '{}' (ext_rc=0x{:X}, inst_exts={}, dev_exts={}, dlss_sr_payload=absent)",
                        loaded_label, dev_name, ext_rc, inst_ext_cnt, dev_ext_cnt);
                } else {
                    dlss_supported_ = true;
                    detail_ = std::format("{} ready on '{}' (req_exts={}/{})",
                                          loaded_label, dev_name, inst_ext_cnt, dev_ext_cnt);
                }
            }
        }

        if (temp_override_lib) {
            core::os_unload_library(temp_override_lib);
        }
    }

    [[nodiscard]] Status init(rhi::VkContext& ctx, const UpscalerCreateDesc& desc) override {
        shutdown();
        ctx_ = &ctx;
        desc_ = desc;
        cached_views_.fill(UpscalerPassViews{});

        // 0. Check in-process mock/ABI dispatch test hook first
        DlssTestDispatchHook test_hook{};
        const bool use_hook = get_dlss_test_dispatch_hook(test_hook);
        stand_in_ = use_hook;

        rhi::ngx::NgxVulkanDispatchTable tbl{};
        std::string loaded_label;
        bool require_nvidia = true;

        if (use_hook) {
            tbl = test_hook.table;
            loaded_label = test_hook.label.empty() ? std::string("mock-dlss-ngx") : test_hook.label;
            runtime_detected_ = tbl.has_core_entry_points();
            payload_present_ = test_hook.payload_present;
            require_nvidia = !test_hook.allow_non_nvidia_vendor;
        } else {
            const char* override_lib = std::getenv("STRATUM_DLSS_LIBRARY");
            if (override_lib && override_lib[0] != '\0') {
                if (auto lib = core::os_load_library(override_lib); lib.has_value()) {
                    owned_override_lib_ = *lib;
                    ngx_lib_ = *lib;
                    loaded_label = override_lib;
                    payload_present_ = true; // explicit library override carries its own payload/mock
                    require_nvidia = false;  // allow testing explicit override libraries on any GPU
                } else {
                    runtime_detected_ = false;
                    payload_present_ = false;
                    dlss_supported_ = false;
                    detail_ = std::format("STRATUM_DLSS_LIBRARY='{}' failed to load", override_lib);
                    return std::unexpected(make_error(ErrorCode::NotFound, detail_));
                }
            } else {
                const CachedNgxLibrary cached = acquire_system_ngx_library();
                ngx_lib_ = cached.handle;
                if (cached.name) {
                    loaded_label = cached.name;
                }
            }

            if (!ngx_lib_) {
                runtime_detected_ = false;
                payload_present_ = false;
                dlss_supported_ = false;
                detail_ = "NGX runtime library (libnvidia-ngx.so.1 / nvngx_dlss.dll) not present on host";
                return std::unexpected(make_error(ErrorCode::NotFound, detail_));
            }

            auto load_sym = [&]<typename Fn>(const char* sym, Fn& out_fn) {
                if (auto r = core::os_get_symbol(ngx_lib_, sym); r.has_value()) {
                    out_fn = reinterpret_cast<Fn>(*r);
                }
            };
            load_sym("NVSDK_NGX_VULKAN_RequiredExtensions", tbl.required_extensions);
            load_sym("NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements", tbl.get_feature_instance_ext_reqs);
            load_sym("NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements", tbl.get_feature_device_ext_reqs);
            load_sym("NVSDK_NGX_VULKAN_GetFeatureRequirements", tbl.get_feature_requirements);
            load_sym("NVSDK_NGX_VULKAN_Init", tbl.init);
            load_sym("NVSDK_NGX_VULKAN_Init_Ext2", tbl.init_ext2);
            load_sym("NVSDK_NGX_VULKAN_Init_ProjectID_Ext", tbl.init_project_id_ext);
            load_sym("NVSDK_NGX_VULKAN_Shutdown", tbl.shutdown);
            load_sym("NVSDK_NGX_VULKAN_Shutdown1", tbl.shutdown1);
            load_sym("NVSDK_NGX_VULKAN_GetCapabilityParameters", tbl.get_capability_parameters);
            load_sym("NVSDK_NGX_VULKAN_AllocateParameters", tbl.allocate_parameters);
            load_sym("NVSDK_NGX_VULKAN_DestroyParameters", tbl.destroy_parameters);
            load_sym("NVSDK_NGX_VULKAN_CreateFeature1", tbl.create_feature1);
            load_sym("NVSDK_NGX_VULKAN_ReleaseFeature", tbl.release_feature);
            load_sym("NVSDK_NGX_VULKAN_EvaluateFeature", tbl.evaluate_feature);

            runtime_detected_ = tbl.has_core_entry_points();
            if (!owned_override_lib_) {
                payload_present_ = probe_dlss_sr_payload(gather_sdk_search_dirs());
            }
        }

        if (!runtime_detected_) {
            dlss_supported_ = false;
            detail_ = std::format("{} loaded but missing required NVSDK_NGX_VULKAN_* exports", loaded_label);
            unload_override_lib();
            return std::unexpected(make_error(ErrorCode::PluginError, detail_));
        }

        VendorUpscalerCreateParams vp = build_create_params(ctx, desc);
        Status st = session_.init(tbl, vp, loaded_label, payload_present_, require_nvidia);
        dlss_supported_ = session_.hardware_supported();
        initialized_ = st.has_value() && session_.is_initialized();
        detail_ = std::string(session_.detail());
        if (!initialized_) {
            session_.shutdown();
            unload_override_lib();
            return st;
        }
        return {};
    }

    [[nodiscard]] Status resize(const UpscalerCreateDesc& desc) override {
        if (!ctx_ || !initialized_) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "DlssNgxUpscaler not initialized"));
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
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "DlssNgxUpscaler not initialized"));
        }
        if (cmd == VK_NULL_HANDLE) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "DlssNgxUpscaler received null command buffer"));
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
        unload_override_lib();
        ngx_lib_ = nullptr;
        initialized_ = false;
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
        // Leave cache_dir empty so DlssNgxAbiSession only creates it lazily after payload & vendor checks pass
        vp.cache_dir.clear();
        vp.sdk_search_dirs = gather_sdk_search_dirs();
        vp.has_device_extension = [&ctx](const char* ext) {
            return ctx.has_device_extension(ext);
        };
        vp.immediate_submit = [&ctx](std::function<void(VkCommandBuffer)> fn) {
            return ctx.immediate_submit(fn);
        };
        return vp;
    }

    void unload_override_lib() noexcept {
        if (owned_override_lib_) {
            core::os_unload_library(owned_override_lib_);
            owned_override_lib_ = nullptr;
        }
    }

    rhi::VkContext* ctx_ = nullptr;
    UpscalerCreateDesc desc_{};
    std::array<UpscalerPassViews, 2> cached_views_{};
    void* ngx_lib_ = nullptr;
    void* owned_override_lib_ = nullptr;
    DlssNgxAbiSession session_{};
    bool runtime_detected_ = false;
    bool stand_in_ = false;
    bool payload_present_ = false;
    bool dlss_supported_ = false;
    bool initialized_ = false;
    std::string detail_;
};

} // namespace

std::unique_ptr<ITemporalUpscaler> create_dlss_ngx_upscaler() {
    return std::make_unique<DlssNgxUpscaler>();
}

} // namespace stratum::render
