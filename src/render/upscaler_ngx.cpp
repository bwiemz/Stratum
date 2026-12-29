#include "stratum/render/upscaler.hpp"

#include "stratum/core/log.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/ngx_abi.hpp"

#include <array>
#include <format>
#include <mutex>
#include <string>

namespace stratum::render {

namespace {

// Process-lifetime cache for libnvidia-ngx.so.1 / nvngx_dlss.dll.
// NVIDIA's Vulkan ICD (libnvidia-glcore) retains driver-side state once NGX
// initializes on a process; keeping the module refcounted avoids unmapping
// driver hooks before VkDevice/VkInstance teardown, while per-context NGX
// state is released via NVSDK_NGX_VULKAN_Shutdown().
struct CachedNgxLibrary {
    void* handle = nullptr;
    const char* name = nullptr;
};

CachedNgxLibrary acquire_ngx_library() {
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

// Clean-room NVIDIA NGX / DLSS Super Resolution dynamic runtime bridge.
// Dynamically loads libnvidia-ngx.so.1 (Linux) / nvngx_dlss.dll (Windows),
// queries Vulkan extension requirements & initializes NGX on NVIDIA GPUs,
// probes for an installed DLSS Super Resolution feature payload, and cleanly
// releases NGX + falls back to NativeTsrUpscaler when the optional proprietary
// SR payload is absent. Zero proprietary headers or binaries vendored.
class DlssNgxUpscaler final : public ITemporalUpscaler {
public:
    DlssNgxUpscaler() = default;
    ~DlssNgxUpscaler() override { shutdown(); }

    [[nodiscard]] UpscalerBackend backend() const noexcept override { return UpscalerBackend::Dlss; }
    [[nodiscard]] std::string_view name() const noexcept override { return "DLSS-NGX"; }
    [[nodiscard]] bool is_initialized() const noexcept override { return initialized_; }
    [[nodiscard]] bool runtime_detected() const noexcept override { return runtime_detected_; }
    [[nodiscard]] bool hardware_supported() const noexcept override { return dlss_supported_; }
    [[nodiscard]] std::string_view probe_detail() const noexcept override { return detail_; }

    [[nodiscard]] Status init(rhi::VkContext& ctx, const UpscalerCreateDesc& desc) override {
        shutdown();
        ctx_ = &ctx;
        desc_ = desc;

        // 1. Dynamically load NVIDIA NGX runtime library (never linked at build time)
#if defined(_WIN32)
        static constexpr std::array<const char*, 1> kDlssPayloadCandidates = {
            "nvngx_dlss.dll"
        };
#else
        static constexpr std::array<const char*, 2> kDlssPayloadCandidates = {
            "nvngx_dlss.so",
            "libnvidia-ngx-dlss.so"
        };
#endif

        const CachedNgxLibrary cached_lib = acquire_ngx_library();
        ngx_lib_ = cached_lib.handle;
        const char* loaded_lib_name = cached_lib.name;
        if (!ngx_lib_) {
            runtime_detected_ = false;
            dlss_supported_ = false;
            detail_ = "NGX runtime library not present on host";
            return std::unexpected(make_error(ErrorCode::NotFound, detail_));
        }

        // 2. Resolve C entry points into clean-room dispatch table
        auto load_sym = [&]<typename Fn>(const char* sym, Fn& out_fn) {
            if (auto r = core::os_get_symbol(ngx_lib_, sym); r.has_value()) {
                out_fn = reinterpret_cast<Fn>(*r);
            }
        };
        load_sym("NVSDK_NGX_VULKAN_RequiredExtensions", ngx_.required_extensions);
        load_sym("NVSDK_NGX_VULKAN_Init", ngx_.init);
        load_sym("NVSDK_NGX_VULKAN_Init_Ext2", ngx_.init_ext2);
        load_sym("NVSDK_NGX_VULKAN_Shutdown", ngx_.shutdown);
        load_sym("NVSDK_NGX_VULKAN_GetCapabilityParameters", ngx_.get_capability_parameters);
        load_sym("NVSDK_NGX_VULKAN_AllocateParameters", ngx_.allocate_parameters);
        load_sym("NVSDK_NGX_VULKAN_DestroyParameters", ngx_.destroy_parameters);
        load_sym("NVSDK_NGX_VULKAN_CreateFeature1", ngx_.create_feature1);
        load_sym("NVSDK_NGX_VULKAN_ReleaseFeature", ngx_.release_feature);
        load_sym("NVSDK_NGX_VULKAN_EvaluateFeature", ngx_.evaluate_feature);

        runtime_detected_ = ngx_.has_core_entry_points();
        if (!runtime_detected_) {
            detail_ = std::format("{} loaded but missing required NVSDK_NGX_VULKAN_* exports", loaded_lib_name);
            shutdown();
            return std::unexpected(make_error(ErrorCode::PluginError, detail_));
        }

        // 3. Query Vulkan instance/device extension requirements directly from live NGX runtime
        unsigned int inst_ext_cnt = 0u;
        const char** inst_exts = nullptr;
        unsigned int dev_ext_cnt = 0u;
        const char** dev_exts = nullptr;
        const rhi::ngx::NgxResult ext_rc = ngx_.required_extensions(
            &inst_ext_cnt, &inst_exts, &dev_ext_cnt, &dev_exts);

        // 4. Only initialize NGX Vulkan context on NVIDIA GPUs (vendorID == 0x10DE)
        const uint32_t vendor_id = ctx.device_properties().vendorID;
        if (vendor_id != rhi::ngx::kNgxVendorIdNvidia) {
            dlss_supported_ = false;
            detail_ = std::format("{} detected (req_exts={}/{}); active GPU vendor 0x{:04X} is non-NVIDIA",
                                  loaded_lib_name, inst_ext_cnt, dev_ext_cnt, vendor_id);
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
        }

        // 4b. Verify every NGX-required Vulkan device extension is enabled on VkDevice before init
        if (ext_rc != rhi::ngx::kNgxSuccess) {
            dlss_supported_ = false;
            detail_ = std::format("{} required_extensions failed (0x{:X})", loaded_lib_name, ext_rc);
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
        }
        if (dev_exts != nullptr) {
            for (unsigned int i = 0; i < dev_ext_cnt; ++i) {
                const char* req = dev_exts[i];
                if (req != nullptr && !ctx.has_device_extension(req)) {
                    dlss_supported_ = false;
                    detail_ = std::format("{} requires unenabled Vulkan device extension '{}'",
                                          loaded_lib_name, req);
                    shutdown();
                    return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
                }
            }
        }

        // 5. Probe whether optional proprietary DLSS Super Resolution model payload is installed
        //    BEFORE calling NVSDK_NGX_VULKAN_Init_Ext2 so hosts without DLSS payloads avoid
        //    unnecessary proprietary driver initialization (and driver 620.x stat(NULL) under ASan).
        bool payload_present = false;
        for (const char* payload_lib : kDlssPayloadCandidates) {
            if (auto pl = core::os_load_library(payload_lib); pl.has_value()) {
                payload_present = true;
                core::os_unload_library(*pl);
                break;
            }
        }

        if (!payload_present) {
            dlss_supported_ = false;
            detail_ = std::format(
                "{} live-probed on '{}' (ext_rc=0x{:X}, inst_exts={}, dev_exts={}, dlss_sr_payload=absent)",
                loaded_lib_name,
                ctx.device_properties().deviceName,
                ext_rc, inst_ext_cnt, dev_ext_cnt);
            shutdown();
            return std::unexpected(make_error(ErrorCode::NotFound, detail_));
        }

        // 6. Initialize live NGX Vulkan context on NVIDIA GPU when DLSS SR payload is present
        static constexpr unsigned long long kStratumNgxAppId = 0x5354524154554D01ULL;
        rhi::ngx::NgxResult init_rc = rhi::ngx::kNgxFailBase;
        if (ngx_.init_ext2) {
            init_rc = ngx_.init_ext2(
                kStratumNgxAppId,
                L"/tmp",
                ctx.instance(),
                ctx.physical_device(),
                ctx.device(),
                ctx.vk().get_instance_proc_addr,
                ctx.vk().get_device_proc_addr,
                rhi::ngx::kNgxVersionApi,
                nullptr);
        } else if (ngx_.init) {
            init_rc = ngx_.init(
                kStratumNgxAppId,
                L"/tmp",
                ctx.instance(),
                ctx.physical_device(),
                ctx.device(),
                rhi::ngx::kNgxVersionApi);
        }

        const bool ngx_init_ok = (init_rc == rhi::ngx::kNgxSuccess);
        if (ngx_init_ok) {
            ngx_initialized_ = true;
            rhi::ngx::NgxParameter* caps = nullptr;
            if (ngx_.get_capability_parameters(&caps) == rhi::ngx::kNgxSuccess && caps != nullptr) {
                ngx_.destroy_parameters(caps);
            }
        }

        if (!ngx_init_ok) {
            dlss_supported_ = false;
            detail_ = std::format(
                "{} live-probed on '{}' (ext_rc=0x{:X}, inst_exts={}, dev_exts={}, ngx_init=0x{:X}, dlss_sr_payload=present)",
                loaded_lib_name,
                ctx.device_properties().deviceName,
                ext_rc, inst_ext_cnt, dev_ext_cnt,
                init_rc);
            // Release live NGX device state cleanly before handing off to NativeTSR fallback
            shutdown();
            return std::unexpected(make_error(ErrorCode::NotFound, detail_));
        }

        // Optional DLSS SR feature payload present: allocate parameter block & create SR feature
        if (ngx_.has_eval_entry_points() &&
            ngx_.allocate_parameters(&eval_params_) == rhi::ngx::kNgxSuccess &&
            eval_params_ != nullptr) {
            rhi::ngx::NgxHandle* handle = nullptr;
            rhi::ngx::NgxResult create_rc = rhi::ngx::kNgxFailBase;
            Status sub = ctx.immediate_submit([&](VkCommandBuffer cmd) {
                create_rc = ngx_.create_feature1(
                    ctx.device(), cmd, rhi::ngx::kNgxFeatureSuperSampling, eval_params_, &handle);
            });
            if (sub.has_value() && create_rc == rhi::ngx::kNgxSuccess && handle != nullptr) {
                dlss_handle_ = handle;
                dlss_supported_ = true;
                initialized_ = true;
                detail_ = std::format("{} DLSS-SR feature active on '{}'",
                                      loaded_lib_name, ctx.device_properties().deviceName);
                return {};
            }
        }

        dlss_supported_ = false;
        detail_ = std::format("{} probed on '{}' (DLSS-SR feature creation unavailable)",
                              loaded_lib_name, ctx.device_properties().deviceName);
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
    }

    [[nodiscard]] Status resize(const UpscalerCreateDesc& desc) override {
        if (!ctx_) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "DlssNgxUpscaler not bound"));
        }
        return init(*ctx_, desc);
    }

    void update_pass_views(uint32_t slot, const UpscalerPassViews& views) override {
        (void)slot;
        (void)views;
    }

    void prepare_frame(uint32_t slot, const UpscalerDispatchDesc& desc) override {
        (void)slot;
        (void)desc;
    }

    void record_upscale(VkCommandBuffer cmd, uint32_t slot, const UpscalerDispatchDesc& desc) override {
        (void)slot;
        (void)desc;
        if (!initialized_ || !dlss_handle_ || !eval_params_ || !ngx_.evaluate_feature) {
            return;
        }
        (void)ngx_.evaluate_feature(cmd, dlss_handle_, eval_params_, nullptr);
    }

    void shutdown() noexcept override {
        if (ctx_ && ctx_->is_initialized() && (dlss_handle_ || ngx_initialized_)) {
            ctx_->vk().device_wait_idle(ctx_->device());
        }
        if (dlss_handle_ && ngx_.release_feature) {
            (void)ngx_.release_feature(dlss_handle_);
            dlss_handle_ = nullptr;
        }
        if (eval_params_ && ngx_.destroy_parameters) {
            (void)ngx_.destroy_parameters(eval_params_);
            eval_params_ = nullptr;
        }
        if (ngx_initialized_ && ctx_ && ctx_->is_initialized() && ngx_.shutdown) {
            (void)ngx_.shutdown();
        }
        ngx_initialized_ = false;
        initialized_ = false;
        ngx_ = {};
        ngx_lib_ = nullptr; // owned by process-lifetime cache
        ctx_ = nullptr;
    }

private:
    rhi::VkContext* ctx_ = nullptr;
    UpscalerCreateDesc desc_{};
    void* ngx_lib_ = nullptr;
    rhi::ngx::NgxVulkanDispatchTable ngx_{};
    rhi::ngx::NgxParameter* eval_params_ = nullptr;
    rhi::ngx::NgxHandle* dlss_handle_ = nullptr;
    bool runtime_detected_ = false;
    bool ngx_initialized_ = false;
    bool dlss_supported_ = false;
    bool initialized_ = false;
    std::string detail_;
};

} // namespace

std::unique_ptr<ITemporalUpscaler> create_dlss_ngx_upscaler() {
    return std::make_unique<DlssNgxUpscaler>();
}

} // namespace stratum::render
