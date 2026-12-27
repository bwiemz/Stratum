#include "stratum/render/upscaler.hpp"

#include "stratum/core/os.hpp"

#include <array>
#include <format>
#include <string>

namespace stratum::render {

namespace {

// Clean-room AMD FidelityFX FSR2/FSR3 dynamic Vulkan runtime bridge.
// Dynamically probes for optional FidelityFX shared libraries without vendoring
// proprietary or external headers/binaries, and cleanly falls back to NativeTsrUpscaler.
class FsrDynamicUpscaler final : public ITemporalUpscaler {
public:
    FsrDynamicUpscaler() = default;
    ~FsrDynamicUpscaler() override { shutdown(); }

    [[nodiscard]] UpscalerBackend backend() const noexcept override { return UpscalerBackend::Fsr; }
    [[nodiscard]] std::string_view name() const noexcept override { return "FSR-Dynamic"; }
    [[nodiscard]] bool is_initialized() const noexcept override { return initialized_; }
    [[nodiscard]] bool runtime_detected() const noexcept override { return runtime_detected_; }
    [[nodiscard]] bool hardware_supported() const noexcept override { return fsr_supported_; }
    [[nodiscard]] std::string_view probe_detail() const noexcept override { return detail_; }

    [[nodiscard]] Status init(rhi::VkContext& ctx, const UpscalerCreateDesc& desc) override {
        shutdown();
        ctx_ = &ctx;
        desc_ = desc;

#if defined(_WIN32)
        static constexpr std::array<const char*, 3> kFsrLibCandidates = {
            "ffx_fsr3upscaler_x64.dll",
            "amd_fidelityfx_vk.dll",
            "ffx_fsr2_api_vk_x64.dll"
        };
#else
        static constexpr std::array<const char*, 4> kFsrLibCandidates = {
            "libffx_fsr3upscaler_vk.so",
            "libffx_fsr3upscaler_vk.so.1",
            "libffx_fsr2_api_vk.so",
            "libamd_fidelityfx_vk.so"
        };
#endif

        const char* loaded_name = nullptr;
        for (const char* cand : kFsrLibCandidates) {
            if (auto lib = core::os_load_library(cand); lib.has_value()) {
                fsr_lib_ = *lib;
                loaded_name = cand;
                break;
            }
        }

        if (!fsr_lib_) {
            runtime_detected_ = false;
            fsr_supported_ = false;
            detail_ = "FSR runtime library (libffx_fsr3upscaler_vk.so / libffx_fsr2_api_vk.so) not installed";
            return std::unexpected(make_error(ErrorCode::NotFound, detail_));
        }

        // Probe standard FidelityFX FSR3 / FSR2 C ABI symbols
        const bool has_fsr3 =
            core::os_get_symbol(fsr_lib_, "ffxFsr3UpscalerContextCreate").has_value() &&
            core::os_get_symbol(fsr_lib_, "ffxFsr3UpscalerContextDispatch").has_value() &&
            core::os_get_symbol(fsr_lib_, "ffxFsr3UpscalerContextDestroy").has_value();
        const bool has_fsr2 =
            core::os_get_symbol(fsr_lib_, "ffxFsr2ContextCreate").has_value() &&
            core::os_get_symbol(fsr_lib_, "ffxFsr2ContextDispatch").has_value() &&
            core::os_get_symbol(fsr_lib_, "ffxFsr2ContextDestroy").has_value();

        runtime_detected_ = has_fsr3 || has_fsr2;
        fsr_supported_ = false;
        detail_ = std::format("{} detected (fsr3={}, fsr2={}); deferring to built-in MIT FSR2/TSR+RCAS pipeline",
                              loaded_name, has_fsr3 ? "yes" : "no", has_fsr2 ? "yes" : "no");
        shutdown();
        return std::unexpected(make_error(ErrorCode::NotFound, detail_));
    }

    [[nodiscard]] Status resize(const UpscalerCreateDesc& desc) override {
        if (!ctx_) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "FsrDynamicUpscaler not bound"));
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
        (void)cmd;
        (void)slot;
        (void)desc;
    }

    void shutdown() noexcept override {
        initialized_ = false;
        if (fsr_lib_) {
            core::os_unload_library(fsr_lib_);
            fsr_lib_ = nullptr;
        }
        ctx_ = nullptr;
    }

private:
    rhi::VkContext* ctx_ = nullptr;
    UpscalerCreateDesc desc_{};
    void* fsr_lib_ = nullptr;
    bool runtime_detected_ = false;
    bool fsr_supported_ = false;
    bool initialized_ = false;
    std::string detail_;
};

} // namespace

std::unique_ptr<ITemporalUpscaler> create_fsr_dynamic_upscaler() {
    return std::make_unique<FsrDynamicUpscaler>();
}

} // namespace stratum::render
