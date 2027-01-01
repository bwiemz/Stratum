#pragma once

#include "stratum/core/error.hpp"
#include "stratum/plugin/plugin_abi.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/rhi/ffx_fsr_abi.hpp"
#include "stratum/rhi/ngx_abi.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/xess_abi.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::render {

// ============================================================================
// Pure-CPU Clean-Room Vendor Upscaler ABI Bridges & Mock Dispatch Test Hooks
// (0 Vulkan link deps — compiled in stratum_lighting_core so both CPU-only
//  sanitizers and live GPU tests execute the exact same ABI marshalling code!)
// ============================================================================

struct VendorUpscalerCreateParams {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;

    uint32_t vendor_id = 0u;
    std::string device_name;

    uint32_t render_width = 1280u;
    uint32_t render_height = 720u;
    uint32_t display_width = 1280u;
    uint32_t display_height = 720u;
    UpscalerQuality quality = UpscalerQuality::Quality;
    float sharpness = 0.35f;

    std::string cache_dir;
    std::vector<std::string> sdk_search_dirs;

    // Optional hooks supplied by VkContext on live GPU or synthetic callbacks in pure-CPU tests
    std::function<bool(const char*)> has_device_extension;
    std::function<Status(std::function<void(VkCommandBuffer)>)> immediate_submit;
};

struct VendorUpscalerEvalParams {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint32_t render_width = 1280u;
    uint32_t render_height = 720u;
    uint32_t display_width = 1280u;
    uint32_t display_height = 720u;

    VkImage color_image = VK_NULL_HANDLE;
    VkImageView color_view = VK_NULL_HANDLE;
    VkFormat color_format = VK_FORMAT_R16G16B16A16_SFLOAT;

    VkImage depth_image = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    VkFormat depth_format = VK_FORMAT_D32_SFLOAT;

    VkImage velocity_image = VK_NULL_HANDLE;
    VkImageView velocity_view = VK_NULL_HANDLE;
    VkFormat velocity_format = VK_FORMAT_R16G16_SFLOAT;

    VkImage reactive_image = VK_NULL_HANDLE;
    VkImageView reactive_view = VK_NULL_HANDLE;
    VkFormat reactive_format = VK_FORMAT_R8_UNORM;

    VkImage transparency_image = VK_NULL_HANDLE;
    VkImageView transparency_view = VK_NULL_HANDLE;
    VkFormat transparency_format = VK_FORMAT_R8_UNORM;

    VkImage exposure_image = VK_NULL_HANDLE;
    VkImageView exposure_view = VK_NULL_HANDLE;
    VkFormat exposure_format = VK_FORMAT_R32_SFLOAT;

    VkImage output_image = VK_NULL_HANDLE;
    VkImageView output_view = VK_NULL_HANDLE;
    VkFormat output_format = VK_FORMAT_R16G16B16A16_SFLOAT;

    Float2 curr_jitter_px{0.0f, 0.0f};
    float sharpness = 0.35f;
    float pre_exposure = 1.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    float fov_y_rad = 1.0471976f;
    float delta_ms = 16.6667f;
    uint32_t frame_index = 0u;
    bool reset_history = false;
};

// Map Stratum UpscalerQuality to vendor-native quality enums
[[nodiscard]] uint32_t map_quality_to_ngx(UpscalerQuality q) noexcept;
[[nodiscard]] uint32_t map_quality_to_ffx(UpscalerQuality q) noexcept;
[[nodiscard]] uint32_t map_quality_to_xess(UpscalerQuality q) noexcept;

// Resolves writable NGX/vendor application cache directory (never hardcoded /tmp).
// Only creates the directory on disk when create_if_missing=true (preserving read-only probes).
[[nodiscard]] std::string resolve_upscaler_cache_dir(bool create_if_missing = false);

// Pure-CPU Plugin upscaler evaluate marshalling helper shared between PluginUpscalerAdapter
// and CPU fault-injection tests (propagates non-STRATUM_PLUGIN_OK as ErrorCode::PluginError).
[[nodiscard]] Status evaluate_plugin_upscaler_dispatch(
    StratumPluginUpscalerEvaluateFn eval_fn,
    const StratumPluginUpscalerDispatchDesc& desc,
    void* user_data,
    std::string_view provider_name);

// ============================================================================
// 1. NVIDIA DLSS NGX Clean-Room ABI Session
// ============================================================================
class DlssNgxAbiSession {
public:
    DlssNgxAbiSession() = default;
    ~DlssNgxAbiSession() { shutdown(); }

    DlssNgxAbiSession(const DlssNgxAbiSession&) = delete;
    DlssNgxAbiSession& operator=(const DlssNgxAbiSession&) = delete;

    [[nodiscard]] Status init(const rhi::ngx::NgxVulkanDispatchTable& table,
                              const VendorUpscalerCreateParams& params,
                              std::string_view runtime_label,
                              bool payload_present,
                              bool require_nvidia_vendor = true);
    [[nodiscard]] Status evaluate(const VendorUpscalerEvalParams& eval);
    [[nodiscard]] Status resize(const VendorUpscalerCreateParams& params);
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool hardware_supported() const noexcept { return supported_; }
    // The last init() or resize() stopped at an error of the vendor's library, not because something it needs is missing.
    [[nodiscard]] bool start_failed() const noexcept { return start_failed_; }
    [[nodiscard]] std::string_view detail() const noexcept { return detail_; }
    [[nodiscard]] uint64_t evaluate_count() const noexcept { return eval_count_; }

private:
    [[nodiscard]] Status create_dlss_feature(const VendorUpscalerCreateParams& params);
    void release_dlss_feature() noexcept;

    rhi::ngx::NgxVulkanDispatchTable ngx_{};
    VendorUpscalerCreateParams create_params_{};
    std::string runtime_label_;
    rhi::ngx::NgxParameter* eval_params_ = nullptr;
    rhi::ngx::NgxHandle* dlss_handle_ = nullptr;
    // Storage backing NgxResourceVk pointers passed to NVSDK_NGX_Parameter::Set(void*)
    rhi::ngx::NgxResourceVk res_color_{};
    rhi::ngx::NgxResourceVk res_depth_{};
    rhi::ngx::NgxResourceVk res_mv_{};
    rhi::ngx::NgxResourceVk res_reactive_{};
    rhi::ngx::NgxResourceVk res_transparency_{};
    rhi::ngx::NgxResourceVk res_exposure_{};
    rhi::ngx::NgxResourceVk res_output_{};
    bool ngx_initialized_ = false;
    bool supported_ = false;
    bool start_failed_ = false;
    bool initialized_ = false;
    uint64_t eval_count_ = 0ULL;
    std::string detail_;
};

// ============================================================================
// 2. AMD FidelityFX FSR 2 / FSR 3 Clean-Room ABI Session
// ============================================================================
class FsrFfxAbiSession {
public:
    FsrFfxAbiSession() = default;
    ~FsrFfxAbiSession() { shutdown(); }

    FsrFfxAbiSession(const FsrFfxAbiSession&) = delete;
    FsrFfxAbiSession& operator=(const FsrFfxAbiSession&) = delete;

    [[nodiscard]] Status init(const rhi::ffx::FfxFsrDispatchTable& table,
                              const VendorUpscalerCreateParams& params,
                              std::string_view runtime_label);
    [[nodiscard]] Status evaluate(const VendorUpscalerEvalParams& eval);
    [[nodiscard]] Status resize(const VendorUpscalerCreateParams& params);
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool hardware_supported() const noexcept { return supported_; }
    // The last init() or resize() stopped at an error of the vendor's library, not because something it needs is missing.
    [[nodiscard]] bool start_failed() const noexcept { return start_failed_; }
    [[nodiscard]] std::string_view detail() const noexcept { return detail_; }
    [[nodiscard]] uint64_t evaluate_count() const noexcept { return eval_count_; }

private:
    rhi::ffx::FfxFsrDispatchTable ffx_{};
    VendorUpscalerCreateParams create_params_{};
    std::string runtime_label_;
    std::unique_ptr<rhi::ffx::FfxUpscalerContext> context_;
    std::vector<uint8_t> scratch_mem_;
    rhi::ffx::FfxInterface backend_iface_{};
    rhi::ffx::FfxVkDeviceContext vk_dev_ctx_{};
    bool context_created_ = false;
    bool supported_ = false;
    bool start_failed_ = false;
    bool initialized_ = false;
    uint64_t eval_count_ = 0ULL;
    std::string detail_;
};

// ============================================================================
// 3. Intel XeSS Clean-Room Vulkan ABI Session
// ============================================================================
class XessVkAbiSession {
public:
    XessVkAbiSession() = default;
    ~XessVkAbiSession() { shutdown(); }

    XessVkAbiSession(const XessVkAbiSession&) = delete;
    XessVkAbiSession& operator=(const XessVkAbiSession&) = delete;

    [[nodiscard]] Status init(const rhi::xess::XessVulkanDispatchTable& table,
                              const VendorUpscalerCreateParams& params,
                              std::string_view runtime_label);
    [[nodiscard]] Status evaluate(const VendorUpscalerEvalParams& eval);
    [[nodiscard]] Status resize(const VendorUpscalerCreateParams& params);
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool hardware_supported() const noexcept { return supported_; }
    // The last init() or resize() stopped at an error of the vendor's library, not because something it needs is missing.
    [[nodiscard]] bool start_failed() const noexcept { return start_failed_; }
    [[nodiscard]] std::string_view detail() const noexcept { return detail_; }
    [[nodiscard]] uint64_t evaluate_count() const noexcept { return eval_count_; }
    [[nodiscard]] rhi::xess::Xess2d optimal_input_resolution() const noexcept { return optimal_input_; }

private:
    rhi::xess::XessVulkanDispatchTable xess_{};
    VendorUpscalerCreateParams create_params_{};
    std::string runtime_label_;
    rhi::xess::XessContextHandle* context_ = nullptr;
    rhi::xess::Xess2d optimal_input_{};
    bool supported_ = false;
    bool start_failed_ = false;
    bool initialized_ = false;
    uint64_t eval_count_ = 0ULL;
    std::string detail_;
};

// ============================================================================
// In-Process Mock / ABI Dispatch Test Hooks (Thread-Safe, RAII-Scoped)
// ============================================================================
struct DlssTestDispatchHook {
    rhi::ngx::NgxVulkanDispatchTable table{};
    std::string label = "mock-dlss-ngx";
    bool payload_present = true;
    bool allow_non_nvidia_vendor = true;
};

struct FsrTestDispatchHook {
    rhi::ffx::FfxFsrDispatchTable table{};
    std::string label = "mock-ffx-fsr3";
};

struct XessTestDispatchHook {
    rhi::xess::XessVulkanDispatchTable table{};
    std::string label = "mock-intel-xess";
};

void set_dlss_test_dispatch_hook(const DlssTestDispatchHook* hook);
void set_fsr_test_dispatch_hook(const FsrTestDispatchHook* hook);
void set_xess_test_dispatch_hook(const XessTestDispatchHook* hook);

[[nodiscard]] bool get_dlss_test_dispatch_hook(DlssTestDispatchHook& out);
[[nodiscard]] bool get_fsr_test_dispatch_hook(FsrTestDispatchHook& out);
[[nodiscard]] bool get_xess_test_dispatch_hook(XessTestDispatchHook& out);

class ScopedDlssTestHook {
public:
    explicit ScopedDlssTestHook(const DlssTestDispatchHook& hook);
    ~ScopedDlssTestHook();
    ScopedDlssTestHook(const ScopedDlssTestHook&) = delete;
    ScopedDlssTestHook& operator=(const ScopedDlssTestHook&) = delete;
private:
    bool had_prev_ = false;
    DlssTestDispatchHook prev_{};
};

class ScopedFsrTestHook {
public:
    explicit ScopedFsrTestHook(const FsrTestDispatchHook& hook);
    ~ScopedFsrTestHook();
    ScopedFsrTestHook(const ScopedFsrTestHook&) = delete;
    ScopedFsrTestHook& operator=(const ScopedFsrTestHook&) = delete;
private:
    bool had_prev_ = false;
    FsrTestDispatchHook prev_{};
};

class ScopedXessTestHook {
public:
    explicit ScopedXessTestHook(const XessTestDispatchHook& hook);
    ~ScopedXessTestHook();
    ScopedXessTestHook(const ScopedXessTestHook&) = delete;
    ScopedXessTestHook& operator=(const ScopedXessTestHook&) = delete;
private:
    bool had_prev_ = false;
    XessTestDispatchHook prev_{};
};

} // namespace stratum::render
