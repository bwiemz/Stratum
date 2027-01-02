#pragma once

#include "stratum/core/error.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/render/upscaler_vendor_abi.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace stratum::render {

struct UpscalerCreateDesc {
    uint32_t render_width = 1280u;
    uint32_t render_height = 720u;
    uint32_t display_width = 1280u;
    uint32_t display_height = 720u;
    UpscalerQuality quality = UpscalerQuality::Quality;
    float sharpness = 0.35f;
    bool bilinear_only = false;
    uint32_t circuit_breaker_threshold = 1u;
};

struct UpscalerPassViews {
    VkImage curr_hdr_image = VK_NULL_HANDLE;
    VkImageView curr_hdr_view = VK_NULL_HANDLE;
    VkImage depth_image = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    VkImage velocity_image = VK_NULL_HANDLE;
    VkImageView velocity_view = VK_NULL_HANDLE;
    VkImage normal_roughness_image = VK_NULL_HANDLE;
    VkImageView normal_roughness_view = VK_NULL_HANDLE;
    VkImage reactive_image = VK_NULL_HANDLE;
    VkImageView reactive_view = VK_NULL_HANDLE;
    VkImage transparency_image = VK_NULL_HANDLE;
    VkImageView transparency_view = VK_NULL_HANDLE;
    VkImage exposure_image = VK_NULL_HANDLE;
    VkImageView exposure_view = VK_NULL_HANDLE;
    VkImage out_upscaled_image = VK_NULL_HANDLE;
    VkImageView out_upscaled_view = VK_NULL_HANDLE;
};

struct UpscalerDispatchDesc {
    uint32_t frame_index = 0u;
    Float2 curr_jitter_px{0.0f, 0.0f};
    Float2 prev_jitter_px{0.0f, 0.0f};
    float sharpness = 0.35f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    float fov_y_rad = 1.0471976f;
    float delta_ms = 16.6667f;
    float exposure = 1.0f;
    bool reset_history = false;
    bool bilinear_only = false;
    Mat4 inv_view_proj{Mat4::identity()};
    Mat4 prev_view_proj{Mat4::identity()};
    UpscalerPassViews views{};
};

// Unified Temporal Upscaler interface implemented by NativeTSR, DlssNgx, FsrDynamic, XessDynamic, and Plugin adapters.
class ITemporalUpscaler {
public:
    virtual ~ITemporalUpscaler() = default;

    [[nodiscard]] virtual UpscalerBackend backend() const noexcept = 0;
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual bool is_initialized() const noexcept = 0;
    [[nodiscard]] virtual bool runtime_detected() const noexcept { return false; }
    [[nodiscard]] virtual bool sdk_payload_present() const noexcept { return false; }
    [[nodiscard]] virtual bool hardware_supported() const noexcept { return false; }
    [[nodiscard]] virtual std::string_view probe_detail() const noexcept = 0;
    // True for DLSS, FSR and XeSS, unless a test replaced the vendor's functions with its own.
    [[nodiscard]] virtual bool is_vendor_library() const noexcept { return false; }
    [[nodiscard]] virtual bool is_test_stand_in() const noexcept { return false; }
    // True after init() or resize() failed in the vendor's library, false when something that it needs is missing.
    [[nodiscard]] virtual bool vendor_start_failed() const noexcept { return false; }

    // Lightweight read-only runtime/payload/hardware availability probe used to keep
    // HardwareFeatureReport.upscalers[] honest for non-selected backends without
    // allocating GPU sessions or touching cache directories.
    virtual void probe_availability(rhi::VkContext& ctx) { (void)ctx; }

    [[nodiscard]] virtual Status init(rhi::VkContext& ctx, const UpscalerCreateDesc& desc) = 0;
    [[nodiscard]] virtual Status resize(const UpscalerCreateDesc& desc) = 0;
    virtual void update_pass_views(uint32_t slot, const UpscalerPassViews& views) = 0;
    virtual void prepare_frame(uint32_t slot, const UpscalerDispatchDesc& desc) = 0;
    [[nodiscard]] virtual Status record_upscale(VkCommandBuffer cmd, uint32_t slot, const UpscalerDispatchDesc& desc) = 0;
    virtual void force_history_reset() noexcept {}
    virtual void shutdown() noexcept = 0;
};

// ============================================================================
// Built-in 100% Original MIT GLSL Compute TSR + RCAS Temporal Upscaler
//   Pass 1 (render res):  upscale_prepare.comp    (3x3 closest-depth velocity dilation + sky MV + reactive/transparency fusion + linear depth)
//   Pass 2 (display res): upscale_accumulate.comp (Lanczos-2 + 5-tap Catmull-Rom + Karis YCoCg clip + depth disocclusion + reactive/transparency masks)
//   Pass 3 (display res): upscale_rcas.comp       (Pre-exposure HDR-safe Robust Contrast-Adaptive Sharpening)
// ============================================================================
class NativeTsrUpscaler final : public ITemporalUpscaler {
public:
    static constexpr uint32_t kMaxSlots = 2u;

    NativeTsrUpscaler() = default;
    ~NativeTsrUpscaler() override { shutdown(); }

    NativeTsrUpscaler(const NativeTsrUpscaler&) = delete;
    NativeTsrUpscaler& operator=(const NativeTsrUpscaler&) = delete;

    [[nodiscard]] UpscalerBackend backend() const noexcept override { return UpscalerBackend::NativeTsr; }
    [[nodiscard]] std::string_view name() const noexcept override { return "NativeTSR"; }
    [[nodiscard]] bool is_initialized() const noexcept override { return initialized_; }
    [[nodiscard]] bool runtime_detected() const noexcept override { return true; }
    [[nodiscard]] bool sdk_payload_present() const noexcept override { return true; }
    [[nodiscard]] bool hardware_supported() const noexcept override { return true; }
    [[nodiscard]] std::string_view probe_detail() const noexcept override { return detail_; }

    [[nodiscard]] Status init(rhi::VkContext& ctx, const UpscalerCreateDesc& desc) override;
    [[nodiscard]] Status resize(const UpscalerCreateDesc& desc) override;
    void update_pass_views(uint32_t slot, const UpscalerPassViews& views) override;
    void prepare_frame(uint32_t slot, const UpscalerDispatchDesc& desc) override;
    [[nodiscard]] Status record_upscale(VkCommandBuffer cmd, uint32_t slot, const UpscalerDispatchDesc& desc) override;
    void force_history_reset() noexcept override { history_needs_reset_ = true; }
    void shutdown() noexcept override;

    [[nodiscard]] VkImageView fused_reactive_view() const noexcept { return reactive_img_.view; }
    [[nodiscard]] VkImageView fused_transparency_view() const noexcept { return transparency_img_.view; }

private:
    struct SlotResources {
        rhi::GpuBuffer ubo_buf{};
        VkDescriptorSet prepare_set = VK_NULL_HANDLE;
        VkDescriptorSet accum_set = VK_NULL_HANDLE;
        VkDescriptorSet rcas_set = VK_NULL_HANDLE;
        UpscalerPassViews cached_views{};
    };

    [[nodiscard]] Status create_pipelines();
    [[nodiscard]] Status allocate_images();
    void destroy_images() noexcept;
    void write_static_descriptors(uint32_t slot);

    rhi::VkContext* ctx_ = nullptr;
    UpscalerCreateDesc desc_{};
    UpscalerResolution res_{};
    bool initialized_ = false;
    bool history_needs_reset_ = true;
    std::string detail_ = "Built-in MIT Compute TSR + RCAS";

    VkSampler linear_sampler_ = VK_NULL_HANDLE;
    VkSampler nearest_sampler_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout prepare_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout prepare_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline prepare_pipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout accum_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout accum_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline accum_pipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout rcas_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout rcas_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline rcas_pipeline_ = VK_NULL_HANDLE;

    rhi::GpuImage default_zero_r8_img_{};
    rhi::GpuImage dilated_vel_img_{};
    rhi::GpuImage reactive_img_{};
    rhi::GpuImage transparency_img_{};
    std::array<rhi::GpuImage, kMaxSlots> prev_depth_imgs_{};
    std::array<rhi::GpuImage, kMaxSlots> history_imgs_{};
    std::array<SlotResources, kMaxSlots> slots_{};
};

// Factory functions for clean-room dynamic vendor runtime upscaler bridges
[[nodiscard]] std::unique_ptr<ITemporalUpscaler> create_dlss_ngx_upscaler();
[[nodiscard]] std::unique_ptr<ITemporalUpscaler> create_fsr_dynamic_upscaler();
[[nodiscard]] std::unique_ptr<ITemporalUpscaler> create_xess_dynamic_upscaler();

// ============================================================================
// High-Level Upscaler Manager (Backend Selection, Fallback & Telemetry)
// ============================================================================
class UpscalerManager {
public:
    UpscalerManager() = default;
    ~UpscalerManager() { shutdown(); }

    UpscalerManager(const UpscalerManager&) = delete;
    UpscalerManager& operator=(const UpscalerManager&) = delete;

    [[nodiscard]] Status init(rhi::VkContext& ctx,
                              UpscalerBackend requested_backend,
                              const UpscalerCreateDesc& desc,
                              const plugin::PluginManager* plugin_mgr = nullptr);

    [[nodiscard]] Status reconfigure(UpscalerBackend requested_backend,
                                     const UpscalerCreateDesc& desc,
                                     const plugin::PluginManager* plugin_mgr = nullptr);

    void update_pass_views(uint32_t slot, const UpscalerPassViews& views);
    void prepare_frame(uint32_t slot, const UpscalerDispatchDesc& desc);
    [[nodiscard]] Status record_upscale(VkCommandBuffer cmd, uint32_t slot, const UpscalerDispatchDesc& desc);
    void set_circuit_breaker_threshold(uint32_t threshold) noexcept;
    [[nodiscard]] Status reset_circuit_breaker();
    void mark_inactive() noexcept;
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] const UpscalerStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const UpscalerResolution& resolution() const noexcept { return res_; }

private:
    [[nodiscard]] Status select_and_init_backend(UpscalerBackend requested,
                                                 const UpscalerCreateDesc& desc,
                                                 const plugin::PluginManager* plugin_mgr,
                                                 bool preserve_lifetime_counters = false);

    rhi::VkContext* ctx_ = nullptr;
    const plugin::PluginManager* last_plugin_mgr_ = nullptr;
    UpscalerBackend requested_backend_ = UpscalerBackend::Auto;
    UpscalerCreateDesc desc_{};
    UpscalerResolution res_{};
    UpscalerStats stats_{};
    UpscalerRecoveryController recovery_{};
    bool initialized_ = false;

    std::unique_ptr<ITemporalUpscaler> active_;
    NativeTsrUpscaler fallback_tsr_{};
    bool using_fallback_ = false;
    std::array<UpscalerPassViews, NativeTsrUpscaler::kMaxSlots> cached_views_{};
    std::array<bool, NativeTsrUpscaler::kMaxSlots> slot_effective_reset_{false, false};
};

} // namespace stratum::render
