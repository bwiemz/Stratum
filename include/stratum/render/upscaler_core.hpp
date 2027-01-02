#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/rhi/feature_report.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace stratum::render {

// ============================================================================
// Production Temporal Upscaling Pure-CPU Core
// (0 Vulkan / 0 SDL3 dependencies — compiled in stratum_lighting_core)
// ============================================================================

enum class UpscalerBackend : uint8_t {
    Auto = 0,      // Prefer DLSS -> FSR -> XeSS -> Plugin -> NativeTSR
    NativeTsr = 1, // Built-in MIT GLSL compute TSR + RCAS
    Dlss = 2,      // NVIDIA NGX / DLSS Super Resolution dynamic runtime bridge (auto-fallback NativeTSR)
    Fsr = 3,       // AMD FidelityFX FSR 2/3 dynamic runtime bridge (auto-fallback NativeTSR)
    Xess = 4,      // Intel XeSS Vulkan dynamic runtime bridge (auto-fallback NativeTSR)
    Plugin = 5     // External PluginManager upscaler provider (auto-fallback NativeTSR)
};

enum class UpscalerQuality : uint8_t {
    NativeAA = 0,         // 1.00x (native resolution temporal anti-aliasing + RCAS)
    UltraQuality = 1,     // 0.77x
    Quality = 2,          // 0.67x
    Balanced = 3,         // 0.59x
    Performance = 4,      // 0.50x
    UltraPerformance = 5  // 0.33x
};

struct UpscalerResolution {
    uint32_t render_width = 1280u;
    uint32_t render_height = 720u;
    uint32_t display_width = 1280u;
    uint32_t display_height = 720u;
    float scale_factor = 1.0f;
    float mip_lod_bias = 0.0f;
    uint32_t jitter_phase_count = 8u;
};

// What one vendor's own library did since the upscaler was created. Stand-ins used by tests are not counted.
struct VendorUpscalerActivity {
    bool tried = false;
    uint64_t starts = 0ULL;
    uint64_t start_failures = 0ULL; // errors of the library itself; a missing library or an unsupported GPU is not one
    uint64_t dispatches = 0ULL;
    uint64_t dispatch_failures = 0ULL;
    std::string start_detail; // the last error, or why it is not available
    std::string dispatch_error;
};

inline constexpr std::array<UpscalerBackend, 3> kVendorUpscalers{UpscalerBackend::Dlss, UpscalerBackend::Fsr,
                                                                 UpscalerBackend::Xess};

struct UpscalerStats {
    bool active = false;
    UpscalerBackend requested_backend = UpscalerBackend::Auto;
    UpscalerBackend active_backend = UpscalerBackend::NativeTsr;
    UpscalerQuality quality = UpscalerQuality::Quality;
    uint32_t render_width = 0u;
    uint32_t render_height = 0u;
    uint32_t display_width = 0u;
    uint32_t display_height = 0u;
    float scale_factor = 1.0f;
    float mip_lod_bias = 0.0f;
    float sharpness = 0.35f;
    float pre_exposure = 1.0f;
    uint32_t jitter_phase_count = 8u;
    bool bilinear_only = false;
    bool ngx_runtime_detected = false;
    bool ngx_sdk_payload_present = false;
    bool ngx_dlss_supported = false;
    bool fsr_runtime_detected = false;
    bool fsr_sdk_payload_present = false;
    bool fsr_supported = false;
    bool xess_runtime_detected = false;
    bool xess_sdk_payload_present = false;
    bool xess_supported = false;
    bool plugin_provider_active = false;
    bool used_fallback = false;
    bool fallback_active = false;
    bool circuit_breaker_tripped = false;
    bool camera_cut_reset_last_frame = false;
    uint64_t camera_cut_reset_count = 0ULL;
    uint64_t dispatch_failures = 0ULL;
    uint32_t consecutive_failures = 0u;
    uint64_t recovery_fallbacks = 0ULL;
    uint64_t history_resets = 0ULL;
    uint32_t circuit_breaker_threshold = 1u;
    UpscalerBackend last_failed_backend = UpscalerBackend::NativeTsr;
    std::array<VendorUpscalerActivity, kVendorUpscalers.size()> vendors; // in the order of kVendorUpscalers
    bool vendor_stand_in_used = false;
    std::string active_backend_name = "none";
    std::string probe_detail;
    std::string last_error_code;
    std::string last_error_message;
    std::string fallback_reason;
    std::string dlss_reason;
    std::string fsr_reason;
    std::string xess_reason;
    std::string native_tsr_reason;
};

// Pure-CPU deterministic failure-recovery, history-invalidation & circuit-breaker
// controller shared identically between live GPU UpscalerManager and CPU unit tests.
class UpscalerRecoveryController {
public:
    void reset_all(uint32_t circuit_breaker_threshold = 1u) noexcept;
    void set_threshold(uint32_t circuit_breaker_threshold) noexcept;
    void arm_all_history_resets() noexcept;

    // Resets circuit breaker & transient error fields on explicit reconfigure().
    // Preserves monotonic lifetime telemetry counters unless preserve_lifetime_counters == false.
    void reset_for_reconfigure(UpscalerStats& stats,
                               uint32_t circuit_breaker_threshold,
                               bool preserve_lifetime_counters = true) noexcept;

    void on_init_fallback(UpscalerStats& stats,
                          UpscalerBackend requested,
                          std::string_view reason);

    void on_resize_failure(UpscalerStats& stats,
                           UpscalerBackend failed_backend,
                           std::string_view failed_name,
                           const Error& err);

    [[nodiscard]] bool effective_active_reset(bool requested_reset) const noexcept {
        return requested_reset || pending_active_history_reset_;
    }
    [[nodiscard]] bool effective_fallback_reset(bool requested_reset) const noexcept {
        return requested_reset || pending_fallback_history_reset_;
    }

    void on_active_dispatch_success(UpscalerStats& stats,
                                    bool did_reset,
                                    std::string_view active_detail = {}) noexcept;

    // Records a failed vendor/plugin dispatch, updates failure & circuit-breaker telemetry,
    // and arms history resets. Does NOT credit recovery_fallbacks/history_resets until
    // on_recovery_fallback_dispatched(stats) confirms fallback execution succeeded.
    [[nodiscard]] bool on_active_dispatch_failure(UpscalerStats& stats,
                                                  UpscalerBackend failed_backend,
                                                  std::string_view failed_name,
                                                  const Error& err);

    // Credits recovery_fallbacks & history_resets after same-frame fallback succeeds.
    void on_recovery_fallback_dispatched(UpscalerStats& stats) noexcept;

    // Marks that a normal fallback/NativeTSR dispatch executed cleanly.
    void on_fallback_dispatch_success(UpscalerStats& stats, bool did_reset) noexcept;

    [[nodiscard]] uint32_t threshold() const noexcept { return threshold_; }
    [[nodiscard]] bool pending_active_history_reset() const noexcept { return pending_active_history_reset_; }
    [[nodiscard]] bool pending_fallback_history_reset() const noexcept { return pending_fallback_history_reset_; }

private:
    uint32_t threshold_ = 1u;
    bool pending_active_history_reset_ = true;
    bool pending_fallback_history_reset_ = true;
};

// Count what a vendor's library did. `vendor` is one of kVendorUpscalers; others are ignored.
void note_vendor_start(UpscalerStats& stats, UpscalerBackend vendor, bool started, bool failed, std::string_view detail);
void note_vendor_dispatch(UpscalerStats& stats, UpscalerBackend vendor, const Status& result);

// Feeds made-up errors to UpscalerRecoveryController. Says nothing about any GPU or vendor library.
[[nodiscard]] rhi::CheckResult check_upscaler_recovery_logic();

// What the running upscaler proves about vendor libraries. Leaves the two parts that need a test of their own at NotRun.
[[nodiscard]] rhi::UpscalerEvidence make_upscaler_evidence(const UpscalerStats& stats, std::string_view gpu_name);

struct CameraCutCheckInput {
    bool has_prev_frame = false;
    bool explicit_reset = false;
    Vec3 prev_pos{0.0f, 0.0f, 0.0f};
    Vec3 curr_pos{0.0f, 0.0f, 0.0f};
    Vec3 prev_fwd{0.0f, 0.0f, -1.0f};
    Vec3 curr_fwd{0.0f, 0.0f, -1.0f};
    float prev_fov_deg = 60.0f;
    float curr_fov_deg = 60.0f;
    float position_jump_threshold_m = 4.0f;
    float forward_dot_threshold = 0.70f;
    float fov_delta_threshold_deg = 10.0f;
};

// Matches GLSL std140 UpscaleUBO (208 bytes = 5 * vec4 + 2 * mat4)
struct alignas(16) GpuUpscaleUniforms {
    uint32_t dims[4]{1280u, 720u, 1280u, 720u};            // x=render_w, y=render_h, z=display_w, w=display_h
    Float4 jitter_px{0.0f, 0.0f, 0.0f, 0.0f};              // xy=curr jitter (render px), zw=prev jitter (render px)
    Float4 params0{0.35f, 0.06f, 0.14f, 0.04f};            // x=sharpness, y=alpha_min, z=alpha_max, w=disocc_depth_thresh
    Float4 params1{0.1f, 500.0f, 1.0f, 1.0f};              // x=near_z, y=far_z, z=reactive_scale, w=pre_exposure
    uint32_t frame_flags[4]{0u, 1u, 0u, 1u};               // x=frame_index, y=reset_history, z=bilinear_only, w=rcas_enabled
    Mat4 inv_view_proj{Mat4::identity()};                  // Current unjittered inverse view-proj (analytical sky velocity)
    Mat4 prev_view_proj{Mat4::identity()};                 // Previous unjittered view-proj (analytical sky velocity)
};
static_assert(sizeof(GpuUpscaleUniforms) == 208);
static_assert(sizeof(GpuUpscaleUniforms) % 16 == 0);

// Returns canonical linear resolution scale factor for each preset.
[[nodiscard]] float upscaler_quality_scale(UpscalerQuality quality) noexcept;

// Human-readable names and parsers for CLI / MCP / telemetry.
[[nodiscard]] std::string_view upscaler_quality_name(UpscalerQuality quality) noexcept;
[[nodiscard]] std::string_view upscaler_backend_name(UpscalerBackend backend) noexcept;
[[nodiscard]] bool parse_upscaler_quality(std::string_view text, UpscalerQuality& out) noexcept;
[[nodiscard]] bool parse_upscaler_backend(std::string_view text, UpscalerBackend& out) noexcept;

// Parses CLI --upscaler off|auto|native_tsr|dlss|fsr|xess|plugin.
[[nodiscard]] bool parse_upscaler_cli_option(std::string_view text,
                                             bool& out_enabled,
                                             UpscalerBackend& out_backend) noexcept;

// Computes internal (render_w, render_h) rounded safely to even integers >= 2 and <= display size,
// together with actual scale factor, texture mip-LOD bias, and Halton jitter phase count.
[[nodiscard]] UpscalerResolution compute_upscaler_resolution(uint32_t display_width,
                                                             uint32_t display_height,
                                                             UpscalerQuality quality) noexcept;

// Computes spec texture & VT mip-LOD bias: -log2(display_w / render_w) + extra_offset,
// clamped to [-3.5, 0.0]; returns 0.0 at native resolution (render_w >= display_w) when extra_offset == 0.
[[nodiscard]] float compute_upscaler_mip_lod_bias(uint32_t render_width,
                                                  uint32_t display_width,
                                                  float extra_offset = 0.0f) noexcept;

// Computes Halton(2, 3) jitter phase count = clamp(ceil(8 * (display_w / render_w)^2), 8, 64).
[[nodiscard]] uint32_t compute_jitter_phase_count(uint32_t render_width,
                                                  uint32_t display_width) noexcept;

// Radical inverse Halton sequence in [0, 1) for 1-based index and prime base.
[[nodiscard]] float halton_sequence(uint32_t index_1based, uint32_t base) noexcept;

// Returns sub-pixel jitter offset in [-0.5, +0.5) render pixels for `frame_index` modulo `phase_count`.
[[nodiscard]] Float2 compute_halton_jitter_pixels(uint32_t frame_index,
                                                  uint32_t phase_count) noexcept;

// Converts render-pixel jitter offset into Vulkan projection NDC offsets (jx, jy) and applies them
// onto a perspective projection matrix (matching Mat4::perspective_vk where cols[2].w == -1).
[[nodiscard]] Float2 jitter_pixels_to_ndc(Float2 jitter_px,
                                          uint32_t render_width,
                                          uint32_t render_height) noexcept;
[[nodiscard]] Mat4 apply_projection_jitter(const Mat4& proj,
                                           Float2 jitter_px,
                                           uint32_t render_width,
                                           uint32_t render_height) noexcept;

// Detects camera cuts, teleports, orientation snaps, FOV jumps, or explicit resets to flush temporal history.
[[nodiscard]] bool detect_upscaler_camera_cut(const CameraCutCheckInput& input) noexcept;

// Computes reactive-mask weight in [0, 1] from current/previous luminance delta, emissive/alpha spike,
// and surface glossiness (higher weight -> faster temporal response, eliminating ghosting).
[[nodiscard]] float compute_reactive_weight(float luma_curr,
                                            float luma_neighbor_max,
                                            float motion_px,
                                            float depth_edge) noexcept;

// Lanczos-2 radial kernel (support |x| < 2) and Catmull-Rom 1D cubic weights for CPU/GPU parity tests.
[[nodiscard]] float lanczos2_weight(float x) noexcept;
void catmull_rom_weights(float frac, float out_w[4]) noexcept;

// Builds sanitized GpuUpscaleUniforms from runtime frame parameters.
[[nodiscard]] GpuUpscaleUniforms build_upscale_uniforms(const UpscalerResolution& res,
                                                        Float2 curr_jitter_px,
                                                        Float2 prev_jitter_px,
                                                        float sharpness,
                                                        float near_z,
                                                        float far_z,
                                                        float exposure,
                                                        uint32_t frame_index,
                                                        bool reset_history,
                                                        bool bilinear_only,
                                                        const Mat4& inv_view_proj = Mat4::identity(),
                                                        const Mat4& prev_view_proj = Mat4::identity()) noexcept;

// Pure-CPU RGB8 PSNR helper (dB; returns +inf when identical, 0 on mismatched/empty inputs).
[[nodiscard]] double compute_rgb_psnr_db(std::span<const uint8_t> img_a,
                                         std::span<const uint8_t> img_b) noexcept;

// Pure-CPU RGB8 SSIM helper ([0, 1]; returns 1.0 when identical, 0 on mismatched/empty inputs).
[[nodiscard]] double compute_rgb_ssim(std::span<const uint8_t> img_a,
                                      std::span<const uint8_t> img_b,
                                      uint32_t width,
                                      uint32_t height) noexcept;

// Pure-CPU Laplacian edge sharpness metric (higher = crisper micro-edges).
[[nodiscard]] double compute_rgb_laplacian_sharpness(std::span<const uint8_t> img_rgb,
                                                     uint32_t width,
                                                     uint32_t height) noexcept;

} // namespace stratum::render
