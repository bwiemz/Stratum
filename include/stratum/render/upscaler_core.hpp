#pragma once

#include "stratum/core/math.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace stratum::render {

// ============================================================================
// Rank 30 DLSS, FSR & Temporal Upscaling Pure-CPU Core
// (0 Vulkan / 0 SDL3 dependencies — compiled in stratum_lighting_core)
// ============================================================================

enum class UpscalerBackend : uint8_t {
    Auto = 0,      // Prefer DLSS (if payload ready) -> FSR (if runtime ready) -> Plugin -> NativeTSR
    NativeTsr = 1, // Built-in MIT GLSL compute FSR2/TSR-class temporal upscaler + RCAS
    Dlss = 2,      // NVIDIA NGX / DLSS Super Resolution dynamic runtime bridge (auto-fallback NativeTSR)
    Fsr = 3,       // AMD FidelityFX FSR2/FSR3 dynamic runtime bridge (auto-fallback NativeTSR)
    Plugin = 4     // External Rank 25 PluginManager upscaler provider (auto-fallback NativeTSR)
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
    uint32_t jitter_phase_count = 8u;
    bool bilinear_only = false;
    bool ngx_runtime_detected = false;
    bool ngx_dlss_supported = false;
    bool fsr_runtime_detected = false;
    bool plugin_provider_active = false;
    bool used_fallback = false;
    std::string active_backend_name = "none";
    std::string probe_detail;
};

// Matches GLSL std140 UpscaleUBO (80 bytes = 5 * vec4)
struct alignas(16) GpuUpscaleUniforms {
    uint32_t dims[4]{1280u, 720u, 1280u, 720u};            // x=render_w, y=render_h, z=display_w, w=display_h
    Float4 jitter_px{0.0f, 0.0f, 0.0f, 0.0f};              // xy=curr jitter (render px), zw=prev jitter (render px)
    Float4 params0{0.35f, 0.06f, 0.14f, 0.04f};            // x=sharpness, y=alpha_min, z=alpha_max, w=disocc_depth_thresh
    Float4 params1{0.1f, 500.0f, 1.0f, 1.0f};              // x=near_z, y=far_z, z=reactive_scale, w=exposure
    uint32_t frame_flags[4]{0u, 1u, 0u, 1u};               // x=frame_index, y=reset_history, z=bilinear_only, w=rcas_enabled
};
static_assert(sizeof(GpuUpscaleUniforms) == 80);
static_assert(sizeof(GpuUpscaleUniforms) % 16 == 0);

// Returns canonical linear resolution scale factor for each preset.
[[nodiscard]] float upscaler_quality_scale(UpscalerQuality quality) noexcept;

// Human-readable names and parsers for CLI / MCP / telemetry.
[[nodiscard]] std::string_view upscaler_quality_name(UpscalerQuality quality) noexcept;
[[nodiscard]] std::string_view upscaler_backend_name(UpscalerBackend backend) noexcept;
[[nodiscard]] bool parse_upscaler_quality(std::string_view text, UpscalerQuality& out) noexcept;
[[nodiscard]] bool parse_upscaler_backend(std::string_view text, UpscalerBackend& out) noexcept;

// Computes internal (render_w, render_h) rounded safely to even integers >= 2 and <= display size,
// together with actual scale factor, texture mip-LOD bias, and Halton jitter phase count.
[[nodiscard]] UpscalerResolution compute_upscaler_resolution(uint32_t display_width,
                                                             uint32_t display_height,
                                                             UpscalerQuality quality) noexcept;

// Computes recommended texture & VT mip-LOD bias: log2(render_w / display_w) - 1.0 when upscaling,
// clamped to [-3.5, 0.0]; returns 0.0 at native resolution (render_w >= display_w).
[[nodiscard]] float compute_upscaler_mip_lod_bias(uint32_t render_width,
                                                  uint32_t display_width) noexcept;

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
                                                        bool bilinear_only) noexcept;

// Pure-CPU RGB8 PSNR helper (dB; returns +inf when identical, 0 on mismatched/empty inputs).
[[nodiscard]] double compute_rgb_psnr_db(std::span<const uint8_t> img_a,
                                         std::span<const uint8_t> img_b) noexcept;

} // namespace stratum::render
