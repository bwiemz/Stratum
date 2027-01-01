#include "stratum/render/upscaler_core.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>

namespace stratum::render {

namespace {

[[nodiscard]] float sanitize_finite(float v, float fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

[[nodiscard]] bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return true;
}

[[nodiscard]] uint32_t round_render_dim(uint32_t display_dim, float scale) noexcept {
    const uint32_t safe_disp = std::max(display_dim, 2u);
    if (scale >= 0.999f) {
        return safe_disp;
    }
    const float scaled = std::round(static_cast<float>(safe_disp) * scale);
    uint32_t v = static_cast<uint32_t>(std::clamp(scaled, 2.0f, static_cast<float>(safe_disp)));
    // Round to nearest even integer so half-res passes (SSAO, Bloom, 2x2 quad derivatives) align cleanly
    v = (v + 1u) & ~1u;
    if (v > safe_disp) {
        v = (safe_disp >= 2u) ? (safe_disp & ~1u) : safe_disp;
    }
    return std::max(v, 2u);
}

} // namespace

float upscaler_quality_scale(UpscalerQuality quality) noexcept {
    switch (quality) {
        case UpscalerQuality::NativeAA:         return 1.00f;
        case UpscalerQuality::UltraQuality:     return 0.77f;
        case UpscalerQuality::Quality:          return 0.67f;
        case UpscalerQuality::Balanced:         return 0.59f;
        case UpscalerQuality::Performance:      return 0.50f;
        case UpscalerQuality::UltraPerformance: return 0.33f;
    }
    return 0.67f;
}

std::string_view upscaler_quality_name(UpscalerQuality quality) noexcept {
    switch (quality) {
        case UpscalerQuality::NativeAA:         return "native_aa";
        case UpscalerQuality::UltraQuality:     return "ultra_quality";
        case UpscalerQuality::Quality:          return "quality";
        case UpscalerQuality::Balanced:         return "balanced";
        case UpscalerQuality::Performance:      return "performance";
        case UpscalerQuality::UltraPerformance: return "ultra_performance";
    }
    return "quality";
}

std::string_view upscaler_backend_name(UpscalerBackend backend) noexcept {
    switch (backend) {
        case UpscalerBackend::Auto:      return "auto";
        case UpscalerBackend::NativeTsr: return "native_tsr";
        case UpscalerBackend::Dlss:      return "dlss";
        case UpscalerBackend::Fsr:       return "fsr";
        case UpscalerBackend::Xess:      return "xess";
        case UpscalerBackend::Plugin:    return "plugin";
    }
    return "native_tsr";
}

bool parse_upscaler_quality(std::string_view text, UpscalerQuality& out) noexcept {
    if (iequals_ascii(text, "native") || iequals_ascii(text, "nativeaa") ||
        iequals_ascii(text, "native_aa") || iequals_ascii(text, "dlaa")) {
        out = UpscalerQuality::NativeAA;
        return true;
    }
    if (iequals_ascii(text, "ultra_quality") || iequals_ascii(text, "ultraquality") || iequals_ascii(text, "uq")) {
        out = UpscalerQuality::UltraQuality;
        return true;
    }
    if (iequals_ascii(text, "quality") || iequals_ascii(text, "q")) {
        out = UpscalerQuality::Quality;
        return true;
    }
    if (iequals_ascii(text, "balanced") || iequals_ascii(text, "b")) {
        out = UpscalerQuality::Balanced;
        return true;
    }
    if (iequals_ascii(text, "performance") || iequals_ascii(text, "perf") || iequals_ascii(text, "p")) {
        out = UpscalerQuality::Performance;
        return true;
    }
    if (iequals_ascii(text, "ultra_performance") || iequals_ascii(text, "ultraperformance") || iequals_ascii(text, "up")) {
        out = UpscalerQuality::UltraPerformance;
        return true;
    }
    return false;
}

bool parse_upscaler_backend(std::string_view text, UpscalerBackend& out) noexcept {
    if (iequals_ascii(text, "auto")) {
        out = UpscalerBackend::Auto;
        return true;
    }
    if (iequals_ascii(text, "tsr") || iequals_ascii(text, "native_tsr") ||
        iequals_ascii(text, "native") || iequals_ascii(text, "nativetsr")) {
        out = UpscalerBackend::NativeTsr;
        return true;
    }
    if (iequals_ascii(text, "dlss") || iequals_ascii(text, "ngx") || iequals_ascii(text, "dlss_ngx")) {
        out = UpscalerBackend::Dlss;
        return true;
    }
    if (iequals_ascii(text, "fsr") || iequals_ascii(text, "fsr2") || iequals_ascii(text, "fsr3")) {
        out = UpscalerBackend::Fsr;
        return true;
    }
    if (iequals_ascii(text, "xess") || iequals_ascii(text, "intel_xess")) {
        out = UpscalerBackend::Xess;
        return true;
    }
    if (iequals_ascii(text, "plugin")) {
        out = UpscalerBackend::Plugin;
        return true;
    }
    return false;
}

bool parse_upscaler_cli_option(std::string_view text,
                               bool& out_enabled,
                               UpscalerBackend& out_backend) noexcept {
    if (iequals_ascii(text, "off") || iequals_ascii(text, "none") ||
        iequals_ascii(text, "disabled") || iequals_ascii(text, "0") || iequals_ascii(text, "false")) {
        out_enabled = false;
        out_backend = UpscalerBackend::Auto;
        return true;
    }
    UpscalerBackend parsed = UpscalerBackend::Auto;
    if (!parse_upscaler_backend(text, parsed)) {
        return false;
    }
    out_enabled = true;
    out_backend = parsed;
    return true;
}

float compute_upscaler_mip_lod_bias(uint32_t render_width,
                                    uint32_t display_width,
                                    float extra_offset) noexcept {
    const float safe_off = sanitize_finite(extra_offset, 0.0f);
    if (render_width == 0u || display_width == 0u || render_width >= display_width) {
        return std::clamp(safe_off, -3.5f, 0.0f);
    }
    const float inv_ratio = static_cast<float>(display_width) / static_cast<float>(render_width);
    const float bias = -std::log2(inv_ratio) + safe_off;
    return std::clamp(bias, -3.5f, 0.0f);
}

uint32_t compute_jitter_phase_count(uint32_t render_width, uint32_t display_width) noexcept {
    if (render_width == 0u || display_width == 0u || render_width >= display_width) {
        return 8u;
    }
    const float inv_ratio = static_cast<float>(display_width) / static_cast<float>(render_width);
    const float raw = std::ceil(8.0f * inv_ratio * inv_ratio);
    return static_cast<uint32_t>(std::clamp(raw, 8.0f, 64.0f));
}

UpscalerResolution compute_upscaler_resolution(uint32_t display_width,
                                               uint32_t display_height,
                                               UpscalerQuality quality) noexcept {
    UpscalerResolution out{};
    out.display_width = std::max(display_width, 2u);
    out.display_height = std::max(display_height, 2u);
    const float req_scale = upscaler_quality_scale(quality);
    out.render_width = round_render_dim(out.display_width, req_scale);
    out.render_height = round_render_dim(out.display_height, req_scale);
    out.scale_factor = static_cast<float>(out.render_width) / static_cast<float>(out.display_width);
    out.mip_lod_bias = compute_upscaler_mip_lod_bias(out.render_width, out.display_width);
    out.jitter_phase_count = compute_jitter_phase_count(out.render_width, out.display_width);
    return out;
}

float halton_sequence(uint32_t index_1based, uint32_t base) noexcept {
    if (base < 2u) {
        return 0.0f;
    }
    float f = 1.0f;
    float r = 0.0f;
    uint32_t i = std::max(index_1based, 1u);
    const float inv_base = 1.0f / static_cast<float>(base);
    while (i > 0u) {
        f *= inv_base;
        r += f * static_cast<float>(i % base);
        i /= base;
    }
    return r;
}

Float2 compute_halton_jitter_pixels(uint32_t frame_index, uint32_t phase_count) noexcept {
    const uint32_t phases = std::clamp(phase_count, 1u, 64u);
    const uint32_t sample_idx = (frame_index % phases) + 1u;
    const float jx = halton_sequence(sample_idx, 2u) - 0.5f;
    const float jy = halton_sequence(sample_idx, 3u) - 0.5f;
    return Float2{jx, jy};
}

Float2 jitter_pixels_to_ndc(Float2 jitter_px,
                            uint32_t render_width,
                            uint32_t render_height) noexcept {
    const float rw = static_cast<float>(std::max(render_width, 1u));
    const float rh = static_cast<float>(std::max(render_height, 1u));
    return Float2{
        (sanitize_finite(jitter_px.x, 0.0f) * 2.0f) / rw,
        (sanitize_finite(jitter_px.y, 0.0f) * 2.0f) / rh
    };
}

Mat4 apply_projection_jitter(const Mat4& proj,
                             Float2 jitter_px,
                             uint32_t render_width,
                             uint32_t render_height) noexcept {
    Mat4 out = proj;
    const Float2 ndc = jitter_pixels_to_ndc(jitter_px, render_width, render_height);
    out.cols[2].x += ndc.x;
    out.cols[2].y += ndc.y;
    return out;
}

bool detect_upscaler_camera_cut(const CameraCutCheckInput& in) noexcept {
    if (!in.has_prev_frame || in.explicit_reset) {
        return true;
    }
    const float pos_thresh = std::max(sanitize_finite(in.position_jump_threshold_m, 4.0f), 0.01f);
    const Vec3 dp = in.curr_pos - in.prev_pos;
    if (!std::isfinite(dp.x) || !std::isfinite(dp.y) || !std::isfinite(dp.z)) {
        return true;
    }
    if (length_sq(dp) > pos_thresh * pos_thresh) {
        return true;
    }
    const Vec3 pf = normalize(in.prev_fwd);
    const Vec3 cf = normalize(in.curr_fwd);
    const float fwd_dot = dot(pf, cf);
    if (!std::isfinite(fwd_dot) || fwd_dot < std::clamp(sanitize_finite(in.forward_dot_threshold, 0.70f), -1.0f, 1.0f)) {
        return true;
    }
    const float fov_delta = std::abs(sanitize_finite(in.curr_fov_deg, 60.0f) - sanitize_finite(in.prev_fov_deg, 60.0f));
    const float fov_thresh = std::max(sanitize_finite(in.fov_delta_threshold_deg, 10.0f), 0.5f);
    if (fov_delta > fov_thresh) {
        return true;
    }
    return false;
}

float compute_reactive_weight(float luma_curr,
                              float luma_neighbor_max,
                              float motion_px,
                              float depth_edge) noexcept {
    const float lc = std::max(sanitize_finite(luma_curr, 0.0f), 0.0f);
    const float lmax = std::max(sanitize_finite(luma_neighbor_max, lc), lc);
    const float mot = std::max(sanitize_finite(motion_px, 0.0f), 0.0f);
    const float dedge = std::clamp(sanitize_finite(depth_edge, 0.0f), 0.0f, 1.0f);

    // High-energy emissive/particle pixels react strongly to prevent glowing trails
    const float hdr_spike = std::clamp((lmax - 1.15f) * 0.45f, 0.0f, 0.75f);
    // Fast motion boosts temporal responsiveness
    const float motion_w = std::clamp((mot - 0.75f) / 6.0f, 0.0f, 0.65f);
    // Silhouette depth discontinuities shed stale occluded history
    const float edge_w = dedge * 0.55f;
    return std::clamp(std::max({hdr_spike, motion_w, edge_w}), 0.0f, 1.0f);
}

float lanczos2_weight(float x) noexcept {
    const float ax = std::abs(sanitize_finite(x, 2.0f));
    if (ax >= 2.0f) {
        return 0.0f;
    }
    if (ax < 1e-4f) {
        return 1.0f;
    }
    const float pix = std::numbers::pi_v<float> * ax;
    const float half_pix = 0.5f * pix;
    return (std::sin(pix) / pix) * (std::sin(half_pix) / half_pix);
}

void catmull_rom_weights(float frac, float out_w[4]) noexcept {
    const float t = std::clamp(sanitize_finite(frac, 0.0f), 0.0f, 1.0f);
    const float t2 = t * t;
    const float t3 = t2 * t;
    out_w[0] = -0.5f * t + t2 - 0.5f * t3;
    out_w[1] = 1.0f - 2.5f * t2 + 1.5f * t3;
    out_w[2] = 0.5f * t + 2.0f * t2 - 1.5f * t3;
    out_w[3] = -0.5f * t2 + 0.5f * t3;
}

GpuUpscaleUniforms build_upscale_uniforms(const UpscalerResolution& res,
                                          Float2 curr_jitter_px,
                                          Float2 prev_jitter_px,
                                          float sharpness,
                                          float near_z,
                                          float far_z,
                                          float exposure,
                                          uint32_t frame_index,
                                          bool reset_history,
                                          bool bilinear_only,
                                          const Mat4& inv_view_proj,
                                          const Mat4& prev_view_proj) noexcept {
    GpuUpscaleUniforms u{};
    u.dims[0] = std::max(res.render_width, 1u);
    u.dims[1] = std::max(res.render_height, 1u);
    u.dims[2] = std::max(res.display_width, 1u);
    u.dims[3] = std::max(res.display_height, 1u);

    u.jitter_px = Float4{
        std::clamp(sanitize_finite(curr_jitter_px.x, 0.0f), -0.5f, 0.5f),
        std::clamp(sanitize_finite(curr_jitter_px.y, 0.0f), -0.5f, 0.5f),
        std::clamp(sanitize_finite(prev_jitter_px.x, 0.0f), -0.5f, 0.5f),
        std::clamp(sanitize_finite(prev_jitter_px.y, 0.0f), -0.5f, 0.5f)
    };

    const float sharp = std::clamp(sanitize_finite(sharpness, 0.35f), 0.0f, 1.0f);
    // Tighter base blend at lower internal scale preserves sub-pixel accumulation across Halton phases
    const float scale = std::clamp(res.scale_factor, 0.25f, 1.0f);
    const float alpha_min = std::clamp(0.05f * scale, 0.025f, 0.08f);
    const float alpha_max = std::clamp(0.16f + 0.14f * (1.0f - scale), 0.12f, 0.32f);
    u.params0 = Float4{sharp, alpha_min, alpha_max, 0.04f};

    const float safe_near = std::max(sanitize_finite(near_z, 0.1f), 1e-4f);
    const float safe_far = std::max(sanitize_finite(far_z, 500.0f), safe_near + 1.0f);
    const float safe_exp = std::max(sanitize_finite(exposure, 1.0f), 0.01f);
    u.params1 = Float4{safe_near, safe_far, 1.0f, safe_exp};

    u.frame_flags[0] = frame_index;
    u.frame_flags[1] = (reset_history || frame_index == 0u) ? 1u : 0u;
    u.frame_flags[2] = bilinear_only ? 1u : 0u;
    u.frame_flags[3] = (!bilinear_only && sharp > 0.001f) ? 1u : 0u;
    u.inv_view_proj = inv_view_proj;
    u.prev_view_proj = prev_view_proj;
    return u;
}

double compute_rgb_psnr_db(std::span<const uint8_t> img_a,
                           std::span<const uint8_t> img_b) noexcept {
    if (img_a.empty() || img_a.size() != img_b.size()) {
        return 0.0;
    }
    double mse = 0.0;
    for (size_t i = 0u; i < img_a.size(); ++i) {
        const double d = static_cast<double>(img_a[i]) - static_cast<double>(img_b[i]);
        mse += d * d;
    }
    mse /= static_cast<double>(img_a.size());
    if (mse <= 1e-12) {
        return std::numeric_limits<double>::infinity();
    }
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

double compute_rgb_ssim(std::span<const uint8_t> img_a,
                        std::span<const uint8_t> img_b,
                        uint32_t width,
                        uint32_t height) noexcept {
    const size_t expected = static_cast<size_t>(width) * height * 3u;
    if (width == 0u || height == 0u || img_a.size() != expected || img_b.size() != expected) {
        return 0.0;
    }
    constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
    constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
    constexpr uint32_t kBlock = 8u;

    auto luma_at = [&](std::span<const uint8_t> rgb, uint32_t x, uint32_t y) noexcept -> double {
        const size_t o = (static_cast<size_t>(y) * width + x) * 3u;
        return 0.2126 * static_cast<double>(rgb[o + 0u]) +
               0.7152 * static_cast<double>(rgb[o + 1u]) +
               0.0722 * static_cast<double>(rgb[o + 2u]);
    };

    double ssim_sum = 0.0;
    uint64_t blocks = 0ULL;
    for (uint32_t by = 0u; by < height; by += kBlock) {
        const uint32_t y_end = std::min(by + kBlock, height);
        for (uint32_t bx = 0u; bx < width; bx += kBlock) {
            const uint32_t x_end = std::min(bx + kBlock, width);
            double ma = 0.0;
            double mb = 0.0;
            uint32_t n = 0u;
            for (uint32_t y = by; y < y_end; ++y) {
                for (uint32_t x = bx; x < x_end; ++x) {
                    ma += luma_at(img_a, x, y);
                    mb += luma_at(img_b, x, y);
                    ++n;
                }
            }
            if (n == 0u) continue;
            ma /= static_cast<double>(n);
            mb /= static_cast<double>(n);

            double va = 0.0;
            double vb = 0.0;
            double cab = 0.0;
            for (uint32_t y = by; y < y_end; ++y) {
                for (uint32_t x = bx; x < x_end; ++x) {
                    const double da = luma_at(img_a, x, y) - ma;
                    const double db = luma_at(img_b, x, y) - mb;
                    va += da * da;
                    vb += db * db;
                    cab += da * db;
                }
            }
            const double inv_n = 1.0 / static_cast<double>(n);
            va *= inv_n;
            vb *= inv_n;
            cab *= inv_n;

            const double num = (2.0 * ma * mb + kC1) * (2.0 * cab + kC2);
            const double den = (ma * ma + mb * mb + kC1) * (va + vb + kC2);
            ssim_sum += (den > 1e-12) ? (num / den) : 1.0;
            ++blocks;
        }
    }
    return (blocks > 0ULL) ? std::clamp(ssim_sum / static_cast<double>(blocks), 0.0, 1.0) : 0.0;
}

double compute_rgb_laplacian_sharpness(std::span<const uint8_t> img_rgb,
                                       uint32_t width,
                                       uint32_t height) noexcept {
    const size_t expected = static_cast<size_t>(width) * height * 3u;
    if (width < 3u || height < 3u || img_rgb.size() != expected) {
        return 0.0;
    }
    auto luma_at = [&](uint32_t x, uint32_t y) noexcept -> double {
        const size_t o = (static_cast<size_t>(y) * width + x) * 3u;
        return 0.2126 * static_cast<double>(img_rgb[o + 0u]) +
               0.7152 * static_cast<double>(img_rgb[o + 1u]) +
               0.0722 * static_cast<double>(img_rgb[o + 2u]);
    };
    double acc = 0.0;
    uint64_t count = 0ULL;
    for (uint32_t y = 1u; y + 1u < height; ++y) {
        for (uint32_t x = 1u; x + 1u < width; ++x) {
            const double c = luma_at(x, y);
            const double lap = -4.0 * c + luma_at(x - 1u, y) + luma_at(x + 1u, y) +
                               luma_at(x, y - 1u) + luma_at(x, y + 1u);
            acc += std::abs(lap);
            ++count;
        }
    }
    return (count > 0ULL) ? (acc / static_cast<double>(count)) : 0.0;
}

// ============================================================================
// UpscalerRecoveryController Implementation
// ============================================================================

void UpscalerRecoveryController::reset_all(uint32_t circuit_breaker_threshold) noexcept {
    threshold_ = std::max(circuit_breaker_threshold, 1u);
    pending_active_history_reset_ = true;
    pending_fallback_history_reset_ = true;
}

void UpscalerRecoveryController::set_threshold(uint32_t circuit_breaker_threshold) noexcept {
    threshold_ = std::max(circuit_breaker_threshold, 1u);
}

void UpscalerRecoveryController::arm_all_history_resets() noexcept {
    pending_active_history_reset_ = true;
    pending_fallback_history_reset_ = true;
}

void UpscalerRecoveryController::reset_for_reconfigure(UpscalerStats& stats,
                                                       uint32_t circuit_breaker_threshold,
                                                       bool preserve_lifetime_counters) noexcept {
    threshold_ = std::max(circuit_breaker_threshold, 1u);
    pending_active_history_reset_ = true;
    pending_fallback_history_reset_ = true;

    stats.circuit_breaker_threshold = threshold_;
    stats.consecutive_failures = 0u;
    stats.circuit_breaker_tripped = false;
    stats.used_fallback = false;
    stats.fallback_active = false;
    stats.last_error_code.clear();
    stats.last_error_message.clear();
    stats.fallback_reason.clear();
    if (!preserve_lifetime_counters) {
        stats.dispatch_failures = 0ULL;
        stats.recovery_fallbacks = 0ULL;
        stats.history_resets = 0ULL;
        stats.camera_cut_reset_count = 0ULL;
        stats.last_failed_backend = UpscalerBackend::NativeTsr;
    }
}

void UpscalerRecoveryController::on_init_fallback(UpscalerStats& stats,
                                                  UpscalerBackend requested,
                                                  std::string_view reason) {
    const bool is_fallback = (requested != UpscalerBackend::NativeTsr);
    stats.used_fallback = is_fallback;
    stats.fallback_active = is_fallback;
    stats.circuit_breaker_tripped = false;
    stats.circuit_breaker_threshold = threshold_;
    if (is_fallback) {
        stats.fallback_reason = reason.empty()
            ? std::format("Requested backend '{}' unavailable -> fallback NativeTSR",
                          upscaler_backend_name(requested))
            : std::string(reason);
    } else {
        stats.fallback_reason.clear();
    }
    pending_fallback_history_reset_ = true;
}

void UpscalerRecoveryController::on_resize_failure(UpscalerStats& stats,
                                                   UpscalerBackend failed_backend,
                                                   std::string_view failed_name,
                                                   const Error& err) {
    const std::string code_str(to_string(err.code));
    stats.last_failed_backend = failed_backend;
    stats.last_error_code = code_str;
    stats.last_error_message = err.message;
    stats.used_fallback = true;
    stats.fallback_active = true;
    stats.plugin_provider_active = false;
    stats.active_backend = UpscalerBackend::NativeTsr;
    stats.active_backend_name = "NativeTSR";
    ++stats.recovery_fallbacks;
    stats.fallback_reason = std::format("{} resize failed ({}): {} -> fallback NativeTSR",
                                        failed_name.empty() ? upscaler_backend_name(failed_backend) : failed_name,
                                        code_str,
                                        err.message);
    stats.probe_detail = stats.fallback_reason;
    if (failed_backend == UpscalerBackend::Dlss) {
        stats.dlss_reason = stats.fallback_reason;
    } else if (failed_backend == UpscalerBackend::Fsr) {
        stats.fsr_reason = stats.fallback_reason;
    } else if (failed_backend == UpscalerBackend::Xess) {
        stats.xess_reason = stats.fallback_reason;
    }
    pending_active_history_reset_ = true;
    pending_fallback_history_reset_ = true;
}

void UpscalerRecoveryController::on_active_dispatch_success(UpscalerStats& stats,
                                                            bool did_reset,
                                                            std::string_view active_detail) noexcept {
    stats.consecutive_failures = 0u;
    stats.used_fallback = false;
    stats.fallback_active = false;
    stats.fallback_reason.clear();
    stats.circuit_breaker_threshold = threshold_;
    if (!active_detail.empty()) {
        stats.probe_detail.assign(active_detail.data(), active_detail.size());
        if (stats.active_backend == UpscalerBackend::Dlss) {
            stats.dlss_reason.assign(active_detail.data(), active_detail.size());
        } else if (stats.active_backend == UpscalerBackend::Fsr) {
            stats.fsr_reason.assign(active_detail.data(), active_detail.size());
        } else if (stats.active_backend == UpscalerBackend::Xess) {
            stats.xess_reason.assign(active_detail.data(), active_detail.size());
        }
    }
    pending_active_history_reset_ = false;
    // Fallback TSR did not accumulate this frame, so it MUST reset history if invoked mid-frame later.
    pending_fallback_history_reset_ = true;
    if (did_reset) {
        ++stats.history_resets;
    }
}

bool UpscalerRecoveryController::on_active_dispatch_failure(UpscalerStats& stats,
                                                            UpscalerBackend failed_backend,
                                                            std::string_view failed_name,
                                                            const Error& err) {
    const std::string code_str(to_string(err.code));
    ++stats.dispatch_failures;
    ++stats.consecutive_failures;
    stats.last_failed_backend = failed_backend;
    stats.last_error_code = code_str;
    stats.last_error_message = err.message;
    stats.used_fallback = true;
    stats.fallback_active = true;
    stats.circuit_breaker_threshold = threshold_;

    // Future retries of active backend MUST also reset history so zero stale vendor state blends.
    pending_active_history_reset_ = true;
    pending_fallback_history_reset_ = true;

    const bool tripped = (stats.consecutive_failures >= threshold_);
    if (tripped) {
        stats.circuit_breaker_tripped = true;
        stats.active_backend = UpscalerBackend::NativeTsr;
        stats.active_backend_name = "NativeTSR";
        stats.plugin_provider_active = false;
    }

    const std::string_view label = failed_name.empty()
        ? upscaler_backend_name(failed_backend)
        : failed_name;
    stats.fallback_reason = std::format(
        "{} dispatch failed ({}): {} -> same-frame NativeTSR fallback{}",
        label,
        code_str,
        err.message,
        tripped ? std::format(" (circuit breaker tripped at {}/{})",
                              stats.consecutive_failures, threshold_)
                : std::format(" (attempt {}/{})",
                              stats.consecutive_failures, threshold_));
    stats.probe_detail = stats.fallback_reason;
    if (failed_backend == UpscalerBackend::Dlss) {
        stats.dlss_reason = stats.fallback_reason;
    } else if (failed_backend == UpscalerBackend::Fsr) {
        stats.fsr_reason = stats.fallback_reason;
    } else if (failed_backend == UpscalerBackend::Xess) {
        stats.xess_reason = stats.fallback_reason;
    }
    return tripped;
}

void UpscalerRecoveryController::on_recovery_fallback_dispatched(UpscalerStats& stats) noexcept {
    // Same-frame fallback ran with reset_history=true and wrote clean history for the current slot.
    ++stats.recovery_fallbacks;
    ++stats.history_resets;
    pending_fallback_history_reset_ = false;
}

void UpscalerRecoveryController::on_fallback_dispatch_success(UpscalerStats& stats, bool did_reset) noexcept {
    stats.circuit_breaker_threshold = threshold_;
    pending_fallback_history_reset_ = false;
    if (did_reset) {
        ++stats.history_resets;
    }
}

rhi::CheckResult check_upscaler_recovery_logic() {
    UpscalerRecoveryController ctrl{};
    ctrl.reset_all(2u);
    UpscalerStats st{};
    st.active = true;
    st.requested_backend = UpscalerBackend::Dlss;
    st.active_backend = UpscalerBackend::Dlss;
    const bool first = ctrl.on_active_dispatch_failure(st, UpscalerBackend::Dlss, "dlss",
                                                       make_error(ErrorCode::VulkanError, "made-up error 1"));
    ctrl.on_recovery_fallback_dispatched(st);
    const bool second = ctrl.on_active_dispatch_failure(st, UpscalerBackend::Dlss, "dlss",
                                                        make_error(ErrorCode::VulkanError, "made-up error 2"));
    ctrl.on_recovery_fallback_dispatched(st);
    const bool ok = !first && second && st.circuit_breaker_tripped && st.fallback_active &&
                    st.active_backend == UpscalerBackend::NativeTsr && st.dispatch_failures == 2ULL &&
                    st.recovery_fallbacks == 2ULL && st.history_resets == 2ULL;
    return {ok ? rhi::CheckState::Passed : rhi::CheckState::Failed,
            std::format("logic only, with made-up errors: failures={}, fallbacks={}, history_resets={}, breaker={}",
                        st.dispatch_failures, st.recovery_fallbacks, st.history_resets,
                        st.circuit_breaker_tripped ? "tripped" : "closed")};
}

void note_vendor_start(UpscalerStats& stats, UpscalerBackend vendor, bool started, bool failed, std::string_view detail) {
    for (size_t i = 0u; i < kVendorUpscalers.size(); ++i) {
        if (kVendorUpscalers[i] != vendor) continue;
        VendorUpscalerActivity& v = stats.vendors[i];
        v.tried = true;
        if (started) {
            ++v.starts;
        } else {
            if (failed) ++v.start_failures;
            // An earlier error must not be replaced by a harmless reason.
            if (failed || v.start_failures == 0ULL) v.start_detail = detail;
        }
    }
}

void note_vendor_dispatch(UpscalerStats& stats, UpscalerBackend vendor, const Status& result) {
    for (size_t i = 0u; i < kVendorUpscalers.size(); ++i) {
        if (kVendorUpscalers[i] != vendor) continue;
        VendorUpscalerActivity& v = stats.vendors[i];
        if (result) {
            ++v.dispatches;
        } else {
            ++v.dispatch_failures;
            v.dispatch_error = result.error().message;
        }
    }
}

rhi::UpscalerEvidence make_upscaler_evidence(const UpscalerStats& s, std::string_view gpu_name) {
    using rhi::CheckState;
    static constexpr std::array<std::string_view, kVendorUpscalers.size()> kNames{"DLSS", "FSR", "XeSS"};
    std::string starts;
    std::string frames;
    const auto add = [](std::string& text, const std::string& part) { text += (text.empty() ? "" : "; ") + part; };
    bool tried = false;
    bool started = false;
    bool start_failed = false;
    bool upscaled = false;
    bool dispatch_failed = false;
    for (size_t i = 0u; i < kNames.size(); ++i) {
        const VendorUpscalerActivity& v = s.vendors[i];
        if (!v.tried) continue;
        tried = true;
        started |= v.starts > 0ULL;
        start_failed |= v.start_failures > 0ULL;
        upscaled |= v.dispatches > 0ULL;
        dispatch_failed |= v.dispatch_failures > 0ULL;
        if (v.start_failures > 0ULL) {
            add(starts, std::format("{} failed to start ({} of {} times): {}", kNames[i], v.start_failures,
                                    v.starts + v.start_failures, v.start_detail));
        } else if (v.starts > 0ULL) {
            add(starts, std::format("{} started", kNames[i]));
        } else {
            add(starts, std::format("{} is not available: {}", kNames[i], v.start_detail));
        }
        if (v.dispatch_failures > 0ULL) {
            add(frames, std::format("{} failed in {} of {} frames: {}", kNames[i], v.dispatch_failures,
                                    v.dispatches + v.dispatch_failures, v.dispatch_error));
        } else if (v.dispatches > 0ULL) {
            add(frames, std::format("{} upscaled {} frames", kNames[i], v.dispatches));
        }
    }

    rhi::UpscalerEvidence e{};
    if (tried) {
        e.vendor_initialization = {start_failed ? CheckState::Failed : started ? CheckState::Passed : CheckState::Unavailable,
                                   std::format("on {}: {}", gpu_name, starts)};
    } else if (s.vendor_stand_in_used) {
        e.vendor_initialization = {CheckState::NotRun, "a test stand-in was used instead of a vendor library"};
    } else {
        e.vendor_initialization = {CheckState::NotRun, "no vendor upscaler was requested"};
    }
    if (dispatch_failed || upscaled) {
        e.vendor_dispatch = {dispatch_failed ? CheckState::Failed : CheckState::Passed,
                             std::format("on {}: {}", gpu_name, frames)};
    } else if (started) {
        e.vendor_dispatch = {CheckState::NotRun, "no frame has been upscaled yet"};
    } else {
        // Without a started library there was nothing to call.
        e.vendor_dispatch = {tried && !start_failed ? CheckState::Unavailable : CheckState::NotRun,
                             "no vendor library is running"};
    }
    return e;
}

} // namespace stratum::render
