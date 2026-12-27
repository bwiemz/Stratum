#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace stratum;
using namespace stratum::render;

STRATUM_TEST(upscaler_presets_resolution_rounding_and_lod_bias) {
    STRATUM_EXPECT_EQ(sizeof(GpuUpscaleUniforms), 80u);
    STRATUM_EXPECT_EQ(sizeof(GpuUpscaleUniforms) % 16u, 0u);

    // Canonical scale presets at 1280x720
    const UpscalerResolution r_nat = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::NativeAA);
    STRATUM_EXPECT_EQ(r_nat.render_width, 1280u);
    STRATUM_EXPECT_EQ(r_nat.render_height, 720u);
    STRATUM_EXPECT_NEAR(r_nat.scale_factor, 1.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(r_nat.mip_lod_bias, 0.0f, 1e-5f);
    STRATUM_EXPECT_EQ(r_nat.jitter_phase_count, 8u);

    const UpscalerResolution r_uq = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::UltraQuality);
    STRATUM_EXPECT_EQ(r_uq.render_width % 2u, 0u);
    STRATUM_EXPECT_EQ(r_uq.render_height % 2u, 0u);
    STRATUM_EXPECT_TRUE(r_uq.render_width > 960u && r_uq.render_width < 1020u);
    STRATUM_EXPECT_TRUE(r_uq.mip_lod_bias < -1.0f && r_uq.mip_lod_bias > -2.0f);

    const UpscalerResolution r_q = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::Quality);
    STRATUM_EXPECT_EQ(r_q.render_width % 2u, 0u);
    STRATUM_EXPECT_EQ(r_q.render_height % 2u, 0u);
    STRATUM_EXPECT_EQ(r_q.render_width, 858u);
    STRATUM_EXPECT_EQ(r_q.render_height, 482u);
    STRATUM_EXPECT_NEAR(r_q.mip_lod_bias, std::log2(858.0f / 1280.0f) - 1.0f, 1e-4f);
    STRATUM_EXPECT_EQ(r_q.jitter_phase_count, 18u);

    const UpscalerResolution r_b = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::Balanced);
    STRATUM_EXPECT_EQ(r_b.render_width % 2u, 0u);
    STRATUM_EXPECT_EQ(r_b.render_height % 2u, 0u);
    STRATUM_EXPECT_TRUE(r_b.render_width < r_q.render_width);

    const UpscalerResolution r_p = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::Performance);
    STRATUM_EXPECT_EQ(r_p.render_width, 640u);
    STRATUM_EXPECT_EQ(r_p.render_height, 360u);
    STRATUM_EXPECT_NEAR(r_p.scale_factor, 0.5f, 1e-4f);
    STRATUM_EXPECT_NEAR(r_p.mip_lod_bias, -2.0f, 1e-4f);
    STRATUM_EXPECT_EQ(r_p.jitter_phase_count, 32u);

    const UpscalerResolution r_up = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::UltraPerformance);
    STRATUM_EXPECT_EQ(r_up.render_width % 2u, 0u);
    STRATUM_EXPECT_EQ(r_up.render_height % 2u, 0u);
    STRATUM_EXPECT_TRUE(r_up.render_width < r_p.render_width);
    STRATUM_EXPECT_EQ(r_up.jitter_phase_count, 64u);
    STRATUM_EXPECT_TRUE(r_up.mip_lod_bias >= -3.5f && r_up.mip_lod_bias < -2.4f);

    // Odd & tiny display dimensions round safely without crashing or exceeding display size
    const UpscalerResolution r_odd = compute_upscaler_resolution(1281u, 721u, UpscalerQuality::Quality);
    STRATUM_EXPECT_EQ(r_odd.render_width % 2u, 0u);
    STRATUM_EXPECT_EQ(r_odd.render_height % 2u, 0u);
    STRATUM_EXPECT_TRUE(r_odd.render_width <= r_odd.display_width);
    STRATUM_EXPECT_TRUE(r_odd.render_height <= r_odd.display_height);

    const UpscalerResolution r_tiny = compute_upscaler_resolution(1u, 1u, UpscalerQuality::UltraPerformance);
    STRATUM_EXPECT_TRUE(r_tiny.render_width >= 2u && r_tiny.render_height >= 2u);

    // CLI string parsers & names roundtrip
    for (UpscalerQuality q : {UpscalerQuality::NativeAA, UpscalerQuality::UltraQuality,
                              UpscalerQuality::Quality, UpscalerQuality::Balanced,
                              UpscalerQuality::Performance, UpscalerQuality::UltraPerformance}) {
        UpscalerQuality parsed{};
        STRATUM_EXPECT_TRUE(parse_upscaler_quality(upscaler_quality_name(q), parsed));
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(parsed), static_cast<uint32_t>(q));
    }
    for (UpscalerBackend b : {UpscalerBackend::Auto, UpscalerBackend::NativeTsr,
                              UpscalerBackend::Dlss, UpscalerBackend::Fsr, UpscalerBackend::Plugin}) {
        UpscalerBackend parsed{};
        STRATUM_EXPECT_TRUE(parse_upscaler_backend(upscaler_backend_name(b), parsed));
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(parsed), static_cast<uint32_t>(b));
    }
    UpscalerQuality bad_q{};
    UpscalerBackend bad_b{};
    STRATUM_EXPECT_FALSE(parse_upscaler_quality("bogus", bad_q));
    STRATUM_EXPECT_FALSE(parse_upscaler_backend("bogus", bad_b));
}

STRATUM_TEST(halton_jitter_coverage_and_projection_matrix) {
    // Halton(2, 3) first 4 values exact check:
    // base 2: 1/2, 1/4, 3/4, 1/8
    // base 3: 1/3, 2/3, 1/9, 4/9
    STRATUM_EXPECT_NEAR(halton_sequence(1u, 2u), 0.5f, 1e-5f);
    STRATUM_EXPECT_NEAR(halton_sequence(2u, 2u), 0.25f, 1e-5f);
    STRATUM_EXPECT_NEAR(halton_sequence(3u, 2u), 0.75f, 1e-5f);
    STRATUM_EXPECT_NEAR(halton_sequence(4u, 2u), 0.125f, 1e-5f);
    STRATUM_EXPECT_NEAR(halton_sequence(1u, 3u), 1.0f / 3.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(halton_sequence(2u, 3u), 2.0f / 3.0f, 1e-5f);

    // 32-phase Performance jitter covers all 4 sub-pixel quadrants evenly and stays within [-0.5, +0.5)
    std::array<uint32_t, 4> quads{0u, 0u, 0u, 0u};
    for (uint32_t f = 0u; f < 32u; ++f) {
        const Float2 j = compute_halton_jitter_pixels(f, 32u);
        STRATUM_EXPECT_TRUE(j.x >= -0.5f && j.x < 0.5f);
        STRATUM_EXPECT_TRUE(j.y >= -0.5f && j.y < 0.5f);
        const uint32_t q = (j.x >= 0.0f ? 1u : 0u) | (j.y >= 0.0f ? 2u : 0u);
        ++quads[q];
    }
    for (uint32_t c : quads) {
        STRATUM_EXPECT_TRUE(c >= 6u);
    }
    // Periodicity: frame 32 repeats frame 0 exactly
    const Float2 j0 = compute_halton_jitter_pixels(0u, 32u);
    const Float2 j32 = compute_halton_jitter_pixels(32u, 32u);
    STRATUM_EXPECT_NEAR(j0.x, j32.x, 1e-6f);
    STRATUM_EXPECT_NEAR(j0.y, j32.y, 1e-6f);

    // Projection jitter offset matches Vulkan right-handed perspective_vk sign convention
    const Mat4 proj = Mat4::perspective_vk(radians(60.0f), 16.0f / 9.0f, 0.1f, 200.0f);
    const Float2 j_px{0.25f, -0.25f};
    const Mat4 jproj = apply_projection_jitter(proj, j_px, 640u, 360u);
    const Vec4 view_pt(0.0f, 0.0f, -5.0f, 1.0f);
    const Vec4 clip_unjit = proj * view_pt;
    const Vec4 clip_jit = jproj * view_pt;
    const float ndc_dx = (clip_jit.x / clip_jit.w) - (clip_unjit.x / clip_unjit.w);
    const float ndc_dy = (clip_jit.y / clip_jit.w) - (clip_unjit.y / clip_unjit.w);
    // Render-pixel shift = ndc_delta * 0.5 * render_dim == -jitter_px
    STRATUM_EXPECT_NEAR(ndc_dx * 0.5f * 640.0f, -j_px.x, 1e-4f);
    STRATUM_EXPECT_NEAR(ndc_dy * 0.5f * 360.0f, -j_px.y, 1e-4f);
}

STRATUM_TEST(upscaler_kernels_reactive_weight_uniforms_and_psnr) {
    // Lanczos-2 exact properties: W(0)=1, W(1)=0, W(>=2)=0, symmetric
    STRATUM_EXPECT_NEAR(lanczos2_weight(0.0f), 1.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(lanczos2_weight(1.0f), 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(lanczos2_weight(2.0f), 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(lanczos2_weight(3.5f), 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(lanczos2_weight(-0.4f), lanczos2_weight(0.4f), 1e-6f);
    STRATUM_EXPECT_TRUE(lanczos2_weight(0.5f) > 0.5f);

    // Catmull-Rom partition of unity (weights sum to 1.0 for every frac in [0, 1])
    for (float t : {0.0f, 0.15f, 0.37f, 0.5f, 0.82f, 1.0f}) {
        float w[4]{};
        catmull_rom_weights(t, w);
        STRATUM_EXPECT_NEAR(w[0] + w[1] + w[2] + w[3], 1.0f, 1e-5f);
    }

    // Reactive weight behavior: static diffuse low -> emissive / fast motion / depth edge high
    const float w_static = compute_reactive_weight(0.4f, 0.5f, 0.0f, 0.0f);
    const float w_emissive = compute_reactive_weight(3.5f, 3.5f, 0.0f, 0.0f);
    const float w_fast = compute_reactive_weight(0.4f, 0.5f, 8.0f, 0.0f);
    const float w_edge = compute_reactive_weight(0.4f, 0.5f, 0.0f, 0.9f);
    STRATUM_EXPECT_NEAR(w_static, 0.0f, 1e-5f);
    STRATUM_EXPECT_TRUE(w_emissive > 0.5f);
    STRATUM_EXPECT_TRUE(w_fast > 0.5f);
    STRATUM_EXPECT_TRUE(w_edge > 0.4f);

    // Uniform sanitization rejects NaN/Inf safely
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const UpscalerResolution res = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::Performance);
    const GpuUpscaleUniforms u = build_upscale_uniforms(
        res, Float2{kNan, kInf}, Float2{-kInf, kNan},
        kNan, -1.0f, kInf, kNan, 5u, false, false);
    STRATUM_EXPECT_EQ(u.dims[0], 640u);
    STRATUM_EXPECT_EQ(u.dims[1], 360u);
    STRATUM_EXPECT_EQ(u.dims[2], 1280u);
    STRATUM_EXPECT_EQ(u.dims[3], 720u);
    STRATUM_EXPECT_TRUE(std::isfinite(u.jitter_px.x) && std::isfinite(u.jitter_px.y));
    STRATUM_EXPECT_TRUE(std::isfinite(u.params0.x) && u.params0.x >= 0.0f && u.params0.x <= 1.0f);
    STRATUM_EXPECT_TRUE(std::isfinite(u.params1.x) && u.params1.x > 0.0f);
    STRATUM_EXPECT_TRUE(std::isfinite(u.params1.y) && u.params1.y > u.params1.x);
    STRATUM_EXPECT_EQ(u.frame_flags[0], 5u);
    STRATUM_EXPECT_EQ(u.frame_flags[1], 0u);
    STRATUM_EXPECT_EQ(u.frame_flags[2], 0u);
    STRATUM_EXPECT_EQ(u.frame_flags[3], 1u);

    // PSNR reference sanity
    const std::vector<uint8_t> ref = {10, 20, 30, 100, 150, 200, 250, 128, 64};
    std::vector<uint8_t> close_img = ref;
    close_img[0] = 12;
    std::vector<uint8_t> noisy_img = ref;
    for (uint8_t& c : noisy_img) c = static_cast<uint8_t>(c ^ 0x3F);
    STRATUM_EXPECT_TRUE(std::isinf(compute_rgb_psnr_db(ref, ref)));
    const double psnr_close = compute_rgb_psnr_db(ref, close_img);
    const double psnr_noisy = compute_rgb_psnr_db(ref, noisy_img);
    STRATUM_EXPECT_TRUE(psnr_close > 40.0);
    STRATUM_EXPECT_TRUE(psnr_close > psnr_noisy + 20.0);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_upscaler_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
