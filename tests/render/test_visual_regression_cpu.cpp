#include "stratum/assets/texture.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/test/visual_regression.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

using namespace stratum;
using namespace stratum::test;

namespace {

PpmImage make_pattern_image(uint32_t w, uint32_t h) {
    PpmImage img{};
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t o = (static_cast<size_t>(y) * w + x) * 3u;
            const bool checker = (((x / 8u) + (y / 8u)) % 2u) == 0u;
            img.rgb[o + 0u] = static_cast<uint8_t>((x * 220u) / std::max(1u, w - 1u));
            img.rgb[o + 1u] = static_cast<uint8_t>((y * 200u) / std::max(1u, h - 1u));
            img.rgb[o + 2u] = checker ? 180u : 55u;
        }
    }
    return img;
}

std::filesystem::path find_golden_manifest_path() {
#if defined(STRATUM_SOURCE_DIR)
    const std::filesystem::path from_src =
        std::filesystem::path(STRATUM_SOURCE_DIR) / "tests" / "golden" / "manifest.json";
    std::error_code ec;
    if (std::filesystem::exists(from_src, ec)) {
        return from_src;
    }
#endif
    return std::filesystem::path("tests/golden/manifest.json");
}

std::filesystem::path make_temp_dir(std::string_view tag) {
    std::error_code ec;
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path(ec) / ("stratum_visual_cpu_" + std::string(tag));
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

} // namespace

STRATUM_TEST(VisualMetrics_PsnrSsimRmseMaeAndRoiMath) {
    const PpmImage base = make_pattern_image(64u, 64u);

    // 1. Identical images
    {
        const VisualMetrics m = compute_visual_metrics(base, base, 4u);
        STRATUM_EXPECT_TRUE(m.dimensions_match);
        STRATUM_EXPECT_TRUE(std::isinf(m.psnr_db) && m.psnr_db > 0.0);
        STRATUM_EXPECT_NEAR(m.ssim, 1.0, 1e-12);
        STRATUM_EXPECT_NEAR(m.rmse, 0.0, 1e-12);
        STRATUM_EXPECT_NEAR(m.mae, 0.0, 1e-12);
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(m.max_channel_delta), 0u);
        STRATUM_EXPECT_NEAR(m.outlier_pixel_fraction, 0.0, 1e-12);
        STRATUM_EXPECT_EQ(m.pixel_count, 64ULL * 64ULL);
    }

    // 2. Uniform +10 shift across all channels
    {
        PpmImage shifted = base;
        for (uint8_t& c : shifted.rgb) {
            c = static_cast<uint8_t>(std::min<int>(255, static_cast<int>(c) + 10));
        }
        // Only test exact math on pixels that didn't saturate (base max is 220 -> +10 = 230 <= 255)
        const VisualMetrics m = compute_visual_metrics(shifted, base, 4u);
        STRATUM_EXPECT_TRUE(m.dimensions_match);
        const double expected_psnr = 20.0 * std::log10(255.0 / 10.0);
        STRATUM_EXPECT_NEAR(m.mae, 10.0, 1e-9);
        STRATUM_EXPECT_NEAR(m.rmse, 10.0, 1e-9);
        STRATUM_EXPECT_NEAR(m.psnr_db, expected_psnr, 1e-6);
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(m.max_channel_delta), 10u);
        STRATUM_EXPECT_NEAR(m.outlier_pixel_fraction, 1.0, 1e-12);
        STRATUM_EXPECT_TRUE(m.ssim > 0.0 && m.ssim < 1.0);
    }

    // 3. Localized ROI perturbation (top-right 32x32 quadrant only)
    {
        PpmImage local = base;
        for (uint32_t y = 0u; y < 32u; ++y) {
            for (uint32_t x = 32u; x < 64u; ++x) {
                const size_t o = (static_cast<size_t>(y) * 64u + x) * 3u;
                local.rgb[o + 0u] = static_cast<uint8_t>(255u - local.rgb[o + 0u]);
                local.rgb[o + 1u] = static_cast<uint8_t>(255u - local.rgb[o + 1u]);
                local.rgb[o + 2u] = static_cast<uint8_t>(255u - local.rgb[o + 2u]);
            }
        }
        const VisualMetrics full_m = compute_visual_metrics(local, base, 4u);
        STRATUM_EXPECT_TRUE(full_m.dimensions_match);
        STRATUM_EXPECT_TRUE(full_m.outlier_pixel_fraction > 0.20 && full_m.outlier_pixel_fraction <= 0.25);

        const RoiRect clean_roi{"clean_tl", 0u, 0u, 32u, 32u};
        const VisualMetrics clean_m = compute_visual_metrics(local, base, 4u, clean_roi);
        STRATUM_EXPECT_TRUE(clean_m.dimensions_match);
        STRATUM_EXPECT_NEAR(clean_m.ssim, 1.0, 1e-12);
        STRATUM_EXPECT_NEAR(clean_m.rmse, 0.0, 1e-12);

        const RoiRect dirty_roi{"dirty_tr", 32u, 0u, 32u, 32u};
        const VisualMetrics dirty_m = compute_visual_metrics(local, base, 4u, dirty_roi);
        STRATUM_EXPECT_TRUE(dirty_m.dimensions_match);
        STRATUM_EXPECT_TRUE(dirty_m.rmse > 40.0);
        STRATUM_EXPECT_TRUE(dirty_m.ssim < 0.5);

        const RoiRect oob_roi{"oob", 48u, 48u, 32u, 32u};
        const VisualMetrics oob_m = compute_visual_metrics(local, base, 4u, oob_roi);
        STRATUM_EXPECT_FALSE(oob_m.dimensions_match);
    }

    // 4. Dimension mismatch
    {
        const PpmImage small = make_pattern_image(32u, 32u);
        const VisualMetrics m = compute_visual_metrics(small, base, 4u);
        STRATUM_EXPECT_FALSE(m.dimensions_match);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(DiffHeatmapAndSideBySideComparison_WriterAndJsonReport) {
    const std::filesystem::path dir = make_temp_dir("artifacts");
    const PpmImage golden = make_pattern_image(80u, 48u);
    PpmImage actual = golden;
    for (uint32_t y = 12u; y < 32u; ++y) {
        for (uint32_t x = 20u; x < 52u; ++x) {
            const size_t o = (static_cast<size_t>(y) * 80u + x) * 3u;
            actual.rgb[o + 0u] = 250u;
            actual.rgb[o + 1u] = 30u;
            actual.rgb[o + 2u] = 20u;
        }
    }

    RoiEvalResult roi_fail{};
    roi_fail.name = "perturbed_box";
    roi_fail.rect = RoiRect{"perturbed_box", 20u, 12u, 32u, 20u};
    roi_fail.passed = false;
    roi_fail.failure_reason = "perturbed";
    const std::vector<RoiEvalResult> rois{roi_fail};

    auto art = write_visual_diff_artifacts(dir, "unit_case", "software", actual, golden, 4u, rois);
    STRATUM_EXPECT_TRUE(art.has_value());
    if (art) {
        auto sbs_loaded = load_ppm(art->diff_path);
        STRATUM_EXPECT_TRUE(sbs_loaded.has_value());
        if (sbs_loaded) {
            STRATUM_EXPECT_EQ(sbs_loaded->width, 80u * 3u + 4u);
            STRATUM_EXPECT_EQ(sbs_loaded->height, 48u + 16u);
        }
        auto heat_loaded = load_ppm(art->heatmap_path);
        STRATUM_EXPECT_TRUE(heat_loaded.has_value());
        if (heat_loaded) {
            STRATUM_EXPECT_EQ(heat_loaded->width, 80u);
            STRATUM_EXPECT_EQ(heat_loaded->height, 48u);
            // Center of perturbed box should be hot (non-gray) in heatmap
            const size_t center_o = (22u * 80u + 36u) * 3u;
            STRATUM_EXPECT_TRUE(heat_loaded->rgb[center_o + 0u] > 180u);
        }
    }

    // Verify RFC-8259 JSON serialization handles +inf PSNR cleanly
    VisualTestReport rep{};
    rep.manifest_path = "tests/golden/manifest.json";
    rep.backend = "software";
    rep.total_cases = 1u;
    rep.passed_cases = 1u;
    rep.passed = true;
    VisualCaseResult cr{};
    cr.name = "exact_case";
    cr.backend = "software";
    cr.width = 80u;
    cr.height = 48u;
    cr.metrics = compute_visual_metrics(golden, golden, 4u);
    cr.passed = true;
    rep.cases.push_back(std::move(cr));

    const std::string json_text = format_visual_report_json(rep, 2);
    auto parsed = scene::parse_json(json_text);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    if (parsed) {
        const auto* cases = parsed->find("cases");
        STRATUM_EXPECT_TRUE(cases && cases->is_array() && cases->array_val.size() == 1u);
        if (cases && cases->array_val.size() == 1u) {
            const auto* psnr = cases->array_val[0].find("psnr_db");
            const auto* exact = cases->array_val[0].find("exact_match");
            STRATUM_EXPECT_TRUE(psnr && psnr->is_number() && std::isfinite(psnr->number_val));
            STRATUM_EXPECT_TRUE(exact && exact->is_bool() && exact->bool_val);
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(GoldenManifest_LoadSaveRoundTrip) {
    const std::filesystem::path manifest_path = find_golden_manifest_path();
    auto loaded = load_golden_manifest(manifest_path);
    STRATUM_EXPECT_TRUE(loaded.has_value());
    if (!loaded) {
        return;
    }
    STRATUM_EXPECT_EQ(loaded->cases.size(), 9u);

    // Loophole guard: NEVER allow max_channel_delta == 255 or max_outlier_pixel_fraction >= 1.0
    auto check_strict_thresh = [](const VisualThresholds& t) {
        STRATUM_EXPECT_TRUE(t.max_channel_delta < 255u);
        STRATUM_EXPECT_TRUE(t.max_outlier_pixel_fraction < 1.0);
        STRATUM_EXPECT_TRUE(t.min_mean_luma > 0.0);
    };
    for (const GoldenCaseSpec& c : loaded->cases) {
        check_strict_thresh(c.thresholds);
        check_strict_thresh(c.vulkan_thresholds);
        check_strict_thresh(c.vulkan_software_thresholds);
        check_strict_thresh(c.opengl_thresholds);
        check_strict_thresh(c.gpu_thresholds);
        if (c.backend == "all") {
            STRATUM_EXPECT_TRUE(!c.opengl_golden_path.empty());
            STRATUM_EXPECT_TRUE(!c.vulkan_golden_path.empty());
        }
    }

    const std::filesystem::path dir = make_temp_dir("manifest_rt");
    const std::filesystem::path tmp_manifest = dir / "manifest_copy.json";
    auto saved = save_golden_manifest(tmp_manifest, *loaded);
    STRATUM_EXPECT_TRUE(saved.has_value());

    auto reloaded = load_golden_manifest(tmp_manifest);
    STRATUM_EXPECT_TRUE(reloaded.has_value());
    if (reloaded) {
        STRATUM_EXPECT_EQ(reloaded->cases.size(), loaded->cases.size());
        for (size_t i = 0u; i < loaded->cases.size(); ++i) {
            STRATUM_EXPECT_EQ(reloaded->cases[i].name, loaded->cases[i].name);
            STRATUM_EXPECT_EQ(reloaded->cases[i].width, loaded->cases[i].width);
            STRATUM_EXPECT_EQ(reloaded->cases[i].height, loaded->cases[i].height);
            STRATUM_EXPECT_EQ(reloaded->cases[i].sim_ticks, loaded->cases[i].sim_ticks);
            STRATUM_EXPECT_EQ(reloaded->cases[i].debug_view_mode, loaded->cases[i].debug_view_mode);
            STRATUM_EXPECT_EQ(reloaded->cases[i].golden_path, loaded->cases[i].golden_path);
            STRATUM_EXPECT_EQ(reloaded->cases[i].vulkan_golden_path, loaded->cases[i].vulkan_golden_path);
            STRATUM_EXPECT_EQ(reloaded->cases[i].opengl_golden_path, loaded->cases[i].opengl_golden_path);
            STRATUM_EXPECT_EQ(reloaded->cases[i].rois.size(), loaded->cases[i].rois.size());
            STRATUM_EXPECT_NEAR(reloaded->cases[i].thresholds.min_psnr_db,
                                loaded->cases[i].thresholds.min_psnr_db, 1e-6);
            STRATUM_EXPECT_NEAR(reloaded->cases[i].thresholds.min_ssim,
                                loaded->cases[i].thresholds.min_ssim, 1e-6);
            STRATUM_EXPECT_NEAR(reloaded->cases[i].vulkan_thresholds.min_psnr_db,
                                loaded->cases[i].vulkan_thresholds.min_psnr_db, 1e-6);
            STRATUM_EXPECT_NEAR(reloaded->cases[i].opengl_thresholds.min_psnr_db,
                                loaded->cases[i].opengl_thresholds.min_psnr_db, 1e-6);
            STRATUM_EXPECT_NEAR(reloaded->cases[i].vulkan_software_thresholds.min_psnr_db,
                                loaded->cases[i].vulkan_software_thresholds.min_psnr_db, 1e-6);
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(VisualHarness_PngRoundTripUpdateGoldenGuardRoiAndValidationStrictness) {
    const std::filesystem::path dir = make_temp_dir("harness_guards");
    const PpmImage base = make_pattern_image(96u, 64u);

    // 1. Lossless PNG save + load bit-exact round-trip
    const std::filesystem::path png_path = dir / "golden.png";
    STRATUM_EXPECT_TRUE(save_visual_image(png_path, base).has_value());
    auto png_loaded = load_visual_image(png_path);
    STRATUM_EXPECT_TRUE(png_loaded.has_value());
    if (png_loaded) {
        const VisualMetrics m = compute_visual_metrics(base, *png_loaded, 1u);
        STRATUM_EXPECT_TRUE(m.dimensions_match);
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(m.max_channel_delta), 0u);
        STRATUM_EXPECT_NEAR(m.rmse, 0.0, 1e-12);
        STRATUM_EXPECT_TRUE(std::isinf(m.psnr_db));
    }

    GoldenCaseSpec spec{};
    spec.name = "guard_case";
    spec.width = 96u;
    spec.height = 64u;
    spec.golden_path = "golden.png";
    spec.vulkan_golden_path = "golden.png";
    spec.thresholds.min_mean_luma = 15.0;
    spec.thresholds.max_channel_delta = 32u;
    spec.thresholds.outlier_channel_threshold = 4u;
    spec.thresholds.max_outlier_pixel_fraction = 0.02;
    spec.vulkan_thresholds = spec.thresholds;

    // 2. --update-golden MUST refuse to overwrite existing valid golden when given blank frame
    {
        PpmImage blank{};
        blank.width = 96u;
        blank.height = 64u;
        blank.rgb.assign(96u * 64u * 3u, 0u);
        VisualEvalOptions upd{};
        upd.update_golden = true;
        const VisualCaseResult r = evaluate_visual_case(spec, dir, "software", blank, upd);
        STRATUM_EXPECT_FALSE(r.passed);
        STRATUM_EXPECT_FALSE(r.updated_golden);
        auto still_good = load_visual_image(png_path);
        STRATUM_EXPECT_TRUE(still_good.has_value());
        if (still_good) {
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(compute_visual_metrics(base, *still_good).max_channel_delta), 0u);
        }
    }

    // 3. --update-golden MUST refuse to overwrite when Vulkan validation errors > 0 or sync_val missing
    {
        PpmImage altered = base;
        altered.rgb[0] = static_cast<uint8_t>(255u - altered.rgb[0]);
        VisualEvalOptions upd{};
        upd.update_golden = true;
        upd.require_validation = true;
        upd.require_sync_validation = true;
        const VisualCaseResult r_err = evaluate_visual_case(
            spec, dir, "vulkan", altered, upd, 1ULL, 0ULL, 0ULL, true, true);
        STRATUM_EXPECT_FALSE(r_err.passed);
        STRATUM_EXPECT_FALSE(r_err.updated_golden);

        const VisualCaseResult r_nosync = evaluate_visual_case(
            spec, dir, "vulkan", altered, upd, 0ULL, 0ULL, 0ULL, true, false);
        STRATUM_EXPECT_FALSE(r_nosync.passed);
        STRATUM_EXPECT_FALSE(r_nosync.updated_golden);

        auto still_good = load_visual_image(png_path);
        STRATUM_EXPECT_TRUE(still_good.has_value());
        if (still_good) {
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(compute_visual_metrics(base, *still_good).max_channel_delta), 0u);
        }
    }

    // 4. --update-golden MUST refuse to overwrite on non-deterministic self-consistency mismatch
    {
        PpmImage mismatched = base;
        for (uint8_t& c : mismatched.rgb) {
            c = static_cast<uint8_t>(255u - c);
        }
        VisualEvalOptions upd{};
        upd.update_golden = true;
        const VisualCaseResult r_nd = evaluate_visual_case(
            spec, dir, "software", base, upd, 0ULL, 0ULL, 0ULL, false, false, &mismatched);
        STRATUM_EXPECT_FALSE(r_nd.passed);
        STRATUM_EXPECT_FALSE(r_nd.updated_golden);
        STRATUM_EXPECT_FALSE(r_nd.self_consistency_passed);
    }

    // 5. ROI enforcement: max_outlier_pixel_fraction AND min_mean_luma MUST fail when violated
    {
        GoldenCaseSpec roi_spec = spec;
        roi_spec.thresholds.min_psnr_db = 10.0;
        roi_spec.thresholds.min_ssim = 0.5;
        roi_spec.thresholds.max_rmse = 80.0;
        roi_spec.thresholds.max_channel_delta = 200u;
        roi_spec.thresholds.outlier_channel_threshold = 4u;
        roi_spec.thresholds.max_outlier_pixel_fraction = 0.5;
        RoiRect roi{};
        roi.name = "strict_roi";
        roi.x = 0u;
        roi.y = 0u;
        roi.width = 32u;
        roi.height = 32u;
        roi.max_outlier_pixel_fraction = 0.05;
        roi.min_mean_luma = 10.0;
        roi_spec.rois.push_back(roi);

        // Shift 20% of ROI pixels by +10 (> outlier_channel_threshold 4) -> outlier fraction 0.20 > 0.05
        PpmImage outlier_img = base;
        for (uint32_t y = 0u; y < 8u; ++y) {
            for (uint32_t x = 0u; x < 32u; ++x) {
                const size_t o = (static_cast<size_t>(y) * 96u + x) * 3u;
                outlier_img.rgb[o + 0u] = static_cast<uint8_t>(std::min<int>(255, outlier_img.rgb[o + 0u] + 10));
            }
        }
        const VisualCaseResult r_out = evaluate_visual_case(roi_spec, dir, "software", outlier_img);
        STRATUM_EXPECT_FALSE(r_out.passed);
        STRATUM_EXPECT_EQ(r_out.roi_results.size(), 1u);
        STRATUM_EXPECT_FALSE(r_out.roi_results[0].passed);

        // Darken ROI to 0 luma while full image stays bright -> ROI min_mean_luma fails
        PpmImage dark_roi = base;
        for (uint32_t y = 0u; y < 32u; ++y) {
            for (uint32_t x = 0u; x < 32u; ++x) {
                const size_t o = (static_cast<size_t>(y) * 96u + x) * 3u;
                dark_roi.rgb[o + 0u] = 0u;
                dark_roi.rgb[o + 1u] = 0u;
                dark_roi.rgb[o + 2u] = 0u;
            }
        }
        RoiRect luma_roi = roi;
        luma_roi.max_outlier_pixel_fraction = 1.0;
        luma_roi.min_mean_luma = 20.0;
        roi_spec.rois[0] = luma_roi;
        const VisualCaseResult r_luma = evaluate_visual_case(roi_spec, dir, "software", dark_roi);
        STRATUM_EXPECT_FALSE(r_luma.passed);
        STRATUM_EXPECT_FALSE(r_luma.roi_results[0].passed);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(PngAndPpm_CodecHardeningRoundTripAndCorruptionRejection) {
    auto test_crc32 = [](const uint8_t* data, size_t len) -> uint32_t {
        uint32_t c = 0xFFFFFFFFu;
        for (size_t i = 0u; i < len; ++i) {
            c ^= data[i];
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
        }
        return c ^ 0xFFFFFFFFu;
    };
    auto write_be32 = [](uint8_t* p, uint32_t v) {
        p[0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        p[2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        p[3] = static_cast<uint8_t>(v & 0xFFu);
    };
    auto read_be32 = [](const uint8_t* p) -> uint32_t {
        return (static_cast<uint32_t>(p[0]) << 24u) |
               (static_cast<uint32_t>(p[1]) << 16u) |
               (static_cast<uint32_t>(p[2]) << 8u) |
               static_cast<uint32_t>(p[3]);
    };

    // 1. 1x1 and odd-dimension >64 KiB incompressible noise round-trip (RGB24 & RGBA8)
    {
        const std::array<uint8_t, 3> px1_rgb = {42u, 137u, 251u};
        auto enc1_rgb = assets::encode_png_rgb24(px1_rgb, 1u, 1u);
        STRATUM_EXPECT_TRUE(enc1_rgb.has_value());
        if (enc1_rgb) {
            auto dec1 = assets::parse_png(*enc1_rgb, true);
            STRATUM_EXPECT_TRUE(dec1.has_value());
            if (dec1) {
                STRATUM_EXPECT_EQ(dec1->width, 1u);
                STRATUM_EXPECT_EQ(dec1->height, 1u);
                STRATUM_EXPECT_EQ(dec1->rgba8[0], 42u);
                STRATUM_EXPECT_EQ(dec1->rgba8[1], 137u);
                STRATUM_EXPECT_EQ(dec1->rgba8[2], 251u);
                STRATUM_EXPECT_EQ(dec1->rgba8[3], 255u);
            }
        }

        const std::array<uint8_t, 4> px1_rgba = {11u, 99u, 200u, 128u};
        auto enc1_rgba = assets::encode_png_rgba8(px1_rgba, 1u, 1u);
        STRATUM_EXPECT_TRUE(enc1_rgba.has_value());
        if (enc1_rgba) {
            auto dec1 = assets::parse_png(*enc1_rgba, true);
            STRATUM_EXPECT_TRUE(dec1.has_value());
            if (dec1) {
                STRATUM_EXPECT_EQ(dec1->rgba8[0], 11u);
                STRATUM_EXPECT_EQ(dec1->rgba8[1], 99u);
                STRATUM_EXPECT_EQ(dec1->rgba8[2], 200u);
                STRATUM_EXPECT_EQ(dec1->rgba8[3], 128u);
            }
        }

        // Incompressible pseudorandom noise >64 KiB (257x131x3 = 101,001 bytes; 193x127x4 = 98,044 bytes)
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        auto next_byte = [&]() -> uint8_t {
            rng ^= rng >> 12u;
            rng ^= rng << 25u;
            rng ^= rng >> 27u;
            return static_cast<uint8_t>((rng * 0x2545F4914F6CDD1DULL) >> 56u);
        };

        const uint32_t nw = 257u;
        const uint32_t nh = 131u;
        std::vector<uint8_t> noise_rgb(static_cast<size_t>(nw) * nh * 3u);
        for (uint8_t& b : noise_rgb) b = next_byte();
        auto enc_rgb = assets::encode_png_rgb24(noise_rgb, nw, nh);
        STRATUM_EXPECT_TRUE(enc_rgb.has_value());
        if (enc_rgb) {
            auto dec = assets::parse_png(*enc_rgb, true);
            STRATUM_EXPECT_TRUE(dec.has_value());
            if (dec) {
                STRATUM_EXPECT_EQ(dec->width, nw);
                STRATUM_EXPECT_EQ(dec->height, nh);
                bool exact = true;
                for (size_t i = 0u; i < static_cast<size_t>(nw) * nh; ++i) {
                    if (dec->rgba8[i * 4u + 0u] != noise_rgb[i * 3u + 0u] ||
                        dec->rgba8[i * 4u + 1u] != noise_rgb[i * 3u + 1u] ||
                        dec->rgba8[i * 4u + 2u] != noise_rgb[i * 3u + 2u] ||
                        dec->rgba8[i * 4u + 3u] != 255u) {
                        exact = false;
                        break;
                    }
                }
                STRATUM_EXPECT_TRUE(exact);
            }
        }

        const uint32_t aw = 193u;
        const uint32_t ah = 127u;
        std::vector<uint8_t> noise_rgba(static_cast<size_t>(aw) * ah * 4u);
        for (uint8_t& b : noise_rgba) b = next_byte();
        auto enc_rgba = assets::encode_png_rgba8(noise_rgba, aw, ah);
        STRATUM_EXPECT_TRUE(enc_rgba.has_value());
        if (enc_rgba) {
            auto dec = assets::parse_png(*enc_rgba, false);
            STRATUM_EXPECT_TRUE(dec.has_value());
            if (dec) {
                STRATUM_EXPECT_EQ(dec->width, aw);
                STRATUM_EXPECT_EQ(dec->height, ah);
                STRATUM_EXPECT_TRUE(dec->rgba8 == noise_rgba);
            }
        }
    }

    // 2. Encoder invalid dimensions & exact buffer size rejection
    {
        const std::vector<uint8_t> buf16(16u, 0x55u);
        auto r0 = assets::encode_png_rgb24(buf16, 0u, 2u);
        STRATUM_EXPECT_FALSE(r0.has_value());
        if (!r0) STRATUM_EXPECT_EQ(static_cast<int>(r0.error().code), static_cast<int>(ErrorCode::InvalidArgument));

        auto r1 = assets::encode_png_rgb24(buf16, 2u, 0u);
        STRATUM_EXPECT_FALSE(r1.has_value());

        auto r_huge_dim = assets::encode_png_rgb24(buf16, 16385u, 1u);
        STRATUM_EXPECT_FALSE(r_huge_dim.has_value());

        auto r_over_cap = assets::encode_png_rgba8(buf16, 10000u, 10000u);
        STRATUM_EXPECT_FALSE(r_over_cap.has_value());

        // Oversized buffer (RGBA8 2x2 = 16 bytes passed to RGB24 2x2 expecting 12 bytes) MUST fail
        auto r_oversized = assets::encode_png_rgb24(buf16, 2u, 2u);
        STRATUM_EXPECT_FALSE(r_oversized.has_value());
        if (!r_oversized) {
            STRATUM_EXPECT_EQ(static_cast<int>(r_oversized.error().code), static_cast<int>(ErrorCode::InvalidArgument));
        }

        // Undersized buffer MUST fail
        auto r_short = assets::encode_png_rgba8(buf16, 3u, 2u);
        STRATUM_EXPECT_FALSE(r_short.has_value());
    }

    // 3. Corrupted PNG rejection: bad CRC32, bad Adler-32, truncated Adler-32, non-empty IEND, chunk before IHDR
    {
        const PpmImage pat = make_pattern_image(33u, 19u);
        auto valid_res = assets::encode_png_rgb24(pat.rgb, pat.width, pat.height);
        STRATUM_EXPECT_TRUE(valid_res.has_value());
        if (valid_res) {
            const std::vector<uint8_t>& valid = *valid_res;
            STRATUM_EXPECT_TRUE(assets::parse_png(valid, true).has_value());

            // 3a. Flip a bit in IHDR CRC32 (bytes 8..32 -> CRC at offset 29..32)
            {
                std::vector<uint8_t> bad = valid;
                bad[32] ^= 0x01u;
                auto res = assets::parse_png(bad, true);
                STRATUM_EXPECT_FALSE(res.has_value());
                if (!res) {
                    STRATUM_EXPECT_EQ(static_cast<int>(res.error().code), static_cast<int>(ErrorCode::ParseError));
                }
            }

            // Locate IDAT and IEND chunk offsets
            size_t idat_off = 0u;
            size_t iend_off = 0u;
            size_t pos = 8u;
            while (pos + 12u <= valid.size()) {
                const uint32_t clen = read_be32(valid.data() + pos);
                if (std::memcmp(valid.data() + pos + 4u, "IDAT", 4u) == 0) idat_off = pos;
                if (std::memcmp(valid.data() + pos + 4u, "IEND", 4u) == 0) iend_off = pos;
                pos += 12u + static_cast<size_t>(clen);
            }
            STRATUM_EXPECT_TRUE(idat_off > 8u && iend_off > idat_off);

            // 3b. Flip a bit in IDAT CRC32
            {
                std::vector<uint8_t> bad = valid;
                const uint32_t clen = read_be32(bad.data() + idat_off);
                bad[idat_off + 8u + clen] ^= 0x80u;
                auto res = assets::parse_png(bad, true);
                STRATUM_EXPECT_FALSE(res.has_value());
                if (!res) {
                    STRATUM_EXPECT_EQ(static_cast<int>(res.error().code), static_cast<int>(ErrorCode::ParseError));
                }
            }

            // 3c. Flip Adler-32 byte inside IDAT AND recompute valid IDAT CRC32 -> inflate_zlib MUST reject
            {
                std::vector<uint8_t> bad = valid;
                const uint32_t clen = read_be32(bad.data() + idat_off);
                bad[idat_off + 8u + clen - 1u] ^= 0x01u;
                const uint32_t new_crc = test_crc32(bad.data() + idat_off + 4u, 4u + clen);
                write_be32(bad.data() + idat_off + 8u + clen, new_crc);
                auto res = assets::parse_png(bad, true);
                STRATUM_EXPECT_FALSE(res.has_value());
                if (!res) {
                    STRATUM_EXPECT_EQ(static_cast<int>(res.error().code), static_cast<int>(ErrorCode::ParseError));
                }
            }

            // 3d. Strip 4-byte Adler-32 trailer from IDAT AND fix IDAT length + CRC32 -> inflate_zlib MUST reject
            {
                const uint32_t clen = read_be32(valid.data() + idat_off);
                STRATUM_EXPECT_TRUE(clen > 6u);
                const uint32_t new_clen = clen - 4u;
                std::vector<uint8_t> bad;
                bad.insert(bad.end(), valid.begin(), valid.begin() + static_cast<std::ptrdiff_t>(idat_off));
                const size_t new_idat = bad.size();
                bad.resize(new_idat + 8u + new_clen + 4u);
                write_be32(bad.data() + new_idat, new_clen);
                std::memcpy(bad.data() + new_idat + 4u, "IDAT", 4u);
                std::memcpy(bad.data() + new_idat + 8u, valid.data() + idat_off + 8u, new_clen);
                const uint32_t new_crc = test_crc32(bad.data() + new_idat + 4u, 4u + new_clen);
                write_be32(bad.data() + new_idat + 8u + new_clen, new_crc);
                bad.insert(bad.end(), valid.begin() + static_cast<std::ptrdiff_t>(iend_off), valid.end());

                auto res = assets::parse_png(bad, true);
                STRATUM_EXPECT_FALSE(res.has_value());
                if (!res) {
                    STRATUM_EXPECT_EQ(static_cast<int>(res.error().code), static_cast<int>(ErrorCode::ParseError));
                }
            }

            // 3e. Non-empty IEND chunk (with valid CRC32) MUST reject
            {
                std::vector<uint8_t> bad(valid.begin(), valid.begin() + static_cast<std::ptrdiff_t>(iend_off));
                const size_t off = bad.size();
                bad.resize(off + 13u);
                write_be32(bad.data() + off, 1u);
                std::memcpy(bad.data() + off + 4u, "IEND", 4u);
                bad[off + 8u] = 0xAAu;
                write_be32(bad.data() + off + 9u, test_crc32(bad.data() + off + 4u, 5u));
                auto res = assets::parse_png(bad, true);
                STRATUM_EXPECT_FALSE(res.has_value());
                if (!res) {
                    STRATUM_EXPECT_EQ(static_cast<int>(res.error().code), static_cast<int>(ErrorCode::ParseError));
                }
            }

            // 3f. Valid-CRC chunk appearing BEFORE IHDR MUST reject
            {
                std::vector<uint8_t> bad(valid.begin(), valid.begin() + 8);
                const size_t off = bad.size();
                bad.resize(off + 13u);
                write_be32(bad.data() + off, 1u);
                std::memcpy(bad.data() + off + 4u, "tEXt", 4u);
                bad[off + 8u] = 'x';
                write_be32(bad.data() + off + 9u, test_crc32(bad.data() + off + 4u, 5u));
                bad.insert(bad.end(), valid.begin() + 8, valid.end());
                auto res = assets::parse_png(bad, true);
                STRATUM_EXPECT_FALSE(res.has_value());
                if (!res) {
                    STRATUM_EXPECT_EQ(static_cast<int>(res.error().code), static_cast<int>(ErrorCode::ParseError));
                }
            }
        }
    }

    // 4. Malformed PPM rejection (strict digit-only dimensions, 16384 / 256 MiB cap, truncation)
    {
        const std::filesystem::path dir = make_temp_dir("ppm_hardening");
        auto write_raw = [&](std::string_view name, std::string_view content) {
            const std::filesystem::path p = dir / name;
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
            return p;
        };

        const auto p_garbage = write_raw("garbage_dim.ppm", "P6\n640abc 4\n255\n0123456789abcdef");
        auto r_garbage = load_ppm(p_garbage);
        STRATUM_EXPECT_FALSE(r_garbage.has_value());
        if (!r_garbage) {
            STRATUM_EXPECT_EQ(static_cast<int>(r_garbage.error().code), static_cast<int>(ErrorCode::ParseError));
        }

        const auto p_over_dim = write_raw("over_dim.ppm", "P6\n20000 1\n255\n123");
        auto r_over_dim = load_ppm(p_over_dim);
        STRATUM_EXPECT_FALSE(r_over_dim.has_value());
        if (!r_over_dim) {
            STRATUM_EXPECT_EQ(static_cast<int>(r_over_dim.error().code), static_cast<int>(ErrorCode::ParseError));
        }

        const auto p_over_budget = write_raw("over_budget.ppm", "P6\n10000 10000\n255\n123");
        auto r_over_budget = load_ppm(p_over_budget);
        STRATUM_EXPECT_FALSE(r_over_budget.has_value());
        if (!r_over_budget) {
            STRATUM_EXPECT_EQ(static_cast<int>(r_over_budget.error().code), static_cast<int>(ErrorCode::ParseError));
        }

        const auto p_trunc = write_raw("truncated.ppm", "P6\n16 16\n255\nabc");
        auto r_trunc = load_ppm(p_trunc);
        STRATUM_EXPECT_FALSE(r_trunc.has_value());
        if (!r_trunc) {
            STRATUM_EXPECT_EQ(static_cast<int>(r_trunc.error().code), static_cast<int>(ErrorCode::ParseError));
        }

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(SoftwareRhi_GoldenManifestAndNegativePerturbationGate) {
    const std::filesystem::path manifest_path = find_golden_manifest_path();
    const std::filesystem::path manifest_dir = manifest_path.parent_path();
    auto manifest_res = load_golden_manifest(manifest_path);
    STRATUM_EXPECT_TRUE(manifest_res.has_value());
    if (!manifest_res) {
        return;
    }

    VisualEvalOptions opts{};
    if (const char* env_diff = std::getenv("STRATUM_VISUAL_DIFF_DIR"); env_diff && env_diff[0] != '\0') {
        opts.diff_dir = env_diff;
    }

    // 1. Positive gate: all 6 Software-compatible canonical scenes pass deterministic Software RHI goldens
    const VisualTestReport rep = run_golden_manifest_software(*manifest_res, manifest_dir, opts);
    STRATUM_EXPECT_EQ(rep.total_cases, 6u);
    STRATUM_EXPECT_EQ(rep.passed_cases, 6u);
    STRATUM_EXPECT_EQ(rep.failed_cases, 0u);
    STRATUM_EXPECT_TRUE(rep.passed);
    STRATUM_EXPECT_EQ(rep.leaked_bytes_after_teardown, 0ULL);
    for (const VisualCaseResult& cr : rep.cases) {
        STRATUM_EXPECT_TRUE(cr.passed);
        STRATUM_EXPECT_TRUE(cr.metrics.ssim >= 0.99);
        STRATUM_EXPECT_TRUE(cr.metrics.psnr_db >= 40.0);
        for (const RoiEvalResult& rr : cr.roi_results) {
            STRATUM_EXPECT_TRUE(rr.passed);
        }
    }

    // 2. Explicit negative perturbation test: alter material albedo + sun light intensity
    //    and confirm visual gate FAILS with degraded PSNR/SSIM and writes a valid side-by-side diff PPM.
    const std::filesystem::path neg_dir = make_temp_dir("negative_perturbation");
    const GoldenCaseSpec& pbr_spec = manifest_res->cases[0];
    STRATUM_EXPECT_EQ(pbr_spec.name, std::string("pbr_materials_shadows"));

    auto doc_res = build_golden_scene_document(pbr_spec.scene_id, pbr_spec.seed, pbr_spec.camera);
    STRATUM_EXPECT_TRUE(doc_res.has_value());
    if (doc_res) {
        scene::SceneDocument perturbed = *doc_res;
        for (scene::SceneLight& l : perturbed.lights) {
            if (l.name == "Sun") {
                l.intensity = 7.5f;
                l.dir = Float3{0.55f, -1.0f, -0.35f};
                l.color = Float3{1.0f, 0.55f, 0.40f};
            }
        }
        for (scene::SceneEntity& e : perturbed.entities) {
            if (e.name == "TerracottaSphere" && e.material.has_value()) {
                e.material->albedo = Float4{0.96f, 0.12f, 0.92f, 1.0f};
            }
            if (e.name == "EmeraldSphere" && e.material.has_value()) {
                e.material->albedo = Float4{0.95f, 0.92f, 0.12f, 1.0f};
            }
            if (e.name == "CobaltPillar" && e.material.has_value()) {
                e.material->albedo = Float4{0.95f, 0.20f, 0.15f, 1.0f};
            }
            if (e.name == "ShadowBackdropWall" && e.material.has_value()) {
                e.material->albedo = Float4{0.12f, 0.16f, 0.24f, 1.0f};
            }
        }

        auto rendered = render_golden_case_software(pbr_spec, manifest_dir, &perturbed);
        STRATUM_EXPECT_TRUE(rendered.has_value());
        if (rendered) {
            VisualEvalOptions neg_opts{};
            neg_opts.diff_dir = neg_dir;
            neg_opts.use_gpu_thresholds = false;
            neg_opts.diff_amplify = 4u;

            const VisualCaseResult neg_res = evaluate_visual_case(
                pbr_spec, manifest_dir, "software", *rendered, neg_opts);
            STRATUM_EXPECT_FALSE(neg_res.passed);
            STRATUM_EXPECT_TRUE(!neg_res.failure_reasons.empty());
            STRATUM_EXPECT_TRUE(neg_res.metrics.psnr_db < 30.0);
            STRATUM_EXPECT_TRUE(neg_res.metrics.ssim < 0.97);
            STRATUM_EXPECT_TRUE(neg_res.metrics.rmse > 8.0);
            STRATUM_EXPECT_TRUE(neg_res.metrics.max_channel_delta > 40u);
            STRATUM_EXPECT_TRUE(!neg_res.diff_path.empty());
            STRATUM_EXPECT_TRUE(!neg_res.heatmap_path.empty());

            // Verify side-by-side diff PPM exists, is non-empty, and loads cleanly
            auto diff_img = load_ppm(neg_res.diff_path);
            STRATUM_EXPECT_TRUE(diff_img.has_value());
            if (diff_img) {
                STRATUM_EXPECT_EQ(diff_img->width, pbr_spec.width * 3u + 4u);
                STRATUM_EXPECT_EQ(diff_img->height, pbr_spec.height + 16u);
            }
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(neg_dir, ec);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main(int argc, char** argv) {
    // Support standalone CLI manifest execution for CPU-only & Windows MSVC CI gates
    std::filesystem::path manifest_path;
    std::filesystem::path diff_dir;
    std::string json_out;
    std::string case_filter;
    bool cli_mode = false;
    bool update_golden = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--manifest" && i + 1 < argc) {
            manifest_path = argv[++i];
            cli_mode = true;
        } else if (arg == "--diff-dir" && i + 1 < argc) {
            diff_dir = argv[++i];
            cli_mode = true;
        } else if (arg == "--json" && i + 1 < argc) {
            json_out = argv[++i];
            cli_mode = true;
        } else if (arg == "--case" && i + 1 < argc) {
            case_filter = argv[++i];
            cli_mode = true;
        } else if (arg == "--update-golden") {
            update_golden = true;
            cli_mode = true;
        }
    }

    if (cli_mode) {
        if (json_out == "-") {
            stratum::set_log_stderr_only(true);
        }
        if (manifest_path.empty()) {
            manifest_path = find_golden_manifest_path();
        }
        auto mres = load_golden_manifest(manifest_path);
        if (!mres) {
            std::fprintf(stderr, "Failed to load manifest '%s': %s\n",
                         manifest_path.string().c_str(), mres.error().message.c_str());
            return 1;
        }
        const std::filesystem::path manifest_dir = manifest_path.has_parent_path()
            ? manifest_path.parent_path()
            : std::filesystem::current_path();

        VisualEvalOptions opts{};
        opts.diff_dir = diff_dir;
        opts.update_golden = update_golden;
        opts.always_write_diffs = false; // only emit diffs on failure in CPU CI mode

        VisualTestReport rep = run_golden_manifest_software(*mres, manifest_dir, opts, case_filter);
        rep.manifest_path = manifest_path.string();
        if (json_out == "-") {
            const std::string text = format_visual_report_json(rep, 2);
            std::fwrite(text.data(), 1u, text.size(), stdout);
            std::fputc('\n', stdout);
        } else {
            if (!json_out.empty()) {
                if (auto wst = write_visual_report_json(json_out, rep); !wst) {
                    std::fprintf(stderr, "Failed writing visual report JSON '%s': %s\n",
                                 json_out.c_str(), wst.error().message.c_str());
                    return 1;
                }
            }
            for (const auto& cr : rep.cases) {
                const double psnr = std::isfinite(cr.metrics.psnr_db) ? cr.metrics.psnr_db : 999.0;
                std::printf("[%s] %-32s | software | psnr=%6.2fdB | ssim=%.5f | rmse=%5.2f\n",
                            cr.passed ? "PASS" : "FAIL",
                            cr.name.c_str(), psnr, cr.metrics.ssim, cr.metrics.rmse);
                if (!cr.passed) {
                    for (const std::string& reason : cr.failure_reasons) {
                        std::fprintf(stderr, "  [FAIL] %s: %s\n", cr.name.c_str(), reason.c_str());
                    }
                    if (!cr.diff_path.empty()) {
                        std::fprintf(stderr, "  [DIFF] %s\n", cr.diff_path.c_str());
                    }
                }
            }
            std::printf("VisualRegressionCPU | cases=%u/%u | leaked=%llu | status=%s\n",
                        rep.passed_cases, rep.total_cases,
                        static_cast<unsigned long long>(rep.leaked_bytes_after_teardown),
                        rep.passed ? "PASS" : "FAIL");
        }
        return rep.passed ? 0 : 1;
    }

    const int rc = stratum::run_all_tests();
    if (MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak after test_visual_regression_cpu: %llu live bytes\n",
                     static_cast<unsigned long long>(MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
