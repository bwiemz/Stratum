#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/test/visual_regression.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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
    STRATUM_EXPECT_EQ(loaded->cases.size(), 5u);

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
            STRATUM_EXPECT_EQ(reloaded->cases[i].golden_path, loaded->cases[i].golden_path);
            STRATUM_EXPECT_EQ(reloaded->cases[i].vulkan_golden_path, loaded->cases[i].vulkan_golden_path);
            STRATUM_EXPECT_EQ(reloaded->cases[i].rois.size(), loaded->cases[i].rois.size());
            STRATUM_EXPECT_NEAR(reloaded->cases[i].thresholds.min_psnr_db,
                                loaded->cases[i].thresholds.min_psnr_db, 1e-6);
            STRATUM_EXPECT_NEAR(reloaded->cases[i].thresholds.min_ssim,
                                loaded->cases[i].thresholds.min_ssim, 1e-6);
            STRATUM_EXPECT_NEAR(reloaded->cases[i].vulkan_thresholds.min_psnr_db,
                                loaded->cases[i].vulkan_thresholds.min_psnr_db, 1e-6);
            STRATUM_EXPECT_NEAR(reloaded->cases[i].vulkan_thresholds.min_ssim,
                                loaded->cases[i].vulkan_thresholds.min_ssim, 1e-6);
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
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

    // 1. Positive gate: all 5 canonical scenes pass deterministic Software RHI goldens
    const VisualTestReport rep = run_golden_manifest_software(*manifest_res, manifest_dir, opts);
    STRATUM_EXPECT_EQ(rep.total_cases, 5u);
    STRATUM_EXPECT_EQ(rep.passed_cases, 5u);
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
