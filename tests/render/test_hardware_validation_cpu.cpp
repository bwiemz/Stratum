#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/render/hardware_validation.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

using namespace stratum;
using namespace stratum::render;

namespace {

struct TempDirGuard {
    std::filesystem::path dir;

    explicit TempDirGuard(std::string_view tag) {
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const std::filesystem::path base(STRATUM_BINARY_DIR);
#else
        const std::filesystem::path base = std::filesystem::current_path(ec);
#endif
        dir = base / ("tmp_hw_val_cpu_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::vector<uint8_t> make_gradient_rgba8(uint32_t w, uint32_t h) {
    std::vector<uint8_t> buf(static_cast<size_t>(w) * h * 4u, 255u);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            buf[o + 0u] = static_cast<uint8_t>((x * 255u) / std::max(1u, w - 1u));
            buf[o + 1u] = static_cast<uint8_t>((y * 255u) / std::max(1u, h - 1u));
            buf[o + 2u] = static_cast<uint8_t>(((x + y) * 127u) / std::max(1u, w + h - 2u));
            buf[o + 3u] = 255u;
        }
    }
    return buf;
}

std::vector<float> make_gradient_rgba32f(uint32_t w, uint32_t h) {
    std::vector<float> buf(static_cast<size_t>(w) * h * 4u, 1.0f);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            buf[o + 0u] = 2.5f * (static_cast<float>(x) / static_cast<float>(std::max(1u, w - 1u)));
            buf[o + 1u] = 1.8f * (static_cast<float>(y) / static_cast<float>(std::max(1u, h - 1u)));
            buf[o + 2u] = 0.25f + 0.75f * (static_cast<float>(x + y) / static_cast<float>(std::max(1u, w + h - 2u)));
            buf[o + 3u] = 1.0f;
        }
    }
    return buf;
}

} // namespace

STRATUM_TEST(PixelIntegrityDetectsBlackUniformNanInfAndValidFrames) {
    constexpr uint32_t kW = 32u;
    constexpr uint32_t kH = 32u;

    // 1. Valid rich RGBA8 gradient passes cleanly
    const auto valid_u8 = make_gradient_rgba8(kW, kH);
    const PixelIntegrityStats ok_u8 = analyze_rgba8_pixels(valid_u8, kW, kH);
    STRATUM_EXPECT_TRUE(ok_u8.passed);
    STRATUM_EXPECT_FALSE(ok_u8.is_black_frame);
    STRATUM_EXPECT_FALSE(ok_u8.is_uniform_frame);
    STRATUM_EXPECT_EQ(ok_u8.pixel_count, static_cast<uint64_t>(kW * kH));
    STRATUM_EXPECT_TRUE(ok_u8.dynamic_range > 100.0);
    STRATUM_EXPECT_TRUE(ok_u8.luma_stddev > 20.0);
    STRATUM_EXPECT_TRUE(ok_u8.unique_luma_levels > 32u);

    // 2. Negative: Black frame rejected
    std::vector<uint8_t> black_u8(static_cast<size_t>(kW) * kH * 4u, 0u);
    const PixelIntegrityStats blk = analyze_rgba8_pixels(black_u8, kW, kH);
    STRATUM_EXPECT_FALSE(blk.passed);
    STRATUM_EXPECT_TRUE(blk.is_black_frame);
    STRATUM_EXPECT_FALSE(blk.failure_reason.empty());

    // 3. Negative: Uniform solid mid-gray frame rejected
    std::vector<uint8_t> uniform_u8(static_cast<size_t>(kW) * kH * 4u, 128u);
    const PixelIntegrityStats uni = analyze_rgba8_pixels(uniform_u8, kW, kH);
    STRATUM_EXPECT_FALSE(uni.passed);
    STRATUM_EXPECT_FALSE(uni.is_black_frame);
    STRATUM_EXPECT_TRUE(uni.is_uniform_frame);
    STRATUM_EXPECT_EQ(uni.unique_luma_levels, 1u);

    // 4. Negative: Blown-out pure white frame rejected
    std::vector<uint8_t> white_u8(static_cast<size_t>(kW) * kH * 4u, 255u);
    const PixelIntegrityStats wht = analyze_rgba8_pixels(white_u8, kW, kH);
    STRATUM_EXPECT_FALSE(wht.passed);
    STRATUM_EXPECT_TRUE(wht.is_uniform_frame);

    // 5. Negative: Empty / truncated payload rejected
    const PixelIntegrityStats bad_sz = analyze_rgba8_pixels(std::span<const uint8_t>(valid_u8.data(), 16u), kW, kH);
    STRATUM_EXPECT_FALSE(bad_sz.passed);

    // 6. Valid HDR RGBA32F passes cleanly
    const auto valid_f32 = make_gradient_rgba32f(kW, kH);
    const PixelIntegrityStats ok_f32 = analyze_rgba32f_pixels(valid_f32, kW, kH);
    STRATUM_EXPECT_TRUE(ok_f32.passed);
    STRATUM_EXPECT_TRUE(ok_f32.hdr_checked);
    STRATUM_EXPECT_EQ(ok_f32.nan_sample_count, 0ULL);
    STRATUM_EXPECT_EQ(ok_f32.inf_sample_count, 0ULL);
    STRATUM_EXPECT_TRUE(ok_f32.hdr_max_channel > 2.0);

    // 7. Negative: Single HDR NaN sample rejected
    auto nan_f32 = valid_f32;
    nan_f32[12u * 4u + 1u] = std::numeric_limits<float>::quiet_NaN();
    const PixelIntegrityStats nan_st = analyze_rgba32f_pixels(nan_f32, kW, kH);
    STRATUM_EXPECT_FALSE(nan_st.passed);
    STRATUM_EXPECT_EQ(nan_st.nan_sample_count, 1ULL);
    STRATUM_EXPECT_EQ(nan_st.inf_sample_count, 0ULL);

    // 8. Negative: HDR +Inf and -Inf samples rejected
    auto inf_f32 = valid_f32;
    inf_f32[5u * 4u + 0u] = std::numeric_limits<float>::infinity();
    inf_f32[9u * 4u + 2u] = -std::numeric_limits<float>::infinity();
    const PixelIntegrityStats inf_st = analyze_rgba32f_pixels(inf_f32, kW, kH);
    STRATUM_EXPECT_FALSE(inf_st.passed);
    STRATUM_EXPECT_EQ(inf_st.inf_sample_count, 2ULL);

    // 9. combine_ldr_and_hdr_integrity fails when LDR looks fine but HDR contains NaN!
    const PixelIntegrityStats merged = combine_ldr_and_hdr_integrity(ok_u8, nan_st);
    STRATUM_EXPECT_FALSE(merged.passed);
    STRATUM_EXPECT_TRUE(merged.hdr_checked);
    STRATUM_EXPECT_EQ(merged.nan_sample_count, 1ULL);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(ImageParityMetricsAndCrossGpuEvaluation) {
    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 48u;
    const auto img_a = make_gradient_rgba8(kW, kH);

    // 1. Bit-exact identical images
    const ImageParityMetrics exact = compare_rgba8_images(img_a, kW, kH, img_a, kW, kH, 4u);
    STRATUM_EXPECT_TRUE(exact.dimensions_match);
    STRATUM_EXPECT_EQ(exact.psnr_db, 999.0);
    STRATUM_EXPECT_EQ(exact.ssim, 1.0);
    STRATUM_EXPECT_EQ(exact.mae, 0.0);
    STRATUM_EXPECT_EQ(exact.rmse, 0.0);
    STRATUM_EXPECT_EQ(exact.max_channel_diff, 0u);

    // 2. Mild cross-driver rounding perturbation (+/-2 on 20% of pixels) -> strong parity PASS
    auto img_mild = img_a;
    for (size_t p = 0u; p < static_cast<size_t>(kW) * kH; p += 5u) {
        const size_t o = p * 4u;
        img_mild[o + 0u] = static_cast<uint8_t>(std::min(255, static_cast<int>(img_mild[o + 0u]) + 2));
        img_mild[o + 1u] = static_cast<uint8_t>(std::max(0, static_cast<int>(img_mild[o + 1u]) - 1));
    }
    const CrossGpuParityFeatureResult pass_res = evaluate_cross_gpu_feature_parity(
        kValFeaturePbrCsm, img_a, kW, kH, img_mild, kW, kH, false, 35.0, 0.98, 4u, "mild delta");
    STRATUM_EXPECT_TRUE(pass_res.passed);
    STRATUM_EXPECT_TRUE(pass_res.metrics.psnr_db > 42.0);
    STRATUM_EXPECT_TRUE(pass_res.metrics.ssim > 0.995);
    STRATUM_EXPECT_EQ(pass_res.metrics.max_channel_diff, 2u);

    // 3. Negative: Inverted / corrupted driver image -> parity FAIL
    auto img_bad = img_a;
    for (size_t i = 0u; i < img_bad.size(); i += 4u) {
        img_bad[i + 0u] = static_cast<uint8_t>(255u - img_bad[i + 0u]);
        img_bad[i + 1u] = static_cast<uint8_t>(255u - img_bad[i + 1u]);
        img_bad[i + 2u] = static_cast<uint8_t>(255u - img_bad[i + 2u]);
    }
    const CrossGpuParityFeatureResult fail_res = evaluate_cross_gpu_feature_parity(
        kValFeaturePbrCsm, img_a, kW, kH, img_bad, kW, kH, false, 24.0, 0.90, 4u, "inverted");
    STRATUM_EXPECT_FALSE(fail_res.passed);
    STRATUM_EXPECT_TRUE(fail_res.metrics.psnr_db < 12.0);
    STRATUM_EXPECT_FALSE(fail_res.failure_reason.empty());

    // 4. Negative: Mismatched dimensions -> parity FAIL
    const auto img_small = make_gradient_rgba8(16u, 16u);
    const CrossGpuParityFeatureResult dim_fail = evaluate_cross_gpu_feature_parity(
        kValFeatureVgeoVt, img_a, kW, kH, img_small, 16u, 16u, false, 24.0, 0.90, 4u);
    STRATUM_EXPECT_FALSE(dim_fail.passed);
    STRATUM_EXPECT_FALSE(dim_fail.metrics.dimensions_match);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(JsonRoundTripAndStrictParserRejection) {
    HardwareRenderValidationReport orig{};
    orig.schema_version = kHardwareValidationSchemaVersion;
    orig.requested_backend = "all";
    orig.all_gpus_requested = true;
    orig.sync_validation_requested = true;
    orig.strict_mode = true;
    orig.cpu_only_build = false;
    orig.width = 320u;
    orig.height = 180u;
    orig.total_devices = 1u;
    orig.passed_devices = 1u;
    orig.failed_devices = 0u;
    orig.total_feature_runs = 1u;
    orig.passed_feature_runs = 1u;
    orig.failed_feature_runs = 0u;
    orig.passed = true;

    HardwareDeviceValidationResult dev{};
    dev.device_id = "vulkan:gpu0";
    dev.backend = "vulkan";
    dev.gpu_index = 0;
    dev.device_name = "Synthetic Blackwell RTX";
    dev.vendor_id = 0x10DEu;
    dev.vendor_name = "NVIDIA";
    dev.driver_name = "NVIDIA";
    dev.driver_info = "595.58";
    dev.api_version = "1.4.350";
    dev.dedicated_vram_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    dev.hardware_accelerated = true;
    dev.vk_validation_enabled = true;
    dev.vk_sync_validation_enabled = true;
    dev.passed_features = 1u;
    dev.passed = true;
    dev.validation_probe.validation_layer_available = true;
    dev.validation_probe.sync_validation_available = true;
    dev.validation_probe.best_practices_available = true;
    dev.validation_probe.best_practices_probed = true;
    dev.validation_probe.best_practices_active = true;
    dev.validation_probe.best_practices_detail = "Active";
    dev.validation_probe.gpu_assisted_probed = true;
    dev.validation_probe.gpu_assisted_detail = "Unavailable";
    dev.active_hardware_features = {"mesh_shader", "ray_query"};
    dev.fallback_hardware_features = {"sparse_residency_2d"};

    FeatureValidationResult feat{};
    feat.feature_id = std::string(kValFeaturePbrCsm);
    feat.display_name = std::string(hardware_validation_feature_display_name(kValFeaturePbrCsm));
    feat.executed = true;
    feat.passed = true;
    feat.hardware_path_active = true;
    feat.active_path = "vk_pbr_bindless+csm3";
    feat.detail = "main_draws=6";
    feat.frames_rendered = 2u;
    feat.render_ms = 12.5;
    feat.pixels = analyze_rgba8_pixels(make_gradient_rgba8(16u, 16u), 16u, 16u);
    dev.features.push_back(feat);
    orig.devices.push_back(dev);

    CrossGpuParityResult par{};
    par.device_a_id = "vulkan:gpu0";
    par.device_a_name = "GPU0";
    par.device_b_id = "vulkan:gpu1";
    par.device_b_name = "GPU1";
    par.avg_psnr_db = 41.25;
    par.min_psnr_db = 41.25;
    par.avg_ssim = 0.992;
    par.min_ssim = 0.992;
    par.passed_features = 1u;
    par.passed = true;
    CrossGpuParityFeatureResult pf{};
    pf.feature_id = std::string(kValFeaturePbrCsm);
    pf.metrics.dimensions_match = true;
    pf.metrics.width_a = 320u; pf.metrics.height_a = 180u;
    pf.metrics.width_b = 320u; pf.metrics.height_b = 180u;
    pf.metrics.psnr_db = 41.25;
    pf.metrics.ssim = 0.992;
    pf.metrics.mae = 0.85;
    pf.metrics.rmse = 2.21;
    pf.metrics.max_channel_diff = 9u;
    pf.metrics.channel_threshold = 4u;
    pf.metrics.pct_pixels_over_threshold = 0.5;
    pf.min_psnr_db = 24.0;
    pf.min_ssim = 0.90;
    pf.passed = true;
    pf.note = "Shared shading parity";
    par.features.push_back(pf);
    orig.cross_gpu_parity.push_back(par);

    const std::string json_txt = to_json(orig, 2);
    auto parsed = parse_hardware_validation_report_json(json_txt);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    if (parsed) {
        STRATUM_EXPECT_TRUE(*parsed == orig);
    }

    // Strict negative parser checks
    STRATUM_EXPECT_FALSE(parse_hardware_validation_report_json("{not valid json").has_value());
    STRATUM_EXPECT_FALSE(parse_hardware_validation_report_json("[]").has_value());

    // Unsupported schema version
    auto bad_ver = scene::parse_json(json_txt);
    STRATUM_EXPECT_TRUE(bad_ver.has_value());
    if (bad_ver) {
        bad_ver->set("schema_version", 99u);
        STRATUM_EXPECT_FALSE(parse_hardware_validation_report_json(scene::dump_json(*bad_ver)).has_value());
    }

    // Invalid requested_backend
    auto bad_backend = scene::parse_json(json_txt);
    if (bad_backend) {
        bad_backend->set("requested_backend", "directx8");
        STRATUM_EXPECT_FALSE(parse_hardware_validation_report_json(scene::dump_json(*bad_backend)).has_value());
    }

    // Unknown feature_id inside device.features
    auto bad_feat = scene::parse_json(json_txt);
    if (bad_feat) {
        bad_feat->find("devices")->array_val[0].find("features")->array_val[0].set("feature_id", "bogus_feature");
        STRATUM_EXPECT_FALSE(parse_hardware_validation_report_json(scene::dump_json(*bad_feat)).has_value());
    }

    // Inconsistent device counts
    auto bad_cnt = scene::parse_json(json_txt);
    if (bad_cnt) {
        bad_cnt->set("passed_devices", 5u);
        STRATUM_EXPECT_FALSE(parse_hardware_validation_report_json(scene::dump_json(*bad_cnt)).has_value());
    }

    // Inconsistent feature run totals
    auto bad_frun = scene::parse_json(json_txt);
    if (bad_frun) {
        bad_frun->set("total_feature_runs", 9u);
        STRATUM_EXPECT_FALSE(parse_hardware_validation_report_json(scene::dump_json(*bad_frun)).has_value());
    }

    // Unknown feature_id inside cross_gpu_parity[].features[]
    auto bad_pf = scene::parse_json(json_txt);
    if (bad_pf) {
        bad_pf->find("cross_gpu_parity")->array_val[0].find("features")->array_val[0].set("feature_id", "bogus_parity_feat");
        STRATUM_EXPECT_FALSE(parse_hardware_validation_report_json(scene::dump_json(*bad_pf)).has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(SoftwareHardwareValidationAll9CasesAndMcpCpuOnlyParity) {
    TempDirGuard tmp("sw_all");

    // 1. Run all 9 validation cases on SoftwareRhiBackend with capture saving
    HardwareRenderValidationConfig cfg{};
    cfg.backend = "software";
    cfg.strict = true;
    cfg.width = 160u;
    cfg.height = 90u;
    cfg.save_captures_dir = tmp.dir / "captures";
#if defined(STRATUM_SOURCE_DIR)
    cfg.project_root = STRATUM_SOURCE_DIR;
#endif

    auto rep_res = run_software_hardware_validation(cfg);
    STRATUM_EXPECT_TRUE(rep_res.has_value());
    if (rep_res) {
        const auto& rep = *rep_res;
        if (!rep.passed) {
            for (const auto& d : rep.devices) {
                for (const auto& f : d.features) {
                    if (!f.passed) {
                        std::fprintf(stderr, "  [SW FAIL %s] %s\n",
                                     f.feature_id.c_str(),
                                     f.failure_reasons.empty() ? "unknown" : f.failure_reasons.front().c_str());
                    }
                }
            }
        }
        STRATUM_EXPECT_TRUE(rep.passed);
        STRATUM_EXPECT_EQ(rep.total_devices, 1u);
        STRATUM_EXPECT_EQ(rep.passed_devices, 1u);
        STRATUM_EXPECT_EQ(rep.total_feature_runs, 9u);
        STRATUM_EXPECT_EQ(rep.passed_feature_runs, 9u);
        STRATUM_EXPECT_EQ(rep.failed_feature_runs, 0u);
        STRATUM_EXPECT_EQ(rep.leaked_bytes_after_teardown, 0ULL);

        for (const auto& f : rep.devices[0].features) {
            STRATUM_EXPECT_TRUE(f.executed);
            STRATUM_EXPECT_TRUE(f.passed);
            STRATUM_EXPECT_TRUE(f.pixels.passed);
            STRATUM_EXPECT_FALSE(f.pixels.is_black_frame);
            STRATUM_EXPECT_FALSE(f.pixels.is_uniform_frame);
            STRATUM_EXPECT_EQ(f.leaked_bytes_after_pass, 0ULL);
            STRATUM_EXPECT_FALSE(f.capture_path.empty());
            STRATUM_EXPECT_TRUE(std::filesystem::is_regular_file(f.capture_path));
        }

        // Write and round-trip JSON report on disk
        const std::filesystem::path rep_file = tmp.dir / "sw_report.json";
        STRATUM_EXPECT_TRUE(write_hardware_validation_report_json(rep_file, rep).has_value());
        auto rt = parse_hardware_validation_report_json(to_json(rep, 2));
        STRATUM_EXPECT_TRUE(rt.has_value() && *rt == rep);
    }

    // 2. Negative: unknown feature filter fails cleanly with InvalidArgument
    {
        HardwareRenderValidationConfig bad_cfg = cfg;
        bad_cfg.feature_filter = {"nonexistent_feature_xyz"};
        auto bad_res = run_software_hardware_validation(bad_cfg);
        STRATUM_EXPECT_FALSE(bad_res.has_value());
        if (!bad_res) {
            STRATUM_EXPECT_EQ(bad_res.error().code, ErrorCode::InvalidArgument);
        }
    }

    // 3. MCP `render.validate_hardware` in pure-CPU AuthoringSession (no GPU backend attached)
    {
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig scfg{};
        scfg.allow_missing_scene = true;
#if defined(STRATUM_SOURCE_DIR)
        scfg.project_dir = STRATUM_SOURCE_DIR;
#endif
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());
        STRATUM_EXPECT_TRUE(mcp::AuthoringSession::is_known_tool("render.validate_hardware"));

        // Default CPU-only call -> honest Software validation!
        scene::JsonValue args = scene::JsonValue::make_object();
        args.set("width", 128u);
        args.set("height", 72u);
        scene::JsonValue feats = scene::JsonValue::make_array();
        feats.push_back(std::string(kValFeaturePbrCsm));
        feats.push_back(std::string(kValFeatureSkinnedIk));
        feats.push_back(std::string(kValFeatureCustomMatUi));
        args.set("features", std::move(feats));
        args.set("output_report_path", (tmp.dir / "mcp_sw_report.json").string());

        auto res = sess.call_tool("render.validate_hardware", args);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res) {
            STRATUM_EXPECT_TRUE(res->find("passed")->bool_val);
            STRATUM_EXPECT_FALSE(res->find("gpu_backend_attached")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(res->find("passed_feature_runs")->number_val), 3u);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(res->find("leaked_bytes_after_teardown")->number_val), 0ULL);
            STRATUM_EXPECT_TRUE(std::filesystem::is_regular_file(tmp.dir / "mcp_sw_report.json"));
        }

        // Negative: requesting Vulkan, OpenGL, or explicit GPU selector in CPU-only session -> Unsupported!
        for (const char* gpu_backend : {"vulkan", "opengl"}) {
            scene::JsonValue bad_a = scene::JsonValue::make_object();
            bad_a.set("backend", gpu_backend);
            auto r_bad = sess.call_tool("render.validate_hardware", bad_a);
            STRATUM_EXPECT_FALSE(r_bad.has_value());
            if (!r_bad) {
                STRATUM_EXPECT_EQ(r_bad.error().code, ErrorCode::Unsupported);
            }
        }
        {
            scene::JsonValue bad_g = scene::JsonValue::make_object();
            bad_g.set("gpu", "0");
            auto r_bad = sess.call_tool("render.validate_hardware", bad_g);
            STRATUM_EXPECT_FALSE(r_bad.has_value());
            if (!r_bad) {
                STRATUM_EXPECT_EQ(r_bad.error().code, ErrorCode::Unsupported);
            }
        }
        {
            scene::JsonValue bad_sv = scene::JsonValue::make_object();
            bad_sv.set("sync_validation", true);
            auto r_bad = sess.call_tool("render.validate_hardware", bad_sv);
            STRATUM_EXPECT_FALSE(r_bad.has_value());
            if (!r_bad) {
                STRATUM_EXPECT_EQ(r_bad.error().code, ErrorCode::Unsupported);
            }
        }
        // Negative: invalid width/height/types rejected strictly with InvalidArgument!
        {
            scene::JsonValue bad_w = scene::JsonValue::make_object();
            bad_w.set("width", 0u);
            auto rw0 = sess.call_tool("render.validate_hardware", bad_w);
            STRATUM_EXPECT_FALSE(rw0.has_value());
            if (!rw0) STRATUM_EXPECT_EQ(rw0.error().code, ErrorCode::InvalidArgument);

            scene::JsonValue bad_h = scene::JsonValue::make_object();
            bad_h.set("height", 9999u);
            auto rh9 = sess.call_tool("render.validate_hardware", bad_h);
            STRATUM_EXPECT_FALSE(rh9.has_value());
            if (!rh9) STRATUM_EXPECT_EQ(rh9.error().code, ErrorCode::InvalidArgument);

            scene::JsonValue bad_wt = scene::JsonValue::make_object();
            bad_wt.set("width", "abc");
            auto rwt = sess.call_tool("render.validate_hardware", bad_wt);
            STRATUM_EXPECT_FALSE(rwt.has_value());
            if (!rwt) STRATUM_EXPECT_EQ(rwt.error().code, ErrorCode::InvalidArgument);

            scene::JsonValue bad_bt = scene::JsonValue::make_object();
            bad_bt.set("sync_validation", "yes");
            auto rbt = sess.call_tool("render.validate_hardware", bad_bt);
            STRATUM_EXPECT_FALSE(rbt.has_value());
            if (!rbt) STRATUM_EXPECT_EQ(rbt.error().code, ErrorCode::InvalidArgument);
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::test::run_all_tests();
}
