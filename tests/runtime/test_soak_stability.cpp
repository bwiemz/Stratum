#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/soak_harness.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool is_sanitizer_or_debug_build() noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || !defined(NDEBUG)
    return true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

bool is_sanitizer_build() noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

uint32_t env_soak_frames(uint32_t default_release, uint32_t default_san_debug) noexcept {
    if (const char* env = std::getenv("STRATUM_SOAK_FRAMES"); env && env[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env, &end, 10);
        if (end && *end == '\0' && v >= 100UL && v <= 500000UL) {
            return static_cast<uint32_t>(v);
        }
    }
    return is_sanitizer_or_debug_build() ? default_san_debug : default_release;
}

fs::path find_optional_aether_plugin() {
#ifdef STRATUM_BINARY_DIR
    const fs::path bin_root(STRATUM_BINARY_DIR);
    const std::string ext(stratum::core::os_shared_library_extension());
    const fs::path candidates[4] = {
        bin_root / "samples" / "aether_citadel" / "plugins" / ("libaether_game_plugin" + ext),
        bin_root / "samples" / "aether_citadel" / "plugins" / ("aether_game_plugin" + ext),
        bin_root / "samples" / "aether_citadel" / ("libaether_game_plugin" + ext),
        bin_root / "samples" / "aether_citadel" / ("aether_game_plugin" + ext)
    };
    std::error_code ec;
    for (const fs::path& c : candidates) {
        if (fs::exists(c, ec) && fs::is_regular_file(c, ec)) {
            return c;
        }
    }
#endif
    return {};
}

} // namespace

STRATUM_TEST(rank8_ols_linear_regression_and_percentiles_math) {
    // 1. Flat series -> exact 0.0 KiB / 1k frames
    const std::pair<double, double> flat_pts[5] = {
        {100.0, 4096.0}, {200.0, 4096.0}, {300.0, 4096.0}, {400.0, 4096.0}, {500.0, 4096.0}
    };
    STRATUM_EXPECT_NEAR(stratum::test::compute_ols_slope_kb_per_1k_frames(flat_pts), 0.0, 1e-9);

    // 2. Exact 2 KiB/frame linear leak -> 2000.0 KiB / 1k frames
    const std::pair<double, double> leak_pts[4] = {
        {100.0, 10240.0},
        {200.0, 10240.0 + 100.0 * 2048.0},
        {300.0, 10240.0 + 200.0 * 2048.0},
        {400.0, 10240.0 + 300.0 * 2048.0}
    };
    STRATUM_EXPECT_NEAR(stratum::test::compute_ols_slope_kb_per_1k_frames(leak_pts), 2000.0, 1e-6);

    // 3. Negative slope (-1 KiB/frame) -> -1000.0 KiB / 1k frames
    const std::pair<double, double> shrink_pts[3] = {
        {0.0, 1024.0 * 1000.0},
        {500.0, 1024.0 * 500.0},
        {1000.0, 0.0}
    };
    STRATUM_EXPECT_NEAR(stratum::test::compute_ols_slope_kb_per_1k_frames(shrink_pts), -1000.0, 1e-6);

    // 4. Degenerate < 2 samples -> 0.0
    const std::pair<double, double> single_pt[1] = {{100.0, 5000.0}};
    STRATUM_EXPECT_NEAR(stratum::test::compute_ols_slope_kb_per_1k_frames(single_pt), 0.0, 1e-9);
}

STRATUM_TEST(rank8_cpu_soak_3000_frames_full_churn_and_zero_leaks) {
    const uint32_t total_frames = env_soak_frames(3000u, 800u);
    const uint32_t warmup = std::min<uint32_t>(200u, total_frames / 4u);

    stratum::test::SoakConfig cfg{};
    cfg.backend_name = "software";
    cfg.frames = total_frames;
    cfg.warmup_frames = warmup;
    cfg.sample_interval = std::max<uint32_t>(25u, total_frames / 40u);
    cfg.entity_churn_interval = 10u;
    cfg.entity_churn_batch = 6u;
    cfg.save_restore_interval = std::max<uint32_t>(100u, total_frames / 6u);
    cfg.scene_reload_interval = 0u; // Synthetic scene has no disk path; disk reload tested on Aether Citadel below
    cfg.asset_evict_interval = 100u;
    cfg.nan_audit_interval = 50u;
    cfg.max_tracked_growth_kb = 128.0;
    cfg.max_tracked_slope_kb_per_1k = 64.0;
    cfg.max_tag_growth_kb = 128.0;
    if (is_sanitizer_build()) {
        // ASan quarantine / TSan shadow memory retain OS RSS intentionally; MemoryTracker stays 100% strict!
        cfg.max_rss_growth_mb = 0.0;
        cfg.max_rss_slope_kb_per_1k = 0.0;
    } else {
        cfg.max_rss_growth_mb = 32.0;
        cfg.max_rss_slope_kb_per_1k = 4096.0;
    }

    // Exercise SoftwareRhiBackend periodically inside the CPU soak as well!
    stratum::rhi::SoftwareRhiBackend sw_rhi;
    stratum::rhi::RhiDeviceConfig rcfg{};
    rcfg.preferred_backend = stratum::rhi::RhiBackendKind::Software;
    rcfg.headless = true;
    rcfg.width = 160u;
    rcfg.height = 90u;
    rcfg.shadow_map_size = 256u;
    STRATUM_EXPECT_TRUE(sw_rhi.init(rcfg).has_value());

    uint32_t sw_rendered = 0u;
    stratum::test::SoakHostHooks hooks{};
    hooks.on_after_step = [&](stratum::runtime::SimulationSession& sim, uint32_t f) -> stratum::Status {
        if ((f % 100u) == 0u || f + 1u == total_frames) {
            auto rres = sw_rhi.render_world(sim.world(), sim.assets());
            if (!rres) return std::unexpected(rres.error());
            ++sw_rendered;
        }
        return {};
    };
    hooks.on_shutdown = [&]() { sw_rhi.shutdown(); };

    auto res = stratum::test::run_cpu_soak(cfg, std::move(hooks));
    sw_rhi.shutdown();

    STRATUM_EXPECT_TRUE(res.has_value());
    if (res) {
        const auto& rep = *res;
        STRATUM_EXPECT_TRUE(sw_rendered >= 4u);
        STRATUM_EXPECT_EQ(rep.frames, total_frames);
        STRATUM_EXPECT_EQ(rep.nan_count, 0ULL);
        STRATUM_EXPECT_TRUE(rep.churn.entity_cycles >= 10ULL);
        STRATUM_EXPECT_EQ(rep.churn.entities_spawned, rep.churn.entities_despawned);
        STRATUM_EXPECT_TRUE(rep.churn.save_restore_cycles >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.churn.fault_injections_rejected >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.churn.asset_evictions >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.churn.ui_churn_cycles >= 5ULL);
        STRATUM_EXPECT_TRUE(rep.passed);
        if (!rep.passed) {
            for (const std::string& v : rep.violations) {
                std::fprintf(stderr, "  [CPU SOAK VIOLATION] %s\n", v.c_str());
            }
        }

        // Verify valid RFC-8259 JSON serialization roundtrip
        const std::string json_txt = stratum::test::format_soak_report_json(rep, 2);
        auto parsed = stratum::scene::parse_json(json_txt);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("passed") && parsed->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(parsed->find("per_tag_deltas") && parsed->find("per_tag_deltas")->is_array() &&
                                parsed->find("per_tag_deltas")->array_val.size() ==
                                    static_cast<size_t>(stratum::MemoryTag::Count));
            STRATUM_EXPECT_TRUE(parsed->find("rss_slope_kb_per_1k_frames") != nullptr);
            STRATUM_EXPECT_TRUE(parsed->find("tracked_slope_kb_per_1k_frames") != nullptr);
            STRATUM_EXPECT_TRUE(parsed->find("p99_frame_ms") != nullptr);
        }
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank8_cpu_soak_aether_citadel_courtyard_live) {
    const fs::path citadel_scene =
        fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene";
    STRATUM_EXPECT_TRUE(fs::exists(citadel_scene));

    const uint32_t total_frames = env_soak_frames(1200u, 360u);
    const uint32_t warmup = std::min<uint32_t>(120u, total_frames / 3u);

    stratum::test::SoakConfig cfg{};
    cfg.scene_path = citadel_scene;
    cfg.backend_name = "software";
    cfg.frames = total_frames;
    cfg.warmup_frames = warmup;
    cfg.sample_interval = std::max<uint32_t>(20u, total_frames / 24u);
    cfg.entity_churn_interval = 12u;
    cfg.entity_churn_batch = 4u;
    cfg.save_restore_interval = std::max<uint32_t>(100u, total_frames / 4u);
    cfg.scene_reload_interval = std::max<uint32_t>(150u, total_frames / 3u);
    cfg.asset_evict_interval = 90u;
    cfg.streaming_churn_interval = 30u;
    cfg.nan_audit_interval = 40u;
    cfg.max_tracked_growth_kb = 256.0;
    cfg.max_tracked_slope_kb_per_1k = 128.0;
    cfg.max_tag_growth_kb = 256.0;
    if (is_sanitizer_build()) {
        cfg.max_rss_growth_mb = 0.0;
        cfg.max_rss_slope_kb_per_1k = 0.0;
    } else {
        cfg.max_rss_growth_mb = 32.0;
        cfg.max_rss_slope_kb_per_1k = 4096.0;
    }

    if (const fs::path plugin = find_optional_aether_plugin(); !plugin.empty()) {
        cfg.plugin_paths.push_back(plugin);
    }

    auto res = stratum::test::run_cpu_soak(cfg);
    STRATUM_EXPECT_TRUE(res.has_value());
    if (res) {
        const auto& rep = *res;
        STRATUM_EXPECT_EQ(rep.nan_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.leaked_bytes_after_teardown, 0ULL);
        STRATUM_EXPECT_TRUE(rep.churn.scene_reloads >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.churn.bad_reloads_rejected >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.churn.save_restore_cycles >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.churn.fault_injections_rejected >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.churn.streaming_sweeps >= 4ULL);
        STRATUM_EXPECT_TRUE(rep.churn.asset_evictions >= 2ULL);
        STRATUM_EXPECT_TRUE(rep.passed);
        if (!rep.passed) {
            for (const std::string& v : rep.violations) {
                std::fprintf(stderr, "  [AETHER CPU SOAK VIOLATION] %s\n", v.c_str());
            }
        }
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank8_negative_leak_and_drift_detector_catches_monotonic_leak) {
    // Deliberately inject a monotonic 4 KiB/frame tracked leak under MemoryTag::Particles
    // inside a scoped soak test, verify the harness flags `passed == false` with exact
    // tracked growth, OLS slope, tag delta, and teardown leak violations, then release the
    // test buffers cleanly so the process exits with 0 live bytes!
    constexpr size_t kLeakBytesPerFrame = 4096u;
    std::vector<void*> injected_leaks;

    stratum::test::SoakConfig cfg{};
    cfg.backend_name = "software";
    cfg.frames = 120u;
    cfg.warmup_frames = 20u;
    cfg.sample_interval = 10u;
    cfg.entity_churn_interval = 0u;
    cfg.save_restore_interval = 0u;
    cfg.scene_reload_interval = 0u;
    cfg.asset_evict_interval = 0u;
    cfg.streaming_churn_interval = 0u;
    cfg.enable_cloth_hair_churn = false;
    cfg.enable_ui_churn = false;
    cfg.enable_nav_crowd_churn = false;
    cfg.max_rss_growth_mb = 0.0;
    cfg.max_rss_slope_kb_per_1k = 0.0;
    cfg.max_tracked_growth_kb = 64.0;
    cfg.max_tracked_slope_kb_per_1k = 128.0;
    cfg.max_tag_growth_kb = 64.0;
    cfg.require_zero_teardown_leaks = true;

    stratum::test::SoakHostHooks hooks{};
    hooks.on_after_step = [&](stratum::runtime::SimulationSession&, uint32_t f) -> stratum::Status {
        if (f >= 20u) {
            void* mem = stratum::tracked_alloc(kLeakBytesPerFrame, 16u, stratum::MemoryTag::Particles);
            if (!mem) {
                return std::unexpected(stratum::make_error(stratum::ErrorCode::OutOfMemory, "leak alloc failed"));
            }
            injected_leaks.push_back(mem);
        }
        return {};
    };

    auto res = stratum::test::run_cpu_soak(cfg, std::move(hooks));

    // Immediately free all injected test buffers BEFORE assertions so teardown is always 0 live bytes!
    for (void* p : injected_leaks) {
        stratum::tracked_free(p, kLeakBytesPerFrame, stratum::MemoryTag::Particles);
    }
    injected_leaks.clear();

    STRATUM_EXPECT_TRUE(res.has_value());
    if (res) {
        const auto& rep = *res;
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(rep.tracked_slope_kb_per_1k_frames > 3000.0);
        STRATUM_EXPECT_TRUE(rep.tracked_growth_kb > 300.0);
        STRATUM_EXPECT_TRUE(rep.leaked_bytes_after_teardown >= 100ULL * kLeakBytesPerFrame);

        bool saw_tracked_slope = false;
        bool saw_particles_tag = false;
        bool saw_teardown_leak = false;
        for (const std::string& v : rep.violations) {
            if (v.find("tracked_slope_kb_per_1k_frames") != std::string::npos) saw_tracked_slope = true;
            if (v.find("MemoryTag::Particles") != std::string::npos) saw_particles_tag = true;
            if (v.find("leaked_bytes_after_teardown") != std::string::npos) saw_teardown_leak = true;
        }
        STRATUM_EXPECT_TRUE(saw_tracked_slope);
        STRATUM_EXPECT_TRUE(saw_particles_tag);
        STRATUM_EXPECT_TRUE(saw_teardown_leak);
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank8_negative_nan_detector_catches_corrupt_transform) {
    stratum::test::SoakConfig cfg{};
    cfg.backend_name = "software";
    cfg.frames = 60u;
    cfg.warmup_frames = 10u;
    cfg.sample_interval = 20u;
    cfg.entity_churn_interval = 0u;
    cfg.save_restore_interval = 0u;
    cfg.scene_reload_interval = 0u;
    cfg.asset_evict_interval = 0u;
    cfg.streaming_churn_interval = 0u;
    cfg.nan_audit_interval = 10u;
    cfg.enable_cloth_hair_churn = false;
    cfg.enable_ui_churn = false;
    cfg.enable_nav_crowd_churn = false;
    cfg.max_rss_growth_mb = 0.0;
    cfg.max_rss_slope_kb_per_1k = 0.0;

    stratum::test::SoakHostHooks hooks{};
    hooks.on_after_step = [](stratum::runtime::SimulationSession& sim, uint32_t f) -> stratum::Status {
        if (f == 25u) {
            const stratum::ecs::Entity e = sim.world().create_entity();
            stratum::ecs::TransformComponent tf{};
            tf.position = {std::nanf(""), 0.0f, 0.0f};
            sim.world().add_component(e, tf);
        }
        return {};
    };

    auto res = stratum::test::run_cpu_soak(cfg, std::move(hooks));
    STRATUM_EXPECT_TRUE(res.has_value());
    if (res) {
        STRATUM_EXPECT_FALSE(res->passed);
        STRATUM_EXPECT_TRUE(res->nan_count > 0ULL);
        bool saw_nan = false;
        for (const std::string& v : res->violations) {
            if (v.find("nan_count") != std::string::npos) saw_nan = true;
        }
        STRATUM_EXPECT_TRUE(saw_nan);
        STRATUM_EXPECT_EQ(res->leaked_bytes_after_teardown, 0ULL);
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank8_invalid_warmup_and_insufficient_samples_rejected) {
    // 1. warmup_frames >= frames must be rejected by run_cpu_soak
    {
        stratum::test::SoakConfig cfg{};
        cfg.frames = 60u;
        cfg.warmup_frames = 60u;
        auto res = stratum::test::run_cpu_soak(cfg);
        STRATUM_EXPECT_FALSE(res.has_value());
        if (!res) {
            STRATUM_EXPECT_EQ(res.error().code, stratum::ErrorCode::InvalidArgument);
        }
    }
    // 2. frames < 2 must be rejected by run_cpu_soak
    {
        stratum::test::SoakConfig cfg{};
        cfg.frames = 1u;
        cfg.warmup_frames = 0u;
        auto res = stratum::test::run_cpu_soak(cfg);
        STRATUM_EXPECT_FALSE(res.has_value());
        if (!res) {
            STRATUM_EXPECT_EQ(res.error().code, stratum::ErrorCode::InvalidArgument);
        }
    }
    // 3. SoakAnalyzer::finalize() with < 2 post-warmup samples must fail explicitly
    {
        stratum::test::SoakConfig cfg{};
        cfg.frames = 60u;
        cfg.warmup_frames = 59u;
        cfg.max_rss_growth_mb = 32.0;
        cfg.max_rss_slope_kb_per_1k = 4096.0;
        stratum::test::SoakAnalyzer an;
        an.begin(cfg);
        stratum::test::SoakSample only{};
        only.frame = 59u;
        only.rss_bytes = 200ULL * 1024ULL * 1024ULL;
        only.peak_rss_bytes = only.rss_bytes;
        an.record_sample_raw(only);
        const stratum::test::SoakReport rep = an.finalize(0ULL);
        STRATUM_EXPECT_FALSE(rep.passed);
        bool saw_insufficient = false;
        for (const std::string& v : rep.violations) {
            if (v.find("insufficient_post_warmup_samples") != std::string::npos) {
                saw_insufficient = true;
            }
        }
        STRATUM_EXPECT_TRUE(saw_insufficient);
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(soak_rss_slope_needs_more_than_sampling_noise) {
    auto run = [](std::initializer_list<std::pair<uint32_t, double>> rss_mib) {
        stratum::test::SoakConfig cfg{};
        cfg.frames = 1200u;
        cfg.warmup_frames = 40u;
        cfg.max_rss_growth_mb = 48.0;
        cfg.max_rss_slope_kb_per_1k = 8192.0;
        stratum::test::SoakAnalyzer an;
        an.begin(cfg);
        for (const auto& [frame, mib] : rss_mib) {
            stratum::test::SoakSample s{};
            s.frame = frame;
            s.rss_bytes = static_cast<uint64_t>(mib * 1024.0 * 1024.0);
            s.peak_rss_bytes = s.rss_bytes;
            an.record_sample_raw(s);
        }
        return an.finalize(0ULL);
    };
    // Recorded on llvmpipe: RSS wobbles by 1 to 2 MiB, yet the fitted slope is 2.5 times the limit
    const auto noise = run({{40u, 628.20}, {60u, 629.20}, {80u, 628.38}, {100u, 629.16}, {119u, 630.23}});
    STRATUM_EXPECT_TRUE(noise.rss_slope_kb_per_1k_frames > 8192.0);
    STRATUM_EXPECT_TRUE(noise.rss_slope_std_error_kb_per_1k > 0.0);
    STRATUM_EXPECT_TRUE(noise.passed);
    STRATUM_EXPECT_TRUE(run({{40u, 637.99}, {60u, 636.17}, {80u, 639.03}, {100u, 641.07}, {119u, 640.05}}).passed);
    // Two more, with more growth and less scatter. Over 800 frames the same test stays flat within 1 MiB
    STRATUM_EXPECT_TRUE(run({{40u, 554.44}, {60u, 555.05}, {80u, 557.04}, {100u, 557.51}, {119u, 557.61}}).passed);
    STRATUM_EXPECT_TRUE(run({{40u, 568.99}, {60u, 571.03}, {80u, 570.28}, {100u, 572.96}, {119u, 572.89}}).passed);
    // More growth than noise can explain is a leak, however short the run, and a slower leak shows in a longer one
    STRATUM_EXPECT_FALSE(run({{40u, 628.2}, {60u, 630.2}, {80u, 632.2}, {100u, 634.2}, {119u, 636.2}}).passed);
    STRATUM_EXPECT_FALSE(run({{40u, 628.2}, {60u, 628.6}, {80u, 629.0}, {100u, 629.4}, {120u, 629.8}, {140u, 630.2},
                              {160u, 630.6}, {180u, 631.0}, {200u, 631.4}}).passed);
    // Leaks that arrive in steps scatter far from the fitted line; that must not count as noise
    STRATUM_EXPECT_FALSE(run({{40u, 600.0}, {60u, 610.0}, {80u, 640.0}}).passed);
    STRATUM_EXPECT_FALSE(run({{40u, 600.0}, {60u, 600.0}, {80u, 600.0}, {100u, 600.0}, {119u, 640.0}}).passed);
    // So is a slope just above the limit with the same noise over a long run
    const auto slow = run({{40u, 628.2}, {140u, 630.1}, {240u, 631.4}, {340u, 631.5}, {440u, 632.6}, {540u, 634.4},
                           {640u, 635.6}, {740u, 635.8}, {840u, 636.8}, {940u, 638.7}, {1040u, 640.1}, {1199u, 641.0}});
    STRATUM_EXPECT_FALSE(slow.passed);
}

STRATUM_TEST(soak_analyzer_judges_the_counted_heap_apart_from_the_driver) {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    struct Curve {
        uint64_t rss_step = 0ULL;
        uint64_t heap_step = 0ULL;
        uint32_t rss_steps = 10u; // Then the process stops growing
        bool counted = true;
        bool gpu = true;
        bool software_gpu = false;
        uint32_t samples = 11u;
        uint32_t interval = 50u;
    };
    auto run = [](const Curve& c) {
        stratum::test::SoakConfig cfg{};
        cfg.backend_name = c.gpu ? "vulkan" : "software";
        cfg.frames = 600u;
        cfg.warmup_frames = 100u;
        cfg.sample_interval = c.interval;
        cfg.check_vram = c.gpu;
        cfg.gpu_is_software = c.software_gpu;
        cfg.max_rss_growth_mb = 32.0;
        cfg.max_rss_slope_kb_per_1k = 4096.0;
        cfg.max_driver_rss_growth_mb = 128.0;
        stratum::test::SoakAnalyzer an;
        an.begin(cfg);
        for (uint32_t i = 0u; i < c.samples; ++i) {
            stratum::test::SoakSample s{};
            s.frame = 100u + i * c.interval;
            s.rss_bytes = (300ULL + std::min(i, c.rss_steps) * c.rss_step) * kMiB;
            s.peak_rss_bytes = s.rss_bytes;
            s.cpp_heap_bytes = c.counted ? (20ULL + i * c.heap_step) * kMiB : 0ULL;
            s.tracked_live_bytes = 2ULL * kMiB;
            s.vram_used_bytes = 64ULL * kMiB;
            s.vram_peak_bytes = 64ULL * kMiB;
            an.record_sample_raw(s);
        }
        return an.finalize(0ULL);
    };
    auto names = [](const stratum::test::SoakReport& rep, std::string_view what) {
        return std::ranges::any_of(rep.violations, [&](const std::string& v) { return v.find(what) != std::string::npos; });
    };

    // +60 MiB in the process, none of it from the engine: the driver compiled shaders
    const auto driver = run({.rss_step = 15ULL, .heap_step = 0ULL, .rss_steps = 4u});
    STRATUM_EXPECT_TRUE(driver.passed);
    STRATUM_EXPECT_NEAR(driver.driver_rss_lasting_growth_mb, 0.0, 1e-6);
    STRATUM_EXPECT_TRUE(driver.cpp_heap_measured);
    STRATUM_EXPECT_NEAR(driver.driver_rss_growth_mb, 60.0, 1e-6);
    STRATUM_EXPECT_NEAR(driver.cpp_heap_growth_mb, 0.0, 1e-6);

    // Growth that never stops is no shader compiler. Vulkan objects the engine forgets to destroy look like this
    const auto objects = run({.rss_step = 6ULL, .heap_step = 0ULL});
    STRATUM_EXPECT_FALSE(objects.passed);
    STRATUM_EXPECT_NEAR(objects.driver_rss_lasting_growth_mb, 60.0, 1e-6);
    STRATUM_EXPECT_TRUE(names(objects, "driver_rss_lasting_growth_mb=60.000"));
    STRATUM_EXPECT_TRUE(run({.rss_step = 3ULL, .heap_step = 0ULL}).passed);

    // The same growth from the engine is a leak, and so is growth without a count to explain it
    const auto engine = run({.rss_step = 6ULL, .heap_step = 6ULL});
    STRATUM_EXPECT_FALSE(engine.passed);
    STRATUM_EXPECT_TRUE(names(engine, "cpp_heap"));
    STRATUM_EXPECT_NEAR(engine.driver_rss_growth_mb, 0.0, 1e-6);
    // The allowance for short runs is for process memory only: 4 MiB over 5 samples is a leak when it is counted exactly
    const auto short_run = run({.rss_step = 0ULL, .heap_step = 1ULL, .samples = 5u, .interval = 20u});
    STRATUM_EXPECT_FALSE(short_run.passed);
    STRATUM_EXPECT_TRUE(names(short_run, "cpp_heap_slope_kb_per_1k_frames"));
    STRATUM_EXPECT_TRUE(run({.rss_step = 1ULL, .counted = false, .samples = 5u, .interval = 20u}).passed);
    const auto uncounted = run({.rss_step = 6ULL, .counted = false});
    STRATUM_EXPECT_FALSE(uncounted.passed);
    STRATUM_EXPECT_FALSE(uncounted.cpp_heap_measured);

    // A driver step makes the process's fit uncertain. That must not excuse a leak in the engine's exact count
    {
        stratum::test::SoakConfig cfg{};
        cfg.backend_name = "vulkan";
        cfg.frames = 600u;
        cfg.warmup_frames = 150u;
        cfg.check_vram = true;
        stratum::test::SoakAnalyzer an;
        an.begin(cfg);
        for (uint32_t i = 0u; i <= 18u; ++i) {
            stratum::test::SoakSample s{};
            s.frame = 150u + i * 25u;
            s.rss_bytes = (i < 9u ? 300ULL : 380ULL) * kMiB;
            s.peak_rss_bytes = s.rss_bytes;
            s.cpp_heap_bytes = 20ULL * kMiB + static_cast<uint64_t>(i) * 256ULL * 1024ULL; // 10 MiB per 1000 frames
            s.tracked_live_bytes = 2ULL * kMiB;
            s.vram_used_bytes = 64ULL * kMiB;
            s.vram_peak_bytes = 64ULL * kMiB;
            an.record_sample_raw(s);
        }
        const auto rep = an.finalize(0ULL);
        STRATUM_EXPECT_NEAR(rep.cpp_heap_slope_kb_per_1k_frames, 10240.0, 1.0);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(names(rep, "cpp_heap_slope_kb_per_1k_frames"));
    }

    // Software Vulkan allocates in the engine's heap, so the count cannot tell them apart
    STRATUM_EXPECT_FALSE(run({.rss_step = 0ULL, .heap_step = 0ULL, .software_gpu = true}).cpp_heap_measured);

    // The driver has a limit of its own, and without a GPU there is no driver to blame
    const auto runaway = run({.rss_step = 20ULL, .heap_step = 0ULL});
    STRATUM_EXPECT_FALSE(runaway.passed);
    STRATUM_EXPECT_TRUE(names(runaway, "driver_rss_growth_mb"));
    STRATUM_EXPECT_FALSE(run({.rss_step = 6ULL, .heap_step = 0ULL, .gpu = false}).passed);

    auto parsed = stratum::scene::parse_json(stratum::test::format_soak_report_json(driver, 2));
    STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
    if (parsed) {
        const auto* growth = parsed->find("driver_rss_growth_mb");
        STRATUM_EXPECT_TRUE(growth != nullptr);
        if (growth) STRATUM_EXPECT_NEAR(growth->number_val, 60.0, 1e-3);
    }
}

STRATUM_TEST(rank8_gpu_driver_step_guard_strict_vs_monotonic_leaks) {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    auto make_base_cfg = []() {
        stratum::test::SoakConfig cfg{};
        cfg.backend_name = "vulkan";
        cfg.frames = 600u;
        cfg.warmup_frames = 100u;
        cfg.sample_interval = 50u;
        cfg.check_vram = true;
        cfg.max_rss_growth_mb = 32.0;
        cfg.max_rss_slope_kb_per_1k = 4096.0;
        cfg.max_tracked_growth_kb = 256.0;
        cfg.max_tracked_slope_kb_per_1k = 128.0;
        cfg.max_vram_growth_mb = 16.0;
        cfg.max_vram_slope_kb_per_1k = 4096.0;
        return cfg;
    };

    // A. Monotonic multi-interval RSS leak (+6 MiB every 50 frames = +60 MiB) MUST FAIL
    {
        stratum::test::SoakAnalyzer an;
        an.begin(make_base_cfg());
        for (uint32_t i = 0u; i <= 10u; ++i) {
            stratum::test::SoakSample s{};
            s.frame = 100u + i * 50u;
            s.rss_bytes = (300ULL + i * 6ULL) * kMiB;
            s.peak_rss_bytes = s.rss_bytes;
            s.tracked_live_bytes = 2048ULL * 1024ULL;
            s.vram_used_bytes = 64ULL * kMiB;
            s.vram_peak_bytes = 64ULL * kMiB;
            an.record_sample_raw(s);
        }
        const stratum::test::SoakReport rep = an.finalize(0ULL);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_NEAR(rep.rss_driver_step_mb, 0.0, 1e-6);
        bool saw_growth = false;
        bool saw_slope = false;
        for (const std::string& v : rep.violations) {
            if (v.find("rss_growth_mb=") != std::string::npos) saw_growth = true;
            if (v.find("rss_slope_kb_per_1k_frames=") != std::string::npos) saw_slope = true;
        }
        STRATUM_EXPECT_TRUE(saw_growth);
        STRATUM_EXPECT_TRUE(saw_slope);
    }

    // B. Single >80 MiB (+96 MiB) jump MUST FAIL strictly
    {
        stratum::test::SoakAnalyzer an;
        an.begin(make_base_cfg());
        for (uint32_t i = 0u; i <= 10u; ++i) {
            stratum::test::SoakSample s{};
            s.frame = 100u + i * 50u;
            s.rss_bytes = (i < 5u ? 300ULL : 396ULL) * kMiB;
            s.peak_rss_bytes = s.rss_bytes;
            s.tracked_live_bytes = 2048ULL * 1024ULL;
            s.vram_used_bytes = 64ULL * kMiB;
            s.vram_peak_bytes = 64ULL * kMiB;
            an.record_sample_raw(s);
        }
        const stratum::test::SoakReport rep = an.finalize(0ULL);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_NEAR(rep.rss_driver_step_mb, 0.0, 1e-6);
    }

    // C. Isolated +55 MiB RSS step WITH a VRAM leak MUST NOT absorb RSS and MUST report both
    {
        stratum::test::SoakAnalyzer an;
        an.begin(make_base_cfg());
        for (uint32_t i = 0u; i <= 10u; ++i) {
            stratum::test::SoakSample s{};
            s.frame = 100u + i * 50u;
            s.rss_bytes = (i < 5u ? 300ULL : 355ULL) * kMiB;
            s.peak_rss_bytes = s.rss_bytes;
            s.tracked_live_bytes = 2048ULL * 1024ULL;
            s.vram_used_bytes = (64ULL + i * 3ULL) * kMiB;
            s.vram_peak_bytes = s.vram_used_bytes;
            an.record_sample_raw(s);
        }
        const stratum::test::SoakReport rep = an.finalize(0ULL);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_NEAR(rep.rss_driver_step_mb, 0.0, 1e-6);
        bool saw_vram = false;
        bool saw_rss = false;
        for (const std::string& v : rep.violations) {
            if (v.find("vram_growth_mb=") != std::string::npos) saw_vram = true;
            if (v.find("rss_growth_mb=") != std::string::npos) saw_rss = true;
        }
        STRATUM_EXPECT_TRUE(saw_vram);
        STRATUM_EXPECT_TRUE(saw_rss);
    }

    // D. Isolated +55 MiB driver-JIT step with flat tracked + flat VRAM + flat plateaus passes
    //    AND exposes rss_driver_step_mb transparently in report & JSON
    {
        stratum::test::SoakAnalyzer an;
        an.begin(make_base_cfg());
        for (uint32_t i = 0u; i <= 10u; ++i) {
            stratum::test::SoakSample s{};
            s.frame = 100u + i * 50u;
            s.rss_bytes = (i < 5u ? 300ULL : 355ULL) * kMiB;
            s.peak_rss_bytes = s.rss_bytes;
            s.tracked_live_bytes = 2048ULL * 1024ULL;
            s.vram_used_bytes = 64ULL * kMiB;
            s.vram_peak_bytes = 64ULL * kMiB;
            an.record_sample_raw(s);
        }
        const stratum::test::SoakReport rep = an.finalize(0ULL);
        STRATUM_EXPECT_TRUE(rep.passed);
        STRATUM_EXPECT_NEAR(rep.rss_growth_mb, 55.0, 1e-6);
        STRATUM_EXPECT_NEAR(rep.rss_driver_step_mb, 55.0, 1e-6);
        STRATUM_EXPECT_NEAR(rep.rss_steady_growth_mb, 0.0, 1e-6);
        const std::string js = stratum::test::format_soak_report_json(rep, 2);
        auto parsed = stratum::scene::parse_json(js);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("rss_driver_step_mb") != nullptr);
            STRATUM_EXPECT_NEAR(parsed->find("rss_driver_step_mb")->number_val, 55.0, 1e-3);
            STRATUM_EXPECT_TRUE(parsed->find("rss_steady_growth_mb") != nullptr);
            STRATUM_EXPECT_TRUE(parsed->find("rss_steady_slope_kb_per_1k_frames") != nullptr);
        }
    }

    // E. Multi-cycle separated jumps (+20 MiB at sample 3 AND +20 MiB at sample 8)
    //    MUST NOT be absorbed (secondary step exceeds 16 MiB cap) and MUST FAIL strictly!
    {
        stratum::test::SoakAnalyzer an;
        an.begin(make_base_cfg());
        for (uint32_t i = 0u; i <= 11u; ++i) {
            stratum::test::SoakSample s{};
            s.frame = 100u + i * 50u;
            const uint64_t mb = (i < 3u) ? 300ULL : ((i < 8u) ? 320ULL : 340ULL);
            s.rss_bytes = mb * kMiB;
            s.peak_rss_bytes = s.rss_bytes;
            s.tracked_live_bytes = 2048ULL * 1024ULL;
            s.vram_used_bytes = 64ULL * kMiB;
            s.vram_peak_bytes = 64ULL * kMiB;
            an.record_sample_raw(s);
        }
        const stratum::test::SoakReport rep = an.finalize(0ULL);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_NEAR(rep.rss_driver_step_mb, 0.0, 1e-6);
    }

    // F. 3-cycle separated periodic leak (+12 MiB x 3 = +36 MiB across 16 samples)
    //    MUST NOT be absorbed (combined 24/36 = 66.7% < 82%) and MUST FAIL strictly!
    {
        auto cfg = make_base_cfg();
        cfg.frames = 900u;
        stratum::test::SoakAnalyzer an;
        an.begin(cfg);
        for (uint32_t i = 0u; i <= 16u; ++i) {
            stratum::test::SoakSample s{};
            s.frame = 100u + i * 50u;
            const uint64_t mb = 300ULL + ((i >= 3u) ? 12ULL : 0ULL) +
                                ((i >= 8u) ? 12ULL : 0ULL) + ((i >= 13u) ? 12ULL : 0ULL);
            s.rss_bytes = mb * kMiB;
            s.peak_rss_bytes = s.rss_bytes;
            s.tracked_live_bytes = 2048ULL * 1024ULL;
            s.vram_used_bytes = 64ULL * kMiB;
            s.vram_peak_bytes = 64ULL * kMiB;
            an.record_sample_raw(s);
        }
        const stratum::test::SoakReport rep = an.finalize(0ULL);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_NEAR(rep.rss_driver_step_mb, 0.0, 1e-6);
    }

    // G. Realistic 2-stage NVIDIA driver PGO (+9 MiB analysis arena + +65 MiB shader compiler
    //    with +10 MiB transient compile peak rebound) with flat tracked/VRAM plateaus passes
    //    AND exposes exact combined rss_driver_step_mb=74.0 MiB transparently!
    {
        auto cfg = make_base_cfg();
        cfg.frames = 2000u;
        cfg.warmup_frames = 150u;
        stratum::test::SoakAnalyzer an;
        an.begin(cfg);
        for (uint32_t i = 0u; i <= 24u; ++i) {
            stratum::test::SoakSample s{};
            s.frame = 150u + i * 75u;
            uint64_t mb = 382ULL;
            if (i >= 5u && i < 14u) {
                mb = 391ULL; // +9 MiB [vkcf] Analysis
            } else if (i == 14u) {
                mb = 430ULL; // [vkps] Update ramp
            } else if (i == 15u) {
                mb = 466ULL; // +10 MiB transient compiler scratch peak
            } else if (i >= 16u) {
                mb = 456ULL; // settled +65 MiB libnvidia-gpucomp plateau
            }
            s.rss_bytes = mb * kMiB;
            s.peak_rss_bytes = mb * kMiB;
            s.tracked_live_bytes = 2420ULL * 1024ULL;
            s.vram_used_bytes = 108ULL * kMiB;
            s.vram_peak_bytes = 108ULL * kMiB;
            an.record_sample_raw(s);
        }
        const stratum::test::SoakReport rep = an.finalize(0ULL);
        STRATUM_EXPECT_TRUE(rep.passed);
        STRATUM_EXPECT_NEAR(rep.rss_growth_mb, 74.0, 1e-6);
        STRATUM_EXPECT_NEAR(rep.rss_driver_step_mb, 74.0, 1e-6);
        STRATUM_EXPECT_NEAR(rep.rss_steady_growth_mb, 0.0, 1e-6);
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::run_all_tests();
}
