#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/perf_budget.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <vector>

using namespace stratum;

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
        dir = base / ("tmp_perf_budget_cpu_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void write_text(const std::filesystem::path& p, std::string_view content) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

std::filesystem::path repo_budgets_dir() {
#if defined(STRATUM_SOURCE_DIR)
    return std::filesystem::path(STRATUM_SOURCE_DIR) / "benchmarks" / "budgets";
#else
    return core::resolve_default_budget_dir();
#endif
}

std::filesystem::path repo_source_dir() {
#if defined(STRATUM_SOURCE_DIR)
    return std::filesystem::path(STRATUM_SOURCE_DIR);
#else
    std::error_code ec;
    return std::filesystem::current_path(ec);
#endif
}

double percentile_sorted(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1u) return sorted[0];
    const double idx = p * static_cast<double>(sorted.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1u, sorted.size() - 1u);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

// Times simulation steps only and draws nothing: input for the evaluator, not a rendering check.
core::PerfBudgetSample measure_live_game_simulation_sample(const std::filesystem::path& scene_path,
                                                           std::string_view game_scene_name,
                                                           uint32_t frames) {
    core::PerfBudgetSample sample{};
    sample.scene = std::string(game_scene_name);
    {
        auto doc_res = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        if (!doc_res) {
            return sample;
        }
        // Strip only external runtime-generated skeleton/plugin-BT refs when stepping pure-CPU
        // without the game binary's runtime plugin/asset generator.
        scene::SceneDocument doc = std::move(*doc_res);
        doc.settings.intro_sequence.clear();
        doc.prefab_instances.clear();
        for (auto& ent : doc.entities) {
            ent.skeleton.reset();
            ent.ai_agent.reset();
            ent.material_graph_uri.clear();
            if (ent.material) {
                ent.material->albedo_tex.clear();
                ent.material->normal_tex.clear();
                ent.material->orm_tex.clear();
                ent.material->emissive_tex.clear();
            }
        }

        runtime::SimulationSession session;
        runtime::SimulationSessionConfig scfg{};
        scfg.clock.fixed_dt = 1.0 / 60.0;
        scfg.rng_seed = 0xB0D6E7ULL;
        const auto init_st = session.init(scfg);
        STRATUM_EXPECT_TRUE(init_st.has_value());
        if (!init_st) {
            return sample;
        }
        const auto load_st = session.load_scene_document(doc, scene_path.parent_path(), false);
        STRATUM_EXPECT_TRUE(load_st.has_value());
        if (!load_st) {
            std::fprintf(stderr, "load_scene_document(%s) failed: %s\n",
                         scene_path.string().c_str(), load_st.error().message.c_str());
            session.shutdown();
            return sample;
        }

        std::vector<double> frame_times;
        frame_times.reserve(frames);
        const uint32_t kWarmup = 4u;
        const uint32_t total = kWarmup + frames;
        for (uint32_t i = 0u; i < total; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto st = session.step_frame_simulation(1.0f / 60.0f);
            STRATUM_EXPECT_TRUE(st.has_value());
            const auto t1 = std::chrono::steady_clock::now();
            if (!st) break;
            if (i >= kWarmup) {
                frame_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
        }

        const platform::ProcessMemoryStats pm = platform::query_process_memory();
        sample.peak_ram_mib =
            static_cast<double>(std::max(pm.rss_bytes, pm.peak_rss_bytes)) / (1024.0 * 1024.0);
        sample.peak_vram_mib = 0.0;
        sample.draw_calls = 0u;

        if (!frame_times.empty()) {
            double sum = 0.0;
            for (double v : frame_times) sum += v;
            std::sort(frame_times.begin(), frame_times.end());
            sample.measured_frames = static_cast<uint32_t>(frame_times.size());
            sample.avg_frame_ms = sum / static_cast<double>(frame_times.size());
            sample.p50_frame_ms = percentile_sorted(frame_times, 0.50);
            sample.p95_frame_ms = percentile_sorted(frame_times, 0.95);
            sample.p99_frame_ms = percentile_sorted(frame_times, 0.99);
            sample.avg_cpu_ms = sample.avg_frame_ms;
            sample.p50_cpu_ms = sample.p50_frame_ms;
            sample.p95_cpu_ms = sample.p95_frame_ms;
            sample.p99_cpu_ms = sample.p99_frame_ms;
        }
        session.shutdown();
    }
    sample.live_bytes_after_teardown = MemoryTracker::total_live_bytes();
    return sample;
}

class ScopedHostTimeScale {
public:
    explicit ScopedHostTimeScale(const char* value) { set(value); }
    ~ScopedHostTimeScale() { set(""); }
    ScopedHostTimeScale(const ScopedHostTimeScale&) = delete;
    ScopedHostTimeScale& operator=(const ScopedHostTimeScale&) = delete;

private:
    static void set(const char* value) {
#if defined(_WIN32)
        (void)::_putenv_s("STRATUM_PERF_HOST_TIME_SCALE", value);
#else
        (void)::setenv("STRATUM_PERF_HOST_TIME_SCALE", value, 1);
#endif
    }
};

} // namespace

STRATUM_TEST(perf_budget_shipped_profiles_load_and_match_hardware) {
    const std::filesystem::path bdir = repo_budgets_dir();
    auto profiles_res = core::load_perf_budget_profiles_dir(bdir);
    STRATUM_EXPECT_TRUE(profiles_res.has_value());
    if (!profiles_res) return;

    const auto& profiles = *profiles_res;
    STRATUM_EXPECT_TRUE(profiles.size() >= 4u);

    // A slow host may only relax software rendering, never a real GPU's budgets
    for (const core::PerfBudgetProfile& p : profiles) {
        STRATUM_EXPECT_NEAR(p.max_host_time_scale, p.profile_id == "software_cpu" ? 4.0 : 1.0, 1e-9);
    }

    // 1. GPU0 NVIDIA RTX PRO 4500 Blackwell (Vulkan exact PCI match)
    {
        core::HardwareFingerprint hw{};
        hw.vendor_id = 0x10DEu;
        hw.device_id = 0x2C31u;
        hw.device_name = "NVIDIA RTX PRO 4500 Blackwell";
        hw.backend = "vulkan";
        hw.cpu_arch = "x86_64";
        hw.build_type = "Release";

        const auto m = core::match_perf_budget_profile(hw, profiles);
        STRATUM_EXPECT_TRUE(m.matched);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("nvidia_rtx_pro_4500_blackwell"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::ExactVendorAndDevice);
    }

    // 2. GPU0 NVIDIA RTX PRO 4500 Blackwell (OpenGL EGL name-based match when device_id=0)
    {
        core::HardwareFingerprint hw{};
        hw.vendor_id = 0x10DEu;
        hw.device_id = 0u;
        hw.device_name = "NVIDIA RTX PRO 4500 Blackwell/PCIe/SSE2";
        hw.backend = "opengl";
        hw.cpu_arch = "x86_64";
        hw.build_type = "Release";

        const auto m = core::match_perf_budget_profile(hw, profiles);
        STRATUM_EXPECT_TRUE(m.matched);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("nvidia_rtx_pro_4500_blackwell"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::VendorAndDeviceName);
    }

    // 3. GPU1 AMD RADV RAPHAEL_MENDOCINO (Vulkan exact PCI match)
    {
        core::HardwareFingerprint hw{};
        hw.vendor_id = 0x1002u;
        hw.device_id = 0x13C0u;
        hw.device_name = "AMD Ryzen 7 9800X3D 8-Core Processor (RADV RAPHAEL_MENDOCINO)";
        hw.backend = "vulkan";
        hw.cpu_arch = "x86_64";
        hw.build_type = "Release";

        const auto m = core::match_perf_budget_profile(hw, profiles);
        STRATUM_EXPECT_TRUE(m.matched);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("amd_radv_raphael_mendocino"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::ExactVendorAndDevice);
    }

    // 3b. GPU1 AMD RADV RAPHAEL_MENDOCINO on OpenGL must fall back to generic_gpu (not Vulkan-only RADV profile)
    {
        core::HardwareFingerprint hw{};
        hw.vendor_id = 0x1002u;
        hw.device_id = 0x13C0u;
        hw.device_name = "AMD Radeon Graphics (radeonsi, raphael_mendocino, ACO)";
        hw.backend = "opengl";
        hw.cpu_arch = "x86_64";
        hw.build_type = "Release";

        const auto m = core::match_perf_budget_profile(hw, profiles);
        STRATUM_EXPECT_TRUE(m.matched);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("generic_gpu"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::GenericFallback);
    }

    // 4. CI Mesa Lavapipe software Vulkan -> software_cpu (DeviceNameOnly)
    {
        core::HardwareFingerprint hw{};
        hw.vendor_id = 0x10005u;
        hw.device_id = 0u;
        hw.device_name = "llvmpipe (LLVM 19.1.1, 256 bits)";
        hw.backend = "vulkan";
        hw.cpu_arch = "x86_64";
        hw.build_type = "Release";

        const auto m = core::match_perf_budget_profile(hw, profiles);
        STRATUM_EXPECT_TRUE(m.matched);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("software_cpu"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::DeviceNameOnly);
    }

    // 5. Pure-CPU Software backend -> software_cpu (BackendFallback)
    {
        core::HardwareFingerprint hw{};
        hw.vendor_id = 0u;
        hw.device_id = 0u;
        hw.device_name = "Stratum Software PBR Rasterizer (CPU)";
        hw.backend = "software";
        hw.cpu_arch = "x86_64";
        hw.build_type = "Release";

        const auto m = core::match_perf_budget_profile(hw, profiles);
        STRATUM_EXPECT_TRUE(m.matched);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("software_cpu"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::BackendFallback);
    }

    // 6. Unrecognized discrete GPU -> generic_gpu (GenericFallback)
    {
        core::HardwareFingerprint hw{};
        hw.vendor_id = 0x8086u;
        hw.device_id = 0x56A0u;
        hw.device_name = "Intel Arc A770 Graphics";
        hw.backend = "vulkan";
        hw.cpu_arch = "x86_64";
        hw.build_type = "Release";

        const auto m = core::match_perf_budget_profile(hw, profiles);
        STRATUM_EXPECT_TRUE(m.matched);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("generic_gpu"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::GenericFallback);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(perf_budget_matching_specificity_priority) {
    auto parse_ok = [](std::string_view j) -> core::PerfBudgetProfile {
        auto r = core::parse_perf_budget_profile_json(j);
        STRATUM_EXPECT_TRUE(r.has_value());
        return r ? std::move(*r) : core::PerfBudgetProfile{};
    };

    const core::PerfBudgetProfile p_generic = parse_ok(R"({
        "profile_id": "p_generic",
        "match": { "is_generic_fallback": true },
        "scenes": { "empty": { "max_avg_frame_ms": 10.0 } }
    })");
    const core::PerfBudgetProfile p_backend = parse_ok(R"({
        "profile_id": "p_backend",
        "match": { "backends": ["vulkan"] },
        "scenes": { "empty": { "max_avg_frame_ms": 8.0 } }
    })");
    const core::PerfBudgetProfile p_vendor = parse_ok(R"({
        "profile_id": "p_vendor_wildcard",
        "match": { "vendor_id": "0x10DE", "backends": ["vulkan"] },
        "scenes": { "empty": { "max_avg_frame_ms": 5.0 } }
    })");
    const core::PerfBudgetProfile p_name = parse_ok(R"({
        "profile_id": "p_name_only",
        "match": { "device_name_substrings": ["TestGPU"], "backends": ["vulkan"] },
        "scenes": { "empty": { "max_avg_frame_ms": 4.0 } }
    })");
    const core::PerfBudgetProfile p_vendor_name = parse_ok(R"({
        "profile_id": "p_vendor_and_name",
        "match": { "vendor_id": "0x10DE", "device_name_substrings": ["TestGPU"], "backends": ["vulkan"] },
        "scenes": { "empty": { "max_avg_frame_ms": 3.0 } }
    })");
    const core::PerfBudgetProfile p_exact = parse_ok(R"({
        "profile_id": "p_exact_pci",
        "match": { "vendor_id": "0x10DE", "device_id": "0x1234", "backends": ["vulkan"] },
        "scenes": { "empty": { "max_avg_frame_ms": 1.0 } }
    })");

    const core::HardwareFingerprint hw{
        0x10DEu, 0x1234u, "NVIDIA TestGPU Ultra", "vulkan", "x86_64", "Release"
    };

    // Exact beats everything
    {
        const std::vector<core::PerfBudgetProfile> all{p_generic, p_backend, p_vendor, p_name, p_vendor_name, p_exact};
        const auto m = core::match_perf_budget_profile(hw, all);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("p_exact_pci"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::ExactVendorAndDevice);
    }
    // Vendor+Name beats NameOnly, VendorWildcard, BackendFallback, GenericFallback
    {
        const std::vector<core::PerfBudgetProfile> subset{p_generic, p_backend, p_vendor, p_name, p_vendor_name};
        const auto m = core::match_perf_budget_profile(hw, subset);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("p_vendor_and_name"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::VendorAndDeviceName);
    }
    // VendorWildcard beats BackendFallback and GenericFallback when name doesn't match
    {
        core::HardwareFingerprint hw_other = hw;
        hw_other.device_id = 0x9999u;
        hw_other.device_name = "NVIDIA Unknown Card";
        const std::vector<core::PerfBudgetProfile> all{p_generic, p_backend, p_vendor, p_name, p_vendor_name, p_exact};
        const auto m = core::match_perf_budget_profile(hw_other, all);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("p_vendor_wildcard"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::VendorWildcard);
    }
    // BackendFallback beats GenericFallback when vendor doesn't match
    {
        core::HardwareFingerprint hw_amd{0x1002u, 0x7777u, "AMD Radeon RX", "vulkan", "x86_64", "Release"};
        const std::vector<core::PerfBudgetProfile> all{p_generic, p_backend, p_vendor, p_name, p_vendor_name, p_exact};
        const auto m = core::match_perf_budget_profile(hw_amd, all);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("p_backend"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::BackendFallback);
    }
    // GenericFallback wins when backend doesn't match
    {
        core::HardwareFingerprint hw_mtl{0x106Bu, 0x0001u, "Apple M3", "metal", "arm64", "Release"};
        const std::vector<core::PerfBudgetProfile> all{p_generic, p_backend, p_vendor};
        const auto m = core::match_perf_budget_profile(hw_mtl, all);
        STRATUM_EXPECT_EQ(m.profile_id, std::string("p_generic"));
        STRATUM_EXPECT_EQ(m.tier, core::PerfBudgetMatchTier::GenericFallback);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(perf_budget_strict_violation_detection_all_metrics) {
    auto prof_res = core::parse_perf_budget_profile_json(R"({
        "schema_version": 1,
        "profile_id": "strict_unit_gpu",
        "display_name": "Strict Unit GPU",
        "debug_time_scale": 3.0,
        "match": { "vendor_id": "0x10DE", "device_id": "0x2C31", "backends": ["vulkan"] },
        "scenes": [
            {
                "scene": "dense",
                "backend": "vulkan",
                "max_avg_frame_ms": 0.75,
                "max_p50_frame_ms": 0.70,
                "max_p95_frame_ms": 0.95,
                "max_p99_frame_ms": 1.25,
                "max_cpu_frame_ms": 0.75,
                "max_p50_cpu_ms": 0.70,
                "max_p95_cpu_ms": 0.90,
                "max_p99_cpu_ms": 1.10,
                "max_gpu_frame_ms": 0.50,
                "max_p50_gpu_ms": 0.45,
                "max_p95_gpu_ms": 0.55,
                "max_p99_gpu_ms": 0.65,
                "max_peak_ram_mib": 400.0,
                "max_peak_vram_mib": 64.0,
                "max_draw_calls": 12000,
                "require_zero_live_bytes": true
            }
        ]
    })");
    STRATUM_EXPECT_TRUE(prof_res.has_value());
    if (!prof_res) return;

    const core::HardwareFingerprint hw{
        0x10DEu, 0x2C31u, "NVIDIA RTX PRO 4500 Blackwell", "vulkan", "x86_64", "Release"
    };

    core::PerfBudgetSample good{};
    good.scene = "dense";
    good.measured_frames = 300u;
    good.measured_gpu_frames = 298u;
    good.avg_frame_ms = 0.41;
    good.p50_frame_ms = 0.40;
    good.p95_frame_ms = 0.42;
    good.p99_frame_ms = 0.44;
    good.avg_cpu_ms = 0.41;
    good.p50_cpu_ms = 0.40;
    good.p95_cpu_ms = 0.42;
    good.p99_cpu_ms = 0.44;
    good.avg_gpu_ms = 0.26;
    good.p50_gpu_ms = 0.26;
    good.p95_gpu_ms = 0.27;
    good.p99_gpu_ms = 0.28;
    good.peak_ram_mib = 297.0;
    good.peak_vram_mib = 40.1;
    good.draw_calls = 11201u;
    good.live_bytes_after_teardown = 0ULL;

    // 1. Clean pass
    {
        const std::array<core::PerfBudgetSample, 1> samples{good};
        const auto rep = core::evaluate_perf_budget(hw, *prof_res, samples);
        STRATUM_EXPECT_TRUE(rep.passed);
        STRATUM_EXPECT_EQ(rep.scenes_checked, 1u);
        STRATUM_EXPECT_EQ(rep.checks_failed, 0u);
        STRATUM_EXPECT_TRUE(rep.checks_passed >= 15u);
        STRATUM_EXPECT_TRUE(rep.min_headroom_pct > 0.0);
        STRATUM_EXPECT_TRUE(rep.violations.empty());

        const std::string j = core::format_perf_budget_report_json(rep);
        auto parsed_j = scene::parse_json(j);
        STRATUM_EXPECT_TRUE(parsed_j.has_value());
        if (parsed_j) {
            const auto* passed_v = parsed_j->find("passed");
            STRATUM_EXPECT_TRUE(passed_v && passed_v->is_bool() && passed_v->bool_val);
        }
    }

    // 2. Prior dense CPU regression (1.049 ms) MUST fail!
    {
        core::PerfBudgetSample regressed = good;
        regressed.avg_frame_ms = 1.049;
        regressed.p50_frame_ms = 1.045;
        regressed.p95_frame_ms = 1.062;
        regressed.avg_cpu_ms = 1.049;
        const std::array<core::PerfBudgetSample, 1> samples{regressed};
        const auto rep = core::evaluate_perf_budget(hw, *prof_res, samples);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(rep.violations.size() >= 4u);
    }

    // 3. Individual single-metric negative checks
    auto expect_single_fail = [&](const char* metric, auto mutator) {
        core::PerfBudgetSample bad = good;
        mutator(bad);
        const std::array<core::PerfBudgetSample, 1> samples{bad};
        const auto rep = core::evaluate_perf_budget(hw, *prof_res, samples);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_EQ(rep.violations.size(), 1u);
        if (!rep.violations.empty()) {
            STRATUM_EXPECT_EQ(rep.violations[0].metric, std::string(metric));
            STRATUM_EXPECT_FALSE(rep.violations[0].passed);
        }
    };

    expect_single_fail("p50_frame_ms", [](auto& s) { s.p50_frame_ms = 0.71; });
    expect_single_fail("p95_frame_ms", [](auto& s) { s.p95_frame_ms = 0.96; });
    expect_single_fail("p99_frame_ms", [](auto& s) { s.p99_frame_ms = 1.26; });
    expect_single_fail("avg_cpu_ms", [](auto& s) { s.avg_cpu_ms = 0.76; });
    expect_single_fail("p95_cpu_ms", [](auto& s) { s.p95_cpu_ms = 0.91; });
    expect_single_fail("p99_cpu_ms", [](auto& s) { s.p99_cpu_ms = 1.11; });
    expect_single_fail("avg_gpu_ms", [](auto& s) { s.avg_gpu_ms = 0.51; });
    expect_single_fail("p95_gpu_ms", [](auto& s) { s.p95_gpu_ms = 0.56; });
    expect_single_fail("p99_gpu_ms", [](auto& s) { s.p99_gpu_ms = 0.66; });
    expect_single_fail("peak_ram_mib", [](auto& s) { s.peak_ram_mib = 400.1; });
    expect_single_fail("peak_vram_mib", [](auto& s) { s.peak_vram_mib = 64.5; });
    expect_single_fail("draw_calls", [](auto& s) { s.draw_calls = 12001u; });
    expect_single_fail("live_bytes_after_teardown", [](auto& s) { s.live_bytes_after_teardown = 64ULL; });
    expect_single_fail("avg_frame_ms", [](auto& s) { s.avg_frame_ms = std::numeric_limits<double>::quiet_NaN(); });
    expect_single_fail("p99_frame_ms", [](auto& s) { s.p99_frame_ms = std::numeric_limits<double>::infinity(); });
    expect_single_fail("peak_vram_mib", [](auto& s) { s.peak_vram_mib = -1.0; });

    // Host scaling needs a profile that allows it, is capped by that profile and never touches memory
    {
        core::PerfBudgetProfile shared_host = *prof_res;
        shared_host.max_host_time_scale = 4.0;
        core::PerfBudgetSample slow = good;
        slow.avg_frame_ms = 1.80;
        slow.p50_frame_ms = 1.70;
        slow.p95_frame_ms = 2.10;
        slow.p99_frame_ms = 2.50;
        core::PerfBudgetSample slow_and_fat = slow;
        slow_and_fat.peak_ram_mib = 405.0;
        const std::array<core::PerfBudgetSample, 1> slow_samples{slow};
        const std::array<core::PerfBudgetSample, 1> fat_samples{slow_and_fat};
        core::PerfBudgetSample slow_gpu = slow;
        slow_gpu.avg_gpu_ms = 0.51;
        const std::array<core::PerfBudgetSample, 1> gpu_samples{slow_gpu};
        auto scale_for = [&](const char* value, const core::PerfBudgetProfile& p) {
            const ScopedHostTimeScale env(value);
            return core::evaluate_perf_budget(hw, p, slow_samples);
        };
        STRATUM_EXPECT_NEAR(scale_for("3", shared_host).applied_time_scale, 3.0, 1e-9);
        STRATUM_EXPECT_TRUE(scale_for("3", shared_host).passed);
        STRATUM_EXPECT_NEAR(scale_for("50", shared_host).applied_time_scale, 4.0, 1e-9);
        STRATUM_EXPECT_FALSE(scale_for("3", *prof_res).passed);
        for (const char* bad : {"0.1", "-3", "nan", "inf", "3x", "fast"}) {
            STRATUM_EXPECT_NEAR(scale_for(bad, shared_host).applied_time_scale, 1.0, 1e-9);
            STRATUM_EXPECT_FALSE(scale_for(bad, shared_host).passed);
        }
        const ScopedHostTimeScale env("3");
        STRATUM_EXPECT_FALSE(core::evaluate_perf_budget(hw, shared_host, fat_samples).passed);
        const auto gpu_rep = core::evaluate_perf_budget(hw, shared_host, gpu_samples);
        STRATUM_EXPECT_EQ(gpu_rep.checks_failed, 1u);
        STRATUM_EXPECT_TRUE(!gpu_rep.violations.empty() && gpu_rep.violations[0].metric == "avg_gpu_ms");
    }

    // 4. Debug time scaling applies ONLY to time metrics, NEVER to RAM/VRAM/leaks!
    {
        core::HardwareFingerprint dbg_hw = hw;
        dbg_hw.build_type = "Debug";

        core::PerfBudgetSample slow_ok = good;
        slow_ok.avg_frame_ms = 1.80; // > 0.75, but <= 0.75 * 3.0 = 2.25
        slow_ok.p50_frame_ms = 1.70;
        slow_ok.p95_frame_ms = 2.10;
        slow_ok.p99_frame_ms = 2.50;
        const std::array<core::PerfBudgetSample, 1> samples_ok{slow_ok};
        const auto rep_ok = core::evaluate_perf_budget(dbg_hw, *prof_res, samples_ok);
        STRATUM_EXPECT_TRUE(rep_ok.passed);
        STRATUM_EXPECT_NEAR(rep_ok.applied_time_scale, 3.0, 1e-9);

        // Peak RAM must still fail at 405 MiB even in Debug!
        core::PerfBudgetSample ram_bad = slow_ok;
        ram_bad.peak_ram_mib = 405.0;
        const std::array<core::PerfBudgetSample, 1> samples_bad{ram_bad};
        const auto rep_bad = core::evaluate_perf_budget(dbg_hw, *prof_res, samples_bad);
        STRATUM_EXPECT_FALSE(rep_bad.passed);
        STRATUM_EXPECT_EQ(rep_bad.violations.size(), 1u);
        if (!rep_bad.violations.empty()) {
            STRATUM_EXPECT_EQ(rep_bad.violations[0].metric, std::string("peak_ram_mib"));
        }
    }

    // 5. Missing scene, empty samples, and no matching profile MUST fail
    {
        core::PerfBudgetSample unknown = good;
        unknown.scene = "nonexistent_scene";
        const std::array<core::PerfBudgetSample, 1> s1{unknown};
        const auto r1 = core::evaluate_perf_budget(hw, *prof_res, s1);
        STRATUM_EXPECT_FALSE(r1.passed);
        STRATUM_EXPECT_EQ(r1.violations[0].metric, std::string("missing_scene_budget"));

        const std::vector<core::PerfBudgetSample> empty_s;
        const auto r2 = core::evaluate_perf_budget(hw, *prof_res, empty_s);
        STRATUM_EXPECT_FALSE(r2.passed);
        STRATUM_EXPECT_EQ(r2.violations[0].metric, std::string("no_samples"));

        core::HardwareFingerprint other_hw{0x9999u, 0x0001u, "AlienGPU", "metal", "arm64", "Release"};
        const std::array<core::PerfBudgetProfile, 1> one_prof{*prof_res};
        const std::array<core::PerfBudgetSample, 1> s_ok{good};
        const auto r3 = core::evaluate_perf_budgets(other_hw, one_prof, s_ok);
        STRATUM_EXPECT_FALSE(r3.passed);
        STRATUM_EXPECT_EQ(r3.violations[0].metric, std::string("no_matching_profile"));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(perf_budget_rejects_missing_and_insufficient_measurements) {
    auto prof_res = core::parse_perf_budget_profile_json(R"({
        "profile_id": "sample_count_gate",
        "match": { "is_generic_fallback": true },
        "scenes": [
            {
                "scene": "cpu_only",
                "max_avg_frame_ms": 50.0,
                "max_p50_frame_ms": 50.0,
                "max_p95_frame_ms": 60.0,
                "max_p99_frame_ms": 70.0,
                "max_cpu_frame_ms": 50.0,
                "max_peak_ram_mib": 1024.0,
                "max_peak_vram_mib": 64.0,
                "max_draw_calls": 1000,
                "require_zero_live_bytes": true
            },
            {
                "scene": "gpu",
                "max_avg_frame_ms": 50.0,
                "max_gpu_frame_ms": 10.0,
                "max_p99_gpu_ms": 12.0
            },
            {
                "scene": "strict",
                "min_measured_frames": 240,
                "max_avg_frame_ms": 50.0
            }
        ]
    })");
    STRATUM_EXPECT_TRUE(prof_res.has_value());
    if (!prof_res) return;
    const core::HardwareFingerprint hw{0u, 0u, "Sample Count Gate", "software", "x86_64", "Release"};

    auto evaluate = [&](const core::PerfBudgetSample& s) {
        const std::array<core::PerfBudgetSample, 1> samples{s};
        return core::evaluate_perf_budget(hw, *prof_res, samples);
    };
    auto has_violation = [](const core::PerfBudgetReport& rep, std::string_view metric) {
        return std::any_of(rep.violations.begin(), rep.violations.end(),
                           [&](const core::PerfBudgetMetricCheck& v) { return v.metric == metric; });
    };
    auto has_check = [](const core::PerfBudgetReport& rep, std::string_view metric) {
        return !rep.scenes.empty() &&
               std::any_of(rep.scenes[0].checks.begin(), rep.scenes[0].checks.end(),
                           [&](const core::PerfBudgetMetricCheck& c) { return c.metric == metric; });
    };

    core::PerfBudgetSample cpu{};
    cpu.scene = "cpu_only";
    cpu.measured_frames = core::kMinPerfBudgetMeasuredFrames;
    cpu.avg_frame_ms = cpu.p50_frame_ms = cpu.p95_frame_ms = cpu.p99_frame_ms = 5.0;
    cpu.avg_cpu_ms = 5.0;
    cpu.peak_ram_mib = 100.0;

    // 1. Exactly the minimum is accepted, and the count itself is reported as a check.
    {
        const auto rep = evaluate(cpu);
        STRATUM_EXPECT_TRUE(rep.passed);
        STRATUM_EXPECT_TRUE(has_check(rep, "measured_frames"));
        STRATUM_EXPECT_NEAR(rep.min_headroom_pct, 90.0, 0.25); // 5 of 50 ms; sample count is not headroom
    }

    // 2. The reported false positive: a run that measured nothing must never pass.
    {
        core::PerfBudgetSample none{};
        none.scene = "cpu_only";
        none.peak_ram_mib = 100.0;
        const auto rep = evaluate(none);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_violation(rep, "measured_frames"));
        STRATUM_EXPECT_FALSE(rep.error_reason.empty());
        STRATUM_EXPECT_TRUE(rep.min_headroom_pct <= -99.0);
        // Timings with no samples behind them are not reported as passing checks...
        STRATUM_EXPECT_FALSE(has_check(rep, "avg_frame_ms"));
        STRATUM_EXPECT_FALSE(has_check(rep, "p99_frame_ms"));
        // ...while measurements that do not depend on frame samples still are.
        STRATUM_EXPECT_TRUE(has_check(rep, "peak_ram_mib"));
        STRATUM_EXPECT_TRUE(has_check(rep, "live_bytes_after_teardown"));

        const std::string summary = core::format_perf_budget_report_summary(rep);
        STRATUM_EXPECT_TRUE(summary.find("Gate: FAIL") != std::string::npos);
        STRATUM_EXPECT_TRUE(summary.find("cpu_only.measured_frames actual=0 < required=30") != std::string::npos);

        auto j = scene::parse_json(core::format_perf_budget_report_json(rep));
        STRATUM_EXPECT_TRUE(j.has_value());
        if (j) {
            const auto* scenes = j->find("scenes");
            STRATUM_EXPECT_TRUE(scenes && scenes->is_array() && scenes->array_val.size() == 1u);
            if (scenes && scenes->is_array() && !scenes->array_val.empty()) {
                const auto* mf = scenes->array_val[0].find("measured_frames");
                const auto* rq = scenes->array_val[0].find("min_measured_frames");
                STRATUM_EXPECT_TRUE(mf && mf->is_number() && mf->number_val == 0.0);
                STRATUM_EXPECT_TRUE(rq && rq->is_number() && rq->number_val == 30.0);
            }
        }
    }

    // 3. One frame short of the minimum fails even with plausible timings.
    {
        core::PerfBudgetSample few = cpu;
        few.measured_frames = core::kMinPerfBudgetMeasuredFrames - 1u;
        const auto rep = evaluate(few);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_EQ(rep.violations.size(), 1u);
        STRATUM_EXPECT_TRUE(has_violation(rep, "measured_frames"));
    }

    // 4. A claimed frame count with a zero timing is an unmeasured metric, not 100% headroom.
    {
        core::PerfBudgetSample hollow = cpu;
        hollow.p95_frame_ms = 0.0;
        const auto rep = evaluate(hollow);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_EQ(rep.violations.size(), 1u);
        STRATUM_EXPECT_TRUE(has_violation(rep, "p95_frame_ms"));
        STRATUM_EXPECT_TRUE(core::format_perf_budget_report_summary(rep).find("cpu_only.p95_frame_ms was not measured") !=
                            std::string::npos);

        core::PerfBudgetSample no_ram = cpu;
        no_ram.peak_ram_mib = 0.0;
        STRATUM_EXPECT_TRUE(has_violation(evaluate(no_ram), "peak_ram_mib"));
    }

    // 5. GPU limits need GPU samples: CPU frames alone cannot satisfy them.
    {
        core::PerfBudgetSample gpu{};
        gpu.scene = "gpu";
        gpu.measured_frames = 120u;
        gpu.avg_frame_ms = 5.0;
        const auto missing = evaluate(gpu);
        STRATUM_EXPECT_FALSE(missing.passed);
        STRATUM_EXPECT_EQ(missing.violations.size(), 1u);
        STRATUM_EXPECT_TRUE(has_violation(missing, "measured_gpu_frames"));
        STRATUM_EXPECT_FALSE(has_check(missing, "avg_gpu_ms"));

        gpu.measured_gpu_frames = 118u;
        gpu.avg_gpu_ms = 3.0;
        gpu.p99_gpu_ms = 4.0;
        STRATUM_EXPECT_TRUE(evaluate(gpu).passed);

        gpu.p99_gpu_ms = 0.0;
        STRATUM_EXPECT_TRUE(has_violation(evaluate(gpu), "p99_gpu_ms"));
        // A profile without GPU limits does not demand GPU samples.
        STRATUM_EXPECT_FALSE(has_check(evaluate(cpu), "measured_gpu_frames"));
    }

    // 6. A scene may demand more samples than the engine floor, never fewer.
    {
        core::PerfBudgetSample strict{};
        strict.scene = "strict";
        strict.avg_frame_ms = 5.0;
        strict.measured_frames = 239u;
        STRATUM_EXPECT_FALSE(evaluate(strict).passed);
        strict.measured_frames = 240u;
        STRATUM_EXPECT_TRUE(evaluate(strict).passed);

        for (const char* too_low : {"0", "1", "29"}) {
            const std::string json = std::string(R"({"profile_id":"lax","match":{"is_generic_fallback":true},)") +
                R"("scenes":{"*":{"max_avg_frame_ms":50.0,"min_measured_frames":)" + too_low + "}}}";
            STRATUM_EXPECT_FALSE(core::parse_perf_budget_profile_json(json).has_value());
        }
    }

    // 7. One unmeasured scene fails the suite even when another scene is healthy.
    {
        core::PerfBudgetSample none{};
        none.scene = "strict";
        const std::array<core::PerfBudgetSample, 2> samples{cpu, none};
        const auto rep = core::evaluate_perf_budget(hw, *prof_res, samples);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_EQ(rep.scenes.size(), 2u);
        if (rep.scenes.size() == 2u) {
            STRATUM_EXPECT_TRUE(rep.scenes[0].passed);
            STRATUM_EXPECT_FALSE(rep.scenes[1].passed);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(perf_budget_malformed_json_and_schema_rejection) {
    const std::vector<std::string_view> bad_inputs = {
        "",
        "   ",
        "{",
        "[]",
        "{\"profile_id\": \"ok\"} trailing",
        "{\"profile_id\": \"dup\", \"profile_id\": \"dup2\"}",
        "{\"profile_id\": \"bad_esc\", \"description\": \"\\q\"}",
        "{\"profile_id\": \"\", \"match\": {}, \"scenes\": {\"a\": {}}}",
        "{\"schema_version\": 2, \"profile_id\": \"v2\", \"match\": {}, \"scenes\": {\"a\": {}}}",
        "{\"profile_id\": \"no_match\", \"scenes\": {\"a\": {}}}",
        "{\"profile_id\": \"both\", \"match\": {}, \"matchers\": [{}], \"scenes\": {\"a\": {}}}",
        "{\"profile_id\": \"bad_hex\", \"match\": {\"vendor_id\": \"0xZZZ\"}, \"scenes\": {\"a\": {}}}",
        "{\"profile_id\": \"neg_val\", \"match\": {}, \"scenes\": {\"a\": {\"max_avg_frame_ms\": -1.0}}}",
        "{\"profile_id\": \"bad_pct\", \"match\": {}, \"scenes\": {\"a\": {\"max_p50_frame_ms\": 5.0, \"max_p95_frame_ms\": 2.0}}}",
        "{\"profile_id\": \"empty_scenes\", \"match\": {}, \"scenes\": []}",
        "{\"profile_id\": \"dup_scene\", \"match\": {}, \"scenes\": [{\"scene\": \"empty\", \"backend\": \"vulkan\"}, {\"scene\": \"empty\", \"backend\": \"vulkan\"}]}",
        "{\"profile_id\": \"bad_scale\", \"debug_time_scale\": 0.0, \"match\": {\"is_generic_fallback\": true}, \"scenes\": {\"a\": {\"max_avg_frame_ms\": 1.0}}}",
        "{\"profile_id\": \"bad_type\", \"match\": {\"is_generic_fallback\": true}, \"scenes\": {\"a\": {\"max_draw_calls\": \"many\"}}}",
        // Strict unknown-key rejection (prevents silent typos from disabling enforcement)
        "{\"profile_id\": \"unknown_root\", \"extra_root_field\": 1, \"match\": {\"is_generic_fallback\": true}, \"scenes\": {\"a\": {\"max_avg_frame_ms\": 1.0}}}",
        "{\"profile_id\": \"unknown_matcher_key\", \"match\": {\"vendor\": \"0x10DE\"}, \"scenes\": {\"a\": {\"max_avg_frame_ms\": 1.0}}}",
        "{\"profile_id\": \"empty_matcher\", \"match\": {}, \"scenes\": {\"a\": {\"max_avg_frame_ms\": 1.0}}}",
        "{\"profile_id\": \"unknown_scene_key\", \"match\": {\"is_generic_fallback\": true}, \"scenes\": {\"a\": {\"max_avg_fram_ms\": 0.1}}}",
        // Percentile ordering across frame/cpu/gpu including p50 > p99 when p95 == 0
        "{\"profile_id\": \"bad_frame_p50_p99\", \"match\": {\"is_generic_fallback\": true}, \"scenes\": {\"a\": {\"max_p50_frame_ms\": 5.0, \"max_p99_frame_ms\": 3.0}}}",
        "{\"profile_id\": \"bad_cpu_p50_p95\", \"match\": {\"is_generic_fallback\": true}, \"scenes\": {\"a\": {\"max_p50_cpu_ms\": 4.0, \"max_p95_cpu_ms\": 2.0}}}",
        "{\"profile_id\": \"bad_cpu_p50_p99\", \"match\": {\"is_generic_fallback\": true}, \"scenes\": {\"a\": {\"max_p50_cpu_ms\": 4.0, \"max_p99_cpu_ms\": 2.0}}}",
        "{\"profile_id\": \"bad_gpu_p95_p99\", \"match\": {\"is_generic_fallback\": true}, \"scenes\": {\"a\": {\"max_p95_gpu_ms\": 4.0, \"max_p99_gpu_ms\": 2.0}}}",
        "{\"profile_id\": \"bad_gpu_p50_p99\", \"match\": {\"is_generic_fallback\": true}, \"scenes\": {\"a\": {\"max_p50_gpu_ms\": 4.0, \"max_p99_gpu_ms\": 2.0}}}",
        // Zero-enabled-check scene budget rejection
        "{\"profile_id\": \"no_checks\", \"match\": {\"is_generic_fallback\": true}, \"scenes\": {\"a\": {\"require_zero_live_bytes\": false}}}"
    };

    for (std::string_view bad : bad_inputs) {
        auto res = core::parse_perf_budget_profile_json(bad);
        STRATUM_EXPECT_FALSE(res.has_value());
    }

    // AssetRegistry monotonic registry_id (ABA address reuse) and residency eviction revision bumps
    {
        alignas(assets::AssetRegistry) unsigned char storage[sizeof(assets::AssetRegistry)];
        auto* reg_a = ::new (static_cast<void*>(storage)) assets::AssetRegistry();
        const uint64_t id_a = reg_a->registry_id();
        auto mesh_res = reg_a->load_mesh("proc://cube");
        auto tex_res = reg_a->load_texture("tex://checker");
        STRATUM_EXPECT_TRUE(mesh_res.has_value());
        STRATUM_EXPECT_TRUE(tex_res.has_value());
        const uint64_t mrev_before = reg_a->mesh_revision();
        const uint64_t trev_before = reg_a->texture_revision();

        assets::ResidencyBudgetConfig rcfg{};
        rcfg.cpu_soft_budget_bytes = 1u;
        rcfg.cpu_hard_budget_bytes = 1u;
        rcfg.gpu_soft_budget_bytes = 1u;
        rcfg.gpu_hard_budget_bytes = 1u;
        rcfg.min_frames_before_evict = 0u;
        rcfg.max_evictions_per_frame = 16u;
        reg_a->set_residency_budget(rcfg);
        const std::unordered_set<uint64_t> empty_refs;
        const auto ev = reg_a->enforce_residency_budget(10u, empty_refs, empty_refs);
        STRATUM_EXPECT_TRUE(ev.evicted_meshes >= 1u);
        STRATUM_EXPECT_TRUE(ev.evicted_textures >= 1u);
        STRATUM_EXPECT_TRUE(reg_a->mesh_revision() > mrev_before);
        STRATUM_EXPECT_TRUE(reg_a->texture_revision() > trev_before);
        reg_a->~AssetRegistry();

        auto* reg_b = ::new (static_cast<void*>(storage)) assets::AssetRegistry();
        const uint64_t id_b = reg_b->registry_id();
        STRATUM_EXPECT_NE(id_a, 0ULL);
        STRATUM_EXPECT_NE(id_b, 0ULL);
        STRATUM_EXPECT_NE(id_a, id_b);
        reg_b->~AssetRegistry();
    }

    TempDirGuard tmp("malformed_dir");
    // Empty directory fails
    STRATUM_EXPECT_FALSE(core::load_perf_budget_profiles_dir(tmp.dir).has_value());
    // Missing directory fails
    STRATUM_EXPECT_FALSE(core::load_perf_budget_profiles_dir(tmp.dir / "does_not_exist").has_value());
    // Missing file fails
    STRATUM_EXPECT_FALSE(core::load_perf_budget_profile(tmp.dir / "missing.json").has_value());

    // Directory containing a malformed JSON file fails loudly
    write_text(tmp.dir / "broken.json", "{ not valid json");
    STRATUM_EXPECT_FALSE(core::load_perf_budget_profiles_dir(tmp.dir).has_value());
    std::filesystem::remove(tmp.dir / "broken.json");

    // Directory containing duplicate profile_id across two files fails loudly
    const char* dup_json = R"({"profile_id":"same_id","match":{"is_generic_fallback":true},"scenes":{"empty":{"max_avg_frame_ms":10.0}}})";
    write_text(tmp.dir / "a.json", dup_json);
    write_text(tmp.dir / "b.json", dup_json);
    STRATUM_EXPECT_FALSE(core::load_perf_budget_profiles_dir(tmp.dir).has_value());

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(perf_budget_live_aether_citadel_and_solaris_vanguard_and_mcp_profiler) {
    const std::filesystem::path bdir = repo_budgets_dir();
    auto profiles_res = core::load_perf_budget_profiles_dir(bdir);
    STRATUM_EXPECT_TRUE(profiles_res.has_value());
    if (!profiles_res) return;

    const std::filesystem::path aether_scene =
        repo_source_dir() / "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene";
    const std::filesystem::path solaris_scene =
        repo_source_dir() / "samples" / "solaris_vanguard" / "scenes" / "orbital_bastion.stscene";
    STRATUM_EXPECT_TRUE(std::filesystem::exists(aether_scene));
    STRATUM_EXPECT_TRUE(std::filesystem::exists(solaris_scene));

    // 1. Live Aether Citadel & Solaris Vanguard CPU frame-budget evaluation
    const core::PerfBudgetSample aether_sample =
        measure_live_game_simulation_sample(aether_scene, "aether_citadel", 60u);
    const core::PerfBudgetSample solaris_sample =
        measure_live_game_simulation_sample(solaris_scene, "solaris_vanguard", 60u);

    STRATUM_EXPECT_EQ(aether_sample.measured_frames, 60u);
    STRATUM_EXPECT_EQ(solaris_sample.measured_frames, 60u);
    STRATUM_EXPECT_EQ(aether_sample.live_bytes_after_teardown, 0ULL);
    STRATUM_EXPECT_EQ(solaris_sample.live_bytes_after_teardown, 0ULL);

    const core::HardwareFingerprint sw_hw = core::make_host_hardware_fingerprint(
        "software", 0u, 0u, "Stratum Software PBR Rasterizer (CPU)");
    const std::array<core::PerfBudgetSample, 2> game_samples{aether_sample, solaris_sample};
    const core::PerfBudgetReport game_rep =
        core::evaluate_perf_budgets(sw_hw, *profiles_res, game_samples);

    STRATUM_EXPECT_TRUE(game_rep.passed);
    STRATUM_EXPECT_EQ(game_rep.match.profile_id, std::string("software_cpu"));
    STRATUM_EXPECT_EQ(game_rep.scenes_checked, 2u);
    STRATUM_EXPECT_TRUE(game_rep.violations.empty());

    // Write deterministic JSON report & verify parse roundtrip
    TempDirGuard tmp("live_games");
    const std::filesystem::path rep_path = tmp.dir / "games_budget_report.json";
    STRATUM_EXPECT_TRUE(core::write_perf_budget_report_json(rep_path, game_rep).has_value());
    STRATUM_EXPECT_TRUE(std::filesystem::exists(rep_path));
    {
        std::ifstream ifs(rep_path, std::ios::binary);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto pj = scene::parse_json(txt);
        STRATUM_EXPECT_TRUE(pj.has_value());
        if (pj) {
            const auto* p = pj->find("passed");
            STRATUM_EXPECT_TRUE(p && p->is_bool() && p->bool_val);
            const auto* sc = pj->find("scenes_checked");
            STRATUM_EXPECT_TRUE(sc && sc->is_number() && sc->number_val == 2.0);
        }
    }

    // Strict negative check on live game metrics with impossible budget
    auto tight_res = core::parse_perf_budget_profile_json(R"({
        "profile_id": "impossible_tight",
        "match": { "is_generic_fallback": true },
        "scenes": {
            "aether_citadel": { "max_avg_frame_ms": 0.00001, "max_peak_ram_mib": 0.1 },
            "solaris_vanguard": { "max_avg_frame_ms": 0.00001, "max_peak_ram_mib": 0.1 }
        }
    })");
    STRATUM_EXPECT_TRUE(tight_res.has_value());
    if (tight_res) {
        const auto fail_rep = core::evaluate_perf_budget(sw_hw, *tight_res, game_samples);
        STRATUM_EXPECT_FALSE(fail_rep.passed);
        STRATUM_EXPECT_TRUE(fail_rep.violations.size() >= 2u);
    }

    // 2. MCP `profiler.capture` hardware_budget integration (CPU-only + strict negative tight file)
    {
        const std::filesystem::path foundry_scene =
            repo_source_dir() / "samples" / "orbital_foundry" / "scenes" / "foundry.stscene";
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig mcfg{};
        mcfg.project_dir = repo_source_dir();
        mcfg.scene_path = foundry_scene;
        mcfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(mcfg).has_value());

        // Tool count remains stable (30 built-in tools; profiler.capture extended in-place)
        const auto defs = sess.tool_definitions();
        STRATUM_EXPECT_EQ(defs.size(), 43u);

        scene::JsonValue args = scene::JsonValue::make_object();
        args.set("frames", core::kMinPerfBudgetMeasuredFrames);
        args.set("include_gpu", false);
        args.set("budget_scene", "aether_citadel");
        args.set("budget_dir", bdir.string());
        auto cap = sess.call_tool("profiler.capture", args);
        STRATUM_EXPECT_TRUE(cap.has_value());
        if (cap) {
            const auto* hb = cap->find("hardware_budget");
            STRATUM_EXPECT_TRUE(hb && hb->is_object());
            if (hb && hb->is_object()) {
                const auto* avail = hb->find("available");
                const auto* passed = hb->find("passed");
                const auto* mp = hb->find("matched_profile");
                const auto* headroom = hb->find("min_headroom_pct");
                STRATUM_EXPECT_TRUE(avail && avail->is_bool() && avail->bool_val);
                // The CPU-only capture draws nothing, so it can match a profile but never pass it.
                STRATUM_EXPECT_TRUE(passed && passed->is_bool() && !passed->bool_val);
                const auto* reason = hb->find("reason");
                STRATUM_EXPECT_TRUE(reason && reason->is_string() &&
                                    reason->string_val.find("rendered no frames") != std::string::npos);
                STRATUM_EXPECT_TRUE(headroom && headroom->is_number());
                STRATUM_EXPECT_TRUE(mp && mp->is_object());
                if (mp && mp->is_object()) {
                    const auto* pid = mp->find("profile_id");
                    STRATUM_EXPECT_TRUE(pid && pid->is_string() && pid->string_val == "software_cpu");
                }
            }
        }

        // Negative: impossible tight budget_file reports passed=false cleanly
        const std::filesystem::path tight_path = tmp.dir / "mcp_impossible.json";
        write_text(tight_path, R"({
            "profile_id": "mcp_impossible",
            "match": { "is_generic_fallback": true },
            "scenes": { "*": { "max_peak_ram_mib": 0.01 } }
        })");
        scene::JsonValue bad_args = scene::JsonValue::make_object();
        bad_args.set("frames", 2u);
        bad_args.set("include_gpu", false);
        bad_args.set("budget_file", tight_path.string());
        auto cap_fail = sess.call_tool("profiler.capture", bad_args);
        STRATUM_EXPECT_TRUE(cap_fail.has_value());
        if (cap_fail) {
            const auto* hb = cap_fail->find("hardware_budget");
            STRATUM_EXPECT_TRUE(hb && hb->is_object());
            if (hb && hb->is_object()) {
                const auto* passed = hb->find("passed");
                STRATUM_EXPECT_TRUE(passed && passed->is_bool() && !passed->bool_val);
                // measured_frames fails on this path too, so name the RAM violation explicitly.
                bool ram_violation = false;
                bool leak_check_listed = false;
                const auto* scenes = hb->find("scenes");
                STRATUM_EXPECT_TRUE(scenes && scenes->is_array() && scenes->array_val.size() == 1u);
                if (scenes && scenes->is_array() && !scenes->array_val.empty()) {
                    const auto* checks = scenes->array_val[0].find("checks");
                    STRATUM_EXPECT_TRUE(checks && checks->is_array());
                    if (checks && checks->is_array()) {
                        for (const auto& check : checks->array_val) {
                            const auto* metric = check.find("metric");
                            const auto* ok = check.find("passed");
                            if (!metric || !ok) continue;
                            ram_violation |= metric->string_val == "peak_ram_mib" && !ok->bool_val;
                            leak_check_listed |= metric->string_val == "live_bytes_after_teardown";
                        }
                    }
                }
                STRATUM_EXPECT_TRUE(ram_violation);
                STRATUM_EXPECT_FALSE(leak_check_listed); // the session is still alive, so nothing was measured
            }
        }

        // Negative: passing both budget_dir and budget_file returns InvalidArgument
        scene::JsonValue conflict_args = scene::JsonValue::make_object();
        conflict_args.set("frames", 2u);
        conflict_args.set("include_gpu", false);
        conflict_args.set("budget_dir", bdir.string());
        conflict_args.set("budget_file", tight_path.string());
        auto cap_conflict = sess.call_tool("profiler.capture", conflict_args);
        STRATUM_EXPECT_FALSE(cap_conflict.has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
