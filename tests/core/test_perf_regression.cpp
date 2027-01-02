#include "stratum/bench/perf_regression.hpp"
#include "stratum/core/perf_budget.hpp"
#include "stratum/test/test_harness.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::bench;

constexpr uint32_t kMinFrames = core::kMinPerfBudgetMeasuredFrames;

BenchSuiteResult make_suite(uint32_t measured_frames, double frame_ms) {
    SceneBenchResult s{};
    s.name = "unit";
    s.measured_frames = measured_frames;
    s.avg_frame_ms = frame_ms;
    s.p95_frame_ms = frame_ms;
    s.cpu_ms = frame_ms;
    s.steady_rss_mb = 100.0;
    s.peak_vram_mb = 10.0;
    BenchSuiteResult suite{};
    suite.gpu_name = "Unit GPU";
    suite.scenes.push_back(s);
    return suite;
}

PerfBaseline make_baseline(double frame_ms) {
    ScenePerfBaseline b{};
    b.name = "unit";
    b.avg_frame_ms = frame_ms;
    b.p95_frame_ms = frame_ms;
    b.cpu_ms = frame_ms;
    b.steady_rss_mb = 100.0;
    b.peak_vram_mb = 10.0;
    PerfBaseline out{};
    out.scenes.emplace(b.name, b);
    return out;
}

bool has_violation(const PerfRegressionReport& r, std::string_view metric, PerfViolationKind kind) {
    for (const PerfViolation& v : r.violations) {
        if (v.metric == metric && v.kind == kind) return true;
    }
    return false;
}

} // namespace

STRATUM_TEST(perf_regression_needs_the_minimum_sample_count) {
    const PerfBaseline base = make_baseline(10.0);

    STRATUM_EXPECT_TRUE(evaluate_perf_regression(make_suite(kMinFrames, 10.0), base).passed);

    for (const uint32_t frames : {0u, 1u, kMinFrames - 1u}) {
        const auto rep = evaluate_perf_regression(make_suite(frames, 1.0), base);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_EQ(rep.violations.size(), 1u);
        STRATUM_EXPECT_TRUE(has_violation(rep, "measured_frames", PerfViolationKind::TooFewSamples));
        const std::string text = format_perf_regression_report(rep);
        STRATUM_EXPECT_TRUE(text.find("Performance Regression Gate: FAIL") != std::string::npos);
        STRATUM_EXPECT_TRUE(text.find("unit.measured_frames actual=" + std::to_string(frames) + " < required=" +
                                      std::to_string(kMinFrames)) != std::string::npos);
    }
}

STRATUM_TEST(perf_regression_rejects_unmeasured_times) {
    const PerfBaseline base = make_baseline(10.0);

    for (const double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
        const auto rep = evaluate_perf_regression(make_suite(kMinFrames, bad), base);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_violation(rep, "avg_frame_ms", PerfViolationKind::Unmeasured));
        STRATUM_EXPECT_TRUE(has_violation(rep, "p95_frame_ms", PerfViolationKind::Unmeasured));
        STRATUM_EXPECT_TRUE(has_violation(rep, "cpu_ms", PerfViolationKind::Unmeasured));
    }

    // Physics that never ran must not look like physics that got faster.
    PerfBaseline physics = make_baseline(10.0);
    physics.scenes.at("unit").physics_ms = 25.0;
    BenchSuiteResult no_physics = make_suite(kMinFrames, 10.0);
    STRATUM_EXPECT_TRUE(has_violation(evaluate_perf_regression(no_physics, physics), "physics_ms",
                                      PerfViolationKind::Unmeasured));
    no_physics.scenes[0].physics_ms = 20.0;
    STRATUM_EXPECT_TRUE(evaluate_perf_regression(no_physics, physics).passed);

    // A baseline without a frame time used to switch the comparison off.
    const auto no_base = evaluate_perf_regression(make_suite(kMinFrames, 10.0), make_baseline(0.0));
    STRATUM_EXPECT_FALSE(no_base.passed);
    STRATUM_EXPECT_EQ(no_base.violations.size(), 1u);
    STRATUM_EXPECT_TRUE(has_violation(no_base, "avg_frame_ms", PerfViolationKind::Unmeasured));
    STRATUM_EXPECT_TRUE(format_perf_regression_report(no_base).find("unit.avg_frame_ms was not measured") !=
                        std::string::npos);

    // p95 and CPU time are optional in a hand-written baseline.
    PerfBaseline avg_only = make_baseline(10.0);
    avg_only.scenes.at("unit").p95_frame_ms = 0.0;
    avg_only.scenes.at("unit").cpu_ms = 0.0;
    STRATUM_EXPECT_TRUE(evaluate_perf_regression(make_suite(kMinFrames, 10.0), avg_only).passed);
}

STRATUM_TEST(perf_regression_still_reports_slowdowns_leaks_and_missing_scenes) {
    const auto slow = evaluate_perf_regression(make_suite(kMinFrames, 20.0), make_baseline(10.0));
    STRATUM_EXPECT_FALSE(slow.passed);
    STRATUM_EXPECT_TRUE(has_violation(slow, "avg_frame_ms", PerfViolationKind::AboveLimit));

    BenchSuiteResult leaky = make_suite(kMinFrames, 10.0);
    leaky.scenes[0].live_bytes_after_teardown = 64u;
    STRATUM_EXPECT_FALSE(evaluate_perf_regression(leaky, make_baseline(10.0)).passed);

    BenchSuiteResult other = make_suite(kMinFrames, 10.0);
    other.scenes[0].name = "other";
    STRATUM_EXPECT_FALSE(evaluate_perf_regression(other, make_baseline(10.0)).passed);

    // A scene without a baseline is allowed next to checked ones, but the report has to name it.
    BenchSuiteResult both = make_suite(kMinFrames, 10.0);
    both.scenes.push_back(other.scenes[0]);
    const auto partial = evaluate_perf_regression(both, make_baseline(10.0));
    STRATUM_EXPECT_TRUE(partial.passed);
    STRATUM_EXPECT_TRUE(format_perf_regression_report(partial).find("[NOT CHECKED] other") != std::string::npos);
}

STRATUM_TEST(perf_regression_refuses_to_save_an_unusable_baseline) {
    const fs::path dir = fs::temp_directory_path() /
        ("stratum_perf_regression_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const fs::path path = dir / "baseline.json";

    STRATUM_EXPECT_FALSE(save_perf_baseline(path, make_suite(kMinFrames - 1u, 10.0)).has_value());
    STRATUM_EXPECT_FALSE(save_perf_baseline(path, make_suite(kMinFrames, 0.0)).has_value());
    BenchSuiteResult no_cpu_time = make_suite(kMinFrames, 10.0);
    no_cpu_time.scenes[0].cpu_ms = 0.0;
    STRATUM_EXPECT_FALSE(save_perf_baseline(path, no_cpu_time).has_value());
    STRATUM_EXPECT_FALSE(fs::exists(path));

    const BenchSuiteResult good = make_suite(kMinFrames, 10.0);
    STRATUM_EXPECT_TRUE(save_perf_baseline(path, good).has_value());
    const auto loaded = load_perf_baseline(path);
    STRATUM_EXPECT_TRUE(loaded.has_value());
    if (loaded) STRATUM_EXPECT_TRUE(evaluate_perf_regression(good, *loaded).passed);

    std::error_code ec;
    fs::remove_all(dir, ec);
}

int main() {
    return stratum::test::run_all_tests();
}
