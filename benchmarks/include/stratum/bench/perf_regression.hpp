#pragma once

#include "stratum/bench/benchmark_suite.hpp"
#include "stratum/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace stratum::bench {

struct ScenePerfBaseline {
    std::string name;
    double avg_frame_ms = 0.0;
    double p95_frame_ms = 0.0;
    double cpu_ms = 0.0;
    double physics_ms = 0.0;
    double steady_rss_mb = 0.0;
    double peak_vram_mb = 0.0;
};

struct PerfBaseline {
    uint32_t version = 1u;
    std::string gpu_name;
    std::unordered_map<std::string, ScenePerfBaseline> scenes;
};

struct PerfRegressionThresholds {
    double max_frame_ratio = 1.25;
    double max_mem_ratio = 1.25;
    bool require_clean_teardown = true;
};

enum class PerfViolationKind : uint8_t {
    AboveLimit,    // actual > limit
    TooFewSamples, // actual < limit (measured frames)
    Unmeasured     // A time that must be compared is 0 in the run or in the baseline
};

struct PerfViolation {
    std::string scene;
    std::string metric;
    double actual = 0.0;
    double baseline = 0.0;
    double limit = 0.0;
    double ratio = 0.0;
    PerfViolationKind kind = PerfViolationKind::AboveLimit;
};

struct PerfRegressionReport {
    bool passed = true;
    uint32_t scenes_checked = 0;
    std::vector<PerfViolation> violations;
    std::vector<std::string> scenes_without_baseline; // Ran, but there was nothing to compare them with
};

// Fails without writing when a scene has fewer than core::kMinPerfBudgetMeasuredFrames measured frames or no
// frame or CPU time, because later runs would be judged against noise.
[[nodiscard]] Status save_perf_baseline(const std::filesystem::path& path,
                                        const BenchSuiteResult& suite);

[[nodiscard]] Result<PerfBaseline> load_perf_baseline(const std::filesystem::path& path);

// Fails closed: timings only count with at least core::kMinPerfBudgetMeasuredFrames measured frames, and a time
// or RSS value that the baseline has but the run did not measure (0), or a baseline without a frame time, is a
// violation rather than a pass.
[[nodiscard]] PerfRegressionReport evaluate_perf_regression(
    const BenchSuiteResult& suite,
    const PerfBaseline& baseline,
    const PerfRegressionThresholds& thresholds = {});

[[nodiscard]] std::string format_perf_regression_report(const PerfRegressionReport& report);

} // namespace stratum::bench
