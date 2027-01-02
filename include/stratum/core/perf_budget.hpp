#pragma once

#include "stratum/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::core {

// Fewest measured frames that can support a pass/fail performance verdict. Below this, P95/P99 are
// decided by one or two frames, and a run that measured nothing would otherwise read as 0 ms.
inline constexpr uint32_t kMinPerfBudgetMeasuredFrames = 30u;

// ============================================================================
// Hardware-Specific Performance Regression Budgets (Pure-CPU / stratum_core)
// Zero Vulkan / SDL3 / OpenGL / stratum_scene dependencies.
// ============================================================================

struct HardwareFingerprint {
    uint32_t vendor_id = 0u;
    uint32_t device_id = 0u;
    std::string device_name;
    std::string backend = "software"; // "vulkan" | "opengl" | "software" | "cpu" | "metal" | "d3d12" | "webgpu"
    std::string cpu_arch;
    std::string build_type;

    bool operator==(const HardwareFingerprint&) const = default;
};

enum class PerfBudgetMatchTier : uint8_t {
    None = 0,
    GenericFallback = 1,
    BackendFallback = 2,
    VendorWildcard = 3,
    DeviceNameOnly = 4,
    VendorAndDeviceName = 5,
    ExactVendorAndDevice = 6,
};

[[nodiscard]] std::string_view to_string(PerfBudgetMatchTier tier) noexcept;
[[nodiscard]] std::string current_cpu_arch();
[[nodiscard]] std::string current_build_type();
[[nodiscard]] std::string normalize_backend_name(std::string_view backend);
[[nodiscard]] std::string format_hex_u32(uint32_t value);
[[nodiscard]] bool parse_u32_hex_or_dec(std::string_view text, uint32_t& out) noexcept;

[[nodiscard]] HardwareFingerprint make_host_hardware_fingerprint(
    std::string_view backend = "software",
    uint32_t vendor_id = 0u,
    uint32_t device_id = 0u,
    std::string_view device_name = "");

struct PerfBudgetMatcher {
    uint32_t vendor_id = 0u; // 0 = wildcard
    uint32_t device_id = 0u; // 0 = wildcard
    std::vector<std::string> device_name_substrings; // case-insensitive substring match; empty = wildcard
    std::vector<std::string> backends;               // case-insensitive exact match; empty = wildcard
    std::vector<std::string> cpu_archs;              // case-insensitive exact match; empty = wildcard
    std::vector<std::string> build_types;            // case-insensitive exact match; empty = wildcard
    bool is_generic_fallback = false;

    bool operator==(const PerfBudgetMatcher&) const = default;
};

struct ScenePerfBudget {
    std::string scene;   // Workload/game name or "*" wildcard
    std::string backend; // Optional backend filter (e.g. "vulkan" vs "opengl"); empty = any matched backend

    // Total wall-clock frame time budgets (ms; <= 0 disables that specific check)
    double max_avg_frame_ms = 0.0;
    double max_p50_frame_ms = 0.0;
    double max_p95_frame_ms = 0.0;
    double max_p99_frame_ms = 0.0;

    // CPU frame time budgets (ms; <= 0 disables)
    double max_cpu_frame_ms = 0.0;
    double max_p50_cpu_ms = 0.0;
    double max_p95_cpu_ms = 0.0;
    double max_p99_cpu_ms = 0.0;

    // GPU frame time budgets (ms; <= 0 disables)
    double max_gpu_frame_ms = 0.0;
    double max_p50_gpu_ms = 0.0;
    double max_p95_gpu_ms = 0.0;
    double max_p99_gpu_ms = 0.0;

    // Memory & draw-call budgets (<= 0 / 0 disables)
    double max_peak_ram_mib = 0.0;
    double max_peak_vram_mib = 0.0;
    uint32_t max_draw_calls = 0u;

    // Samples required before any result for this scene can pass. A profile may raise this above
    // kMinPerfBudgetMeasuredFrames but never lower it.
    uint32_t min_measured_frames = kMinPerfBudgetMeasuredFrames;

    // Strict zero-leak teardown gate (MemoryTracker::total_live_bytes() == 0)
    bool require_zero_live_bytes = true;

    bool operator==(const ScenePerfBudget&) const = default;
};

struct PerfBudgetProfile {
    uint32_t schema_version = 1u;
    std::string profile_id;
    std::string display_name;
    std::string description;
    std::string source_path;
    double debug_time_scale = 1.0; // Multiplier applied to time budgets only on Debug builds when > 1.0
    // Largest STRATUM_PERF_HOST_TIME_SCALE this profile accepts. That variable lets a slow shared CI host relax
    // time budgets; reports show the applied scale. 1.0 (the default) ignores the variable.
    double max_host_time_scale = 1.0;
    std::vector<PerfBudgetMatcher> matchers;
    std::vector<ScenePerfBudget> scenes;

    bool operator==(const PerfBudgetProfile&) const = default;
};

struct PerfBudgetSample {
    std::string scene;
    uint32_t measured_frames = 0u;     // Frames whose wall time was actually recorded (not frames requested)
    uint32_t measured_gpu_frames = 0u; // Frames with a resolved GPU timestamp; required by GPU time limits

    double avg_frame_ms = 0.0;
    double p50_frame_ms = 0.0;
    double p95_frame_ms = 0.0;
    double p99_frame_ms = 0.0;

    double avg_cpu_ms = 0.0;
    double p50_cpu_ms = 0.0;
    double p95_cpu_ms = 0.0;
    double p99_cpu_ms = 0.0;

    double avg_gpu_ms = 0.0;
    double p50_gpu_ms = 0.0;
    double p95_gpu_ms = 0.0;
    double p99_gpu_ms = 0.0;

    double peak_ram_mib = 0.0;
    double peak_vram_mib = 0.0;
    uint32_t draw_calls = 0u;
    uint64_t live_bytes_after_teardown = 0ULL;
    // false while the workload is still running: the leak check is left out, not reported as passed
    bool teardown_measured = true;
};

enum class PerfBudgetCheckKind : uint8_t {
    UpperLimit = 0,      // actual must not exceed limit
    MinimumRequired = 1, // actual must reach limit (sample counts)
    Unmeasured = 2,      // a limit is configured but the metric was never measured; always a failure
};

[[nodiscard]] std::string_view to_string(PerfBudgetCheckKind kind) noexcept;

struct PerfBudgetMetricCheck {
    std::string scene;
    std::string metric;
    PerfBudgetCheckKind kind = PerfBudgetCheckKind::UpperLimit;
    double actual = 0.0;
    double limit = 0.0;
    double headroom_pct = 0.0; // Positive = under budget, negative = over budget
    bool passed = true;
};

struct PerfBudgetMatchResult {
    bool matched = false;
    size_t profile_index = 0u;
    std::string profile_id;
    std::string display_name;
    std::string source_path;
    PerfBudgetMatchTier tier = PerfBudgetMatchTier::None;
    int32_t score = 0;
};

struct PerfBudgetSceneResult {
    std::string scene;
    std::string matched_budget_scene;
    uint32_t measured_frames = 0u;
    uint32_t measured_gpu_frames = 0u;
    uint32_t min_measured_frames = 0u;
    bool passed = true;
    double min_headroom_pct = 0.0;
    std::vector<PerfBudgetMetricCheck> checks;
    std::vector<PerfBudgetMetricCheck> violations;
};

struct PerfBudgetReport {
    bool passed = false;
    HardwareFingerprint hardware{};
    PerfBudgetMatchResult match{};
    double applied_time_scale = 1.0;
    uint32_t scenes_checked = 0u;
    uint32_t checks_passed = 0u;
    uint32_t checks_failed = 0u;
    double min_headroom_pct = 0.0;
    std::vector<PerfBudgetSceneResult> scenes;
    std::vector<PerfBudgetMetricCheck> violations;
    std::string error_reason;
};

[[nodiscard]] Result<PerfBudgetProfile> parse_perf_budget_profile_json(
    std::string_view json_text,
    std::string_view source_label = "");

[[nodiscard]] Result<PerfBudgetProfile> load_perf_budget_profile(
    const std::filesystem::path& path);

[[nodiscard]] Result<std::vector<PerfBudgetProfile>> load_perf_budget_profiles_dir(
    const std::filesystem::path& dir);

// Resolves the default `benchmarks/budgets` directory from an optional hint,
// `STRATUM_BUDGET_DIR`, current working directory, or executable-relative SDK paths.
[[nodiscard]] std::filesystem::path resolve_default_budget_dir(
    const std::filesystem::path& hint_dir = {});

[[nodiscard]] PerfBudgetMatchResult match_perf_budget_profile(
    const HardwareFingerprint& hw,
    std::span<const PerfBudgetProfile> profiles);

[[nodiscard]] PerfBudgetReport evaluate_perf_budget(
    const HardwareFingerprint& hw,
    const PerfBudgetProfile& profile,
    std::span<const PerfBudgetSample> samples);

[[nodiscard]] PerfBudgetReport evaluate_perf_budgets(
    const HardwareFingerprint& hw,
    std::span<const PerfBudgetProfile> profiles,
    std::span<const PerfBudgetSample> samples);

[[nodiscard]] std::string format_perf_budget_report_json(const PerfBudgetReport& report);
[[nodiscard]] std::string format_perf_budget_report_summary(const PerfBudgetReport& report);
[[nodiscard]] Status write_perf_budget_report_json(const std::filesystem::path& path,
                                                   const PerfBudgetReport& report);

} // namespace stratum::core
