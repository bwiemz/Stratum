#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/perf_budget.hpp"
#include "stratum/rhi/feature_report.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace stratum::bench {

struct BenchConfig {
    std::string scene = "all"; // "empty" | "dense" | "physics" | "nextgen" | "all"
    uint32_t frames = 300;
    uint32_t warmup = 60;
    uint32_t width = 1280;
    uint32_t height = 720;
    rhi::VkDeviceSelection device_selection{};
};

// Predefined non-measured target thresholds (literature/projected synthetic budget references;
// strictly separated from measured same-host base UE 5.9 comparisons).
struct PredefinedTargetBudget {
    double target_frame_ms = 0.0;
    double target_ram_mb = 0.0;
    double target_vram_mb = 0.0;
    double projected_nextgen_frame_ms = 0.0;
    double projected_nextgen_ram_mb = 0.0;
    double projected_nextgen_vram_mb = 0.0;

    double ratio_vs_target_frame = 0.0;
    double ratio_vs_projected_frame = 0.0;
    double ram_ratio_vs_target = 0.0;
    double vram_ratio_vs_target = 0.0;
    double vram_driver_ratio_vs_target = 0.0;
    double ram_ratio_vs_projected = 0.0;
    double vram_ratio_vs_projected = 0.0;
    bool passes_speed_target = false;
    bool passes_memory_target = false;
};

// Measured same-host head-to-head comparison against base Unreal Engine 5.9.0-preview-2
// (/home/brandon/UE5.9-src on AMD Ryzen 7 9800X3D + NVIDIA RTX PRO 4500 Blackwell, 1280x720 Vulkan).
struct MeasuredSameHostUe59 {
    bool same_host_hardware_match = false;
    std::string engine_version;
    std::string reference_host;
    std::string recorded_date;
    std::string variant_label;
    double ue59_avg_frame_ms = 0.0;
    double ue59_gpu_ms = 0.0;
    double ue59_rss_mb = 0.0;
    double ue59_vram_mib = 0.0;

    std::string alt_variant_label;
    double ue59_alt_avg_frame_ms = 0.0;

    // Populated strictly when `same_host_hardware_match == true` (0.0 on mismatched hardware)
    double measured_speedup_vs_ue59 = 0.0;
    double measured_speedup_vs_ue59_alt = 0.0;
    double measured_ram_ratio_vs_ue59 = 0.0;
    double measured_vram_ratio_vs_ue59 = 0.0;
};

struct SceneBenchResult {
    std::string name;
    std::string description;
    uint32_t entity_count = 0;
    uint32_t mesh_instance_count = 0;
    uint32_t physics_body_count = 0;
    uint32_t warmup_frames = 0;
    uint32_t measured_frames = 0;     // Frames actually timed
    uint32_t measured_gpu_frames = 0; // Frames with a resolved GPU timestamp
    uint32_t width = 0;
    uint32_t height = 0;

    // Frame timing (wall-clock per frame inside timed loop, non-stalling)
    double avg_frame_ms = 0.0;
    double p50_frame_ms = 0.0;
    double p95_frame_ms = 0.0;
    double p99_frame_ms = 0.0;
    double min_frame_ms = 0.0;
    double max_frame_ms = 0.0;
    double fps = 0.0;

    // CPU & GPU breakdown (including P50/P95/P99 percentiles)
    double cpu_ms = 0.0;
    double p50_cpu_ms = 0.0;
    double p95_cpu_ms = 0.0;
    double p99_cpu_ms = 0.0;
    double cpu_record_ms = 0.0;
    double physics_ms = 0.0;
    double gpu_ms = 0.0;
    double p50_gpu_ms = 0.0;
    double p95_gpu_ms = 0.0;
    double p99_gpu_ms = 0.0;
    double gpu_cull_ms = 0.0;
    double gpu_shadow_ms = 0.0;
    double gpu_pbr_ms = 0.0;
    double gpu_ssao_ms = 0.0;
    double gpu_gi_ms = 0.0;
    double gpu_bloom_ms = 0.0;
    double gpu_taa_ms = 0.0;
    double gpu_tonemap_ms = 0.0;
    uint32_t avg_main_draws = 0;
    uint32_t avg_shadow_draws = 0;
    uint32_t avg_meshlet_draws = 0;

    // Process RAM (/proc/self/status)
    double steady_rss_mb = 0.0;
    double peak_rss_mb = 0.0;

    // Vulkan VRAM (GpuAllocator + VK_EXT_memory_budget)
    double steady_vram_mb = 0.0;         // tracked_used_bytes (MiB)
    double peak_vram_mb = 0.0;           // tracked_peak_bytes (MiB)
    double steady_vram_alloc_mb = 0.0;   // tracked_allocated_bytes (MiB)
    double steady_vram_driver_mb = 0.0;  // driver_usage_bytes (MiB)
    double peak_vram_driver_mb = 0.0;    // peak driver_usage_bytes (MiB)
    double vram_driver_budget_mb = 0.0;  // driver_budget_bytes (MiB)

    // Teardown leak verification
    uint64_t live_bytes_after_teardown = 0;

    // Strictly separated: predefined synthetic targets vs measured same-host base UE 5.9
    PredefinedTargetBudget predefined_target_budget{};
    MeasuredSameHostUe59 measured_same_host_ue59{};

    // Convenience mirrors of predefined_target_budget flags
    bool passes_speed_target = false;
    bool passes_memory_target = false;
};

struct BenchSuiteResult {
    std::string gpu_name;
    uint32_t gpu_vendor_id = 0u;
    uint32_t gpu_device_id = 0u;
    uint32_t gpu_device_index = 0u;
    std::string backend = "vulkan";
    uint32_t vulkan_api_version = 0;
    float timestamp_period_ns = 0.0f;
    BenchConfig config{};
    std::vector<SceneBenchResult> scenes;
    bool all_teardowns_clean = true;
    bool all_targets_met = true;
};

[[nodiscard]] Result<BenchSuiteResult> run_benchmarks(const BenchConfig& config);
[[nodiscard]] core::HardwareFingerprint make_bench_hardware_fingerprint(const BenchSuiteResult& result);
[[nodiscard]] std::vector<core::PerfBudgetSample> make_bench_budget_samples(const BenchSuiteResult& result);
[[nodiscard]] std::string format_bench_json(const BenchSuiteResult& result,
                                            const core::PerfBudgetReport* budget_report = nullptr);
[[nodiscard]] std::string format_bench_summary(const BenchSuiteResult& result);

} // namespace stratum::bench
