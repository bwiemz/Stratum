#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/runtime/real_time_pacer.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stratum::assets {
class AssetRegistry;
} // namespace stratum::assets

namespace stratum::runtime {

class SimulationSession;

inline constexpr uint32_t kGameplaySoakReportSchemaVersion = 1u;
inline constexpr double kGameplaySoakTicksPerHour60Hz = 216000.0; // 60 * 3600

struct GameplaySoakConfig {
    double simulated_hours = 4.0;             // 4.0 simulated hours = 864,000 ticks @ 60 Hz
    uint64_t override_total_ticks = 0ULL;     // If > 0, overrides simulated_hours * 216,000
    uint64_t warmup_ticks = 3600ULL;          // Warmup ticks before steady-state drift window (auto-clamped)
    uint64_t sample_interval_ticks = 36000ULL; // Sample cadence (36,000 = every 10 simulated minutes; auto-clamped)
    float fixed_dt = 1.0f / 60.0f;
    uint64_t rng_seed = 0x50A4864000ULL;

    // Backend & GPU rendering controls
    std::string backend = "cpu";              // "cpu" | "software" | "vulkan"
    bool enable_gpu = false;
    int32_t gpu_device_index = -1;            // -1 = auto / STRATUM_VK_DEVICE env, 0 = GPU0, 1 = GPU1
    std::string gpu_selector;                 // Optional VkDeviceSelection string (e.g. "0", "1", "discrete")
    uint32_t render_width = 320u;
    uint32_t render_height = 180u;
    uint32_t render_every_n_ticks = 60u;      // Render every N ticks (1 = every tick in GPU soak mode)

    // Runs the game at its real speed instead of as fast as possible: one tick per fixed_dt of wall-clock time, with
    // the sleeps, clock changes and idle times a player's machine has. Hours then mean hours on the clock.
    // Rendering every 2nd tick is a game at 30 FPS: both ticks and the picture share one deadline.
    bool real_time = false;

    // If set, the report so far is written here at every sample, so a crash or power cut still leaves the data
    std::filesystem::path progress_report_path;

    // Multi-system workload cadences (0 disables that workload category)
    uint32_t save_reload_cycles = 16u;        // DET2 binary save + reload checkpoints across the soak
    uint32_t entity_churn_interval_ticks = 120u;
    uint32_t entity_churn_batch = 6u;
    uint32_t combat_wave_interval_ticks = 600u;
    uint32_t scene_undo_redo_interval_ticks = 1800u;
    uint32_t asset_churn_interval_ticks = 900u;
    uint32_t stream_update_interval_ticks = 15u;
    uint32_t stream_cell_grid_dim = 4u;       // NxN streamed .stpartition cells (default 4x4 = 16 cells)
    uint32_t residency_budget_mib = 4u;       // Hard CPU+GPU asset residency budget in MiB

    // Optional NVMe staging directory (NEVER /tmp); defaults to CWD when empty and deleted on exit.
    std::filesystem::path work_dir;

    // Steady-state drift, performance degradation & host memory safety gates (<= 0 disables check)
    double max_rss_drift_mib = 32.0;
    // On a hardware GPU in a program that counts its C++ heap, max_rss_drift_mib judges that heap. The rest of the
    // growth belongs to the driver, which can take over 100 MiB when it recompiles shaders, and has this limit. Growth
    // there that goes on through both halves of the run is a leak too and has to stay within max_rss_drift_mib.
    double max_driver_rss_drift_mib = 192.0;
    double max_tracked_drift_mib = 1.0;
    double max_vram_drift_mib = 16.0;
    double max_vram_fragmentation_pct = 35.0;
    // late_p99_tick_ms / early_p99_tick_ms. From 1 up, the rise must also exceed what 10 ms of scheduler delay can add
    // to the P99 of a sample window: 3.3 ms for 200-tick windows, negligible in long runs.
    double max_p99_ratio = 2.5;

    // Real-time gates. They leave out the warm-up and the time spent taking samples.
    double max_late_frame_pct = 1.0;          // Frames that end after their deadline
    double max_longest_frame_ms = 250.0;      // A longer frame is a visible freeze
    double max_lost_time_pct = 0.5;           // Wall-clock time the simulation fell behind and gave up
    // Process memory growth in the second half of the run, when warm-up effects are over. Needs 10 minutes of it.
    double max_rss_growth_mib_per_hour = 16.0;
    uint64_t catastrophic_rss_limit_mib = 4096ULL;
    uint64_t max_absolute_iterations = 2000000ULL;
    bool require_zero_teardown_leaks = true;
    bool require_zero_vvl_errors = true;

    // Subsystem toggles (all enabled by default for realistic multi-system gameplay)
    bool enable_streaming = true;
    bool enable_motion_matching_ik = true;
    bool enable_ai_combat = true;
    bool enable_particles_audio = true;
    bool enable_scene_undo_redo = true;
};

struct SoakSamplePoint {
    uint64_t sim_ticks = 0ULL;
    double sim_hours = 0.0;
    uint64_t tracked_live_bytes = 0ULL;
    double rss_mib = 0.0;
    double cpp_heap_mib = 0.0;                // 0 = this program does not count it
    double vram_used_mib = 0.0;
    double vram_fragmentation_pct = 0.0;
    uint32_t gpu_slab_count = 0u;
    uint32_t gpu_descriptor_pool_count = 0u;
    uint64_t vvl_error_count = 0ULL;
    uint64_t vvl_sync_error_count = 0ULL;
    uint32_t ecs_live_entities = 0u;
    uint32_t ecs_slot_capacity = 0u;
    uint32_t ecs_archetype_count = 0u;
    uint64_t ecs_recycled_count = 0ULL;
    uint64_t asset_resident_bytes = 0ULL;
    double p50_tick_ms = 0.0;
    double p99_tick_ms = 0.0;
    uint64_t save_reload_cycles = 0ULL;
    uint64_t stream_cell_loads = 0ULL;
    uint64_t stream_cell_unloads = 0ULL;

    // Real-time runs only, counted since the previous sample
    uint64_t late_frames = 0ULL;
    double longest_frame_ms = 0.0;
    double avg_gpu_ms = 0.0;
    double max_gpu_ms = 0.0;

    bool operator==(const SoakSamplePoint&) const = default;
};

struct SoakDriftMetrics {
    double early_rss_mib = 0.0;
    double late_rss_mib = 0.0;
    double rss_drift_mib = 0.0;
    double rss_driver_step_mib = 0.0;
    double peak_rss_mib = 0.0;

    bool cpp_heap_measured = false;
    double early_cpp_heap_mib = 0.0;
    double late_cpp_heap_mib = 0.0;
    double cpp_heap_drift_mib = 0.0;
    double driver_rss_lasting_growth_mib = 0.0; // Outside the heap: twice the smaller growth of the run's two halves

    double early_tracked_mib = 0.0;
    double late_tracked_mib = 0.0;
    double tracked_drift_mib = 0.0;
    double peak_tracked_mib = 0.0;

    double early_vram_mib = 0.0;
    double late_vram_mib = 0.0;
    double vram_drift_mib = 0.0;
    double peak_vram_mib = 0.0;
    double peak_vram_fragmentation_pct = 0.0;

    uint32_t early_gpu_slab_count = 0u;
    uint32_t late_gpu_slab_count = 0u;
    uint32_t peak_gpu_slab_count = 0u;
    uint32_t early_gpu_descriptor_pool_count = 0u;
    uint32_t late_gpu_descriptor_pool_count = 0u;
    uint32_t peak_gpu_descriptor_pool_count = 0u;

    double early_p50_tick_ms = 0.0;
    double late_p50_tick_ms = 0.0;
    double early_p99_tick_ms = 0.0;
    double late_p99_tick_ms = 0.0;
    double p99_degradation_ratio = 1.0;

    uint32_t max_ecs_slot_capacity = 0u;
    uint32_t max_ecs_archetype_count = 0u;
    uint64_t total_ecs_recycled = 0ULL;
    uint64_t max_ecs_generation = 0ULL;
    uint64_t physics_generation_wraps = 0ULL;
    uint64_t leaked_bytes_after_teardown = 0ULL;

    bool operator==(const SoakDriftMetrics&) const = default;
};

struct SoakRealTimeMetrics {
    bool enabled = false;
    double target_hz = 0.0;
    RealTimeStats frames{};                   // After the warm-up
    double late_frame_pct = 0.0;
    double slow_gpu_frame_pct = 0.0;          // Share of the pictures with a known GPU time
    double lost_time_pct = 0.0;
    bool rss_growth_judged = false;           // The second half was long enough to tell growth from noise
    double rss_growth_mib_per_hour = 0.0;     // Kept up through the whole second half; a single step does not count
    double cpp_heap_growth_mib_per_hour = 0.0; // The same for the engine's own heap, 0 if that is not counted

    bool operator==(const SoakRealTimeMetrics&) const = default;
};

struct GameplaySoakReport {
    uint32_t schema_version = kGameplaySoakReportSchemaVersion;
    std::string backend = "cpu";
    std::string gpu_device_name;
    bool gpu_enabled = false;
    // A Vulkan device that runs on the CPU, such as llvmpipe. Its video memory is ordinary process memory, so the RSS gate
    // leaves out the growth that the video memory gate already judges.
    bool gpu_is_software = false;
    double requested_hours = 0.0;
    double simulated_hours = 0.0;
    uint64_t total_ticks = 0ULL;
    uint64_t warmup_ticks = 0ULL;
    double wall_elapsed_sec = 0.0;

    uint64_t rendered_frames = 0ULL;
    uint64_t save_reload_cycles = 0ULL;
    uint64_t stream_cell_loads = 0ULL;
    uint64_t stream_cell_unloads = 0ULL;
    uint64_t asset_evictions = 0ULL;
    uint64_t combat_waves_completed = 0ULL;
    uint64_t raycasts_executed = 0ULL;
    uint64_t trigger_callbacks_fired = 0ULL;
    uint64_t motion_matching_searches = 0ULL;
    uint64_t ik_solves = 0ULL;
    uint64_t undo_redo_cycles = 0ULL;
    uint64_t audio_voices_spawned = 0ULL;
    uint64_t particle_bursts = 0ULL;
    uint64_t nan_count = 0ULL;
    uint64_t vvl_error_count = 0ULL;
    uint64_t vvl_sync_error_count = 0ULL;
    bool aborted_catastrophic_rss = false;
    bool completed = true;                    // False while a run is going on and when it ended early
    std::string runtime_error;                // Why the run broke off, such as a lost GPU

    SoakRealTimeMetrics real_time{};
    SoakDriftMetrics drift{};
    std::vector<SoakSamplePoint> samples;

    bool passed = false;
    std::vector<std::string> violations;
};

struct GpuSoakTelemetry {
    double vram_used_mib = 0.0;
    double vram_fragmentation_pct = 0.0;
    uint32_t gpu_slab_count = 0u;
    uint32_t gpu_descriptor_pool_count = 0u;
    uint64_t vvl_error_count = 0ULL;
    uint64_t vvl_sync_error_count = 0ULL;
    std::string gpu_device_name;
};

// Optional host callbacks for GPU rendering integration or deterministic negative fault injection.
struct GameplaySoakHooks {
    std::function<Status(SimulationSession& sim, uint64_t tick)> on_after_tick;
    std::function<Status(SimulationSession& sim, uint64_t tick)> on_render_tick;
    std::function<GpuSoakTelemetry()> query_gpu_telemetry;
    std::function<void(const assets::AssetRegistry&)> on_assets_evicted;
    std::function<void()> on_shutdown;
    std::function<bool()> stop_requested;     // Asked once per tick; a stopped run keeps its data but cannot pass
};

// Resolves effective total ticks from `config.override_total_ticks` or `config.simulated_hours` (at 60 Hz).
[[nodiscard]] uint64_t resolve_gameplay_soak_total_ticks(const GameplaySoakConfig& config) noexcept;

// Computes early-vs-late steady-state drift metrics from sampled points (after warmup_ticks).
[[nodiscard]] SoakDriftMetrics compute_gameplay_soak_drift(
    std::span<const SoakSamplePoint> samples,
    uint64_t warmup_ticks,
    uint64_t leaked_bytes_after_teardown,
    bool gpu_enabled = false,
    double max_rss_drift_mib = 0.0) noexcept;

// How many ticks share one frame in a real-time run. Above 6 (10 FPS), pictures are only samples and each tick counts.
[[nodiscard]] uint32_t real_time_ticks_per_frame(uint32_t render_every_n_ticks) noexcept;

// Fills in the shares and the memory growth rate of a real-time run from its frame counts and samples.
[[nodiscard]] SoakRealTimeMetrics compute_soak_real_time_metrics(
    const RealTimeStats& frames,
    double target_hz, // Frames per second
    std::span<const SoakSamplePoint> samples,
    uint64_t warmup_ticks,
    uint32_t ticks_per_frame = 1u);

// Evaluates all stability, drift, fragmentation, P99 degradation, real-time, VVL, and teardown-leak gates.
void evaluate_gameplay_soak_gates(GameplaySoakReport& report, const GameplaySoakConfig& config);

// Runs a complete multi-hour realistic gameplay soak on CPU (or Software RHI when backend == "software").
// Zero Vulkan / SDL3 / GL / EGL dependencies; works identically in CPU-only builds.
[[nodiscard]] Result<GameplaySoakReport> run_gameplay_soak(
    const GameplaySoakConfig& config,
    GameplaySoakHooks hooks = {});

// Runs the same multi-hour realistic gameplay soak with live Vulkan GPU rendering, monitoring
// GpuAllocator slab count, VRAM usage, fragmentation ratio, descriptor pools, and VVL/SyncVal errors.
// Returns ErrorCode::Unsupported in CPU-only builds (STRATUM_NO_VULKAN).
[[nodiscard]] Result<GameplaySoakReport> run_gameplay_soak_gpu(
    const GameplaySoakConfig& config,
    GameplaySoakHooks hooks = {});

// Deterministic RFC-8259 JSON serialization & strict schema-validated parser.
[[nodiscard]] scene::JsonValue gameplay_soak_report_to_json(const GameplaySoakReport& report);
[[nodiscard]] std::string format_gameplay_soak_report_json(const GameplaySoakReport& report, int indent = 2);
[[nodiscard]] Status write_gameplay_soak_report_json(const std::filesystem::path& path,
                                                     const GameplaySoakReport& report);
[[nodiscard]] Result<GameplaySoakReport> parse_gameplay_soak_report_json(std::string_view json_text);

} // namespace stratum::runtime
