#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/nav_obstacle.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stratum::test {

// Canonical human-readable name for every MemoryTag bucket.
[[nodiscard]] const char* memory_tag_name(MemoryTag tag) noexcept;

// Numerically stable mean-centered Ordinary Least Squares slope in KiB per 1,000 frames
// over (frame_index, bytes) pairs. Returns 0.0 when fewer than 2 distinct frame points exist.
// `std_error`, when given, receives the slope's standard error in the same unit (0 with fewer than 3 points).
[[nodiscard]] double compute_ols_slope_kb_per_1k_frames(
    std::span<const std::pair<double, double>> frame_bytes_samples, double* std_error = nullptr) noexcept;

// Audits every alive entity's TransformComponent (pos/rot/scale/world_matrix),
// RigidBodyDescComponent & PhysicsWorld body pose/velocities, CharacterControllerComponent,
// ClothSim, and HairSim for NaN/Inf values. Returns total non-finite values detected.
[[nodiscard]] uint64_t audit_world_finite(
    const ecs::World& world,
    const physics::PhysicsWorld* physics = nullptr) noexcept;

struct SoakSample {
    uint32_t frame = 0u;
    uint64_t rss_bytes = 0ULL;
    uint64_t peak_rss_bytes = 0ULL;
    uint64_t cpp_heap_bytes = 0ULL; // 0 = this program does not count it
    uint64_t tracked_live_bytes = 0ULL;
    uint64_t tracked_peak_bytes = 0ULL;
    uint64_t vram_used_bytes = 0ULL;
    uint64_t vram_peak_bytes = 0ULL;
    uint32_t alive_entities = 0u;
    std::array<uint64_t, static_cast<size_t>(MemoryTag::Count)> tag_bytes{};
};

struct SoakTagDelta {
    MemoryTag tag = MemoryTag::Core;
    std::string name;
    uint64_t warmup_bytes = 0ULL;
    uint64_t final_bytes = 0ULL;
    uint64_t peak_bytes = 0ULL;
    int64_t delta_bytes = 0LL;
    double slope_kb_per_1k_frames = 0.0;
};

struct SoakChurnCounts {
    uint64_t entity_cycles = 0ULL;
    uint64_t entities_spawned = 0ULL;
    uint64_t entities_despawned = 0ULL;
    uint64_t save_restore_cycles = 0ULL;
    uint64_t fault_injections_rejected = 0ULL;
    uint64_t scene_reloads = 0ULL;
    uint64_t bad_reloads_rejected = 0ULL;
    uint64_t asset_evictions = 0ULL;
    uint64_t streaming_sweeps = 0ULL;
    uint64_t ui_churn_cycles = 0ULL;
    uint64_t nav_retargets = 0ULL;
    uint64_t gpu_churn_cycles = 0ULL;
};

struct SoakConfig {
    std::filesystem::path scene_path;
    std::filesystem::path partition_path; // Optional .stpartition; auto-discovered if empty & present
    std::vector<std::filesystem::path> plugin_paths;
    std::string backend_name = "software";

    uint32_t frames = 3000u;
    uint32_t warmup_frames = 200u;
    uint32_t sample_interval = 50u;
    float fixed_dt = 1.0f / 60.0f;

    // Production churn cadences (0 disables that churn category)
    uint32_t entity_churn_interval = 10u;
    uint32_t entity_churn_batch = 6u;
    uint32_t save_restore_interval = 250u;
    uint32_t scene_reload_interval = 600u;
    uint32_t asset_evict_interval = 150u;
    uint32_t streaming_churn_interval = 40u;
    uint32_t gpu_churn_interval = 120u;
    uint32_t nan_audit_interval = 50u;

    // Stability & memory thresholds (<= 0 disables an individual check)
    double max_rss_growth_mb = 32.0;
    double max_rss_slope_kb_per_1k = 4096.0;
    // In GPU runs of a program that counts its C++ heap, the two RSS limits judge that heap. The rest of the growth
    // belongs to the driver, which can take over 100 MiB when it recompiles shaders, and has this limit. Growth there
    // that goes on through both halves of the run is a leak too and has to stay within max_rss_growth_mb.
    double max_driver_rss_growth_mb = 192.0;
    double max_tracked_growth_kb = 256.0;
    double max_tracked_slope_kb_per_1k = 128.0;
    double max_tag_growth_kb = 256.0;
    double max_vram_growth_mb = 16.0;
    double max_vram_slope_kb_per_1k = 4096.0;
    double max_p99_frame_ms = 0.0;
    bool check_vram = false;
    bool gpu_is_software = false; // The Vulkan driver runs on the CPU and allocates in the engine's heap
    bool require_zero_teardown_leaks = true;

    bool enable_cloth_hair_churn = true;
    bool enable_particle_churn = true;
    bool enable_script_churn = true;
    bool enable_ui_churn = true;
    bool enable_nav_crowd_churn = true;
    bool auto_discover_partition = true;
};

struct SoakReport {
    std::string scene;
    std::string backend = "software";
    uint32_t frames = 0u;
    uint32_t warmup_frames = 0u;
    uint32_t sample_interval = 0u;

    double warmup_rss_mb = 0.0;
    double final_rss_mb = 0.0;
    double peak_rss_mb = 0.0;
    double rss_growth_mb = 0.0;
    double rss_slope_kb_per_1k_frames = 0.0;
    double rss_slope_std_error_kb_per_1k = 0.0; // Uncertainty of the fitted slope; large for short runs
    double rss_driver_step_mb = 0.0;
    double rss_steady_growth_mb = 0.0;
    double rss_steady_slope_kb_per_1k_frames = 0.0;

    bool cpp_heap_measured = false; // Then the values below replace the driver step estimate above
    double cpp_heap_growth_mb = 0.0;
    double cpp_heap_slope_kb_per_1k_frames = 0.0;
    double driver_rss_growth_mb = 0.0;
    double driver_rss_lasting_growth_mb = 0.0; // Twice the smaller growth of the run's two halves

    double warmup_tracked_kb = 0.0;
    double final_tracked_kb = 0.0;
    double peak_tracked_kb = 0.0;
    double tracked_growth_kb = 0.0;
    double tracked_slope_kb_per_1k_frames = 0.0;

    std::vector<SoakTagDelta> per_tag_deltas;

    bool vram_checked = false;
    double warmup_vram_mb = 0.0;
    double final_vram_mb = 0.0;
    double peak_vram_mb = 0.0;
    double vram_growth_mb = 0.0;
    double vram_slope_kb_per_1k_frames = 0.0;

    double avg_frame_ms = 0.0;
    double p50_frame_ms = 0.0;
    double p95_frame_ms = 0.0;
    double p99_frame_ms = 0.0;
    double max_frame_ms = 0.0;

    uint64_t nan_count = 0ULL;
    uint64_t leaked_bytes_after_teardown = 0ULL;
    SoakChurnCounts churn{};
    std::vector<SoakSample> samples;

    bool passed = false;
    std::vector<std::string> violations;
};

// Stateful analyzer collecting periodic memory/VRAM/frame-time samples, computing OLS slopes
// and percentiles, evaluating stability gates, and emitting RFC-8259 JSON reports.
class SoakAnalyzer {
public:
    void begin(const SoakConfig& config);

    void record_frame_time_ms(uint32_t frame, double frame_ms);
    void record_sample(uint32_t frame,
                       uint32_t alive_entities,
                       uint64_t vram_used_bytes = 0ULL,
                       uint64_t vram_peak_bytes = 0ULL);
    void record_sample_raw(const SoakSample& sample);
    void add_nan_count(uint64_t count) noexcept { nan_count_ += count; }
    void set_churn_counts(const SoakChurnCounts& counts) noexcept { churn_ = counts; }
    void add_violation(std::string reason) { extra_violations_.push_back(std::move(reason)); }

    [[nodiscard]] SoakReport finalize(uint64_t leaked_bytes_after_teardown) const;

private:
    SoakConfig config_{};
    std::vector<SoakSample> samples_;
    std::vector<double> frame_times_ms_;
    uint64_t nan_count_ = 0ULL;
    SoakChurnCounts churn_{};
    std::vector<std::string> extra_violations_;
};

// Host callbacks enabling SoakChurnDriver and run_cpu_soak to integrate seamlessly with
// SoftwareRhiBackend, EngineRuntime (GPU Vulkan/OpenGL), or custom negative test fault injectors.
struct SoakHostHooks {
    std::function<Status(runtime::SimulationSession&, uint32_t frame)> on_after_step;
    std::function<std::pair<uint64_t, uint64_t>()> query_vram_bytes;
    std::function<Status(const std::filesystem::path& scene_path,
                         runtime::SceneTransitionMode mode)>
        reload_scene;
    std::function<Result<scene::SaveGameData>()> capture_save;
    std::function<Result<scene::SaveRestoreResult>(const scene::SaveGameData&)> apply_save;
    std::function<void(const assets::AssetRegistry&)> on_assets_evicted;
    std::function<Status(uint32_t cycle_index)> on_gpu_churn;
    std::function<void()> on_shutdown;
};

// Reusable deterministic production-churn driver operating on any SimulationSession
// (standalone CPU SimulationSession or EngineRuntime::sim_session()).
class SoakChurnDriver {
public:
    SoakChurnDriver() = default;
    ~SoakChurnDriver();

    SoakChurnDriver(const SoakChurnDriver&) = delete;
    SoakChurnDriver& operator=(const SoakChurnDriver&) = delete;

    [[nodiscard]] Status attach(runtime::SimulationSession& sim,
                                const SoakConfig& config,
                                SoakHostHooks hooks = {});

    // Executes scheduled churn operations for `frame` (and guaranteed warm-up coverage
    // before `warmup_frames` ends so post-warmup baselines are truly steady-state).
    [[nodiscard]] Status run_frame_churn(uint32_t frame, bool force_warmup_cycle = false);

    // Cleans up all temporary churn entities, UI widgets, dynamic assets, and nav/crowd state
    // so steady-state sampling and teardown hit exact baseline / 0 live bytes.
    void cleanup_transient_state();
    void detach() noexcept;

    [[nodiscard]] const SoakChurnCounts& counts() const noexcept { return counts_; }
    [[nodiscard]] uint64_t audit_finite() const noexcept;

private:
    [[nodiscard]] Status run_entity_churn_cycle();
    void despawn_transient_entities();
    [[nodiscard]] Status run_asset_eviction_cycle();
    [[nodiscard]] Status run_save_restore_cycle();
    [[nodiscard]] Status run_scene_reload_cycle();
    [[nodiscard]] Status run_streaming_sweep_cycle(uint32_t frame);
    void run_ui_churn_cycle(uint32_t frame);
    void rebuild_nav_and_crowd();
    void attach_partition_if_available();

    struct TransientEntity {
        ecs::Entity entity = ecs::Entity::null();
        std::string name;
        scene::EntityId persistent_id{};
        uint64_t owned_cloth_mesh_id = 0ULL;
    };

    runtime::SimulationSession* sim_ = nullptr;
    SoakConfig config_{};
    SoakHostHooks hooks_{};
    std::filesystem::path resolved_partition_path_;

    uint64_t churn_script_id_ = 0ULL;
    bool churn_script_registered_ = false;
    uint64_t entity_seq_ = 0ULL;
    uint64_t evict_seq_ = 0ULL;
    uint32_t gpu_cycle_seq_ = 0u;
    std::vector<TransientEntity> transient_entities_;
    std::vector<ui::UiNodeId> transient_ui_nodes_;

    nav::NavMesh navmesh_{};
    nav::NavObstacleManager nav_obstacles_{};
    nav::CrowdManager crowd_{};
    std::vector<nav::CrowdAgentHandle> crowd_handles_;

    SoakChurnCounts counts_{};
};

// Runs a complete pure-CPU soak test (init -> warmup -> N frames full churn -> teardown -> leak check).
// Zero Vulkan / SDL3 / GL / EGL dependencies.
[[nodiscard]] Result<SoakReport> run_cpu_soak(
    const SoakConfig& config,
    SoakHostHooks hooks = {});

// Auto-discovers a companion `.stpartition` manifest next to a `.stscene` (e.g. `outposts/*.stpartition`).
[[nodiscard]] std::filesystem::path discover_companion_partition(const std::filesystem::path& scene_path);

// Serializes SoakReport to structured RFC-8259 JSON.
[[nodiscard]] scene::JsonValue soak_report_to_json(const SoakReport& report);
[[nodiscard]] std::string format_soak_report_json(const SoakReport& report, int indent = 2);
[[nodiscard]] Status write_soak_report_json(const std::filesystem::path& path, const SoakReport& report);

// ============================================================================
// Large-World Streaming & Async Asset Loading Stress Mode (Rank 7 P1)
// ============================================================================

struct StreamingStressConfig {
    std::filesystem::path work_dir; // Optional parent dir for temp world; cleaned up on exit
    std::string backend_name = "software";

    uint32_t grid_dim = 8u;                 // NxN procedural cells (default 8x8 = 64 cells)
    float cell_size_m = 32.0f;
    float load_radius_m = 20.0f;
    float unload_radius_m = 32.0f;
    float hlod_radius_m = 96.0f;
    float hlod_unload_radius_m = 112.0f;
    uint32_t max_commits_per_frame = 2u;
    uint32_t max_async_loads_in_flight = 6u;
    uint32_t frames = 200u;
    uint32_t teleports = 12u;
    uint32_t zigzag_frames = 30u;
    uint32_t budget_mb = 10u;               // Hard CPU+GPU residency budget in MiB (0 = unlimited)
    uint32_t mesh_grid_res = 72u;           // ~246 KiB unique mesh per cell
    uint32_t texture_dim = 256u;            // 256x256 RGBA8 = 256 KiB unique texture per cell
    uint32_t worker_threads = 4u;
    bool inject_corrupt_cell = true;
    bool deterministic_sync = false;
};

struct StreamingStressWorldInfo {
    std::filesystem::path root_dir;
    std::filesystem::path manifest_path;
    std::filesystem::path base_scene_path;
    scene::GridCoord corrupt_target_coord{0, 0};
    std::filesystem::path corrupt_target_path;
    scene::SceneDocument corrupt_target_valid_doc{};
    uint32_t total_cells = 0u;
    uint64_t total_dataset_bytes = 0ULL;
};

struct StreamingStressReport {
    std::string backend = "software";
    uint32_t grid_dim = 0u;
    uint32_t total_cells = 0u;
    uint32_t frames = 0u;
    uint32_t teleports = 0u;
    uint32_t budget_mb = 0u;
    uint64_t total_dataset_bytes = 0ULL;

    uint64_t cells_loaded = 0ULL;
    uint64_t cells_unloaded = 0ULL;
    uint64_t loads_dispatched = 0ULL;
    uint64_t cancellations = 0ULL;
    uint64_t hlod_swaps = 0ULL;
    uint64_t failed_loads = 0ULL;
    uint64_t corrupt_cell_recoveries = 0ULL;
    uint64_t asset_dedup_hits = 0ULL;

    uint64_t peak_cpu_residency_bytes = 0ULL;
    uint64_t peak_gpu_residency_bytes = 0ULL;
    uint64_t final_cpu_residency_bytes = 0ULL;
    uint64_t final_gpu_residency_bytes = 0ULL;
    uint64_t peak_vram_delta_bytes = 0ULL;
    uint64_t evictions_total = 0ULL;
    uint64_t reloads_total = 0ULL;
    uint64_t thrash_warnings = 0ULL;
    uint64_t budget_overrun_frames = 0ULL;

    double avg_frame_ms = 0.0;
    double p50_frame_ms = 0.0;
    double p95_frame_ms = 0.0;
    double p99_frame_ms = 0.0;
    double max_frame_ms = 0.0;

    uint64_t leaked_bytes_after_teardown = 0ULL;
    bool passed = false;
    std::vector<std::string> violations;
};

// Generates a self-contained NxN procedural streamed world on disk (unique per-cell meshes & textures,
// shared cross-cell mesh for async dedup, HLOD proxies, and atomic .stpartition manifest).
[[nodiscard]] Result<StreamingStressWorldInfo> generate_streaming_stress_world(
    const std::filesystem::path& out_dir,
    const StreamingStressConfig& config);

// Evaluates frame-time percentiles and invariant gates for a completed StreamingStressReport.
void finalize_streaming_stress_report(StreamingStressReport& report,
                                      const StreamingStressConfig& config,
                                      std::span<const double> frame_times_ms,
                                      uint64_t leaked_bytes_after_teardown);

// Executes a full pure-CPU large-world streaming stress run (teleports, zigzag hysteresis,
// tight residency eviction, corrupt-cell injection & hot-repair recovery, and leak teardown check).
[[nodiscard]] Result<StreamingStressReport> run_cpu_streaming_stress(
    const StreamingStressConfig& config);

[[nodiscard]] scene::JsonValue streaming_stress_report_to_json(const StreamingStressReport& report);
[[nodiscard]] std::string format_streaming_stress_report_json(const StreamingStressReport& report, int indent = 2);
[[nodiscard]] Status write_streaming_stress_report_json(const std::filesystem::path& path,
                                                        const StreamingStressReport& report);

} // namespace stratum::test
