#pragma once

#include "stratum/runtime/simulation_session.hpp"
#include "stratum/runtime/soak_harness.hpp"

#include <filesystem>
#include <functional>

namespace stratum::runtime::detail {

struct GameplaySoakSessionAdapters {
    std::function<Status(const std::filesystem::path& scene_path)> load_base_scene;
    std::function<Status(const std::filesystem::path& manifest_path,
                         const WorldStreamerConfig& wcfg)> attach_partition;
    std::function<void()> detach_partition;
    std::function<Result<scene::SaveGameData>()> capture_save;
    std::function<Result<scene::SaveRestoreResult>(const scene::SaveGameData&)> apply_save;
    std::function<Status(SimulationSession& sim, uint64_t tick)> render_tick;
    std::function<GpuSoakTelemetry()> query_gpu_telemetry;
    std::function<double()> last_gpu_frame_ms; // GPU time of the last finished frame, 0 if unknown
    std::function<void(const assets::AssetRegistry&)> on_assets_evicted;
    std::string effective_backend;
    bool gpu_enabled = false;
    bool gpu_is_software = false;
};

struct GameplaySoakWorkspace {
    std::filesystem::path work_dir;
    std::filesystem::path base_scene_path;
    std::filesystem::path partition_manifest_path;
    std::filesystem::path save_slot_path;
    float world_span_m = 96.0f;
    float cell_size_m = 24.0f;
    uint32_t grid_dim = 4u;
};

// Creates a self-contained streamed world (.stpartition + cells + base_scene) on NVMe.
[[nodiscard]] Result<GameplaySoakWorkspace> prepare_gameplay_soak_workspace(
    const GameplaySoakConfig& config);

// Executes the full multi-system gameplay soak loop on an initialized SimulationSession.
// Caller owns session lifecycle and checks MemoryTracker::total_live_bytes() after teardown.
[[nodiscard]] Result<GameplaySoakReport> execute_gameplay_soak_loop(
    SimulationSession& sim,
    const GameplaySoakConfig& config,
    const GameplaySoakWorkspace& ws,
    const GameplaySoakHooks& hooks,
    const GameplaySoakSessionAdapters& adapters);

} // namespace stratum::runtime::detail
