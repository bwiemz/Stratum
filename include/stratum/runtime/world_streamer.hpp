#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/world_partition.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stratum::runtime {

enum class CellStreamState : uint8_t {
    Unloaded = 0,
    HlodOnly = 1,
    Loading = 2,
    Loaded = 3,
};

struct WorldStreamerCallbacks {
    // Invoked on the main thread immediately after a cell's entities are committed to World & Physics.
    std::function<void(scene::GridCoord coord,
                       std::span<const ecs::Entity> entities,
                       const scene::SceneDocument& cell_doc,
                       const std::filesystem::path& cell_base_dir)> on_cell_loaded;
    // Invoked on the main thread right before a cell's entities are destroyed (to stop audio/scripts/anim).
    std::function<void(scene::GridCoord coord,
                       std::span<const ecs::Entity> entities)> on_cell_unloading;
    // Invoked on the main thread after AssetRegistry::evict_unused() (e.g. Renderer::evict_unused_textures).
    std::function<void(const assets::AssetRegistry& assets)> on_post_evict;
    // Invoked on the main thread for each asset evicted by AssetRegistry::enforce_residency_budget()
    // (e.g. Renderer::defer_evict_asset(asset_id, kind)).
    assets::ResidencyEvictCallback on_residency_evict;
};

struct WorldStreamerStats {
    uint32_t total_cells = 0u;
    uint32_t loaded_cells = 0u;
    uint32_t loading_cells = 0u;
    uint32_t hlod_cells = 0u;
    uint32_t unloaded_cells = 0u;
    uint32_t failed_cells = 0u;
    uint32_t retired_jobs_in_flight = 0u;
    uint32_t active_owned_entities = 0u;
    uint32_t commits_last_update = 0u;
    uint64_t total_loads_dispatched = 0u;
    uint64_t total_loads_cancelled = 0u;
    uint64_t total_cells_committed = 0u;
    uint64_t total_cells_unloaded = 0u;
    uint64_t total_hlod_swaps = 0u;
    uint64_t total_migrations = 0u;
    uint64_t total_failed_loads = 0u;
    uint64_t total_corrupt_recoveries = 0u;
    uint64_t total_asset_dedup_hits = 0u;
    uint64_t evicted_meshes = 0u;
    uint64_t evicted_textures = 0u;
    uint64_t evicted_bytes = 0u;
};

struct WorldStreamerConfig {
    bool auto_evict_on_unload = true;
    // When true, update() waits for in-flight async JobSystem loads dispatched in earlier steps
    // before committing up to `max_commits_per_frame` in deterministic sorted order.
    bool deterministic_sync = false;
    // Override `manifest.grid.max_commits_per_frame` when > 0.
    uint32_t max_commits_per_frame_override = 0u;
    // Backpressure cap on still-running cancelled (retired) jobs before deferring new dispatches.
    // 0 = auto (max(16, 2 * max_async_loads_in_flight) or 32 when unlimited).
    uint32_t max_retired_jobs_backpressure = 0u;
    // Optional automatic retry cooldown (in update frames) for failed cells (including forced cells).
    // 0 = latch until cell exits unload_radius_m or retry_failed_cells() is called explicitly.
    uint32_t failed_retry_cooldown_frames = 0u;
    // Optional consecutive frames outside unload_radius_m required before unloading a loaded cell.
    // 0 = unload immediately once past unload_radius_m (relying on load/unload radius hysteresis).
    uint32_t unload_cooldown_frames = 0u;
};

// Pure-CPU asynchronous spatial world streamer (ZERO SDL3/Vulkan dependencies).
// Dispatches cell `.stscene` parsing, validation, prefab expansion, and file mesh/texture
// decoding onto `JobSystem` worker threads; commits ready cells on the main thread under
// a strict per-frame commit budget via `StagedScene`; seamlessly swaps HLOD proxies <->
// detailed cell entities; migrates moving cell-owned entities across loaded cell boundaries;
// and reclaims unloaded cell assets via `AssetRegistry::evict_unused()` + post-evict hook.
class WorldStreamer {
public:
    WorldStreamer() = default;
    ~WorldStreamer() noexcept;

    WorldStreamer(const WorldStreamer&) = delete;
    WorldStreamer& operator=(const WorldStreamer&) = delete;
    WorldStreamer(WorldStreamer&&) = delete;
    WorldStreamer& operator=(WorldStreamer&&) = delete;

    [[nodiscard]] Status init(const scene::WorldPartitionManifest& manifest,
                              const std::filesystem::path& base_dir,
                              ecs::World& world,
                              assets::AssetRegistry& assets,
                              physics::PhysicsWorld* physics,
                              scene::EntityMap* entity_map,
                              JobSystem* jobs,
                              WorldStreamerCallbacks callbacks = {},
                              const WorldStreamerConfig& config = {});

    [[nodiscard]] Status init_from_file(const std::filesystem::path& manifest_path,
                                        ecs::World& world,
                                        assets::AssetRegistry& assets,
                                        physics::PhysicsWorld* physics,
                                        scene::EntityMap* entity_map,
                                        JobSystem* jobs,
                                        WorldStreamerCallbacks callbacks = {},
                                        const WorldStreamerConfig& config = {});

    // Cancels and waits for all in-flight JobSystem tasks, destroys streamed & HLOD entities,
    // and evicts unreferenced assets cleanly (TSan-clean, zero leaks).
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] const scene::WorldPartitionManifest& manifest() const noexcept { return manifest_; }
    [[nodiscard]] const scene::WorldPartitionGrid& grid() const noexcept { return grid_; }
    [[nodiscard]] const std::filesystem::path& base_dir() const noexcept { return base_dir_; }
    [[nodiscard]] const WorldStreamerConfig& config() const noexcept { return config_; }

    void set_deterministic_sync(bool enable) noexcept { config_.deterministic_sync = enable; }
    [[nodiscard]] bool deterministic_sync() const noexcept { return config_.deterministic_sync; }

    // Floating-origin support: keeps cell grid coordinates anchored in true world space across rebases
    // without spuriously unloading/reloading active cells.
    void set_world_origin(WorldCoord3 origin_world_m) noexcept { world_origin_ = origin_world_m; }
    [[nodiscard]] WorldCoord3 world_origin() const noexcept { return world_origin_; }
    void rebase_origin(WorldCoord3 new_origin_world_m, Vec3 local_shift) noexcept;

    // Streaming source management (e.g., player/camera positions)
    void set_sources(std::span<const scene::StreamingSource> sources);
    void set_primary_source(Vec3 world_pos, float radius_scale = 1.0f);
    void clear_sources() noexcept { sources_.clear(); }
    [[nodiscard]] const std::vector<scene::StreamingSource>& sources() const noexcept { return sources_; }

    // Dynamic StreamingVolume overrides (in addition to volumes from manifest)
    void add_volume(scene::StreamingVolume volume);
    bool set_volume_enabled(std::string_view name, bool enabled) noexcept;
    void clear_dynamic_volumes() noexcept { dynamic_volumes_.clear(); }
    [[nodiscard]] const std::vector<scene::StreamingVolume>& dynamic_volumes() const noexcept {
        return dynamic_volumes_;
    }
    void set_dynamic_volumes(std::span<const scene::StreamingVolume> volumes) {
        dynamic_volumes_.assign(volumes.begin(), volumes.end());
    }

    // Main-thread per-frame update:
    //   1. Migrates moving cell-owned entities into loaded neighbor cells.
    //   2. Evaluates streaming radii (with hysteresis) + volumes -> dispatches async loads,
    //      spawns/removes HLOD proxies, and unloads out-of-range cells (+ asset eviction).
    //   3. Commits up to `max_commits_per_frame` completed async cell loads via `StagedScene`.
    [[nodiscard]] Status update();

    // Deterministic fixed-tick update used during replay recording/playback: temporarily forces
    // synchronous wait on async loads and drives residency frame indexing purely from `fixed_tick`
    // so streaming commits and evictions are completely frame-rate independent.
    [[nodiscard]] Status update_deterministic(uint64_t fixed_tick);

    // Deterministic state hash over cell streaming states, owned persistent IDs, sources, and volumes.
    [[nodiscard]] uint64_t compute_state_hash() const;

    // Convenience helper: updates primary source position and runs `update()`.
    [[nodiscard]] Status update(Vec3 primary_source_pos) {
        set_primary_source(primary_source_pos);
        return update();
    }

    // Waits for all currently in-flight JobSystem cell loads to finish and commits them
    // (across bounded steps or unconditionally if `commit_all == true`).
    [[nodiscard]] Status flush_pending(bool commit_all = true);

    // Manually triggers asset eviction for assets no longer referenced by `world_`.
    assets::EvictionReport evict_unused_assets() noexcept;

    // Enforces configured AssetRegistry residency budgets using active `world_` references.
    assets::ResidencyEnforceResult enforce_residency_budget();

    // Inspection & fault-recovery APIs
    [[nodiscard]] CellStreamState cell_state(scene::GridCoord coord) const noexcept;
    [[nodiscard]] ecs::Entity cell_hlod_entity(scene::GridCoord coord) const noexcept;
    [[nodiscard]] std::vector<ecs::Entity> cell_entities(scene::GridCoord coord) const;
    [[nodiscard]] std::vector<scene::GridCoord> loaded_cell_coords() const;
    [[nodiscard]] bool entity_owning_cell(ecs::Entity entity, scene::GridCoord& out_coord) const noexcept;
    [[nodiscard]] uint32_t pending_job_count() const noexcept;
    [[nodiscard]] uint32_t retired_job_count() const noexcept;
    [[nodiscard]] WorldStreamerStats stats() const noexcept;
    [[nodiscard]] std::string last_error() const { return last_error_; }
    [[nodiscard]] std::optional<std::string> cell_error(scene::GridCoord coord) const;
    void retry_failed_cells() noexcept;
    bool retry_failed_cell(scene::GridCoord coord) noexcept;

    // Rank 19 Save-Game restoration (Rank 3 transactional): pre-stages and validates EVERY cell
    // referenced in `loaded_cells` with zero live mutation before committing cell transitions,
    // replenishing missing streamed entities and keeping ownership tables pruned after despawns.
    struct StagedCellRestoreImpl;
    struct StagedCellRestore {
        std::shared_ptr<StagedCellRestoreImpl> impl;
        [[nodiscard]] bool valid() const noexcept { return impl != nullptr; }
    };

    [[nodiscard]] Result<StagedCellRestore> stage_restore_cell_states(
        Vec3 primary_source,
        std::span<const scene::GridCoord> loaded_cells,
        std::span<const scene::EntityId> missing_saved_ids = {}) const;
    [[nodiscard]] Status commit_staged_cell_states(StagedCellRestore&& staged);
    [[nodiscard]] Status restore_cell_states(Vec3 primary_source,
                                             std::span<const scene::GridCoord> loaded_cells,
                                             std::span<const scene::EntityId> missing_saved_ids = {});
    void notify_entity_destroyed(ecs::Entity entity) noexcept;
    void prune_dead_entities() noexcept;
    void collect_owned_entity_packed_ids(std::unordered_set<uint64_t>& out) const;

private:
    struct AsyncCellPayload;
    struct PendingJob;
    struct AssetDecodeCache;
    struct AssetDbSnapshot;
    struct ResidentSnapshot;

    struct CellRuntime {
        scene::WorldCellDesc desc{};
        CellStreamState state = CellStreamState::Unloaded;
        uint64_t active_generation = 0u;
        uint64_t ready_generation = 0u;
        ecs::Entity hlod_entity = ecs::Entity::null();
        std::vector<ecs::Entity> owned_entities;
        std::shared_ptr<PendingJob> inflight_job;
        std::shared_ptr<AsyncCellPayload> ready_payload;
        float last_distance = 1e30f;
        uint32_t outside_unload_frames = 0u;
        uint64_t failed_frame = 0ULL;
        uint32_t fail_count = 0u;
        bool load_failed = false;
        bool ever_failed = false;
        std::string last_error_msg;
    };

    [[nodiscard]] static Result<AsyncCellPayload> load_cell_payload_from_disk(
        const std::filesystem::path& abs_scene_path,
        const std::filesystem::path& cell_base_dir,
        const std::atomic<bool>* cancel_flag,
        const ResidentSnapshot* resident_snapshot = nullptr,
        const AssetDbSnapshot* asset_db_snapshot = nullptr,
        AssetDecodeCache* decode_cache = nullptr);

    void migrate_moving_entities();
    [[nodiscard]] Vec3 local_to_grid_world_vec3(Vec3 local_pos) const noexcept;
    [[nodiscard]] bool is_cell_volume_forced(const scene::WorldCellDesc& cell) const noexcept;
    [[nodiscard]] float compute_cell_effective_distance(scene::GridCoord coord) const noexcept;
    [[nodiscard]] bool has_live_hlod(CellRuntime& cell) noexcept;
    void refresh_asset_db_snapshot();
    void dispatch_cell_load(CellRuntime& cell,
                            const std::shared_ptr<const ResidentSnapshot>& resident_snap);
    void cancel_cell_job(CellRuntime& cell) noexcept;
    [[nodiscard]] Status commit_cell_payload(CellRuntime& cell,
                                             AsyncCellPayload& payload,
                                             bool replenish_only = false);
    void unload_cell_entities(CellRuntime& cell) noexcept;
    void touch_entity_assets(ecs::Entity e,
                             uint64_t frame,
                             float priority,
                             float distance,
                             bool visible) noexcept;
    void touch_cell_assets(const CellRuntime& cell,
                           uint64_t frame,
                           float priority,
                           float distance,
                           bool visible) noexcept;
    void demote_cell_assets_on_unload(const CellRuntime& cell,
                                      uint64_t frame,
                                      float priority,
                                      float distance) noexcept;
    void ensure_hlod_proxy(CellRuntime& cell);
    void destroy_hlod_proxy(CellRuntime& cell) noexcept;
    void collect_subtree_entities(ecs::Entity root, std::vector<ecs::Entity>& out) const;
    void destroy_entity_fully(ecs::Entity e) noexcept;
    void remove_owned_entity_swap_pop(CellRuntime& cell, ecs::Entity e) noexcept;
    void recompute_state_counts() noexcept;
    [[nodiscard]] Status update_impl(std::optional<uint64_t> explicit_frame);

    scene::WorldPartitionManifest manifest_{};
    scene::WorldPartitionGrid grid_{};
    std::filesystem::path base_dir_;
    WorldStreamerConfig config_{};
    WorldStreamerCallbacks callbacks_{};

    ecs::World* world_ = nullptr;
    assets::AssetRegistry* assets_ = nullptr;
    physics::PhysicsWorld* physics_ = nullptr;
    scene::EntityMap* entity_map_ = nullptr;
    JobSystem* jobs_ = nullptr;
    std::unique_ptr<JobSystem> owned_jobs_;

    std::vector<scene::StreamingSource> sources_;
    std::vector<scene::StreamingVolume> dynamic_volumes_;
    std::unordered_map<scene::GridCoord, CellRuntime, scene::GridCoordHash> cells_;
    std::vector<scene::GridCoord> sorted_coords_;
    std::unordered_set<scene::GridCoord, scene::GridCoordHash> busy_cells_;
    scene::GridCoord grid_min_coord_{0, 0};
    scene::GridCoord grid_max_coord_{0, 0};
    std::unordered_map<uint64_t, scene::GridCoord> entity_owner_cell_;
    std::unordered_map<scene::EntityId, ecs::Entity> live_by_persistent_id_;
    // Keeps cancelled jobs alive until finished or shutdown() waits on them (TSan safety).
    std::vector<std::shared_ptr<PendingJob>> retired_jobs_;
    std::shared_ptr<AssetDecodeCache> decode_cache_;
    std::shared_ptr<const AssetDbSnapshot> asset_db_snapshot_;
    size_t asset_db_snapshot_count_ = 0u;
    const assets::AssetDatabase* asset_db_snapshot_ptr_ = nullptr;

    uint64_t next_generation_ = 1u;
    uint64_t update_frame_ = 0ULL;
    WorldCoord3 world_origin_{0.0, 0.0, 0.0};
    WorldStreamerStats stats_{};
    std::string last_error_;
    bool initialized_ = false;
};

} // namespace stratum::runtime
