#pragma once

#include "stratum/ai/ai_system.hpp"
#include "stratum/animation/anim_graph.hpp"
#include "stratum/animation/animation_cpu.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/ecs/scheduler.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/nav_obstacle.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/gameplay_debugger.hpp"
#include "stratum/runtime/input_buffer.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/sequence_player.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/scene/sequence.hpp"
#include "stratum/scene/world_partition.hpp"
#include "stratum/scripting/script_system.hpp"
#include "stratum/ui/ui_context.hpp"
#include "stratum/world/destruction.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::runtime {

enum class SceneTransitionMode : uint8_t {
    ReplaceWorld = 0,
    ReconcileInPlace = 1,
};

// Configuration for the canonical pure-CPU deterministic simulation core shared across
// Standalone EngineRuntime, EditorApp Play mode, MCP AuthoringSession, and CPU-only builds.
struct SimulationSessionConfig {
    bool headless_audio = true;
    bool enable_audio = true;
    bool enable_animation = true;
    bool enable_ai = true;
    bool enable_scripts = true;
    bool enable_particles = true;
    bool enable_cloth_hair = true;
    bool enable_ui = true;
    bool enable_job_system = false;
    bool auto_step_character_controllers = true;
    bool auto_step_crowd = false;
    bool start_paused = false;

    SimulationClockConfig clock{};
    float input_buffer_window_sec = 0.0f;
    uint64_t rng_seed = 0ULL;
    uint32_t ui_width = 1280u;
    uint32_t ui_height = 720u;

    std::filesystem::path scene_path;
    std::vector<std::filesystem::path> plugin_paths;
};

// Host hooks invoked from inside SimulationSession's single canonical stepping pipeline.
struct SimulationStepCallbacks {
    void* plugin_host_ptr = nullptr;
    // Runs right before EACH individual fixed simulation substep with that tick's exact 1-based
    // index (`1, 2, ...`) after advancing `input().begin_frame()`, right before latching per-tick
    // inputs into `FixedStepInputBuffer` and prior to scripts/physics/gameplay. Automatically
    // skipped during active replay playback so recorded inputs are never contaminated.
    std::function<void(uint64_t tick, float fixed_dt)> on_before_fixed_tick;
    std::function<void(float step_dt)> on_fixed_update;
    std::function<void(float fixed_dt)> on_post_physics;
    // Runs after fixed-tick replay checkpoint record/verify (safe for deterministic level transitions between substeps).
    std::function<Status(uint64_t tick)> on_after_fixed_tick;
    std::function<void(float raw_dt, float alpha)> on_variable_update;
    uint32_t ui_width = 0u;
    uint32_t ui_height = 0u;
    bool run_variable_update = true;
    bool input_already_latched = false;
    // Optional per-call ceiling on fixed substeps executed during this frame (in addition to
    // `clock().max_substeps()` and `clock().target_tick()`).
    std::optional<uint32_t> max_fixed_ticks{};
};

struct SimulationStepStats {
    uint32_t fixed_ticks_executed = 0u;
    uint32_t particle_ticks = 0u;
    uint32_t cloth_hair_ticks = 0u;
    float vis_dt = 0.0f;
};

// Pure-CPU staged payloads prepared before committing a scene transition.
struct StagedCpuSubsystems {
    struct StagedSkeleton {
        std::string uri;
        animation::SkinnedMeshAsset asset;
    };

    struct StagedAnimGraph {
        std::string skeleton_uri;
        std::string anim_graph_uri;
        animation::CompiledAnimGraph compiled{};
    };

    struct StagedAudioClip {
        std::string uri;
        audio::AudioClip clip;
    };

    struct StagedAudioStream {
        std::string uri;
        std::filesystem::path resolved_path;
    };

    struct StagedScript {
        std::string uri;
        std::filesystem::path resolved_path;
        bool is_module = false;
        scripting::ScriptProgram program;
    };

    struct StagedBehaviorTree {
        std::string uri;
        ai::BehaviorTreeAsset asset{};
    };

    std::vector<StagedSkeleton> skeletons;
    std::vector<StagedAnimGraph> anim_graphs;
    std::vector<StagedAudioClip> audio_clips;
    std::vector<StagedAudioStream> audio_streams;
    std::vector<StagedScript> scripts;
    std::vector<StagedBehaviorTree> behavior_trees;
    bool need_audio = false;
    bool need_ai = false;

    std::unique_ptr<animation::AnimationSystemCpu> pending_anim;
    std::unique_ptr<audio::AudioSystem> pending_audio;
};

// Optional host extensions invoked during SimulationSession transactional save restoration
// so GPU hosts (EngineRuntime) can stage custom GPU shaders and synchronize GPU skinning,
// particle, cloth/hair, and atmosphere state while pure-CPU hosts execute identically with
// zero Vulkan/SDL3 dependencies.
struct SaveRestoreHostHooks {
    std::function<Result<StagedCpuSubsystems>(const scene::SceneDocument& doc,
                                              const std::filesystem::path& base_dir)>
        stage_target_scene_subsystems;
    std::function<Status(const scene::SceneDocument& doc,
                         const std::filesystem::path& base_dir,
                         const std::filesystem::path& source_path)>
        load_target_scene;
    std::function<void()> unload_scene;
    std::function<Status(const scene::WorldPartitionManifest& manifest,
                         const std::filesystem::path& base_dir,
                         const WorldStreamerConfig& config)>
        attach_partition;
    std::function<Status()> init_gpu_animation;
    std::function<void()> register_gpu_animation;
    std::function<void()> reset_gpu_particles;
    std::function<void()> reset_gpu_cloth_and_atmosphere;
};

// Canonical pure-CPU deterministic simulation pipeline (zero Vulkan/GL/EGL dependencies,
// and zero SDL3 dependencies in CPU-only builds).
// Owned directly by Standalone EngineRuntime, EditorApp (via EngineRuntime), and MCP
// AuthoringSession::PlaySession so all three surfaces execute the exact same fixed-step
// simulation order and produce bit-exact `compute_simulation_state_hash()` values.
class SimulationSession {
public:
    using AnimationFactory = std::function<std::unique_ptr<animation::AnimationSystemCpu>()>;
    using PhysicsEventObserver = std::function<void(const physics::ContactEvent&)>;
    using ParticleBurstObserver = std::function<void(ecs::Entity, uint32_t count, uint32_t substep_index)>;
    using StreamerCellObserver = std::function<void(const assets::AssetRegistry&)>;
    using BeforeFixedTickCallback = std::function<void(uint64_t tick, float fixed_dt)>;
    using OriginRebaseObserver = std::function<void(const WorldOriginRebaseEvent&)>;

    SimulationSession() = default;
    ~SimulationSession();

    SimulationSession(const SimulationSession&) = delete;
    SimulationSession& operator=(const SimulationSession&) = delete;

    // Optional host customization hooks (e.g. EngineRuntime supplies GPU-capable AnimationSystem
    // factory and GPU particle-burst / texture-eviction observers).
    void set_animation_factory(AnimationFactory factory) noexcept { anim_factory_ = std::move(factory); }
    void set_external_plugin_manager(plugin::PluginManager* mgr) noexcept {
        external_plugin_manager_ = mgr;
        synced_plugin_manager_ptr_ = nullptr;
        synced_plugin_systems_rev_ = 0ULL;
    }
    void set_physics_event_observer(PhysicsEventObserver observer);
    void set_particle_burst_observer(ParticleBurstObserver observer) noexcept {
        particle_burst_observer_ = std::move(observer);
    }
    void set_origin_rebase_observer(OriginRebaseObserver observer) noexcept {
        origin_rebase_observer_ = std::move(observer);
    }

    // --- Large-World Coordinates & Atomic Floating-Origin Rebasing (P2 Rank 16) ---
    [[nodiscard]] Status set_world_origin_config(const WorldOriginConfig& cfg);
    [[nodiscard]] const WorldOriginConfig& world_origin_config() const noexcept { return world_origin_config_; }
    [[nodiscard]] const WorldOriginState& world_origin() const noexcept { return world_origin_; }
    [[nodiscard]] WorldCoord3 local_to_world_coord(Vec3 local_pos) const noexcept {
        return local_to_world(local_pos, world_origin_);
    }
    [[nodiscard]] Vec3 world_to_local_coord(const WorldCoord3& world_pos) const noexcept {
        return world_to_local(world_pos, world_origin_);
    }
    // Atomically shifts ECS root transforms, world matrices, PhysicsWorld bodies/joints/BVH,
    // CharacterControllers, AudioSystem listener & 3D voices, ParticleSystem, WorldStreamer,
    // NavMesh query offset, CrowdManager, and registered Renderer observer to `new_origin_world_m`.
    [[nodiscard]] Result<WorldOriginRebaseEvent> rebase_world_origin(WorldCoord3 new_origin_world_m);
    // Evaluates hysteresis against `world_origin_.rebase_threshold_m` for `focus_local` and
    // atomically rebases to the sector-aligned origin when exceeded. Returns true iff rebased.
    [[nodiscard]] Result<bool> maybe_rebase_world_origin(Vec3 focus_local,
                                                         WorldOriginRebaseEvent* out_event = nullptr);
    void reset_world_origin() noexcept;

    [[nodiscard]] Status init(const SimulationSessionConfig& config = {});
    void shutdown() noexcept;

    // --- Transactional Scene Loading & Subsystem Staging (Pure-CPU) ---
    void ensure_owned_asset_database(const std::filesystem::path& dir_or_file);

    [[nodiscard]] Result<StagedCpuSubsystems> stage_cpu_subsystems(
        const scene::SceneDocument& doc,
        const std::filesystem::path& base_dir,
        bool initialize_missing_systems,
        bool verify_external_deps = true);

    [[nodiscard]] Status commit_cpu_subsystems(
        StagedCpuSubsystems& staged,
        SceneTransitionMode mode);

    [[nodiscard]] Status load_scene_transactional(
        const std::filesystem::path& scene_path,
        SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld,
        const scene::ReconcileOptions& reconcile_opts = {},
        bool verify_external_deps = true,
        const std::function<void()>& on_before_unload = {});

    [[nodiscard]] Status load_scene_document_transactional(
        const scene::SceneDocument& doc,
        const std::filesystem::path& base_dir = {},
        SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld,
        const scene::ReconcileOptions& reconcile_opts = {},
        bool verify_external_deps = true,
        const std::filesystem::path& source_path = {},
        const std::function<void()>& on_before_unload = {});

    [[nodiscard]] Status load_scene(const std::filesystem::path& scene_path);
    [[nodiscard]] Status load_scene_document(const scene::SceneDocument& doc,
                                             const std::filesystem::path& base_dir = {},
                                             bool verify_external_deps = true);
    void unload_active_scene() noexcept;

    // Synchronizes cloth meshes (creating procedural cloth meshes if needed) and managed
    // CharacterControllers from the active ECS world.
    void sync_world_cloth_meshes();
    void sync_character_controllers_from_ecs();
    void reset_character_controllers_state() noexcept;
    void reset_simulation_for_play() noexcept;
    void propagate_rng_seed_to_subsystems() noexcept;
    [[nodiscard]] bool is_replay_deterministic_session() const noexcept;

    // Registers a persistent per-fixed-tick pre-step input callback invoked right before EACH
    // individual fixed tick with that tick's exact 1-based index (immune to render FPS and parity).
    void set_before_fixed_tick_callback(BeforeFixedTickCallback cb) noexcept {
        before_fixed_tick_callback_ = std::move(cb);
    }
    [[nodiscard]] bool has_before_fixed_tick_callback() const noexcept {
        return static_cast<bool>(before_fixed_tick_callback_);
    }

    // Hard fixed-tick ceiling / budget controls forwarded to `SimulationClock`.
    void set_target_tick(uint64_t target_tick) noexcept { clock_.set_target_tick(target_tick); }
    void clear_target_tick() noexcept { clock_.clear_target_tick(); }
    [[nodiscard]] std::optional<uint64_t> target_tick() const noexcept { return clock_.target_tick(); }
    [[nodiscard]] bool target_tick_reached() const noexcept { return clock_.target_tick_reached(); }
    void set_tick_budget(uint64_t additional_ticks) noexcept { clock_.set_tick_budget(additional_ticks); }
    [[nodiscard]] std::optional<uint64_t> remaining_tick_budget() const noexcept {
        return clock_.remaining_tick_budget();
    }

    // --- Single Canonical Deterministic Stepping Pipeline ---
    // Advances fixed substeps according to `clock_.step(raw_dt)` (strictly bounded by
    // `clock().target_tick()` and `cbs.max_fixed_ticks`) and runs variable update.
    [[nodiscard]] Result<SimulationStepStats> step_frame_simulation(
        float raw_dt,
        const SimulationStepCallbacks& cbs = {});

    // Advances fixed substeps by `raw_dt`, executing at most `max_ticks` fixed ticks in this call.
    [[nodiscard]] Result<SimulationStepStats> step_frame_with_budget(
        float raw_dt,
        uint32_t max_ticks,
        const SimulationStepCallbacks& cbs = {});

    // Advances an exact number of fixed substeps (used by MCP `runtime.step` and deterministic tests)
    // through the exact same `execute_fixed_substep()` pipeline (also bounded by `clock().target_tick()`).
    [[nodiscard]] Result<SimulationStepStats> step_exact_ticks(
        uint32_t ticks,
        const SimulationStepCallbacks& cbs = {});

    // Explicit per-step entity drives (velocity/force/impulse) applied on fixed ticks.
    void set_entity_drives(std::vector<SimulationEntityDrive> drives) {
        pending_drives_ = std::move(drives);
    }
    void clear_entity_drives() noexcept { pending_drives_.clear(); }
    [[nodiscard]] const std::vector<SimulationEntityDrive>& entity_drives() const noexcept {
        return pending_drives_;
    }

    // --- Replay Recording, Validated Playback & Comprehensive State Hash ---
    void set_replay_recorder(ReplayRecorder* recorder) noexcept;
    [[nodiscard]] ReplayRecorder* replay_recorder() noexcept { return replay_recorder_; }
    void set_replay_player(ReplayPlayer* player) noexcept;
    [[nodiscard]] ReplayPlayer* replay_player() noexcept { return replay_player_; }

    [[nodiscard]] uint64_t active_scene_hash() const noexcept { return active_scene_hash_; }
    void set_active_scene_hash(uint64_t h) noexcept { active_scene_hash_ = h; }
    [[nodiscard]] SimulationStateHashContext simulation_state_hash_context() const noexcept;
    [[nodiscard]] uint64_t compute_simulation_state_hash() const noexcept;

    [[nodiscard]] Status start_replay_recording(ReplayRecorder* recorder,
                                                uint32_t checkpoint_interval = 1u);
    [[nodiscard]] Status start_replay_playback(ReplayPlayer* player,
                                               std::optional<uint64_t> expected_scene_hash = std::nullopt,
                                               std::optional<uint64_t> expected_seed = std::nullopt);
    [[nodiscard]] Status verify_active_replay_complete(bool allow_empty_checkpoints = false);

    // --- P2 Rank 19: Zero-Overhead Opt-In AI-Assisted Gameplay Debugger ---
    [[nodiscard]] GameplayDebugger& gameplay_debugger() noexcept { return gameplay_debugger_; }
    [[nodiscard]] const GameplayDebugger& gameplay_debugger() const noexcept { return gameplay_debugger_; }
    [[nodiscard]] Status configure_gameplay_debugger(const GameplayDebuggerConfig& cfg);
    void set_gameplay_debugger_enabled(bool enabled) noexcept;
    [[nodiscard]] bool is_gameplay_debugger_enabled() const noexcept { return gameplay_debugger_.is_enabled(); }
    uint64_t record_gameplay_event(GameplayEventCategory category,
                                   ecs::Entity entity,
                                   std::string_view state_tag,
                                   std::string_view detail = {},
                                   float value_f32 = 0.0f,
                                   ecs::Entity peer = ecs::Entity::null(),
                                   std::optional<Vec3> local_pos_override = std::nullopt);
    uint64_t record_gameplay_event_named(GameplayEventCategory category,
                                         std::string_view entity_name,
                                         std::string_view state_tag,
                                         std::string_view detail = {},
                                         float value_f32 = 0.0f,
                                         std::string_view peer_name = {},
                                         WorldCoord3 world_pos = {});
    [[nodiscard]] GameplayTrace export_gameplay_trace() const;

    // --- Particles, AnimGraphs, Sequences, World Partitioning & Plugins ---
    void trigger_particle_burst(ecs::Entity entity, uint32_t count);

    [[nodiscard]] Result<animation::CompiledAnimGraph> compile_and_bind_anim_graph(
        ecs::Entity entity,
        const animation::AnimGraph& graph);

    [[nodiscard]] Status load_sequence(const std::filesystem::path& seq_path,
                                       std::string source_uri = {});
    [[nodiscard]] Status load_sequence_document(const scene::SequenceDocument& doc,
                                                std::string source_uri = {});
    [[nodiscard]] Status play_sequence(bool restart_from_zero = true);
    void pause_sequence() noexcept { sequence_player_.pause(); }
    void resume_sequence() noexcept { sequence_player_.resume(); }
    void stop_sequence() noexcept;
    [[nodiscard]] Status seek_sequence(float time_sec, bool fire_cues = false);
    void wire_sequence_callbacks();
    void sync_sequence_subtitles_to_ui(uint32_t screen_w = 0u, uint32_t screen_h = 0u);
    void set_suppress_sequence_subtitles(bool suppress) noexcept {
        suppress_sequence_subtitles_ = suppress;
        if (suppress) {
            sync_sequence_subtitles_to_ui();
        }
    }
    void set_sequence_event_callback(std::function<void(const scene::EventCueKey&)> cb) noexcept {
        sequence_event_callback_ = std::move(cb);
    }

    [[nodiscard]] Status load_world_partition(const std::filesystem::path& manifest_path,
                                              const WorldStreamerConfig& config = {},
                                              StreamerCellObserver on_post_evict = {},
                                              std::function<void(bool)> on_cell_loaded_post = {},
                                              assets::ResidencyEvictCallback on_residency_evict = {});
    [[nodiscard]] Status attach_world_partition(const std::filesystem::path& manifest_path,
                                                const WorldStreamerConfig& config = {},
                                                StreamerCellObserver on_post_evict = {},
                                                std::function<void(bool)> on_cell_loaded_post = {},
                                                assets::ResidencyEvictCallback on_residency_evict = {});
    [[nodiscard]] Status attach_world_partition(const scene::WorldPartitionManifest& manifest,
                                                const std::filesystem::path& base_dir,
                                                const WorldStreamerConfig& config = {},
                                                StreamerCellObserver on_post_evict = {},
                                                std::function<void(bool)> on_cell_loaded_post = {},
                                                assets::ResidencyEvictCallback on_residency_evict = {});
    void detach_world_partition() noexcept;

    // --- Rank 19 / Rank 3 Transactional Save-Game Capture & Restoration (Pure-CPU Core) ---
    [[nodiscard]] Result<scene::SaveGameData> capture_save_data(
        const scene::SaveCustomBag& custom_bag = {}) const;

    [[nodiscard]] Result<scene::SaveRestoreResult> apply_save_data(
        const scene::SaveGameData& save,
        scene::SaveCustomBag* out_custom_bag = nullptr,
        const SaveRestoreHostHooks* host_hooks = nullptr);

    [[nodiscard]] Result<scene::SaveWriteResult> save_to_slot(
        const std::filesystem::path& path,
        const scene::SaveCustomBag& custom_bag = {},
        scene::SaveFormat format = scene::SaveFormat::Binary,
        bool rotate_backup = true) const;

    [[nodiscard]] Result<scene::SaveRestoreResult> load_from_slot(
        const std::filesystem::path& path,
        scene::SaveCustomBag* out_custom_bag = nullptr,
        const scene::SaveMigrationRegistry* migrators = nullptr,
        std::optional<scene::SaveFormat> format_hint = std::nullopt,
        const SaveRestoreHostHooks* host_hooks = nullptr);

    [[nodiscard]] Result<scene::SaveFallbackLoadResult> load_from_slot_with_fallback(
        const std::filesystem::path& path,
        scene::SaveCustomBag* out_custom_bag = nullptr,
        const scene::SaveMigrationRegistry* migrators = nullptr,
        std::optional<scene::SaveFormat> format_hint = std::nullopt,
        const SaveRestoreHostHooks* host_hooks = nullptr);

    [[nodiscard]] Result<plugin::LoadedPluginInfo> load_plugin(const std::filesystem::path& library_path);
    [[nodiscard]] Status unload_plugin(std::string_view plugin_name);
    [[nodiscard]] Result<plugin::LoadedPluginInfo> reload_plugin(
        std::string_view plugin_name,
        const std::filesystem::path& new_library_path = {});

    // Ensures ScriptSystem is allocated with full canonical Blueprint runtime hooks wired.
    [[nodiscard]] scripting::ScriptSystem& ensure_scripts();
    // Wires AI anim-param and audio sound-stimulus callbacks.
    void wire_ai_and_audio_callbacks();

    // --- Accessors ---
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool has_scene() const noexcept { return has_scene_; }
    void set_has_scene(bool v) noexcept { has_scene_ = v; }

    [[nodiscard]] SimulationSessionConfig& config() noexcept { return config_; }
    [[nodiscard]] const SimulationSessionConfig& config() const noexcept { return config_; }
    void set_auto_step_character_controllers(bool enable) noexcept {
        config_.auto_step_character_controllers = enable;
        if (enable && has_scene_) {
            sync_character_controllers_from_ecs();
        }
    }
    void set_auto_step_crowd(bool enable) noexcept { config_.auto_step_crowd = enable; }
    void set_rng_seed(uint64_t seed) noexcept;
    [[nodiscard]] uint64_t rng_seed() const noexcept { return rng_seed_; }

    [[nodiscard]] SimulationClock& clock() noexcept { return clock_; }
    [[nodiscard]] const SimulationClock& clock() const noexcept { return clock_; }
    [[nodiscard]] FixedStepInputBuffer& input_buffer() noexcept { return input_buffer_; }
    [[nodiscard]] const FixedStepInputBuffer& input_buffer() const noexcept { return input_buffer_; }
    [[nodiscard]] platform::InputSystem& input() noexcept { return input_; }
    [[nodiscard]] const platform::InputSystem& input() const noexcept { return input_; }

    [[nodiscard]] assets::AssetDatabase& owned_asset_db() noexcept { return owned_asset_db_; }
    [[nodiscard]] bool using_owned_asset_db() const noexcept { return using_owned_asset_db_; }
    void set_using_owned_asset_db(bool v) noexcept { using_owned_asset_db_ = v; }
    [[nodiscard]] assets::AssetRegistry& assets() noexcept { return assets_; }
    [[nodiscard]] const assets::AssetRegistry& assets() const noexcept { return assets_; }
    [[nodiscard]] ecs::World& world() noexcept { return world_; }
    [[nodiscard]] const ecs::World& world() const noexcept { return world_; }
    [[nodiscard]] physics::PhysicsWorld& physics() noexcept { return physics_; }
    [[nodiscard]] const physics::PhysicsWorld& physics() const noexcept { return physics_; }
    [[nodiscard]] particles::ParticleSystemCpu& particles() noexcept { return particles_; }
    [[nodiscard]] const particles::ParticleSystemCpu& particles() const noexcept { return particles_; }

    // P2 Rank 17: Destruction & Environmental Interaction systems
    [[nodiscard]] world::DestructionSystem& destruction() noexcept { return destruction_; }
    [[nodiscard]] const world::DestructionSystem& destruction() const noexcept { return destruction_; }
    [[nodiscard]] world::EnvironmentInteractionSystem& environment_interaction() noexcept {
        return env_interaction_;
    }
    [[nodiscard]] const world::EnvironmentInteractionSystem& environment_interaction() const noexcept {
        return env_interaction_;
    }
    void set_nav_obstacle_manager(nav::NavObstacleManager* mgr) noexcept { nav_obstacles_ = mgr; }
    [[nodiscard]] nav::NavObstacleManager* nav_obstacle_manager() noexcept { return nav_obstacles_; }
    [[nodiscard]] const nav::NavObstacleManager* nav_obstacle_manager() const noexcept { return nav_obstacles_; }

    [[nodiscard]] Result<world::DestructionImpactResult> apply_destruction_impact(
        ecs::Entity entity,
        Vec3 hit_world_pos,
        float radius_m,
        float damage,
        float blast_impulse);

    [[nodiscard]] animation::AnimationSystemCpu* animation() noexcept { return anim_.get(); }
    [[nodiscard]] const animation::AnimationSystemCpu* animation() const noexcept { return anim_.get(); }
    [[nodiscard]] animation::AnimationSystemCpu* ensure_animation_system();
    [[nodiscard]] std::unique_ptr<animation::AnimationSystemCpu>& anim_storage() noexcept { return anim_; }

    [[nodiscard]] ai::AiSystem* ai() noexcept { return ai_.get(); }
    [[nodiscard]] const ai::AiSystem* ai() const noexcept { return ai_.get(); }
    [[nodiscard]] std::unique_ptr<ai::AiSystem>& ai_storage() noexcept { return ai_; }

    void set_crowd_manager(nav::CrowdManager* crowd) noexcept { crowd_ = crowd; }
    [[nodiscard]] nav::CrowdManager* crowd_manager() noexcept { return crowd_; }
    [[nodiscard]] const nav::CrowdManager* crowd_manager() const noexcept { return crowd_; }

    void set_navmesh(nav::NavMesh* navmesh) noexcept {
        navmesh_ = navmesh;
        if (navmesh_) {
            navmesh_->set_query_origin_world(world_origin_.origin_world_m);
        }
    }
    [[nodiscard]] nav::NavMesh* navmesh() noexcept { return navmesh_; }
    [[nodiscard]] const nav::NavMesh* navmesh() const noexcept { return navmesh_; }

    [[nodiscard]] audio::AudioSystem* audio() noexcept { return audio_.get(); }
    [[nodiscard]] const audio::AudioSystem* audio() const noexcept { return audio_.get(); }
    [[nodiscard]] std::unique_ptr<audio::AudioSystem>& audio_storage() noexcept { return audio_; }

    [[nodiscard]] scripting::ScriptSystem* scripts() noexcept { return scripts_.get(); }
    [[nodiscard]] const scripting::ScriptSystem* scripts() const noexcept { return scripts_.get(); }
    [[nodiscard]] std::unique_ptr<scripting::ScriptSystem>& scripts_storage() noexcept { return scripts_; }

    [[nodiscard]] ui::UiContext* ui_context() noexcept { return ui_.get(); }
    [[nodiscard]] const ui::UiContext* ui_context() const noexcept { return ui_.get(); }
    [[nodiscard]] ui::UiContext& ui() noexcept { return *ui_; }
    [[nodiscard]] const ui::UiContext& ui() const noexcept { return *ui_; }
    [[nodiscard]] std::unique_ptr<ui::UiContext>& ui_storage() noexcept { return ui_; }

    [[nodiscard]] WorldStreamer* world_streamer() noexcept { return streamer_.get(); }
    [[nodiscard]] const WorldStreamer* world_streamer() const noexcept { return streamer_.get(); }
    [[nodiscard]] SequencePlayer& sequence_player() noexcept { return sequence_player_; }
    [[nodiscard]] const SequencePlayer& sequence_player() const noexcept { return sequence_player_; }
    [[nodiscard]] plugin::PluginManager& plugin_manager() noexcept {
        return external_plugin_manager_ ? *external_plugin_manager_ : plugin_manager_;
    }
    [[nodiscard]] const plugin::PluginManager& plugin_manager() const noexcept {
        return external_plugin_manager_ ? *external_plugin_manager_ : plugin_manager_;
    }
    [[nodiscard]] core::JobSystem* job_system() noexcept { return job_system_.get(); }
    [[nodiscard]] std::unique_ptr<core::JobSystem>& job_system_storage() noexcept { return job_system_; }

    // Rank 12 Dependency-Based ECS System Scheduler & Introspection
    [[nodiscard]] ecs::SystemScheduler& scheduler() noexcept { return scheduler_; }
    [[nodiscard]] const ecs::SystemScheduler& scheduler() const noexcept { return scheduler_; }
    [[nodiscard]] Status add_custom_system(ecs::SystemDesc desc);
    bool remove_custom_system(std::string_view name);
    void clear_custom_systems();
    [[nodiscard]] bool has_custom_system(std::string_view name) const noexcept;
    [[nodiscard]] size_t custom_system_count() const noexcept { return custom_systems_.size(); }
    [[nodiscard]] Status rebuild_scheduler();
    [[nodiscard]] ecs::SystemScheduleReport schedule_report() const;
    [[nodiscard]] static ecs::SystemScheduleReport build_canonical_schedule_report(
        const plugin::PluginManager* plugins = nullptr);

    // Managed CharacterControllers (keyed by entity name)
    [[nodiscard]] const std::unordered_map<std::string, physics::CharacterController>&
    character_controllers() const noexcept {
        return controllers_;
    }
    [[nodiscard]] physics::CharacterController* find_character_controller(std::string_view name) noexcept;
    [[nodiscard]] const physics::CharacterController* find_character_controller(std::string_view name) const noexcept;

    [[nodiscard]] scene::SceneDocument& scene_doc() noexcept { return scene_doc_; }
    [[nodiscard]] const scene::SceneDocument& scene_doc() const noexcept { return scene_doc_; }
    [[nodiscard]] scene::EntityMap& entity_map() noexcept { return entity_map_; }
    [[nodiscard]] const scene::EntityMap& entity_map() const noexcept { return entity_map_; }
    [[nodiscard]] std::vector<scene::EntityId>& base_scene_entity_ids() noexcept { return base_scene_entity_ids_; }
    [[nodiscard]] const std::vector<scene::EntityId>& base_scene_entity_ids() const noexcept {
        return base_scene_entity_ids_;
    }
    [[nodiscard]] std::filesystem::path& scene_path_mut() noexcept { return scene_path_; }
    [[nodiscard]] const std::filesystem::path& scene_path() const noexcept { return scene_path_; }
    [[nodiscard]] std::filesystem::path& scene_base_dir_mut() noexcept { return scene_base_dir_; }
    [[nodiscard]] const std::filesystem::path& scene_base_dir() const noexcept { return scene_base_dir_; }
    [[nodiscard]] std::filesystem::path& sequence_base_dir_mut() noexcept { return sequence_base_dir_; }
    [[nodiscard]] const std::filesystem::path& sequence_base_dir() const noexcept { return sequence_base_dir_; }
    [[nodiscard]] uint32_t active_fixed_substep_index() const noexcept { return active_fixed_substep_index_; }

    // Helper exposed for host save/restore and EngineRuntime path resolution
    [[nodiscard]] std::filesystem::path resolve_uri_path(std::string_view uri,
                                                         const std::filesystem::path& base_dir) const;

private:
    struct ActiveStepState {
        const SimulationStepCallbacks* cbs = nullptr;
        const platform::InputSystem* ui_input = nullptr;
        void* plugin_host = nullptr;
        std::optional<Error>* out_error = nullptr;
        SimulationStepStats* out_stats = nullptr;
        physics::BoneMatrixLookupFn cloth_bone_lookup;
        physics::BoneIndexLookupFn cloth_bone_index_lookup;
        float vis_dt = 0.0f;
        uint32_t fixed_ticks_executed = 0u;
        uint32_t step_entity_count = 0u;
    };

    [[nodiscard]] Status ensure_scheduler_synced();
    [[nodiscard]] std::unique_ptr<animation::AnimationSystemCpu> create_animation_system() const;
    [[nodiscard]] Status ensure_replay_playback_validated();
    void sync_deterministic_audio_mode() noexcept;
    void execute_fixed_substep(float fixed_dt,
                               uint32_t substep_index,
                               const SimulationStepCallbacks& cbs,
                               std::optional<Error>& out_error,
                               SimulationStepStats& out_stats,
                               const platform::InputSystem* pre_substep_input = nullptr);
    [[nodiscard]] Status run_variable_update(float raw_dt,
                                             float vis_dt,
                                             const SimulationStepCallbacks& cbs,
                                             uint32_t fixed_ticks_executed,
                                             const platform::InputSystem* ui_input_override = nullptr);
    void step_managed_character_controllers(float step_dt);
    void mix_headless_audio(float fixed_dt) noexcept;
    void sync_raw_input_from_buffer() noexcept;
    [[nodiscard]] std::string entity_name_for(ecs::Entity e) const;
    void capture_gameplay_debug_inputs(uint64_t tick);
    void capture_gameplay_debug_physics_events(uint64_t tick);
    void capture_gameplay_debug_ai_and_anim_events(uint64_t tick);
    void capture_gameplay_debug_checkpoint(uint64_t tick, double sim_time);

    SimulationSessionConfig config_{};
    SimulationClock clock_{};
    FixedStepInputBuffer input_buffer_{};
    GameplayDebugger gameplay_debugger_{};
    ReplayRecorder* replay_recorder_ = nullptr;
    ReplayPlayer* replay_player_ = nullptr;
    bool replay_playback_active_ = false;

    std::unique_ptr<core::JobSystem> job_system_;
    ecs::SystemScheduler scheduler_{};
    std::vector<ecs::SystemDesc> custom_systems_;
    ActiveStepState active_step_{};
    const plugin::PluginManager* synced_plugin_manager_ptr_ = nullptr;
    uint64_t synced_plugin_systems_rev_ = 0ULL;
    bool scheduler_built_ = false;
    platform::InputSystem input_{};
    assets::AssetDatabase owned_asset_db_{};
    bool using_owned_asset_db_ = false;
    assets::AssetRegistry assets_{};
    ecs::World world_{};
    physics::PhysicsWorld physics_{};
    particles::ParticleSystemCpu particles_{};
    world::DestructionSystem destruction_{};
    world::EnvironmentInteractionSystem env_interaction_{};

    AnimationFactory anim_factory_;
    PhysicsEventObserver physics_event_observer_;
    ParticleBurstObserver particle_burst_observer_;
    StreamerCellObserver streamer_post_evict_observer_;
    assets::ResidencyEvictCallback streamer_residency_evict_observer_;
    std::function<void(bool)> streamer_cell_loaded_observer_;
    BeforeFixedTickCallback before_fixed_tick_callback_;
    OriginRebaseObserver origin_rebase_observer_;

    WorldOriginConfig world_origin_config_{};
    WorldOriginState world_origin_{};

    std::unique_ptr<animation::AnimationSystemCpu> anim_;
    std::unique_ptr<ai::AiSystem> ai_;
    nav::CrowdManager* crowd_ = nullptr;
    nav::NavMesh* navmesh_ = nullptr;
    nav::NavObstacleManager* nav_obstacles_ = nullptr;
    std::unique_ptr<audio::AudioSystem> audio_;
    std::unique_ptr<scripting::ScriptSystem> scripts_;
    std::unique_ptr<ui::UiContext> ui_;
    std::unique_ptr<WorldStreamer> streamer_;
    SequencePlayer sequence_player_{};
    plugin::PluginManager plugin_manager_{};
    plugin::PluginManager* external_plugin_manager_ = nullptr;
    std::function<void(const scene::EventCueKey&)> sequence_event_callback_;

    std::unordered_map<std::string, physics::CharacterController> controllers_;
    std::unordered_map<std::string, float> controller_vy_;
    std::vector<SimulationEntityDrive> pending_drives_;

    scene::SceneDocument scene_doc_{};
    scene::EntityMap entity_map_{};
    std::vector<scene::EntityId> base_scene_entity_ids_;
    std::filesystem::path scene_path_;
    std::filesystem::path scene_base_dir_;
    std::filesystem::path sequence_base_dir_;
    uint64_t active_scene_hash_ = 0ULL;
    uint64_t rng_seed_ = 0ULL;
    uint64_t prefab_spawn_seq_ = 0ULL;
    uint32_t active_fixed_substep_index_ = 0u;
    bool suppress_sequence_subtitles_ = false;
    bool has_scene_ = false;
    bool initialized_ = false;
};

} // namespace stratum::runtime
