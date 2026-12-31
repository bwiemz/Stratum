#pragma once

#if defined(STRATUM_NO_VULKAN)

#include "stratum/animation/animation_cpu.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/pipeline_prewarm.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/rhi/shader_inspector.hpp"
#include "stratum/scene/save_game.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::runtime {

class EngineRuntime;

struct CpuFrameStats {
    uint64_t frame_index = 0ULL;
    uint32_t draw_calls = 0u;
    uint32_t triangles = 0u;
    double cpu_frame_ms = 0.0;
};

struct RuntimeConfig {
    rhi::RhiBackendKind backend = rhi::RhiBackendKind::Software;
    bool headless = true;
    bool enable_renderer = true;
    uint32_t width = 1280;
    uint32_t height = 720;
    std::string title;
    bool resizable = true;
    bool enable_validation = false;
    bool require_validation = false;
    bool enable_sync_validation = false;
    bool enable_best_practices = false;
    bool enable_gpu_assisted = false;
    std::vector<std::string> allowed_validation_vuids;
    rhi::VkDeviceSelection device_selection{};
    bool enable_hdr_swapchain = false;
    bool nextgen = false;
    bool enable_ddgi = false;
    bool enable_virtual_geometry = false;
    bool prefer_mesh_shaders = true;
    bool enable_virtual_texturing = false;
    bool enable_ray_tracing = false;
    bool rt_shadows = true;
    bool rt_reflections = true;
    bool rt_gi = true;
    bool enable_upscaling = false;
    render::UpscalerBackend upscaler_backend = render::UpscalerBackend::Auto;
    render::UpscalerQuality upscaler_quality = render::UpscalerQuality::Quality;
    float upscaler_sharpness = 0.35f;
    bool upscaler_bilinear_only = false;
    uint32_t upscaler_circuit_breaker_threshold = 1u;
    bool enable_cloth_hair = false;
    bool enable_atmosphere = false;
    bool enable_volumetric_clouds = false;
    bool enable_pbr_maps = true;
    std::filesystem::path pipeline_cache_dir;
    bool enable_pipeline_cache = true;
    bool enable_async_pipeline_prewarm = true;
    bool wait_prewarm_on_scene_load = true;
    double hitch_threshold_ms = 33.33;
    uint64_t streaming_upload_budget_bytes_per_frame = 0ULL;
    uint32_t shadow_map_size = 256;
    float exposure = 1.0f;
    uint32_t software_render_interval = 1u;

    bool enable_audio = false;
    bool headless_audio = true;
    bool enable_animation = true;
    bool enable_ai = true;
    bool enable_scripts = true;
    bool enable_job_system = false;
    bool enable_ui = true;
    bool enable_particles = true;
    bool auto_step_character_controllers = true;
    bool auto_step_crowd = false;

    bool start_paused = false;
    bool defer_input_begin_frame = false;
    bool quit_on_escape = true;
    uint32_t max_frames = 0;

    SimulationClockConfig clock{};
    float input_buffer_window_sec = 0.0f;
    uint64_t rng_seed = 0ULL;

    std::filesystem::path scene_path;
    std::vector<std::filesystem::path> plugin_paths;
};

struct RuntimeHooks {
    std::function<void(EngineRuntime&, float raw_dt)> on_frame_input;
    // Runs right before EACH individual fixed tick with that tick's exact 1-based index
    // (after `input().begin_frame()`, before latching into `FixedStepInputBuffer` and prior
    // to scripts/physics/gameplay). Automatically skipped during active replay playback.
    std::function<void(EngineRuntime&, uint64_t tick, float fixed_dt)> on_before_fixed_tick;
    std::function<void(EngineRuntime&, float fixed_dt)> on_fixed_update;
    std::function<void(EngineRuntime&, float fixed_dt)> on_post_physics;
    std::function<Status(EngineRuntime&, uint64_t tick)> on_after_fixed_tick;
    std::function<void(EngineRuntime&, float raw_dt, float alpha)> on_variable_update;
    std::function<void(EngineRuntime&)> on_scene_loaded;
    std::function<void(EngineRuntime&)> on_scene_unloading;
};

// Pure-CPU portable EngineRuntime facade (ZERO Vulkan/SDL3/GL/EGL dependencies)
// backed by SimulationSession + SoftwareRhiBackend so standalone SDK games compile
// cleanly against BOTH full GPU and CPU-only SDK installs using one header.
class EngineRuntime {
public:
    EngineRuntime() = default;
    ~EngineRuntime();

    EngineRuntime(const EngineRuntime&) = delete;
    EngineRuntime& operator=(const EngineRuntime&) = delete;

    [[nodiscard]] Status init(const RuntimeConfig& config, RuntimeHooks hooks = {});
    void shutdown() noexcept;

    void set_hooks(RuntimeHooks hooks) noexcept { hooks_ = std::move(hooks); }
    void set_before_fixed_tick_callback(
        std::function<void(EngineRuntime&, uint64_t tick, float fixed_dt)> cb) noexcept {
        hooks_.on_before_fixed_tick = std::move(cb);
    }

    // Hard fixed-tick ceiling / budget controls forwarded to `SimulationClock`.
    void set_target_tick(uint64_t target_tick) noexcept { sim_.set_target_tick(target_tick); }
    void clear_target_tick() noexcept { sim_.clear_target_tick(); }
    [[nodiscard]] std::optional<uint64_t> target_tick() const noexcept { return sim_.target_tick(); }
    [[nodiscard]] bool target_tick_reached() const noexcept { return sim_.target_tick_reached(); }
    void set_tick_budget(uint64_t additional_ticks) noexcept { sim_.set_tick_budget(additional_ticks); }
    [[nodiscard]] std::optional<uint64_t> remaining_tick_budget() const noexcept {
        return sim_.remaining_tick_budget();
    }

    [[nodiscard]] SimulationSession& sim_session() noexcept { return sim_; }
    [[nodiscard]] const SimulationSession& sim_session() const noexcept { return sim_; }
    [[nodiscard]] ecs::SystemScheduler& scheduler() noexcept { return sim_.scheduler(); }
    [[nodiscard]] const ecs::SystemScheduler& scheduler() const noexcept { return sim_.scheduler(); }
    [[nodiscard]] Status add_custom_system(ecs::SystemDesc desc) {
        return sim_.add_custom_system(std::move(desc));
    }
    bool remove_custom_system(std::string_view name) { return sim_.remove_custom_system(name); }
    void clear_custom_systems() { sim_.clear_custom_systems(); }
    [[nodiscard]] bool has_custom_system(std::string_view name) const noexcept {
        return sim_.has_custom_system(name);
    }
    [[nodiscard]] size_t custom_system_count() const noexcept { return sim_.custom_system_count(); }
    [[nodiscard]] ecs::SystemScheduleReport schedule_report() const { return sim_.schedule_report(); }

    void set_replay_recorder(ReplayRecorder* recorder) noexcept { sim_.set_replay_recorder(recorder); }
    [[nodiscard]] ReplayRecorder* replay_recorder() noexcept { return sim_.replay_recorder(); }
    void set_replay_player(ReplayPlayer* player) noexcept { sim_.set_replay_player(player); }
    [[nodiscard]] ReplayPlayer* replay_player() noexcept { return sim_.replay_player(); }

    [[nodiscard]] uint64_t active_scene_hash() const noexcept { return sim_.active_scene_hash(); }
    [[nodiscard]] SimulationStateHashContext simulation_state_hash_context() const noexcept {
        return sim_.simulation_state_hash_context();
    }
    [[nodiscard]] uint64_t compute_simulation_state_hash() const noexcept {
        return sim_.compute_simulation_state_hash();
    }

    [[nodiscard]] Status start_replay_recording(ReplayRecorder* recorder,
                                                uint32_t checkpoint_interval = 1u) {
        return sim_.start_replay_recording(recorder, checkpoint_interval);
    }
    [[nodiscard]] Status start_replay_playback(ReplayPlayer* player,
                                               std::optional<uint64_t> expected_scene_hash = std::nullopt,
                                               std::optional<uint64_t> expected_seed = std::nullopt) {
        return sim_.start_replay_playback(player, expected_scene_hash, expected_seed);
    }
    [[nodiscard]] Status verify_active_replay_complete(bool allow_empty_checkpoints = false) {
        return sim_.verify_active_replay_complete(allow_empty_checkpoints);
    }

    // P2 Rank 19: Zero-Overhead Opt-In AI-Assisted Gameplay Debugger (CPU-only parity)
    [[nodiscard]] GameplayDebugger& gameplay_debugger() noexcept { return sim_.gameplay_debugger(); }
    [[nodiscard]] const GameplayDebugger& gameplay_debugger() const noexcept { return sim_.gameplay_debugger(); }
    [[nodiscard]] Status configure_gameplay_debugger(const GameplayDebuggerConfig& cfg) {
        return sim_.configure_gameplay_debugger(cfg);
    }
    void set_gameplay_debugger_enabled(bool enabled) noexcept {
        sim_.set_gameplay_debugger_enabled(enabled);
    }
    [[nodiscard]] bool is_gameplay_debugger_enabled() const noexcept {
        return sim_.is_gameplay_debugger_enabled();
    }
    uint64_t record_gameplay_event(GameplayEventCategory category,
                                   ecs::Entity entity,
                                   std::string_view state_tag,
                                   std::string_view detail = {},
                                   float value_f32 = 0.0f,
                                   ecs::Entity peer = ecs::Entity::null(),
                                   std::optional<Vec3> local_pos_override = std::nullopt) {
        return sim_.record_gameplay_event(category, entity, state_tag, detail, value_f32, peer, local_pos_override);
    }
    uint64_t record_gameplay_event_named(GameplayEventCategory category,
                                         std::string_view entity_name,
                                         std::string_view state_tag,
                                         std::string_view detail = {},
                                         float value_f32 = 0.0f,
                                         std::string_view peer_name = {},
                                         WorldCoord3 world_pos = {}) {
        return sim_.record_gameplay_event_named(category, entity_name, state_tag, detail, value_f32, peer_name, world_pos);
    }
    [[nodiscard]] GameplayTrace export_gameplay_trace() const {
        return sim_.export_gameplay_trace();
    }

    [[nodiscard]] Status load_scene_transactional(
        const std::filesystem::path& scene_path,
        SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld,
        const scene::ReconcileOptions& reconcile_opts = {});

    [[nodiscard]] Status load_scene_document_transactional(
        const scene::SceneDocument& doc,
        const std::filesystem::path& base_dir = {},
        SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld,
        const scene::ReconcileOptions& reconcile_opts = {});

    [[nodiscard]] Status reload_scene_transactional(
        SceneTransitionMode mode = SceneTransitionMode::ReconcileInPlace,
        const scene::ReconcileOptions& reconcile_opts = {});

    [[nodiscard]] Status load_scene(const std::filesystem::path& scene_path) {
        return load_scene_transactional(scene_path, SceneTransitionMode::ReplaceWorld);
    }
    [[nodiscard]] Status load_scene_document(const scene::SceneDocument& doc,
                                             const std::filesystem::path& base_dir = {}) {
        return load_scene_document_transactional(doc, base_dir, SceneTransitionMode::ReplaceWorld);
    }

    [[nodiscard]] Status load_world_partition(const std::filesystem::path& manifest_path,
                                              const WorldStreamerConfig& config = {}) {
        return sim_.load_world_partition(manifest_path, config);
    }
    [[nodiscard]] Status attach_world_partition(const std::filesystem::path& manifest_path,
                                                const WorldStreamerConfig& config = {}) {
        return sim_.attach_world_partition(manifest_path, config);
    }
    [[nodiscard]] Status attach_world_partition(const scene::WorldPartitionManifest& manifest,
                                                const std::filesystem::path& base_dir,
                                                const WorldStreamerConfig& config = {}) {
        return sim_.attach_world_partition(manifest, base_dir, config);
    }
    void detach_world_partition() noexcept { sim_.detach_world_partition(); }
    [[nodiscard]] WorldStreamer* world_streamer() noexcept { return sim_.world_streamer(); }
    [[nodiscard]] const WorldStreamer* world_streamer() const noexcept { return sim_.world_streamer(); }

    // P2 Rank 16 Large-World Coordinates & Atomic Floating-Origin Rebasing (CPU-only parity)
    [[nodiscard]] Status set_world_origin_config(const WorldOriginConfig& cfg) {
        return sim_.set_world_origin_config(cfg);
    }
    [[nodiscard]] const WorldOriginConfig& world_origin_config() const noexcept {
        return sim_.world_origin_config();
    }
    [[nodiscard]] const WorldOriginState& world_origin() const noexcept { return sim_.world_origin(); }
    [[nodiscard]] Result<WorldOriginRebaseEvent> rebase_world_origin(WorldCoord3 new_origin_world_m) {
        return sim_.rebase_world_origin(new_origin_world_m);
    }
    [[nodiscard]] Result<bool> maybe_rebase_world_origin(Vec3 focus_local,
                                                         WorldOriginRebaseEvent* out_event = nullptr) {
        return sim_.maybe_rebase_world_origin(focus_local, out_event);
    }
    void set_navmesh(nav::NavMesh* navmesh) noexcept { sim_.set_navmesh(navmesh); }
    [[nodiscard]] nav::NavMesh* navmesh() noexcept { return sim_.navmesh(); }
    void set_nav_obstacle_manager(nav::NavObstacleManager* mgr) noexcept { sim_.set_nav_obstacle_manager(mgr); }
    [[nodiscard]] nav::NavObstacleManager* nav_obstacle_manager() noexcept { return sim_.nav_obstacle_manager(); }
    [[nodiscard]] world::DestructionSystem& destruction() noexcept { return sim_.destruction(); }
    [[nodiscard]] const world::DestructionSystem& destruction() const noexcept { return sim_.destruction(); }
    [[nodiscard]] world::EnvironmentInteractionSystem& environment_interaction() noexcept {
        return sim_.environment_interaction();
    }
    [[nodiscard]] const world::EnvironmentInteractionSystem& environment_interaction() const noexcept {
        return sim_.environment_interaction();
    }
    [[nodiscard]] Result<world::DestructionImpactResult> apply_destruction_impact(
        ecs::Entity entity,
        Vec3 hit_world_pos,
        float radius_m,
        float damage,
        float blast_impulse) {
        return sim_.apply_destruction_impact(entity, hit_world_pos, radius_m, damage, blast_impulse);
    }

    void set_rng_seed(uint64_t seed) noexcept { sim_.set_rng_seed(seed); }
    [[nodiscard]] uint64_t rng_seed() const noexcept { return sim_.rng_seed(); }
    void reset_simulation_for_play() noexcept { sim_.reset_simulation_for_play(); }

    [[nodiscard]] Result<scene::SaveGameData> capture_save_data(
        const scene::SaveCustomBag& custom_bag = {}) const {
        return sim_.capture_save_data(custom_bag);
    }
    [[nodiscard]] Result<scene::SaveRestoreResult> apply_save_data(
        const scene::SaveGameData& save,
        scene::SaveCustomBag* out_custom_bag = nullptr) {
        auto res = sim_.apply_save_data(save, out_custom_bag);
        if (res && sw_rhi_.is_initialized()) {
            sw_rhi_.set_cinematic_post_params(sim_.sequence_player().cinematic_post_params());
        }
        return res;
    }
    [[nodiscard]] Result<scene::SaveWriteResult> save_to_slot(
        const std::filesystem::path& path,
        const scene::SaveCustomBag& custom_bag = {},
        scene::SaveFormat format = scene::SaveFormat::Binary,
        bool rotate_backup = true) const {
        return sim_.save_to_slot(path, custom_bag, format, rotate_backup);
    }
    [[nodiscard]] Result<scene::SaveRestoreResult> load_from_slot(
        const std::filesystem::path& path,
        scene::SaveCustomBag* out_custom_bag = nullptr,
        const scene::SaveMigrationRegistry* migrators = nullptr,
        std::optional<scene::SaveFormat> format_hint = std::nullopt) {
        auto res = sim_.load_from_slot(path, out_custom_bag, migrators, format_hint);
        if (res && sw_rhi_.is_initialized()) {
            sw_rhi_.set_cinematic_post_params(sim_.sequence_player().cinematic_post_params());
        }
        return res;
    }
    [[nodiscard]] Result<scene::SaveFallbackLoadResult> load_from_slot_with_fallback(
        const std::filesystem::path& path,
        scene::SaveCustomBag* out_custom_bag = nullptr,
        const scene::SaveMigrationRegistry* migrators = nullptr,
        std::optional<scene::SaveFormat> format_hint = std::nullopt) {
        auto res = sim_.load_from_slot_with_fallback(path, out_custom_bag, migrators, format_hint);
        if (res && sw_rhi_.is_initialized()) {
            sw_rhi_.set_cinematic_post_params(sim_.sequence_player().cinematic_post_params());
        }
        return res;
    }

    void request_scene_transition(std::filesystem::path next_scene_path,
                                  SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld,
                                  const scene::ReconcileOptions& reconcile_opts = {});
    void request_scene_transition(scene::SceneDocument next_doc,
                                  std::filesystem::path base_dir = {},
                                  SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld,
                                  const scene::ReconcileOptions& reconcile_opts = {});
    [[nodiscard]] bool has_pending_scene_transition() const noexcept {
        return pending_transition_.active;
    }

    [[nodiscard]] Result<CpuFrameStats> step_frame(float raw_dt);
    [[nodiscard]] Result<CpuFrameStats> step_frame_with_budget(float raw_dt, uint32_t max_ticks);
    [[nodiscard]] Status run();

    [[nodiscard]] Status readback_rgba8(std::vector<uint8_t>& out_rgba8,
                                        uint32_t& out_width,
                                        uint32_t& out_height);
    [[nodiscard]] Status dump_ppm(const std::filesystem::path& out_path);
    [[nodiscard]] Status dump_png(const std::filesystem::path& out_path);
    [[nodiscard]] std::string_view active_backend_name() const noexcept {
        return sw_rhi_.is_initialized() ? "software" : "none";
    }
    [[nodiscard]] rhi::HardwareFeatureReport hardware_feature_report() const;

    // Rank 10 Integrated CPU/GPU Frame Debugger & Memory Visualization (opt-in, zero overhead when idle)
    void request_frame_debug_capture(const core::FrameDebugCaptureOptions& opts = {});
    [[nodiscard]] Result<core::FrameDebugCapture> capture_frame_debug(
        const core::FrameDebugCaptureOptions& opts = {},
        float raw_dt = 1.0f / 60.0f);
    [[nodiscard]] core::MemoryDebugSnapshot capture_memory_snapshot(std::string_view label = {}) const;

    // Rank 9 Shader Compilation & Pipeline Prewarm / Hitch Telemetry (CPU-only parity)
    [[nodiscard]] Status prewarm_scene_pipelines(bool wait_for_completion = true, uint32_t timeout_ms = 0u);
    bool wait_for_prewarm(uint32_t timeout_ms = 0u);
    [[nodiscard]] rhi::PipelineHitchStats pipeline_hitch_stats() const;
    void set_hitch_threshold_ms(double threshold_ms) noexcept;

    void request_quit() noexcept { quit_requested_ = true; }
    [[nodiscard]] bool quit_requested() const noexcept { return quit_requested_; }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool has_scene() const noexcept { return sim_.has_scene(); }

    [[nodiscard]] const RuntimeConfig& config() const noexcept { return config_; }
    [[nodiscard]] SimulationClock& clock() noexcept { return sim_.clock(); }
    [[nodiscard]] const SimulationClock& clock() const noexcept { return sim_.clock(); }
    [[nodiscard]] FixedStepInputBuffer& input_buffer() noexcept { return sim_.input_buffer(); }
    [[nodiscard]] const FixedStepInputBuffer& input_buffer() const noexcept { return sim_.input_buffer(); }
    [[nodiscard]] platform::InputSystem& input() noexcept { return sim_.input(); }
    [[nodiscard]] const platform::InputSystem& input() const noexcept { return sim_.input(); }
    [[nodiscard]] assets::AssetRegistry& assets() noexcept { return sim_.assets(); }
    [[nodiscard]] const assets::AssetRegistry& assets() const noexcept { return sim_.assets(); }
    [[nodiscard]] ecs::World& world() noexcept { return sim_.world(); }
    [[nodiscard]] const ecs::World& world() const noexcept { return sim_.world(); }
    [[nodiscard]] physics::PhysicsWorld& physics() noexcept { return sim_.physics(); }
    [[nodiscard]] const physics::PhysicsWorld& physics() const noexcept { return sim_.physics(); }
    [[nodiscard]] particles::ParticleSystemCpu& particles() noexcept { return sim_.particles(); }
    [[nodiscard]] const particles::ParticleSystemCpu& particles() const noexcept { return sim_.particles(); }
    [[nodiscard]] rhi::SoftwareRhiBackend& software_backend() noexcept { return sw_rhi_; }
    [[nodiscard]] const rhi::SoftwareRhiBackend& software_backend() const noexcept { return sw_rhi_; }

    void trigger_particle_burst(ecs::Entity entity, uint32_t count) {
        sim_.trigger_particle_burst(entity, count);
    }

    [[nodiscard]] Result<animation::CompiledAnimGraph> compile_and_bind_anim_graph(
        ecs::Entity entity,
        const animation::AnimGraph& graph) {
        return sim_.compile_and_bind_anim_graph(entity, graph);
    }

    [[nodiscard]] Status load_sequence(const std::filesystem::path& seq_path,
                                       std::string source_uri = {}) {
        return sim_.load_sequence(seq_path, std::move(source_uri));
    }
    [[nodiscard]] Status load_sequence_document(const scene::SequenceDocument& doc,
                                                std::string source_uri = {}) {
        return sim_.load_sequence_document(doc, std::move(source_uri));
    }
    [[nodiscard]] Status play_sequence(bool restart_from_zero = true) {
        return sim_.play_sequence(restart_from_zero);
    }
    void pause_sequence() noexcept { sim_.pause_sequence(); }
    void resume_sequence() noexcept { sim_.resume_sequence(); }
    void stop_sequence() noexcept { sim_.stop_sequence(); }
    [[nodiscard]] Status seek_sequence(float time_sec, bool fire_cues = false) {
        return sim_.seek_sequence(time_sec, fire_cues);
    }
    void set_suppress_sequence_subtitles(bool suppress) noexcept {
        sim_.set_suppress_sequence_subtitles(suppress);
    }
    void set_sequence_event_callback(std::function<void(const scene::EventCueKey&)> cb) noexcept {
        sim_.set_sequence_event_callback(std::move(cb));
    }
    [[nodiscard]] SequencePlayer& sequence_player() noexcept { return sim_.sequence_player(); }
    [[nodiscard]] const SequencePlayer& sequence_player() const noexcept { return sim_.sequence_player(); }

    [[nodiscard]] Result<plugin::LoadedPluginInfo> load_plugin(const std::filesystem::path& library_path) {
        return sim_.load_plugin(library_path);
    }
    [[nodiscard]] Status unload_plugin(std::string_view plugin_name) {
        return sim_.unload_plugin(plugin_name);
    }
    [[nodiscard]] Result<plugin::LoadedPluginInfo> reload_plugin(
        std::string_view plugin_name,
        const std::filesystem::path& new_library_path = {}) {
        return sim_.reload_plugin(plugin_name, new_library_path);
    }
    [[nodiscard]] plugin::PluginManager& plugin_manager() noexcept { return sim_.plugin_manager(); }
    [[nodiscard]] const plugin::PluginManager& plugin_manager() const noexcept { return sim_.plugin_manager(); }

    [[nodiscard]] animation::AnimationSystemCpu* animation() noexcept { return sim_.animation(); }
    [[nodiscard]] const animation::AnimationSystemCpu* animation() const noexcept { return sim_.animation(); }
    [[nodiscard]] ai::AiSystem* ai() noexcept { return sim_.ai(); }
    [[nodiscard]] const ai::AiSystem* ai() const noexcept { return sim_.ai(); }
    void set_crowd_manager(nav::CrowdManager* crowd) noexcept { sim_.set_crowd_manager(crowd); }
    [[nodiscard]] nav::CrowdManager* crowd_manager() noexcept { return sim_.crowd_manager(); }
    [[nodiscard]] audio::AudioSystem* audio() noexcept { return sim_.audio(); }
    [[nodiscard]] const audio::AudioSystem* audio() const noexcept { return sim_.audio(); }
    [[nodiscard]] scripting::ScriptSystem* scripts() noexcept { return sim_.scripts(); }
    [[nodiscard]] const scripting::ScriptSystem* scripts() const noexcept { return sim_.scripts(); }
    [[nodiscard]] scripting::ScriptSystem& ensure_scripts() { return sim_.ensure_scripts(); }
    [[nodiscard]] ui::UiContext* ui_context() noexcept { return sim_.ui_context(); }
    [[nodiscard]] const ui::UiContext* ui_context() const noexcept { return sim_.ui_context(); }
    [[nodiscard]] ui::UiContext& ui() noexcept { return sim_.ui(); }
    [[nodiscard]] const ui::UiContext& ui() const noexcept { return sim_.ui(); }
    [[nodiscard]] core::JobSystem* job_system() noexcept { return sim_.job_system(); }

    [[nodiscard]] scene::SceneDocument& scene_doc() noexcept { return sim_.scene_doc(); }
    [[nodiscard]] const scene::SceneDocument& scene_doc() const noexcept { return sim_.scene_doc(); }
    [[nodiscard]] scene::EntityMap& entity_map() noexcept { return sim_.entity_map(); }
    [[nodiscard]] const scene::EntityMap& entity_map() const noexcept { return sim_.entity_map(); }
    [[nodiscard]] const std::filesystem::path& scene_path() const noexcept { return sim_.scene_path(); }
    [[nodiscard]] const std::filesystem::path& scene_base_dir() const noexcept { return sim_.scene_base_dir(); }
    [[nodiscard]] const CpuFrameStats& last_frame_stats() const noexcept { return last_stats_; }
    // Frames actually drawn, which can be fewer than step_frame() calls: software_render_interval
    // skips rasterization, and last_frame_stats() then repeats the previous frame's values.
    [[nodiscard]] uint64_t rendered_frame_count() const noexcept { return rendered_frames_; }
    // Draws in the last rendered frame, shadow passes included.
    [[nodiscard]] uint32_t rendered_draw_calls() const noexcept { return rendered_draw_calls_; }

private:
    struct PendingSceneTransition {
        bool active = false;
        bool has_doc = false;
        SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld;
        scene::ReconcileOptions reconcile_opts{};
        std::filesystem::path scene_path;
        std::filesystem::path base_dir;
        scene::SceneDocument doc{};
    };

    [[nodiscard]] Result<CpuFrameStats> step_frame_impl(float raw_dt, std::optional<uint32_t> max_ticks);
    [[nodiscard]] Status ensure_sw_rendered();

    RuntimeConfig config_{};
    RuntimeHooks hooks_{};
    SimulationSession sim_{};
    rhi::SoftwareRhiBackend sw_rhi_{};
    PendingSceneTransition pending_transition_{};
    CpuFrameStats last_stats_{};
    rhi::FrameHitchTracker cpu_hitch_tracker_{};
    core::FrameDebugCaptureOptions pending_frame_debug_opts_{};
    bool frame_debug_capture_requested_ = false;
    uint64_t frames_stepped_ = 0ULL;
    uint64_t rendered_frames_ = 0ULL;
    uint32_t rendered_draw_calls_ = 0u;
    bool sw_frame_dirty_ = true;
    bool quit_requested_ = false;
    bool initialized_ = false;
};

} // namespace stratum::runtime

#else

#include "stratum/animation/animation_system.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/platform/window.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/rhi/shader_inspector.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/ui/ui_renderer.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace stratum::runtime {

class EngineRuntime;

struct RuntimeConfig {
    rhi::RhiBackendKind backend = rhi::RhiBackendKind::Auto;
    bool headless = true;
    bool enable_renderer = true;
    uint32_t width = 1280;
    uint32_t height = 720;
    std::string title;
    bool resizable = true;
    bool enable_validation = false;
    bool require_validation = false;
    bool enable_sync_validation = false;
    bool enable_best_practices = false;
    bool enable_gpu_assisted = false;
    std::vector<std::string> allowed_validation_vuids;
    rhi::VkDeviceSelection device_selection{};
    bool enable_hdr_swapchain = false;
    bool nextgen = false;
    bool enable_ddgi = false;
    bool enable_virtual_geometry = false;
    bool prefer_mesh_shaders = true;
    bool enable_virtual_texturing = false;
    bool enable_ray_tracing = false;
    bool rt_shadows = true;
    bool rt_reflections = true;
    bool rt_gi = true;
    bool enable_upscaling = false;
    render::UpscalerBackend upscaler_backend = render::UpscalerBackend::Auto;
    render::UpscalerQuality upscaler_quality = render::UpscalerQuality::Quality;
    float upscaler_sharpness = 0.35f;
    bool upscaler_bilinear_only = false;
    uint32_t upscaler_circuit_breaker_threshold = 1u;
    bool enable_cloth_hair = false;
    bool enable_atmosphere = false;
    bool enable_volumetric_clouds = false;
    bool enable_pbr_maps = true;
    std::filesystem::path pipeline_cache_dir;
    bool enable_pipeline_cache = true;
    bool enable_async_pipeline_prewarm = true;
    bool wait_prewarm_on_scene_load = true;
    double hitch_threshold_ms = 33.33;
    uint64_t streaming_upload_budget_bytes_per_frame = 0ULL;
    uint32_t shadow_map_size = 2048;
    float exposure = 1.0f;
    uint32_t software_render_interval = 1u;

    bool enable_audio = false;
    bool headless_audio = false;
    bool enable_animation = true;
    bool enable_ai = true;
    bool enable_scripts = true;
    bool enable_job_system = false;
    bool enable_ui = true;
    bool enable_particles = true;
    bool auto_step_character_controllers = true;
    bool auto_step_crowd = false;

    bool start_paused = false;
    bool defer_input_begin_frame = false;
    bool quit_on_escape = true;
    uint32_t max_frames = 0;

    SimulationClockConfig clock{};
    float input_buffer_window_sec = 0.0f;
    uint64_t rng_seed = 0ULL;

    std::filesystem::path scene_path;
    std::vector<std::filesystem::path> plugin_paths;
};

struct RuntimeHooks {
    // Runs once per rendered frame after polling platform events and before latching the input buffer.
    std::function<void(EngineRuntime&, float raw_dt)> on_frame_input;
    // Runs right before EACH individual fixed simulation substep with that tick's exact 1-based index
    // (after `input().begin_frame()`, before latching per-tick inputs into `FixedStepInputBuffer`
    // and prior to scripts/physics/gameplay). Automatically skipped during active replay playback.
    std::function<void(EngineRuntime&, uint64_t tick, float fixed_dt)> on_before_fixed_tick;
    // Runs on every fixed simulation substep after scripts and before physics integration.
    std::function<void(EngineRuntime&, float fixed_dt)> on_fixed_update;
    // Runs on every fixed simulation substep immediately after physics sync_to_ecs().
    std::function<void(EngineRuntime&, float fixed_dt)> on_post_physics;
    // Runs at the end of every fixed simulation substep after replay checkpoint recording/verification
    // (outside physics stepping; safe for deterministic level transitions across multi-substep frames).
    std::function<Status(EngineRuntime&, uint64_t tick)> on_after_fixed_tick;
    // Runs once per rendered frame after fixed substeps and before transform propagation & rendering.
    std::function<void(EngineRuntime&, float raw_dt, float alpha)> on_variable_update;
    // Runs after a scene has been loaded and its subsystems bound.
    std::function<void(EngineRuntime&)> on_scene_loaded;
    // Runs right before an active scene is unloaded or runtime shuts down.
    std::function<void(EngineRuntime&)> on_scene_unloading;
};

// Unified deterministic application runtime shared across CLI (`stratum run`),
// `orbital_foundry`, `stratum init` projects, standalone games, and `EditorApp`.
// Delegates all deterministic simulation state and fixed-step execution directly to
// the canonical pure-CPU `SimulationSession` core, composing GPU rendering, windowing,
// and GPU skinning/UI overlays on top.
class EngineRuntime {
public:
    EngineRuntime();
    ~EngineRuntime();

    EngineRuntime(const EngineRuntime&) = delete;
    EngineRuntime& operator=(const EngineRuntime&) = delete;

    [[nodiscard]] Status init(const RuntimeConfig& config, RuntimeHooks hooks = {});
    void shutdown() noexcept;

    void set_hooks(RuntimeHooks hooks) noexcept { hooks_ = std::move(hooks); }
    void set_before_fixed_tick_callback(
        std::function<void(EngineRuntime&, uint64_t tick, float fixed_dt)> cb) noexcept {
        hooks_.on_before_fixed_tick = std::move(cb);
    }

    // Hard fixed-tick ceiling / budget controls forwarded to `SimulationClock`.
    void set_target_tick(uint64_t target_tick) noexcept { sim_.set_target_tick(target_tick); }
    void clear_target_tick() noexcept { sim_.clear_target_tick(); }
    [[nodiscard]] std::optional<uint64_t> target_tick() const noexcept { return sim_.target_tick(); }
    [[nodiscard]] bool target_tick_reached() const noexcept { return sim_.target_tick_reached(); }
    void set_tick_budget(uint64_t additional_ticks) noexcept { sim_.set_tick_budget(additional_ticks); }
    [[nodiscard]] std::optional<uint64_t> remaining_tick_budget() const noexcept {
        return sim_.remaining_tick_budget();
    }

    [[nodiscard]] SimulationSession& sim_session() noexcept { return sim_; }
    [[nodiscard]] const SimulationSession& sim_session() const noexcept { return sim_; }
    [[nodiscard]] ecs::SystemScheduler& scheduler() noexcept { return sim_.scheduler(); }
    [[nodiscard]] const ecs::SystemScheduler& scheduler() const noexcept { return sim_.scheduler(); }
    [[nodiscard]] Status add_custom_system(ecs::SystemDesc desc) {
        return sim_.add_custom_system(std::move(desc));
    }
    bool remove_custom_system(std::string_view name) { return sim_.remove_custom_system(name); }
    void clear_custom_systems() { sim_.clear_custom_systems(); }
    [[nodiscard]] bool has_custom_system(std::string_view name) const noexcept {
        return sim_.has_custom_system(name);
    }
    [[nodiscard]] size_t custom_system_count() const noexcept { return sim_.custom_system_count(); }
    [[nodiscard]] ecs::SystemScheduleReport schedule_report() const { return sim_.schedule_report(); }

    void set_replay_recorder(ReplayRecorder* recorder) noexcept { sim_.set_replay_recorder(recorder); }
    [[nodiscard]] ReplayRecorder* replay_recorder() noexcept { return sim_.replay_recorder(); }
    void set_replay_player(ReplayPlayer* player) noexcept { sim_.set_replay_player(player); }
    [[nodiscard]] ReplayPlayer* replay_player() noexcept { return sim_.replay_player(); }

    // Canonical active scene hash and comprehensive deterministic simulation state hash context.
    [[nodiscard]] uint64_t active_scene_hash() const noexcept { return sim_.active_scene_hash(); }
    [[nodiscard]] SimulationStateHashContext simulation_state_hash_context() const noexcept {
        return sim_.simulation_state_hash_context();
    }
    [[nodiscard]] uint64_t compute_simulation_state_hash() const noexcept {
        return sim_.compute_simulation_state_hash();
    }

    // Strict Rank 5 deterministic replay recording & validated playback lifecycle.
    [[nodiscard]] Status start_replay_recording(ReplayRecorder* recorder,
                                                uint32_t checkpoint_interval = 1u);
    [[nodiscard]] Status start_replay_playback(ReplayPlayer* player,
                                               std::optional<uint64_t> expected_scene_hash = std::nullopt,
                                               std::optional<uint64_t> expected_seed = std::nullopt);
    [[nodiscard]] Status verify_active_replay_complete(bool allow_empty_checkpoints = false);

    // P2 Rank 19: Zero-Overhead Opt-In AI-Assisted Gameplay Debugger
    [[nodiscard]] GameplayDebugger& gameplay_debugger() noexcept { return sim_.gameplay_debugger(); }
    [[nodiscard]] const GameplayDebugger& gameplay_debugger() const noexcept { return sim_.gameplay_debugger(); }
    [[nodiscard]] Status configure_gameplay_debugger(const GameplayDebuggerConfig& cfg) {
        return sim_.configure_gameplay_debugger(cfg);
    }
    void set_gameplay_debugger_enabled(bool enabled) noexcept {
        sim_.set_gameplay_debugger_enabled(enabled);
    }
    [[nodiscard]] bool is_gameplay_debugger_enabled() const noexcept {
        return sim_.is_gameplay_debugger_enabled();
    }
    uint64_t record_gameplay_event(GameplayEventCategory category,
                                   ecs::Entity entity,
                                   std::string_view state_tag,
                                   std::string_view detail = {},
                                   float value_f32 = 0.0f,
                                   ecs::Entity peer = ecs::Entity::null(),
                                   std::optional<Vec3> local_pos_override = std::nullopt) {
        return sim_.record_gameplay_event(category, entity, state_tag, detail, value_f32, peer, local_pos_override);
    }
    uint64_t record_gameplay_event_named(GameplayEventCategory category,
                                         std::string_view entity_name,
                                         std::string_view state_tag,
                                         std::string_view detail = {},
                                         float value_f32 = 0.0f,
                                         std::string_view peer_name = {},
                                         WorldCoord3 world_pos = {}) {
        return sim_.record_gameplay_event_named(category, entity_name, state_tag, detail, value_f32, peer_name, world_pos);
    }
    [[nodiscard]] GameplayTrace export_gameplay_trace() const {
        return sim_.export_gameplay_trace();
    }

    // Two-phase transactional scene loading (Stage meshes/textures/skeletons/audio/scripts
    // before mutating active state; rollback cleanly with zero leaks on any error).
    [[nodiscard]] Status load_scene_transactional(
        const std::filesystem::path& scene_path,
        SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld,
        const scene::ReconcileOptions& reconcile_opts = {});

    [[nodiscard]] Status load_scene_document_transactional(
        const scene::SceneDocument& doc,
        const std::filesystem::path& base_dir = {},
        SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld,
        const scene::ReconcileOptions& reconcile_opts = {});

    // Transactionally reloads the active `scene_path()` from disk (preserving surviving
    // entity handles, hierarchies, and script VM variables in `ReconcileInPlace` mode).
    [[nodiscard]] Status reload_scene_transactional(
        SceneTransitionMode mode = SceneTransitionMode::ReconcileInPlace,
        const scene::ReconcileOptions& reconcile_opts = {});

    // Loads and activates a scene immediately (transactional ReplaceWorld).
    [[nodiscard]] Status load_scene(const std::filesystem::path& scene_path);
    [[nodiscard]] Status load_scene_document(const scene::SceneDocument& doc,
                                             const std::filesystem::path& base_dir = {});

    // Rank 18 World Partitioning & Asynchronous Streaming integration.
    [[nodiscard]] Status load_world_partition(const std::filesystem::path& manifest_path,
                                              const WorldStreamerConfig& config = {});
    [[nodiscard]] Status attach_world_partition(const std::filesystem::path& manifest_path,
                                                const WorldStreamerConfig& config = {});
    [[nodiscard]] Status attach_world_partition(const scene::WorldPartitionManifest& manifest,
                                                const std::filesystem::path& base_dir,
                                                const WorldStreamerConfig& config = {});
    void detach_world_partition() noexcept;
    [[nodiscard]] WorldStreamer* world_streamer() noexcept { return sim_.world_streamer(); }
    [[nodiscard]] const WorldStreamer* world_streamer() const noexcept { return sim_.world_streamer(); }

    // P2 Rank 16 Large-World Coordinates & Atomic Floating-Origin Rebasing (auto-syncs Renderer prev transforms)
    [[nodiscard]] Status set_world_origin_config(const WorldOriginConfig& cfg) {
        return sim_.set_world_origin_config(cfg);
    }
    [[nodiscard]] const WorldOriginConfig& world_origin_config() const noexcept {
        return sim_.world_origin_config();
    }
    [[nodiscard]] const WorldOriginState& world_origin() const noexcept { return sim_.world_origin(); }
    [[nodiscard]] Result<WorldOriginRebaseEvent> rebase_world_origin(WorldCoord3 new_origin_world_m) {
        return sim_.rebase_world_origin(new_origin_world_m);
    }
    [[nodiscard]] Result<bool> maybe_rebase_world_origin(Vec3 focus_local,
                                                         WorldOriginRebaseEvent* out_event = nullptr) {
        return sim_.maybe_rebase_world_origin(focus_local, out_event);
    }
    void set_navmesh(nav::NavMesh* navmesh) noexcept { sim_.set_navmesh(navmesh); }
    [[nodiscard]] nav::NavMesh* navmesh() noexcept { return sim_.navmesh(); }
    void set_nav_obstacle_manager(nav::NavObstacleManager* mgr) noexcept { sim_.set_nav_obstacle_manager(mgr); }
    [[nodiscard]] nav::NavObstacleManager* nav_obstacle_manager() noexcept { return sim_.nav_obstacle_manager(); }
    [[nodiscard]] world::DestructionSystem& destruction() noexcept { return sim_.destruction(); }
    [[nodiscard]] const world::DestructionSystem& destruction() const noexcept { return sim_.destruction(); }
    [[nodiscard]] world::EnvironmentInteractionSystem& environment_interaction() noexcept {
        return sim_.environment_interaction();
    }
    [[nodiscard]] const world::EnvironmentInteractionSystem& environment_interaction() const noexcept {
        return sim_.environment_interaction();
    }
    [[nodiscard]] Result<world::DestructionImpactResult> apply_destruction_impact(
        ecs::Entity entity,
        Vec3 hit_world_pos,
        float radius_m,
        float damage,
        float blast_impulse) {
        return sim_.apply_destruction_impact(entity, hit_world_pos, radius_m, damage, blast_impulse);
    }

    // Rank 19 Save-Game Serialization (.stsave / .stsave.json) with Rank 3 Transactional Restoration.
    void set_rng_seed(uint64_t seed) noexcept { sim_.set_rng_seed(seed); }
    [[nodiscard]] uint64_t rng_seed() const noexcept { return sim_.rng_seed(); }
    void reset_simulation_for_play() noexcept { sim_.reset_simulation_for_play(); }

    [[nodiscard]] Result<scene::SaveGameData> capture_save_data(
        const scene::SaveCustomBag& custom_bag = {}) const;

    [[nodiscard]] Result<scene::SaveRestoreResult> apply_save_data(
        const scene::SaveGameData& save,
        scene::SaveCustomBag* out_custom_bag = nullptr);

    [[nodiscard]] Result<scene::SaveWriteResult> save_to_slot(
        const std::filesystem::path& path,
        const scene::SaveCustomBag& custom_bag = {},
        scene::SaveFormat format = scene::SaveFormat::Binary,
        bool rotate_backup = true) const;

    [[nodiscard]] Result<scene::SaveRestoreResult> load_from_slot(
        const std::filesystem::path& path,
        scene::SaveCustomBag* out_custom_bag = nullptr,
        const scene::SaveMigrationRegistry* migrators = nullptr,
        std::optional<scene::SaveFormat> format_hint = std::nullopt);

    [[nodiscard]] Result<scene::SaveFallbackLoadResult> load_from_slot_with_fallback(
        const std::filesystem::path& path,
        scene::SaveCustomBag* out_custom_bag = nullptr,
        const scene::SaveMigrationRegistry* migrators = nullptr,
        std::optional<scene::SaveFormat> format_hint = std::nullopt);

    // Schedules a deferred transactional scene transition committed cleanly at the start
    // of the next frame (never mid-substep).
    void request_scene_transition(std::filesystem::path next_scene_path,
                                  SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld,
                                  const scene::ReconcileOptions& reconcile_opts = {});
    void request_scene_transition(scene::SceneDocument next_doc,
                                  std::filesystem::path base_dir = {},
                                  SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld,
                                  const scene::ReconcileOptions& reconcile_opts = {});
    [[nodiscard]] bool has_pending_scene_transition() const noexcept {
        return pending_transition_.active;
    }

    // Executes one complete deterministic runtime frame (transition -> input ->
    // SimulationSession fixed/variable steps -> render).
    [[nodiscard]] Result<render::FrameStats> step_frame(float raw_dt);

    // Executes one deterministic runtime frame while capping fixed substeps in this call
    // to at most `max_ticks` (also bounded by `clock().max_substeps()` and `target_tick()`).
    [[nodiscard]] Result<render::FrameStats> step_frame_with_budget(float raw_dt, uint32_t max_ticks);

    // Executes the main frame loop until `max_frames`, `target_tick()`, window close, or quit request.
    [[nodiscard]] Status run();

    [[nodiscard]] Status flush_and_readback_stats(render::FrameStats& out_stats);
    [[nodiscard]] Status readback_rgba8(std::vector<uint8_t>& out_rgba8,
                                        uint32_t& out_width,
                                        uint32_t& out_height);
    [[nodiscard]] Status dump_ppm(const std::filesystem::path& out_path);
    [[nodiscard]] Status dump_png(const std::filesystem::path& out_path);
    [[nodiscard]] std::string_view active_backend_name() const noexcept;
    [[nodiscard]] rhi::HardwareFeatureReport hardware_feature_report() const;

    // Rank 10 Integrated CPU/GPU Frame Debugger & Memory Visualization (opt-in, zero overhead when idle)
    void request_frame_debug_capture(const core::FrameDebugCaptureOptions& opts = {});
    [[nodiscard]] Result<core::FrameDebugCapture> capture_frame_debug(
        const core::FrameDebugCaptureOptions& opts = {},
        float raw_dt = 1.0f / 60.0f);
    [[nodiscard]] core::MemoryDebugSnapshot capture_memory_snapshot(std::string_view label = {}) const;

    // Rank 9 Shader Compilation & Pipeline Prewarm / Hitch Telemetry (CPU-only parity)
    [[nodiscard]] Status prewarm_scene_pipelines(bool wait_for_completion = true, uint32_t timeout_ms = 0u);
    bool wait_for_prewarm(uint32_t timeout_ms = 0u);
    [[nodiscard]] rhi::PipelineHitchStats pipeline_hitch_stats() const;
    void set_hitch_threshold_ms(double threshold_ms) noexcept;

    void request_quit() noexcept { quit_requested_ = true; }
    [[nodiscard]] bool quit_requested() const noexcept { return quit_requested_; }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool has_scene() const noexcept { return sim_.has_scene(); }

    [[nodiscard]] const RuntimeConfig& config() const noexcept { return config_; }
    [[nodiscard]] SimulationClock& clock() noexcept { return sim_.clock(); }
    [[nodiscard]] const SimulationClock& clock() const noexcept { return sim_.clock(); }
    [[nodiscard]] FixedStepInputBuffer& input_buffer() noexcept { return sim_.input_buffer(); }
    [[nodiscard]] const FixedStepInputBuffer& input_buffer() const noexcept { return sim_.input_buffer(); }

    [[nodiscard]] platform::PlatformWindow& window() noexcept { return window_; }
    [[nodiscard]] const platform::PlatformWindow& window() const noexcept { return window_; }
    [[nodiscard]] platform::InputSystem& input() noexcept { return sim_.input(); }
    [[nodiscard]] const platform::InputSystem& input() const noexcept { return sim_.input(); }
    [[nodiscard]] assets::AssetRegistry& assets() noexcept { return sim_.assets(); }
    [[nodiscard]] const assets::AssetRegistry& assets() const noexcept { return sim_.assets(); }
    [[nodiscard]] ecs::World& world() noexcept { return sim_.world(); }
    [[nodiscard]] const ecs::World& world() const noexcept { return sim_.world(); }
    [[nodiscard]] physics::PhysicsWorld& physics() noexcept { return sim_.physics(); }
    [[nodiscard]] const physics::PhysicsWorld& physics() const noexcept { return sim_.physics(); }
    [[nodiscard]] render::Renderer& renderer() noexcept { return renderer_; }
    [[nodiscard]] const render::Renderer& renderer() const noexcept { return renderer_; }
    [[nodiscard]] particles::ParticleSystemCpu& particles() noexcept { return sim_.particles(); }
    [[nodiscard]] const particles::ParticleSystemCpu& particles() const noexcept { return sim_.particles(); }

    void trigger_particle_burst(ecs::Entity entity, uint32_t count) {
        sim_.trigger_particle_burst(entity, count);
    }

    // Rank 20 / Rank 11 P2 Visual Material Graph live compilation, shader debug & safe fallback
    struct MaterialLiveCompileResult {
        bool ok = false;
        bool used_fallback = false;
        bool cache_hit = false;
        uint64_t material_id = 0u;
        scene::CompiledMaterialGraph compiled{};
        std::vector<scene::MaterialCompileDiagnostic> diagnostics;
        rhi::ShaderComplexityStats complexity{};
        std::vector<uint32_t> spv_words;
        std::string raw_compiler_output;
        Error error{};
    };

    [[nodiscard]] Result<scene::CompiledMaterialGraph> compile_and_register_material_graph(
        const scene::MaterialGraph& graph,
        std::string_view debug_name = "live_material.frag");

    [[nodiscard]] MaterialLiveCompileResult compile_and_register_material_graph_detailed(
        const scene::MaterialGraph& graph,
        const scene::MaterialCompileOptions& opts = {},
        std::string_view debug_name = "live_material.frag",
        bool fallback_on_error = true,
        uint64_t fallback_material_id = 0u);

    // Rank 9 Non-blocking background .stmat compilation & scene pipeline prewarm
    [[nodiscard]] Result<uint64_t> compile_and_register_material_graph_async(
        const scene::MaterialGraph& graph,
        const scene::MaterialCompileOptions& opts = {},
        std::string_view debug_name = "live_material.frag",
        uint64_t override_material_id = 0u,
        rhi::PrewarmPriority priority = rhi::PrewarmPriority::High);

    [[nodiscard]] Result<uint64_t> register_lazy_material_graph(
        const scene::MaterialGraph& graph,
        const scene::MaterialCompileOptions& opts = {},
        std::string_view debug_name = "lazy_material.frag",
        uint64_t override_material_id = 0u);

    // Rank 21 Visual Animation Graph live compilation & hot-reload
    [[nodiscard]] Result<animation::CompiledAnimGraph> compile_and_bind_anim_graph(
        ecs::Entity entity,
        const animation::AnimGraph& graph) {
        return sim_.compile_and_bind_anim_graph(entity, graph);
    }

    // Rank 24 Cinematic Timeline & Sequencing (.stseq)
    [[nodiscard]] Status load_sequence(const std::filesystem::path& seq_path,
                                       std::string source_uri = {});
    [[nodiscard]] Status load_sequence_document(const scene::SequenceDocument& doc,
                                                std::string source_uri = {});
    [[nodiscard]] Status play_sequence(bool restart_from_zero = true);
    void pause_sequence() noexcept { sim_.pause_sequence(); }
    void resume_sequence() noexcept { sim_.resume_sequence(); }
    void stop_sequence() noexcept { sim_.stop_sequence(); }
    [[nodiscard]] Status seek_sequence(float time_sec, bool fire_cues = false);
    void set_suppress_sequence_subtitles(bool suppress) noexcept {
        sim_.set_suppress_sequence_subtitles(suppress);
    }
    void set_sequence_event_callback(std::function<void(const scene::EventCueKey&)> cb) noexcept {
        sim_.set_sequence_event_callback(std::move(cb));
    }
    [[nodiscard]] SequencePlayer& sequence_player() noexcept { return sim_.sequence_player(); }
    [[nodiscard]] const SequencePlayer& sequence_player() const noexcept { return sim_.sequence_player(); }

    // Rank 25 Plugin & Extension SDK
    [[nodiscard]] Result<plugin::LoadedPluginInfo> load_plugin(const std::filesystem::path& library_path) {
        return sim_.load_plugin(library_path);
    }
    [[nodiscard]] Status unload_plugin(std::string_view plugin_name) {
        return sim_.unload_plugin(plugin_name);
    }
    [[nodiscard]] Result<plugin::LoadedPluginInfo> reload_plugin(
        std::string_view plugin_name,
        const std::filesystem::path& new_library_path = {}) {
        return sim_.reload_plugin(plugin_name, new_library_path);
    }
    [[nodiscard]] plugin::PluginManager& plugin_manager() noexcept { return sim_.plugin_manager(); }
    [[nodiscard]] const plugin::PluginManager& plugin_manager() const noexcept { return sim_.plugin_manager(); }

    [[nodiscard]] animation::AnimationSystem* animation() noexcept {
        return static_cast<animation::AnimationSystem*>(sim_.animation());
    }
    [[nodiscard]] const animation::AnimationSystem* animation() const noexcept {
        return static_cast<const animation::AnimationSystem*>(sim_.animation());
    }
    [[nodiscard]] ai::AiSystem* ai() noexcept { return sim_.ai(); }
    [[nodiscard]] const ai::AiSystem* ai() const noexcept { return sim_.ai(); }
    void set_crowd_manager(nav::CrowdManager* crowd) noexcept { sim_.set_crowd_manager(crowd); }
    [[nodiscard]] nav::CrowdManager* crowd_manager() noexcept { return sim_.crowd_manager(); }
    [[nodiscard]] audio::AudioSystem* audio() noexcept { return sim_.audio(); }
    [[nodiscard]] const audio::AudioSystem* audio() const noexcept { return sim_.audio(); }
    [[nodiscard]] scripting::ScriptSystem* scripts() noexcept { return sim_.scripts(); }
    [[nodiscard]] const scripting::ScriptSystem* scripts() const noexcept { return sim_.scripts(); }
    [[nodiscard]] scripting::ScriptSystem& ensure_scripts() { return sim_.ensure_scripts(); }
    [[nodiscard]] ui::UiContext* ui_context() noexcept { return sim_.ui_context(); }
    [[nodiscard]] const ui::UiContext* ui_context() const noexcept { return sim_.ui_context(); }
    [[nodiscard]] ui::UiContext& ui() noexcept { return sim_.ui(); }
    [[nodiscard]] const ui::UiContext& ui() const noexcept { return sim_.ui(); }
    [[nodiscard]] ui::UiRenderer* ui_renderer() noexcept { return ui_renderer_.get(); }
    [[nodiscard]] core::JobSystem* job_system() noexcept { return sim_.job_system(); }

    [[nodiscard]] scene::SceneDocument& scene_doc() noexcept { return sim_.scene_doc(); }
    [[nodiscard]] const scene::SceneDocument& scene_doc() const noexcept { return sim_.scene_doc(); }
    [[nodiscard]] scene::EntityMap& entity_map() noexcept { return sim_.entity_map(); }
    [[nodiscard]] const scene::EntityMap& entity_map() const noexcept { return sim_.entity_map(); }
    [[nodiscard]] const std::filesystem::path& scene_path() const noexcept { return sim_.scene_path(); }
    [[nodiscard]] const std::filesystem::path& scene_base_dir() const noexcept { return sim_.scene_base_dir(); }
    [[nodiscard]] const render::FrameStats& last_frame_stats() const noexcept { return last_stats_; }
    // Frames actually drawn, which can be fewer than step_frame() calls: software_render_interval
    // skips rasterization, and last_frame_stats() then repeats the previous frame's values.
    [[nodiscard]] uint64_t rendered_frame_count() const noexcept {
        return renderer_.is_initialized() ? renderer_.frame_index() : 0ULL;
    }
    // Draws in the last rendered frame, shadow passes included.
    [[nodiscard]] uint32_t rendered_draw_calls() const noexcept {
        if (!renderer_.is_initialized()) return 0u;
        const auto& stats = renderer_.last_frame_stats();
        return stats.main_visible_draws + stats.shadow_visible_draws;
    }

private:
    struct PendingSceneTransition {
        bool active = false;
        bool has_doc = false;
        SceneTransitionMode mode = SceneTransitionMode::ReplaceWorld;
        scene::ReconcileOptions reconcile_opts{};
        std::filesystem::path scene_path;
        std::filesystem::path base_dir;
        scene::SceneDocument doc{};
    };

    struct StagedSubsystems;

    void unload_active_scene() noexcept;
    [[nodiscard]] Result<StagedSubsystems> stage_scene_subsystems(
        const scene::SceneDocument& doc,
        const std::filesystem::path& base_dir,
        bool initialize_missing_systems);
    [[nodiscard]] Status commit_staged_subsystems(StagedSubsystems& staged,
                                                  SceneTransitionMode mode);
    [[nodiscard]] Status load_scene_document_internal(const scene::SceneDocument& doc,
                                                      const std::filesystem::path& base_dir,
                                                      const std::filesystem::path& source_path,
                                                      SceneTransitionMode mode,
                                                      const scene::ReconcileOptions& reconcile_opts);

    [[nodiscard]] Result<render::FrameStats> step_frame_impl(float raw_dt, std::optional<uint32_t> max_ticks);
    [[nodiscard]] Status ensure_sw_rendered();

    static void ui_overlay_callback(const render::OverlayRenderContext& ctx, void* user_data);

    RuntimeConfig config_{};
    RuntimeHooks hooks_{};
    SimulationSession sim_{};

    platform::PlatformWindow window_{};
    render::Renderer renderer_{};
    std::unique_ptr<ui::UiRenderer> ui_renderer_;
    uint32_t ui_overlay_handle_ = 0u;

    PendingSceneTransition pending_transition_{};
    render::FrameStats last_stats_{};
    uint64_t sw_frames_stepped_ = 0ULL;
    bool sw_frame_dirty_ = true;
    bool quit_requested_ = false;
    bool initialized_ = false;
};

} // namespace stratum::runtime

#endif // STRATUM_NO_VULKAN
