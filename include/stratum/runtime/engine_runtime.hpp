#pragma once

#include "stratum/ai/ai_system.hpp"
#include "stratum/animation/anim_graph.hpp"
#include "stratum/animation/animation_system.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/window.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/input_buffer.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/sequence_player.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/scene/sequence.hpp"
#include "stratum/scene/world_partition.hpp"
#include "stratum/scripting/script_system.hpp"
#include "stratum/ui/ui_context.hpp"
#include "stratum/ui/ui_renderer.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>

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
    bool enable_cloth_hair = false;
    bool enable_atmosphere = false;
    bool enable_volumetric_clouds = false;
    uint32_t shadow_map_size = 2048;
    float exposure = 1.0f;

    bool enable_audio = false;
    bool enable_animation = true;
    bool enable_ai = true;
    bool enable_scripts = true;
    bool enable_job_system = false;
    bool enable_ui = true;
    bool enable_particles = true;

    bool start_paused = false;
    bool defer_input_begin_frame = false;
    bool quit_on_escape = true;
    uint32_t max_frames = 0;

    SimulationClockConfig clock{};
    float input_buffer_window_sec = 0.0f;

    std::filesystem::path scene_path;
    std::vector<std::filesystem::path> plugin_paths;
};

struct RuntimeHooks {
    // Runs once per rendered frame after polling platform events and before latching the input buffer.
    std::function<void(EngineRuntime&, float raw_dt)> on_frame_input;
    // Runs on every fixed simulation substep after scripts and before physics integration.
    std::function<void(EngineRuntime&, float fixed_dt)> on_fixed_update;
    // Runs on every fixed simulation substep immediately after physics sync_to_ecs().
    std::function<void(EngineRuntime&, float fixed_dt)> on_post_physics;
    // Runs once per rendered frame after fixed substeps and before transform propagation & rendering.
    std::function<void(EngineRuntime&, float raw_dt, float alpha)> on_variable_update;
    // Runs after a scene has been loaded and its subsystems bound.
    std::function<void(EngineRuntime&)> on_scene_loaded;
    // Runs right before an active scene is unloaded or runtime shuts down.
    std::function<void(EngineRuntime&)> on_scene_unloading;
};

enum class SceneTransitionMode : uint8_t {
    ReplaceWorld = 0,
    ReconcileInPlace = 1,
};

// Unified deterministic application runtime shared across CLI (`stratum run`),
// `orbital_foundry`, `stratum init` projects, standalone games, and `EditorApp`.
class EngineRuntime {
public:
    EngineRuntime() = default;
    ~EngineRuntime();

    EngineRuntime(const EngineRuntime&) = delete;
    EngineRuntime& operator=(const EngineRuntime&) = delete;

    [[nodiscard]] Status init(const RuntimeConfig& config, RuntimeHooks hooks = {});
    void shutdown() noexcept;

    void set_hooks(RuntimeHooks hooks) noexcept { hooks_ = std::move(hooks); }

    void set_replay_recorder(ReplayRecorder* recorder) noexcept { replay_recorder_ = recorder; }
    [[nodiscard]] ReplayRecorder* replay_recorder() noexcept { return replay_recorder_; }
    void set_replay_player(ReplayPlayer* player) noexcept {
        replay_player_ = player;
        if (player != nullptr) {
            input_buffer_.clear();
        }
        replay_playback_active_ = false;
    }
    [[nodiscard]] ReplayPlayer* replay_player() noexcept { return replay_player_; }

    // Canonical active scene hash and comprehensive deterministic simulation state hash context.
    [[nodiscard]] uint64_t active_scene_hash() const noexcept { return active_scene_hash_; }
    [[nodiscard]] SimulationStateHashContext simulation_state_hash_context() const noexcept;
    [[nodiscard]] uint64_t compute_simulation_state_hash() const noexcept;

    // Strict Rank 5 deterministic replay recording & validated playback lifecycle.
    [[nodiscard]] Status start_replay_recording(ReplayRecorder* recorder,
                                                uint32_t checkpoint_interval = 1u);
    [[nodiscard]] Status start_replay_playback(ReplayPlayer* player,
                                               std::optional<uint64_t> expected_scene_hash = std::nullopt,
                                               std::optional<uint64_t> expected_seed = std::nullopt);
    [[nodiscard]] Status verify_active_replay_complete(bool allow_empty_checkpoints = false);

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
    [[nodiscard]] WorldStreamer* world_streamer() noexcept { return streamer_.get(); }
    [[nodiscard]] const WorldStreamer* world_streamer() const noexcept { return streamer_.get(); }

    // Rank 19 Save-Game Serialization (.stsave / .stsave.json) with Rank 3 Transactional Restoration.
    void set_rng_seed(uint64_t seed) noexcept { rng_seed_ = seed; }
    [[nodiscard]] uint64_t rng_seed() const noexcept { return rng_seed_; }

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

    // Executes one complete deterministic runtime frame (transition -> input -> fixed steps ->
    // variable update -> render).
    [[nodiscard]] Result<render::FrameStats> step_frame(float raw_dt);

    // Executes the main frame loop until `max_frames`, window close, or quit request.
    [[nodiscard]] Status run();

    [[nodiscard]] Status flush_and_readback_stats(render::FrameStats& out_stats);
    [[nodiscard]] Status dump_ppm(const std::filesystem::path& out_path);

    void request_quit() noexcept { quit_requested_ = true; }
    [[nodiscard]] bool quit_requested() const noexcept { return quit_requested_; }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool has_scene() const noexcept { return has_scene_; }

    [[nodiscard]] const RuntimeConfig& config() const noexcept { return config_; }
    [[nodiscard]] SimulationClock& clock() noexcept { return clock_; }
    [[nodiscard]] const SimulationClock& clock() const noexcept { return clock_; }
    [[nodiscard]] FixedStepInputBuffer& input_buffer() noexcept { return input_buffer_; }
    [[nodiscard]] const FixedStepInputBuffer& input_buffer() const noexcept { return input_buffer_; }

    [[nodiscard]] platform::PlatformWindow& window() noexcept { return window_; }
    [[nodiscard]] const platform::PlatformWindow& window() const noexcept { return window_; }
    [[nodiscard]] platform::InputSystem& input() noexcept { return input_; }
    [[nodiscard]] const platform::InputSystem& input() const noexcept { return input_; }
    [[nodiscard]] assets::AssetRegistry& assets() noexcept { return assets_; }
    [[nodiscard]] const assets::AssetRegistry& assets() const noexcept { return assets_; }
    [[nodiscard]] ecs::World& world() noexcept { return world_; }
    [[nodiscard]] const ecs::World& world() const noexcept { return world_; }
    [[nodiscard]] physics::PhysicsWorld& physics() noexcept { return physics_; }
    [[nodiscard]] const physics::PhysicsWorld& physics() const noexcept { return physics_; }
    [[nodiscard]] render::Renderer& renderer() noexcept { return renderer_; }
    [[nodiscard]] const render::Renderer& renderer() const noexcept { return renderer_; }
    [[nodiscard]] particles::ParticleSystemCpu& particles() noexcept { return particles_; }
    [[nodiscard]] const particles::ParticleSystemCpu& particles() const noexcept { return particles_; }

    void trigger_particle_burst(ecs::Entity entity, uint32_t count);

    // Rank 20 Visual Material Graph live compilation & pipeline hot-reload
    [[nodiscard]] Result<scene::CompiledMaterialGraph> compile_and_register_material_graph(
        const scene::MaterialGraph& graph,
        std::string_view debug_name = "live_material.frag");

    // Rank 21 Visual Animation Graph live compilation & hot-reload
    [[nodiscard]] Result<animation::CompiledAnimGraph> compile_and_bind_anim_graph(
        ecs::Entity entity,
        const animation::AnimGraph& graph);

    // Rank 24 Cinematic Timeline & Sequencing (.stseq)
    [[nodiscard]] Status load_sequence(const std::filesystem::path& seq_path,
                                       std::string source_uri = {});
    [[nodiscard]] Status load_sequence_document(const scene::SequenceDocument& doc,
                                                std::string source_uri = {});
    [[nodiscard]] Status play_sequence(bool restart_from_zero = true);
    void pause_sequence() noexcept { sequence_player_.pause(); }
    void resume_sequence() noexcept { sequence_player_.resume(); }
    void stop_sequence() noexcept;
    [[nodiscard]] Status seek_sequence(float time_sec, bool fire_cues = false);
    void set_sequence_event_callback(std::function<void(const scene::EventCueKey&)> cb) noexcept {
        sequence_event_callback_ = std::move(cb);
    }
    [[nodiscard]] SequencePlayer& sequence_player() noexcept { return sequence_player_; }
    [[nodiscard]] const SequencePlayer& sequence_player() const noexcept { return sequence_player_; }

    // Rank 25 Plugin & Extension SDK
    [[nodiscard]] Result<plugin::LoadedPluginInfo> load_plugin(const std::filesystem::path& library_path);
    [[nodiscard]] Status unload_plugin(std::string_view plugin_name);
    [[nodiscard]] Result<plugin::LoadedPluginInfo> reload_plugin(
        std::string_view plugin_name,
        const std::filesystem::path& new_library_path = {});
    [[nodiscard]] plugin::PluginManager& plugin_manager() noexcept { return plugin_manager_; }
    [[nodiscard]] const plugin::PluginManager& plugin_manager() const noexcept { return plugin_manager_; }

    [[nodiscard]] animation::AnimationSystem* animation() noexcept { return anim_.get(); }
    [[nodiscard]] const animation::AnimationSystem* animation() const noexcept { return anim_.get(); }
    [[nodiscard]] ai::AiSystem* ai() noexcept { return ai_.get(); }
    [[nodiscard]] const ai::AiSystem* ai() const noexcept { return ai_.get(); }
    void set_crowd_manager(nav::CrowdManager* crowd) noexcept { crowd_ = crowd; }
    [[nodiscard]] nav::CrowdManager* crowd_manager() noexcept { return crowd_; }
    [[nodiscard]] audio::AudioSystem* audio() noexcept { return audio_.get(); }
    [[nodiscard]] const audio::AudioSystem* audio() const noexcept { return audio_.get(); }
    [[nodiscard]] scripting::ScriptSystem* scripts() noexcept { return scripts_.get(); }
    [[nodiscard]] const scripting::ScriptSystem* scripts() const noexcept { return scripts_.get(); }
    [[nodiscard]] scripting::ScriptSystem& ensure_scripts();
    [[nodiscard]] ui::UiContext* ui_context() noexcept { return ui_.get(); }
    [[nodiscard]] const ui::UiContext* ui_context() const noexcept { return ui_.get(); }
    [[nodiscard]] ui::UiContext& ui() noexcept { return *ui_; }
    [[nodiscard]] const ui::UiContext& ui() const noexcept { return *ui_; }
    [[nodiscard]] ui::UiRenderer* ui_renderer() noexcept { return ui_renderer_.get(); }
    [[nodiscard]] core::JobSystem* job_system() noexcept { return job_system_.get(); }

    [[nodiscard]] scene::SceneDocument& scene_doc() noexcept { return scene_doc_; }
    [[nodiscard]] const scene::SceneDocument& scene_doc() const noexcept { return scene_doc_; }
    [[nodiscard]] scene::EntityMap& entity_map() noexcept { return entity_map_; }
    [[nodiscard]] const scene::EntityMap& entity_map() const noexcept { return entity_map_; }
    [[nodiscard]] const std::filesystem::path& scene_path() const noexcept { return scene_path_; }
    [[nodiscard]] const std::filesystem::path& scene_base_dir() const noexcept { return scene_base_dir_; }
    [[nodiscard]] const render::FrameStats& last_frame_stats() const noexcept { return last_stats_; }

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
    void ensure_owned_asset_database(const std::filesystem::path& dir_or_file);
    void sync_world_cloth_meshes();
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
    void wire_sequence_callbacks();

    RuntimeConfig config_{};
    RuntimeHooks hooks_{};
    SimulationClock clock_{};
    FixedStepInputBuffer input_buffer_{};
    ReplayRecorder* replay_recorder_ = nullptr;
    ReplayPlayer* replay_player_ = nullptr;
    bool replay_playback_active_ = false;

    std::unique_ptr<core::JobSystem> job_system_;
    platform::PlatformWindow window_{};
    platform::InputSystem input_{};
    assets::AssetDatabase owned_asset_db_{};
    bool using_owned_asset_db_ = false;
    assets::AssetRegistry assets_{};
    ecs::World world_{};
    physics::PhysicsWorld physics_{};
    particles::ParticleSystemCpu particles_{};
    render::Renderer renderer_{};

    static void ui_overlay_callback(const render::OverlayRenderContext& ctx, void* user_data);

    std::unique_ptr<animation::AnimationSystem> anim_;
    std::unique_ptr<ai::AiSystem> ai_;
    nav::CrowdManager* crowd_ = nullptr;
    std::unique_ptr<audio::AudioSystem> audio_;
    std::unique_ptr<scripting::ScriptSystem> scripts_;
    std::unique_ptr<ui::UiContext> ui_;
    std::unique_ptr<ui::UiRenderer> ui_renderer_;
    std::unique_ptr<WorldStreamer> streamer_;
    SequencePlayer sequence_player_{};
    plugin::PluginManager plugin_manager_{};
    std::function<void(const scene::EventCueKey&)> sequence_event_callback_;
    uint32_t ui_overlay_handle_ = 0u;

    scene::SceneDocument scene_doc_{};
    scene::EntityMap entity_map_{};
    std::vector<scene::EntityId> base_scene_entity_ids_;
    std::filesystem::path scene_path_;
    std::filesystem::path scene_base_dir_;
    std::filesystem::path sequence_base_dir_;
    PendingSceneTransition pending_transition_{};
    uint64_t active_scene_hash_ = 0ULL;
    uint64_t rng_seed_ = 0;
    uint64_t prefab_spawn_seq_ = 0;

    render::FrameStats last_stats_{};
    uint32_t active_fixed_substep_index_ = 0u;
    bool has_scene_ = false;
    bool quit_requested_ = false;
    bool initialized_ = false;
};

} // namespace stratum::runtime
