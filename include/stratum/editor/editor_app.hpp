#pragma once

#include "stratum/animation/anim_graph.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/gltf_export.hpp"
#include "stratum/scene/gltf_import.hpp"
#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/reflection.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/debug_draw.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/editor/editor_ui.hpp"
#include "stratum/editor/editor_viewport.hpp"
#include "stratum/editor/gizmo.hpp"
#include "stratum/editor/node_graph_ui.hpp"
#include "stratum/editor/recovery_journal.hpp"
#include "stratum/editor/scene_sync.hpp"
#include "stratum/editor/timeline_ui.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/shader_inspector.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scripting/blueprint_compiler.hpp"
#include "stratum/scripting/blueprint_debugger.hpp"
#include "stratum/scripting/blueprint_graph.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace stratum::editor {

enum class EditorPlayState : uint8_t {
    Edit = 0,
    Playing = 1,
    Paused = 2
};

enum class ComponentKind : uint8_t {
    Mesh = 0,
    Material = 1,
    Physics = 2,
    Audio = 3,
    Script = 4,
    Skeleton = 5,
    Network = 6
};

struct EditorConfig {
    bool headless = true;
    uint32_t width = 1280;
    uint32_t height = 720;
    std::filesystem::path scene_path;
    bool allow_missing_scene = false;
    bool enable_validation = false;
    bool auto_save = true;
    bool poll_disk = true;
    std::filesystem::path recovery_dir;
    bool enable_recovery_journal = true;
    float autosave_interval_sec = 30.0f;
    uint32_t autosave_edit_threshold = 5u;
    bool nextgen_rendering = false;
    bool enable_cloth_hair = false;
    bool auto_step_character_controllers = true;
    bool open_frame_debugger = false;
    bool open_memory_visualizer = false;
    bool open_material_editor = false;
    bool open_shader_debug = false;
    std::filesystem::path open_material_path;
    bool open_timeline = false;
    bool open_curve_editor = false;
    std::filesystem::path open_sequence_path;
    float initial_timeline_time_sec = -1.0f;
    bool open_vfx_inspector = false;
    std::filesystem::path open_vfx_path;
    std::vector<std::filesystem::path> plugin_paths;
};

class EditorApp {
public:
    static constexpr float kToolbarHeight = 32.0f;
    static constexpr float kHierarchyWidth = 240.0f;
    static constexpr float kInspectorWidth = 280.0f;
    static constexpr float kAssetBrowserHeight = 160.0f;

    EditorApp() = default;
    ~EditorApp();

    EditorApp(const EditorApp&) = delete;
    EditorApp& operator=(const EditorApp&) = delete;

    [[nodiscard]] Status init(const EditorConfig& config);
    [[nodiscard]] Result<render::FrameStats> step_frame(float dt = 1.0f / 60.0f);
    [[nodiscard]] Status run();
    [[nodiscard]] Status dump_ppm(const std::filesystem::path& out_path);
    [[nodiscard]] Status dump_png(const std::filesystem::path& out_path);

    [[nodiscard]] Status save_scene(bool force = false);
    [[nodiscard]] Result<bool> poll_disk_changes();
    void set_lock_options(const scene::SceneLockOptions& opts) noexcept { sync_.set_lock_options(opts); }
    [[nodiscard]] const scene::SceneLockOptions& lock_options() const noexcept { return sync_.lock_options(); }

    // Revision-aware concurrent sync conflict state & resolution (Rank 2)
    [[nodiscard]] bool has_sync_conflict() const noexcept { return sync_.has_conflict(); }
    [[nodiscard]] const SyncConflictState& sync_conflict() const noexcept { return sync_.conflict_state(); }
    [[nodiscard]] Status resolve_conflict(ConflictResolution resolution);

    // Write-ahead crash recovery journal, autosave snapshots & legacy `.autosave` recovery (Rank 12)
    [[nodiscard]] bool has_pending_recovery() const noexcept {
        return pending_recovery_plan_.has_value() || pending_recovery_doc_.has_value();
    }
    [[nodiscard]] RecoveryStatus recovery_status() const;
    [[nodiscard]] Status apply_recovery(bool merge_if_diverged = false, bool force_override = false);
    void discard_recovery() noexcept;
    [[nodiscard]] RecoveryJournal& recovery_journal() noexcept { return recovery_journal_; }
    [[nodiscard]] const RecoveryJournal& recovery_journal() const noexcept { return recovery_journal_; }
    [[nodiscard]] Status recover_autosave();
    void discard_autosave() noexcept;
    [[nodiscard]] Status write_autosave_now();

    // Isolated Play / Pause / Step / Stop mode (never mutates authoring doc or disk during Play)
    [[nodiscard]] EditorPlayState play_state() const noexcept { return play_state_; }
    [[nodiscard]] bool is_in_play_mode() const noexcept {
        return initialized_ && play_state_ != EditorPlayState::Edit;
    }
    [[nodiscard]] Status enter_play_mode();
    void pause_play_mode() noexcept;
    [[nodiscard]] Status step_play_tick();
    [[nodiscard]] Status stop_play_mode();

    // Deterministic Play-mode Replay recording, validated playback, and mid-save resumption
    [[nodiscard]] Status start_play_replay_recording(uint32_t checkpoint_interval = 1u);
    [[nodiscard]] Status stop_play_replay_recording(const std::filesystem::path& out_path = {});
    [[nodiscard]] Status start_play_replay_playback(const std::filesystem::path& replay_path);
    [[nodiscard]] Status start_play_replay_playback(runtime::ReplayData data);
    [[nodiscard]] Status resume_play_replay_from_save(const std::filesystem::path& save_path,
                                                      const std::filesystem::path& replay_path);
    [[nodiscard]] Status verify_play_replay_complete(bool allow_empty_checkpoints = false);
    void stop_play_replay() noexcept;
    [[nodiscard]] bool is_play_replay_recording() const noexcept { return play_replay_recording_; }
    [[nodiscard]] bool is_play_replay_playing() const noexcept { return play_replay_playing_; }
    [[nodiscard]] const runtime::ReplayRecorder& play_replay_recorder() const noexcept {
        return play_replay_recorder_;
    }
    [[nodiscard]] const runtime::ReplayPlayer& play_replay_player() const noexcept {
        return play_replay_player_;
    }

    // Command-pattern Undo / Redo (routed through UndoStack)
    [[nodiscard]] Status undo();
    [[nodiscard]] Status redo();
    [[nodiscard]] bool can_undo() const noexcept { return undo_stack_.can_undo(); }
    [[nodiscard]] bool can_redo() const noexcept { return undo_stack_.can_redo(); }
    [[nodiscard]] UndoStack& undo_stack() noexcept { return undo_stack_; }
    [[nodiscard]] const UndoStack& undo_stack() const noexcept { return undo_stack_; }

    // Authoring mutations (all undoable and blocked during Play mode)
    [[nodiscard]] Status add_entity(const scene::SceneEntity& desc);
    [[nodiscard]] Status remove_selected_entity();
    [[nodiscard]] Status remove_selected_entities(bool include_descendants = false);
    [[nodiscard]] Status reparent_entity(std::string_view child, std::string_view new_parent);
    [[nodiscard]] Status duplicate_selected_entities();
    void copy_selected_entities();
    [[nodiscard]] Status paste_clipboard_entities();
    [[nodiscard]] const std::vector<scene::SceneEntity>& clipboard() const noexcept { return clipboard_; }

    [[nodiscard]] Status add_component_to_selected(ComponentKind kind, std::string_view uri = {});
    [[nodiscard]] Status remove_component_from_selected(ComponentKind kind);
    [[nodiscard]] Status reset_selected_transform();
    [[nodiscard]] Status reset_selected_component(ComponentKind kind);

    // Rank 11 Reflection-Driven Inspector API (built-in & plugin components, all Undo/Redo-backed)
    [[nodiscard]] std::vector<std::shared_ptr<const ecs::ComponentTypeDesc>> inspected_reflected_components() const;
    [[nodiscard]] Status attach_reflected_component_to_selected(std::string_view component_name);
    [[nodiscard]] Status detach_reflected_component_from_selected(std::string_view component_name);
    [[nodiscard]] Result<scene::JsonValue> get_selected_reflected_property(
        std::string_view component_name, std::string_view property_name) const;
    [[nodiscard]] Status set_selected_reflected_property(
        std::string_view component_name,
        std::string_view property_name,
        const scene::JsonValue& value,
        uint64_t merge_token = 0u);
    [[nodiscard]] Status reset_selected_reflected_property(
        std::string_view component_name, std::string_view property_name);
    [[nodiscard]] Status reset_selected_reflected_component(std::string_view component_name);
    void set_inspector_scroll_y(float scroll_y) noexcept {
        inspector_scroll_y_ = std::max(0.0f, scroll_y);
    }
    [[nodiscard]] float inspector_scroll_y() const noexcept { return inspector_scroll_y_; }
    [[nodiscard]] float inspector_content_height() const noexcept { return inspector_last_content_h_; }
    [[nodiscard]] uint32_t inspector_reflected_property_count() const noexcept {
        return inspector_reflected_prop_count_;
    }
    [[nodiscard]] Status add_scene_camera(const scene::SceneCamera& cam);
    [[nodiscard]] Status remove_scene_camera(std::string_view name);
    [[nodiscard]] Status add_scene_light(const scene::SceneLight& light);
    [[nodiscard]] Status remove_scene_light(std::string_view name);
    [[nodiscard]] Status add_prefab_instance(const scene::ScenePrefabInstance& instance);
    [[nodiscard]] Status remove_prefab_instance(std::string_view instance_name);
    [[nodiscard]] Status set_prefab_override(std::string_view instance_name,
                                             const scene::PrefabOverride& ov);
    [[nodiscard]] Status clear_prefab_override(std::string_view instance_name,
                                               std::string_view target_path,
                                               std::string_view field_path);
    [[nodiscard]] Status commit_inspector_mutation();

    // Rank 10 shared structured Authoring API hooks (identical StagedScene + UndoStack path as CLI/MCP)
    [[nodiscard]] Result<scene::JsonValue> query_scene_structured(
        const scene::JsonValue& args = scene::JsonValue::make_object()) const;
    [[nodiscard]] Result<scene::JsonValue> apply_scene_patch(const scene::JsonValue& args);

    // Single & multi-selection + viewport marquee selection
    void select_entity(std::string_view name);
    void select_entity(ecs::Entity entity);
    void toggle_select_entity(std::string_view name);
    void toggle_select_entity(ecs::Entity entity);
    void set_selection(const std::vector<std::string>& names, std::string_view primary = {});
    void select_entities_in_rect(float x0, float y0, float x1, float y1, bool additive = false);
    void clear_selection() noexcept;
    [[nodiscard]] bool is_entity_selected(std::string_view name) const noexcept {
        return selected_set_.contains(std::string(name));
    }
    [[nodiscard]] const std::vector<std::string>& selected_entity_names() const noexcept {
        return selected_names_;
    }
    [[nodiscard]] size_t selected_count() const noexcept { return selected_names_.size(); }

    // Asset Browser panel actions & state (full headless parity)
    [[nodiscard]] Status refresh_asset_browser();
    void set_asset_filter(std::optional<assets::AssetType> filter) noexcept { asset_filter_ = filter; }
    [[nodiscard]] std::optional<assets::AssetType> asset_filter() const noexcept { return asset_filter_; }
    void set_asset_search(std::string query) { asset_search_query_ = std::move(query); }
    [[nodiscard]] const std::string& asset_search() const noexcept { return asset_search_query_; }
    [[nodiscard]] std::vector<const assets::AssetRecord*> filtered_assets() const;
    void select_asset(const assets::AssetUuid& uuid);
    [[nodiscard]] const assets::AssetUuid& selected_asset_uuid() const noexcept { return selected_asset_uuid_; }
    [[nodiscard]] Status assign_selected_asset_to_entity();
    [[nodiscard]] Status reimport_selected_asset(assets::TextureCompression compression, bool srgb);

    // Rank 9 Blender / glTF 2.0 round-trip workflow (export selection, diff preview, undoable 3-way reimport)
    [[nodiscard]] Result<assets::GltfExportResult> export_selection_to_glb(
        const std::filesystem::path& out_path,
        bool include_colliders = true);
    [[nodiscard]] Result<scene::GltfReimportDiff> preview_gltf_reimport_diff(
        const std::filesystem::path& glb_path,
        const scene::GltfImportOptions& options = {});
    [[nodiscard]] Result<scene::GltfImportResult> reimport_gltf_asset(
        const std::filesystem::path& glb_path,
        const scene::GltfImportOptions& options = {});
    [[nodiscard]] const std::optional<scene::GltfReimportDiff>& last_reimport_diff() const noexcept {
        return last_reimport_diff_;
    }
    [[nodiscard]] bool is_reimport_diff_visible() const noexcept { return reimport_diff_visible_; }
    void set_reimport_diff_visible(bool visible) noexcept { reimport_diff_visible_ = visible; }
    void clear_reimport_diff_preview() noexcept {
        reimport_diff_visible_ = false;
        last_reimport_diff_.reset();
        pending_reimport_glb_path_.clear();
    }
    [[nodiscard]] assets::EvictionReport evict_unused_assets(uint32_t* out_evicted_gpu_textures = nullptr);
    [[nodiscard]] assets::AssetDatabase& asset_database() noexcept { return asset_db_; }
    [[nodiscard]] const assets::AssetDatabase& asset_database() const noexcept { return asset_db_; }
    [[nodiscard]] UiRect asset_browser_rect() const noexcept;
    [[nodiscard]] UiRect viewport_rect() const noexcept;

    void shutdown() noexcept;

    [[nodiscard]] runtime::EngineRuntime& runtime() noexcept { return runtime_; }
    [[nodiscard]] const runtime::EngineRuntime& runtime() const noexcept { return runtime_; }
    [[nodiscard]] platform::InputSystem& input() noexcept { return runtime_.input(); }
    [[nodiscard]] const platform::InputSystem& input() const noexcept { return runtime_.input(); }
    [[nodiscard]] EditorViewport& viewport() noexcept { return viewport_; }
    [[nodiscard]] const EditorViewport& viewport() const noexcept { return viewport_; }
    [[nodiscard]] TransformGizmo& gizmo() noexcept { return gizmo_; }
    [[nodiscard]] const TransformGizmo& gizmo() const noexcept { return gizmo_; }
    [[nodiscard]] UiCanvas& ui() noexcept { return ui_; }
    [[nodiscard]] const UiCanvas& ui() const noexcept { return ui_; }
    [[nodiscard]] LiveSceneSync& sync() noexcept { return sync_; }
    [[nodiscard]] const LiveSceneSync& sync() const noexcept { return sync_; }
    [[nodiscard]] scene::SceneDocument& scene_doc() noexcept { return runtime_.scene_doc(); }
    [[nodiscard]] const scene::SceneDocument& scene_doc() const noexcept { return runtime_.scene_doc(); }
    [[nodiscard]] ecs::World& world() noexcept { return runtime_.world(); }
    [[nodiscard]] const ecs::World& world() const noexcept { return runtime_.world(); }
    [[nodiscard]] physics::PhysicsWorld& physics() noexcept { return runtime_.physics(); }
    [[nodiscard]] const physics::PhysicsWorld& physics() const noexcept { return runtime_.physics(); }
    [[nodiscard]] assets::AssetRegistry& assets() noexcept { return runtime_.assets(); }
    [[nodiscard]] const scene::EntityMap& entity_map() const noexcept { return runtime_.entity_map(); }
    [[nodiscard]] const render::Renderer& renderer() const noexcept { return runtime_.renderer(); }
    [[nodiscard]] ecs::Entity selected_entity() const noexcept { return selected_entity_; }
    [[nodiscard]] const std::string& selected_entity_name() const noexcept { return selected_entity_name_; }
    [[nodiscard]] const std::string& status_message() const noexcept { return status_message_; }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] uint64_t frame_count() const noexcept { return frame_count_; }
    [[nodiscard]] bool sim_running() const noexcept {
        return initialized_ && play_state_ == EditorPlayState::Playing;
    }
    void set_sim_running(bool running);

    // Rank 16 Live CPU/GPU Profiler Overlay (toggleable via [Profiler] toolbar button, F3, or API)
    void set_profiler_overlay_visible(bool visible) noexcept;
    [[nodiscard]] bool is_profiler_overlay_visible() const noexcept { return profiler_overlay_visible_; }
    [[nodiscard]] Status export_profiler_trace(const std::filesystem::path& out_path);
    [[nodiscard]] const std::filesystem::path& last_profiler_trace_path() const noexcept {
        return last_profiler_trace_path_;
    }

    // Rank 10 Integrated CPU/GPU Frame Debugger & Memory Visualizer Panels
    void set_frame_debugger_visible(bool visible) noexcept;
    [[nodiscard]] bool is_frame_debugger_visible() const noexcept { return frame_debugger_visible_; }
    void set_frame_debugger_tab(uint32_t tab) noexcept { frame_debugger_tab_ = tab % 3u; }
    [[nodiscard]] uint32_t frame_debugger_tab() const noexcept { return frame_debugger_tab_; }
    [[nodiscard]] Status capture_debug_frame(const core::FrameDebugCaptureOptions& opts = {});
    [[nodiscard]] Status select_frame_debug_preview(std::string_view attachment_name);
    [[nodiscard]] const core::FrameDebugCapture& last_frame_debug_capture() const noexcept {
        return last_frame_capture_;
    }
    [[nodiscard]] bool has_frame_debug_capture() const noexcept { return has_frame_capture_; }

    void set_memory_visualizer_visible(bool visible) noexcept;
    [[nodiscard]] bool is_memory_visualizer_visible() const noexcept { return memory_visualizer_visible_; }

    // Rank 18 Advanced VFX Authoring Inspector Drawer (.stvfx live overrides, burst preview & hot-reload)
    void set_vfx_inspector_visible(bool visible) noexcept { vfx_inspector_visible_ = visible; }
    [[nodiscard]] bool is_vfx_inspector_visible() const noexcept { return vfx_inspector_visible_; }
    [[nodiscard]] Status load_vfx_asset_for_inspector(const std::filesystem::path& path,
                                                       std::string* out_error = nullptr);
    [[nodiscard]] Status hot_reload_vfx_inspector(std::string* out_error = nullptr);
    bool trigger_vfx_preview_burst(std::string_view stage_name, uint32_t count = 16u);
    [[nodiscard]] Status set_vfx_stage_override(std::string_view stage_name,
                                                float spawn_rate_scale,
                                                float curl_strength,
                                                float soft_fade_dist,
                                                bool sub_emitters_enabled);
    [[nodiscard]] UiRect vfx_inspector_rect() const noexcept;
    [[nodiscard]] UiRect vfx_toolbar_button_rect() const noexcept { return tb_vfx_rect_; }
    [[nodiscard]] std::string vfx_inspector_last_error() const { return vfx_last_error_; }
    [[nodiscard]] uint32_t vfx_inspector_selected_stage() const noexcept { return vfx_selected_stage_; }
    void set_vfx_inspector_selected_stage(uint32_t idx) noexcept { vfx_selected_stage_ = idx; }
    [[nodiscard]] const std::filesystem::path& vfx_inspector_path() const noexcept { return vfx_path_; }
    void set_memory_diff_mode(bool enabled) noexcept { memory_diff_mode_ = enabled; }
    [[nodiscard]] bool is_memory_diff_mode() const noexcept { return memory_diff_mode_; }
    void refresh_memory_snapshot();
    void capture_memory_baseline();
    [[nodiscard]] const core::MemoryDebugSnapshot& last_memory_snapshot() const noexcept {
        return last_memory_snapshot_;
    }
    [[nodiscard]] const std::optional<core::MemoryDebugSnapshot>& memory_baseline() const noexcept {
        return memory_baseline_snapshot_;
    }
    [[nodiscard]] core::MemoryDiffReport last_memory_diff() const;

    // Rank 14 Diagnostic Snapshot capture (atomic .stcrash.json with breadcrumbs, stack, memory, profiler, logs)
    [[nodiscard]] Result<core::DiagnosticSnapshotResult> capture_diagnostic_snapshot(
        const std::filesystem::path& out_path = {},
        std::string_view reason = "editor_diagnostic_snapshot");
    [[nodiscard]] const std::filesystem::path& last_diagnostic_snapshot_path() const noexcept {
        return last_diagnostic_snapshot_path_;
    }

    // Rank 17 Terrain Sculpt & Splat Paint Brushes (routed through UndoStack with live physics/GPU refresh)
    void set_terrain_brush_params(const terrain::TerrainBrushParams& params) noexcept {
        terrain_brush_params_ = params;
    }
    [[nodiscard]] const terrain::TerrainBrushParams& terrain_brush_params() const noexcept {
        return terrain_brush_params_;
    }
    [[nodiscard]] Status apply_terrain_brush(std::string_view entity_name,
                                             Vec3 world_hit_pos,
                                             const terrain::TerrainBrushParams& params,
                                             uint64_t merge_token = 0u);

    // Rank 23 Foliage Paint & Erase Brushes (routed through UndoStack with Play/Stop isolation)
    void set_foliage_brush_params(const terrain::FoliageBrushParams& params) noexcept {
        foliage_brush_params_ = params;
    }
    [[nodiscard]] const terrain::FoliageBrushParams& foliage_brush_params() const noexcept {
        return foliage_brush_params_;
    }
    [[nodiscard]] Status apply_foliage_brush(std::string_view entity_name,
                                             Vec3 world_hit_pos,
                                             const terrain::FoliageBrushParams& params,
                                             uint64_t merge_token = 0u);

    // Rank 20 Visual Material Graph Editor Panel (toggleable via [Material] toolbar button or API)
    void set_material_editor_visible(bool visible) noexcept;
    [[nodiscard]] bool is_material_editor_visible() const noexcept { return material_editor_visible_; }
    [[nodiscard]] Status open_material_graph(const std::filesystem::path& stmat_path,
                                             std::string_view preview_entity = {});
    [[nodiscard]] Status open_material_graph_from_selected();
    [[nodiscard]] Status apply_material_graph_edit(const scene::MaterialGraph& next_graph,
                                                   std::string_view label = "Edit Material Graph",
                                                   uint64_t merge_token = 0u);
    [[nodiscard]] Status save_material_graph(const std::filesystem::path& out_path = {});
    [[nodiscard]] const scene::MaterialGraph& material_graph() const noexcept { return material_graph_; }
    [[nodiscard]] bool has_material_graph() const noexcept { return material_graph_loaded_; }
    [[nodiscard]] uint64_t active_material_graph_id() const noexcept { return active_material_graph_id_; }
    [[nodiscard]] const std::string& material_preview_entity_name() const noexcept {
        return material_preview_entity_;
    }
    [[nodiscard]] NodeGraphCanvas& material_graph_canvas() noexcept { return material_graph_canvas_; }
    [[nodiscard]] const NodeGraphCanvas& material_graph_canvas() const noexcept { return material_graph_canvas_; }

    // Rank 11 P2 Real-Time Shader Debugging, Solo-Node Preview, Complexity & Safe Hot-Reload Fallback
    void set_material_shader_debug_visible(bool visible) noexcept { material_shader_debug_visible_ = visible; }
    [[nodiscard]] bool is_material_shader_debug_visible() const noexcept { return material_shader_debug_visible_; }
    [[nodiscard]] Status set_material_solo_node(uint32_t node_id, bool false_color = false);
    [[nodiscard]] uint32_t material_solo_node_id() const noexcept { return material_solo_node_id_; }
    [[nodiscard]] Status set_material_param_override(std::string_view name, Float4 value);
    [[nodiscard]] const std::vector<std::pair<std::string, Float4>>& material_param_overrides() const noexcept {
        return material_live_param_overrides_;
    }
    [[nodiscard]] const std::vector<scene::MaterialCompileDiagnostic>& material_compile_diagnostics() const noexcept {
        return last_material_diagnostics_;
    }
    [[nodiscard]] const rhi::ShaderComplexityStats& material_complexity_stats() const noexcept {
        return last_material_complexity_;
    }
    [[nodiscard]] const scene::CompiledMaterialGraph& last_compiled_material_graph() const noexcept {
        return last_compiled_material_;
    }
    [[nodiscard]] bool material_using_fallback() const noexcept { return last_material_used_fallback_; }
    [[nodiscard]] Status reload_material_graph_from_disk();

    // Rank 21 Visual Animation Graph Editor Panel (reusing NodeGraphCanvas; toggleable via [AnimGraph] or API)
    void set_anim_graph_editor_visible(bool visible) noexcept;
    [[nodiscard]] bool is_anim_graph_editor_visible() const noexcept { return anim_graph_editor_visible_; }
    [[nodiscard]] Status open_anim_graph(const std::filesystem::path& stanim_path,
                                         std::string_view preview_entity = {});
    [[nodiscard]] Status open_anim_graph_from_selected();
    [[nodiscard]] Status apply_anim_graph_edit(const animation::AnimGraph& next_graph,
                                               std::string_view label = "Edit Anim Graph",
                                               uint64_t merge_token = 0u);
    [[nodiscard]] Status save_anim_graph(const std::filesystem::path& out_path = {});
    bool set_anim_graph_float_param(std::string_view name, float value) noexcept;
    bool set_anim_graph_bool_param(std::string_view name, bool value) noexcept;
    bool set_anim_graph_int_param(std::string_view name, int32_t value) noexcept;
    bool trigger_anim_graph_param(std::string_view name) noexcept;
    bool scrub_anim_graph_time(float time_sec);
    [[nodiscard]] const animation::AnimGraph& anim_graph() const noexcept { return anim_graph_; }
    [[nodiscard]] bool has_anim_graph() const noexcept { return anim_graph_loaded_; }
    [[nodiscard]] uint64_t active_anim_graph_id() const noexcept { return active_anim_graph_id_; }
    [[nodiscard]] std::string active_anim_graph_state() const;
    [[nodiscard]] const std::filesystem::path& anim_graph_path() const noexcept {
        return anim_graph_path_;
    }
    [[nodiscard]] const std::string& anim_preview_entity_name() const noexcept {
        return anim_preview_entity_;
    }
    [[nodiscard]] float anim_scrub_time_sec() const noexcept { return anim_scrub_time_sec_; }
    [[nodiscard]] NodeGraphCanvas& anim_graph_canvas() noexcept { return anim_graph_canvas_; }
    [[nodiscard]] const NodeGraphCanvas& anim_graph_canvas() const noexcept { return anim_graph_canvas_; }

    // Rank 24 / Rank 12 Cinematic Timeline & Curve Editor Panel (toggleable via [Timeline] toolbar button or API)
    void set_timeline_editor_visible(bool visible) noexcept;
    [[nodiscard]] bool is_timeline_editor_visible() const noexcept { return timeline_editor_visible_; }
    void set_timeline_curve_editor_open(bool open) noexcept { timeline_state_.curve_editor_open = open; }
    [[nodiscard]] bool is_timeline_curve_editor_open() const noexcept { return timeline_state_.curve_editor_open; }
    void set_timeline_snap_fps(uint32_t fps) noexcept { timeline_state_.snap_fps = sanitize_timeline_fps(fps); }
    [[nodiscard]] uint32_t timeline_snap_fps() const noexcept { return timeline_state_.snap_fps; }
    void set_timeline_snap_enabled(bool enabled) noexcept { timeline_state_.snap_enabled = enabled; }
    [[nodiscard]] bool is_timeline_snap_enabled() const noexcept { return timeline_state_.snap_enabled; }
    void set_timeline_show_guides(bool show) noexcept { timeline_state_.show_guides = show; }
    [[nodiscard]] bool timeline_show_guides() const noexcept { return timeline_state_.show_guides; }
    void select_timeline_key(const TimelineKeySelection& sel) noexcept { timeline_state_.selection = sel; }
    [[nodiscard]] const TimelineEditorState& timeline_state() const noexcept { return timeline_state_; }
    [[nodiscard]] Status open_sequence(const std::filesystem::path& stseq_path);
    [[nodiscard]] Status open_sequence_from_scene();
    [[nodiscard]] Status apply_sequence_edit(const scene::SequenceDocument& next_seq,
                                             std::string_view label = "Edit Sequence",
                                             uint64_t merge_token = 0u);
    [[nodiscard]] Status save_sequence(const std::filesystem::path& out_path = {});
    [[nodiscard]] Status scrub_sequence_time(float time_sec);
    [[nodiscard]] Status play_sequence(bool restart_from_zero = false);
    void pause_sequence() noexcept;
    void stop_sequence() noexcept;
    [[nodiscard]] const scene::SequenceDocument& timeline_sequence() const noexcept {
        return timeline_sequence_;
    }
    [[nodiscard]] bool has_timeline_sequence() const noexcept { return timeline_loaded_; }
    [[nodiscard]] const std::filesystem::path& timeline_sequence_path() const noexcept {
        return timeline_path_;
    }
    [[nodiscard]] float timeline_scrub_time_sec() const noexcept { return timeline_scrub_time_sec_; }
    [[nodiscard]] bool is_timeline_playing() const noexcept { return timeline_preview_playing_; }

    // Rank 25 Plugin & Extension SDK Panels
    [[nodiscard]] Result<plugin::LoadedPluginInfo> load_plugin(const std::filesystem::path& library_path) {
        return runtime_.load_plugin(library_path);
    }
    [[nodiscard]] Status unload_plugin(std::string_view plugin_name) {
        return runtime_.unload_plugin(plugin_name);
    }
    [[nodiscard]] plugin::PluginManager& plugin_manager() noexcept { return runtime_.plugin_manager(); }
    [[nodiscard]] const plugin::PluginManager& plugin_manager() const noexcept { return runtime_.plugin_manager(); }
    [[nodiscard]] size_t plugin_panel_count() const {
        return runtime_.plugin_manager().editor_panels().size();
    }
    [[nodiscard]] uint64_t plugin_panels_drawn_count() const noexcept {
        return plugin_panels_drawn_count_;
    }

    // Rank 34 Visual Gameplay Blueprint Editor Panel (reuses NodeGraphCanvas; toggleable via [Blueprint] or API)
    void set_blueprint_editor_visible(bool visible) noexcept;
    [[nodiscard]] bool is_blueprint_editor_visible() const noexcept { return blueprint_editor_visible_; }
    [[nodiscard]] Status open_blueprint(const std::filesystem::path& stbp_path,
                                        std::string_view entity_name = {});
    [[nodiscard]] Status open_blueprint_from_selected();
    [[nodiscard]] Status apply_blueprint_edit(const scripting::BlueprintGraph& next_graph,
                                              std::string_view label = "Edit Blueprint",
                                              uint64_t merge_token = 0u);
    [[nodiscard]] Status save_blueprint(const std::filesystem::path& out_path = {});
    bool toggle_blueprint_breakpoint(uint32_t node_id);
    void blueprint_resume();
    void blueprint_step_over();
    [[nodiscard]] std::vector<scripting::BlueprintWatchEntry> blueprint_variable_watch() const;
    [[nodiscard]] const scripting::BlueprintGraph& blueprint_graph() const noexcept { return blueprint_graph_; }
    [[nodiscard]] bool has_blueprint_graph() const noexcept { return blueprint_graph_loaded_; }
    [[nodiscard]] const std::filesystem::path& blueprint_path() const noexcept { return blueprint_path_; }
    [[nodiscard]] const std::string& blueprint_preview_entity_name() const noexcept { return blueprint_preview_entity_; }
    [[nodiscard]] NodeGraphCanvas& blueprint_graph_canvas() noexcept { return blueprint_graph_canvas_; }
    [[nodiscard]] const NodeGraphCanvas& blueprint_graph_canvas() const noexcept { return blueprint_graph_canvas_; }
    [[nodiscard]] scripting::BlueprintDebugger& blueprint_debugger() noexcept { return blueprint_debugger_; }
    [[nodiscard]] const scripting::BlueprintDebugger& blueprint_debugger() const noexcept { return blueprint_debugger_; }

    // Rank 16 Advanced Editor Debugging & Visualization (DebugViewMode, Overlays, Scheduler DAG, Live Entity Watch)
    struct EntityWatchProperty {
        std::string component;
        std::string property;
        std::string value;
    };

    struct EntityWatchSnapshot {
        std::string entity_name;
        bool alive = false;
        Float3 world_pos{0.0f, 0.0f, 0.0f};
        std::vector<EntityWatchProperty> properties;
    };

    void set_debug_view_mode(DebugViewMode mode) noexcept;
    void cycle_debug_view_mode(int32_t delta = 1) noexcept;
    [[nodiscard]] DebugViewMode debug_view_mode() const noexcept { return debug_view_mode_; }

    // Rank 14 / P0 Rank 5 Editor Upscaler controls, recovery telemetry panel & Reactive Mask preview
    void set_upscaler_enabled(bool enabled) noexcept;
    void set_upscaler_backend(render::UpscalerBackend backend) noexcept;
    void set_upscaler_quality(render::UpscalerQuality quality) noexcept;
    void set_upscaler_sharpness(float sharpness) noexcept;
    void cycle_upscaler_backend() noexcept;
    void cycle_upscaler_quality() noexcept;
    void toggle_reactive_mask_preview() noexcept;
    void set_upscaling_panel_visible(bool visible) noexcept { upscaling_panel_visible_ = visible; }
    [[nodiscard]] bool upscaling_panel_visible() const noexcept { return upscaling_panel_visible_; }
    [[nodiscard]] Status reset_upscaler_circuit_breaker() noexcept;
    [[nodiscard]] render::UpscalerStats upscaler_stats() const;
    [[nodiscard]] bool upscaler_enabled() const noexcept;
    [[nodiscard]] render::UpscalerBackend upscaler_backend() const noexcept;
    [[nodiscard]] render::UpscalerQuality upscaler_quality() const noexcept;
    [[nodiscard]] float upscaler_sharpness() const noexcept;

    void set_debug_overlay_flags(DebugOverlayFlags flags) noexcept;
    void toggle_debug_overlay(DebugOverlayFlags bit) noexcept;
    [[nodiscard]] DebugOverlayFlags debug_overlay_flags() const noexcept { return debug_overlay_flags_; }

    void set_debug_toolbar_visible(bool visible) noexcept { debug_toolbar_visible_ = visible; }
    [[nodiscard]] bool is_debug_toolbar_visible() const noexcept { return debug_toolbar_visible_; }
    void set_scheduler_dag_visible(bool visible) noexcept { scheduler_dag_visible_ = visible; }
    [[nodiscard]] bool is_scheduler_dag_visible() const noexcept { return scheduler_dag_visible_; }
    void set_entity_watch_visible(bool visible) noexcept { entity_watch_visible_ = visible; }
    [[nodiscard]] bool is_entity_watch_visible() const noexcept { return entity_watch_visible_; }

    void set_debug_navmesh(const nav::NavMesh* navmesh) noexcept { debug_navmesh_ = navmesh; }
    [[nodiscard]] const nav::NavMesh* debug_navmesh() const noexcept { return debug_navmesh_; }
    [[nodiscard]] const DebugDrawBatch& debug_draw_batch() const noexcept { return debug_draw_batch_; }

    void add_watched_entity(std::string_view entity_name);
    void remove_watched_entity(std::string_view entity_name);
    void clear_watched_entities() noexcept { watched_entity_names_.clear(); }
    [[nodiscard]] const std::vector<std::string>& watched_entities() const noexcept {
        return watched_entity_names_;
    }
    [[nodiscard]] std::vector<EntityWatchSnapshot> sample_entity_watch() const;

private:
    struct PlayModeSnapshot {
        scene::SceneDocument authoring_doc{};
        std::unordered_map<std::string, std::shared_ptr<terrain::TerrainData>> terrain_snapshots;
        std::unordered_map<std::string, std::shared_ptr<terrain::FoliageData>> foliage_snapshots;
        scene::MaterialGraph material_graph{};
        std::filesystem::path material_graph_path;
        std::string material_preview_entity;
        bool material_graph_loaded = false;
        animation::AnimGraph anim_graph{};
        std::filesystem::path anim_graph_path;
        std::string anim_preview_entity;
        bool anim_graph_loaded = false;
        float anim_scrub_time_sec = 0.0f;
        scene::SequenceDocument timeline_sequence{};
        std::filesystem::path timeline_path;
        bool timeline_loaded = false;
        float timeline_scrub_time_sec = 0.0f;
        scripting::BlueprintGraph blueprint_graph{};
        std::filesystem::path blueprint_path;
        std::string blueprint_preview_entity;
        bool blueprint_graph_loaded = false;
        std::vector<std::string> selected_names;
        std::string primary_selected;
        Vec3 vp_target{0.0f, 0.0f, 0.0f};
        float vp_yaw = 0.45f;
        float vp_pitch = 0.35f;
        float vp_dist = 14.0f;
        bool was_dirty = false;
        bool active = false;
    };

    struct GizmoDragSnapshot {
        std::string name;
        ecs::Entity entity = ecs::Entity::null();
        Float3 before_pos{0.0f, 0.0f, 0.0f};
        Float3 before_rot{0.0f, 0.0f, 0.0f};
        Float3 before_scale{1.0f, 1.0f, 1.0f};
    };

    static void overlay_callback(const render::OverlayRenderContext& ctx, void* user_data);
    void render_overlay(const render::OverlayRenderContext& ctx);

    [[nodiscard]] std::filesystem::path scene_base_dir() const;
    [[nodiscard]] EditorCommandContext make_command_context();
    [[nodiscard]] Status execute_undoable(std::unique_ptr<IEditorCommand> cmd,
                                          std::string_view success_msg = {});
    [[nodiscard]] Status finalize_authoring_mutation(bool write_disk_or_autosave = true);
    [[nodiscard]] std::vector<ecs::Entity> resolve_selected_entities() const;
    [[nodiscard]] std::string lookup_entity_name(ecs::Entity entity) const;
    void sync_primary_selection_from_list();
    void cancel_active_gizmo_drag() noexcept;

    void build_ui();
    void build_toolbar_ui();
    void build_conflict_banner_ui();
    void build_recovery_banner_ui();
    void build_hierarchy_ui();
    void build_inspector_ui();
    void build_asset_browser_ui();
    void build_reimport_diff_ui();
    void build_profiler_overlay_ui();
    void build_frame_debugger_ui();
    void build_memory_visualizer_ui();
    void build_vfx_inspector_ui();
    void build_debug_toolbar_ui();
    void build_upscaling_panel_ui();
    void build_scheduler_dag_ui();
    void build_entity_watch_ui();
    void update_debug_draw_overlays();
    void build_material_graph_ui();
    [[nodiscard]] Status compile_and_preview_material_graph(const scene::MaterialGraph& graph);
    void build_anim_graph_ui();
    [[nodiscard]] Status compile_and_preview_anim_graph(const animation::AnimGraph& graph);
    [[nodiscard]] ecs::Entity resolve_anim_preview_entity() const noexcept;
    void build_timeline_ui();
    void build_blueprint_ui();
    [[nodiscard]] Status compile_and_bind_blueprint(const scripting::BlueprintGraph& graph);
    [[nodiscard]] ecs::Entity resolve_blueprint_preview_entity() const noexcept;
    void build_plugin_panels_ui();
    [[nodiscard]] Status sync_timeline_to_runtime(bool preserve_scrub_pose);
    void handle_shortcuts();
    void handle_viewport_interaction(float dt);
    void resolve_selection_after_reconcile();
    void ensure_editor_camera();
    [[nodiscard]] scene::SceneEntity* find_doc_entity(std::string_view name) noexcept;

    EditorConfig config_{};
    assets::AssetDatabase asset_db_{};
    runtime::EngineRuntime runtime_{};
    EditorViewport viewport_{};
    TransformGizmo gizmo_{};
    UiCanvas ui_{};
    LiveSceneSync sync_{};

    UndoStack undo_stack_{};
    std::vector<scene::SceneEntity> clipboard_;
    EditorPlayState play_state_ = EditorPlayState::Edit;
    PlayModeSnapshot play_snapshot_{};
    runtime::ReplayRecorder play_replay_recorder_{};
    runtime::ReplayPlayer play_replay_player_{};
    std::filesystem::path play_replay_path_;
    bool play_replay_recording_ = false;
    bool play_replay_playing_ = false;
    RecoveryJournal recovery_journal_{};
    std::optional<RecoveryPlan> pending_recovery_plan_;
    RecoveryStatus cached_recovery_status_{};
    std::optional<scene::SceneDocument> pending_recovery_doc_;

    ecs::Entity editor_camera_entity_ = ecs::Entity::null();
    ecs::Entity selected_entity_ = ecs::Entity::null();
    std::string selected_entity_name_;
    std::vector<std::string> selected_names_;
    std::unordered_set<std::string> selected_set_;

    std::unordered_set<std::string> collapsed_nodes_;
    std::string new_entity_name_ = "Entity";
    std::string status_message_ = "Ready";

    // Hierarchy drag-and-drop reparenting state
    std::string dragged_entity_name_;
    float hierarchy_drag_start_y_ = 0.0f;
    bool hierarchy_dragging_ = false;

    // Viewport marquee/box selection state
    bool marquee_pending_ = false;
    bool marquee_active_ = false;
    bool marquee_additive_ = false;
    Float2 marquee_start_{0.0f, 0.0f};
    Float2 marquee_end_{0.0f, 0.0f};

    // Coalesced gizmo & inspector undo drag tracking
    std::vector<GizmoDragSnapshot> gizmo_drag_before_;
    scene::SceneDocument gizmo_drag_before_doc_{};
    uint64_t gizmo_drag_merge_token_ = 0;
    bool gizmo_drag_pushed_ = false;
    std::optional<UndoStack::TransactionGuard> gizmo_drag_tx_;
    std::optional<LiveSceneSync::StateSnapshot> gizmo_drag_sync_snapshot_;
    uint64_t inspector_active_widget_ = 0;
    uint64_t inspector_merge_token_ = 0;

    // Asset Browser UI state
    std::filesystem::path asset_root_dir_;
    std::optional<assets::AssetType> asset_filter_;
    std::string asset_search_query_;
    assets::AssetUuid selected_asset_uuid_{};
    assets::TextureCompression asset_reimport_compression_ = assets::TextureCompression::None;
    bool asset_reimport_srgb_ = true;
    float asset_browser_scroll_y_ = 0.0f;

    // Rank 9 GLB export / 3-way reimport diff preview UI state
    std::optional<scene::GltfReimportDiff> last_reimport_diff_;
    std::filesystem::path pending_reimport_glb_path_;
    bool reimport_diff_visible_ = false;
    float reimport_diff_scroll_y_ = 0.0f;

    float hierarchy_scroll_y_ = 0.0f;
    float inspector_scroll_y_ = 0.0f;
    float inspector_last_content_h_ = 680.0f;
    uint32_t inspector_reflected_prop_count_ = 0u;
    uint64_t frame_count_ = 0;
    uint32_t current_frame_slot_ = 0;
    bool profiler_overlay_visible_ = false;
    bool upscaling_panel_visible_ = false;

    // Rank 10 Frame Debugger & Memory Visualizer panel state
    bool frame_debugger_visible_ = false;
    bool frame_debug_capture_pending_ = false;
    bool has_frame_capture_ = false;
    uint32_t frame_debugger_tab_ = 0u; // 0 = Passes, 1 = CPU Flame, 2 = Resources
    uint32_t frame_debugger_selected_pass_ = 0u;
    std::string frame_debug_preview_attachment_ = "HDR";
    std::string frame_debug_preview_pending_att_;
    core::FrameDebugCapture last_frame_capture_{};

    bool memory_visualizer_visible_ = false;
    bool memory_diff_mode_ = false;
    core::MemoryDebugSnapshot last_memory_snapshot_{};
    std::optional<core::MemoryDebugSnapshot> memory_baseline_snapshot_;

    terrain::TerrainBrushParams terrain_brush_params_{};
    terrain::FoliageBrushParams foliage_brush_params_{};

    // Rank 20 / Rank 11 P2 Visual Material Graph Editor & Real-Time Shader Debugger state
    bool material_editor_visible_ = false;
    bool material_graph_loaded_ = false;
    scene::MaterialGraph material_graph_{};
    std::filesystem::path material_graph_path_;
    std::string material_preview_entity_;
    uint64_t active_material_graph_id_ = 0u;
    NodeGraphCanvas material_graph_canvas_{};
    uint64_t material_drag_merge_token_ = 0u;
    uint32_t material_palette_category_ = 0u; // 0=Core, 1=Procedural, 2=UV/Geo, 3=Math, 4=Params
    uint32_t material_solo_node_id_ = 0u;
    bool material_solo_false_color_ = false;
    bool material_shader_debug_visible_ = false;
    uint32_t material_shader_debug_tab_ = 0u; // 0=GLSL+LineMap, 1=SPIR-V/Complexity, 2=Params
    bool last_material_used_fallback_ = false;
    scene::CompiledMaterialGraph last_compiled_material_{};
    std::vector<scene::MaterialCompileDiagnostic> last_material_diagnostics_;
    rhi::ShaderComplexityStats last_material_complexity_{};
    std::string last_material_disasm_;
    std::vector<std::pair<std::string, Float4>> material_live_param_overrides_;

    // Rank 21 Visual Animation Graph Editor state (reuses NodeGraphCanvas)
    bool anim_graph_editor_visible_ = false;
    bool anim_graph_loaded_ = false;
    animation::AnimGraph anim_graph_{};
    std::filesystem::path anim_graph_path_;
    std::string anim_preview_entity_;
    uint64_t active_anim_graph_id_ = 0u;
    float anim_scrub_time_sec_ = 0.0f;
    NodeGraphCanvas anim_graph_canvas_{};
    uint64_t anim_drag_merge_token_ = 0u;

    // Rank 24 / Rank 12 Cinematic Timeline & Curve Editor Panel state
    bool timeline_editor_visible_ = false;
    bool timeline_loaded_ = false;
    bool timeline_preview_playing_ = false;
    UiRect tb_vfx_rect_{};
    scene::SequenceDocument timeline_sequence_{};
    std::filesystem::path timeline_path_;
    float timeline_scrub_time_sec_ = 0.0f;
    TimelineEditorState timeline_state_{};

    // Rank 34 Visual Gameplay Blueprint Editor Panel state (reuses NodeGraphCanvas)
    bool blueprint_editor_visible_ = false;
    bool blueprint_graph_loaded_ = false;
    scripting::BlueprintGraph blueprint_graph_{};
    std::filesystem::path blueprint_path_;
    std::string blueprint_preview_entity_;
    uint64_t active_blueprint_script_id_ = 0u;
    NodeGraphCanvas blueprint_graph_canvas_{};
    uint64_t blueprint_drag_merge_token_ = 0u;
    scripting::BlueprintDebugger blueprint_debugger_{};

    bool profiler_owned_enable_ = false;
    bool profiler_used_by_editor_ = false;
    bool crash_reporter_owned_ = false;
    std::filesystem::path last_profiler_trace_path_;
    std::filesystem::path last_diagnostic_snapshot_path_;
    uint64_t plugin_panels_drawn_count_ = 0ULL;

    // Rank 16 Debug Visualization & Introspection state
    DebugViewMode debug_view_mode_ = DebugViewMode::Lit;
    DebugOverlayFlags debug_overlay_flags_ = DebugOverlayFlags::None;
    bool debug_toolbar_visible_ = false;
    bool scheduler_dag_visible_ = false;
    bool entity_watch_visible_ = false;
    float scheduler_dag_scroll_y_ = 0.0f;
    float entity_watch_scroll_y_ = 0.0f;
    const nav::NavMesh* debug_navmesh_ = nullptr;
    DebugDrawBatch debug_draw_batch_{};
    std::vector<std::string> watched_entity_names_;

    // Rank 18 VFX Authoring Inspector Drawer state
    bool vfx_inspector_visible_ = false;
    std::filesystem::path vfx_path_;
    ecs::Entity vfx_preview_entity_ = ecs::Entity::null();
    uint32_t vfx_selected_stage_ = 0u;
    std::string vfx_last_error_;
    bool vfx_status_ok_ = true;

    bool initialized_ = false;
};

} // namespace stratum::editor
