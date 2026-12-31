#pragma once

#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/debug_draw.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/editor/recovery_journal.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/render/hardware_validation.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/input_buffer.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/sequence_player.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/ui/ui_context.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::mcp {

struct ToolDefinition {
    std::string name;
    std::string description;
    scene::JsonValue input_schema;
};

struct UiWidgetSpec {
    std::string kind;   // "panel" | "label" | "button" | "slider" | "toggle" | "progress_bar" | "image" | "nineslice"
    std::string name;
    std::string parent;
    std::string text;
    std::string texture_uri;
    Float2 pos{16.0f, 16.0f};
    Float2 size{200.0f, 40.0f};
    Float2 anchor_min{0.0f, 0.0f};
    Float2 anchor_max{0.0f, 0.0f};
    Float2 pivot{0.0f, 0.0f};
    Float4 color{0.12f, 0.16f, 0.24f, 0.90f};
    float font_size = 18.0f;
    float value = 0.5f;
    float min_value = 0.0f;
    float max_value = 1.0f;
    bool checked = false;
    bool visible = true;
    int32_t z_order = 0;

    bool operator==(const UiWidgetSpec&) const = default;
};

struct PatchBuildResult {
    scene::SceneDocument candidate_doc{};
    std::vector<UiWidgetSpec> candidate_ui{};
    uint32_t ops_applied = 0;
    std::string label;
    scene::JsonValue diff{};
    bool ui_modified = false;
};

// Atomic transactional UndoStack command applying a complete SceneDocument transition.
// Shared between AuthoringSession (CLI / MCP) and EditorApp so all frontends use the
// exact same StagedScene + UndoStack semantics.
class ScenePatchCommand final : public editor::IEditorCommand {
public:
    ScenePatchCommand(scene::SceneDocument before_doc,
                      scene::SceneDocument after_doc,
                      std::string action_label = "Scene Patch");

    [[nodiscard]] Status execute(editor::EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(editor::EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override { return label_; }

    [[nodiscard]] const scene::SceneDocument& before_doc() const noexcept { return before_doc_; }
    [[nodiscard]] const scene::SceneDocument& after_doc() const noexcept { return after_doc_; }

private:
    [[nodiscard]] Status apply_doc(editor::EditorCommandContext& ctx,
                                   const scene::SceneDocument& target_doc) const;

    scene::SceneDocument before_doc_;
    scene::SceneDocument after_doc_;
    std::string label_;
};

// --- Shared Pure-CPU Scene Query / Diff / Patch Helpers (used by MCP, CLI, and EditorApp) ---

[[nodiscard]] Result<scene::JsonValue> query_scene_document(
    const scene::SceneDocument& doc,
    const scene::JsonValue& args,
    const ecs::World* live_world = nullptr,
    const scene::EntityMap* live_map = nullptr);

[[nodiscard]] scene::JsonValue diff_scene_documents(
    const scene::SceneDocument& before,
    const scene::SceneDocument& after);

[[nodiscard]] Result<PatchBuildResult> build_scene_patch(
    const scene::SceneDocument& current_doc,
    const scene::JsonValue& args,
    std::unique_ptr<editor::IEditorCommand>* out_cmd = nullptr,
    const std::vector<UiWidgetSpec>* current_ui = nullptr);

// --- Optional Headless GPU Backend Interface (implemented in stratum_mcp when Vulkan enabled) ---

struct RenderCaptureRequest {
    std::filesystem::path out_path;
    std::string camera_name;
    bool has_custom_pose = false;
    Float3 pos{0.0f, 3.0f, 8.0f};
    Float3 look_at{0.0f, 0.0f, 0.0f};
    float fov = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    uint32_t width = 640u;
    uint32_t height = 480u;
    bool nextgen = false;
    rhi::DebugViewMode debug_view = rhi::DebugViewMode::Lit;
    editor::DebugOverlayFlags debug_overlays = editor::DebugOverlayFlags::None;
    const physics::PhysicsWorld* debug_physics = nullptr;
    const nav::NavMesh* debug_navmesh = nullptr;
    const nav::CrowdManager* debug_crowd = nullptr;
    const ai::AiSystem* debug_ai = nullptr;
    const runtime::WorldStreamer* debug_world_streamer = nullptr;
    std::filesystem::path reference_path;
    std::filesystem::path diff_out_path;
};

struct RenderCaptureResponse {
    std::filesystem::path output_path;
    uint32_t width = 0;
    uint32_t height = 0;
    std::string camera_used;
    std::string debug_view_used = "lit";
    uint32_t debug_overlay_lines = 0u;
    bool has_ui_overlay = false;
    bool has_diff = false;
    bool dimensions_match = false;
    double ssim = 0.0;
    double psnr_db = 0.0;
    double mae = 0.0;
    uint8_t max_channel_diff = 0;
};

struct GpuProfileSample {
    bool gpu_active = false;
    uint32_t frames = 0;              // Frames actually timed
    uint32_t measured_gpu_frames = 0; // Frames with a resolved GPU timestamp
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
    uint32_t main_draws = 0;
    uint32_t shadow_draws = 0;
    uint64_t vram_used_bytes = 0;
    uint64_t peak_vram_bytes = 0;
    uint64_t vram_budget_bytes = 0;
    bool pipeline_cache_warm = false;
    uint64_t pipeline_cache_bytes = 0;
    double pipeline_cache_warm_load_ms = 0.0;
    bool pipeline_cache_rebuilt = false;
    core::PipelineHitchStats pipeline_hitch{};
    uint32_t vendor_id = 0u;
    uint32_t device_id = 0u;
    std::string device_name;
    std::string backend = "vulkan";
};

struct RenderCapabilitiesRequest {
    rhi::VkDeviceSelection device_selection{};
    bool nextgen = false;
    bool p3_all = false;
    bool prefer_mesh_shaders = true;
    std::string upscaler_backend = "auto";
    std::string upscaler_quality = "quality";
    uint32_t upscaler_circuit_breaker_threshold = 1u;
    uint32_t probe_frames = 0u;
    bool enable_sync_validation = false;
    const plugin::PluginManager* plugin_manager = nullptr;
};

struct FrameDebugMcpRequest {
    uint32_t width = 640u;
    uint32_t height = 480u;
    bool nextgen = false;
    bool p3_all = false;
    bool enable_upscaling = false;
    std::string upscaler_backend;
    std::string upscaler_quality;
    uint32_t upscaler_circuit_breaker_threshold = 1u;
    uint32_t warmup_frames = 1u;
    rhi::VkDeviceSelection device_selection{};
    core::FrameDebugCaptureOptions capture_opts{};
    const plugin::PluginManager* plugin_manager = nullptr;
};

class IMcpGpuBackend {
public:
    virtual ~IMcpGpuBackend() = default;

    [[nodiscard]] virtual Result<RenderCaptureResponse> capture_render(
        const scene::SceneDocument& doc,
        ecs::World& world,
        assets::AssetRegistry& assets,
        ui::UiContext* ui_ctx,
        const RenderCaptureRequest& req) = 0;

    [[nodiscard]] virtual Result<GpuProfileSample> profile_frames(
        const scene::SceneDocument& doc,
        ecs::World& world,
        assets::AssetRegistry& assets,
        ui::UiContext* ui_ctx,
        uint32_t frames,
        uint32_t width,
        uint32_t height,
        bool nextgen) = 0;

    [[nodiscard]] virtual Result<rhi::HardwareFeatureReport> query_capabilities(
        const RenderCapabilitiesRequest& req) {
        (void)req;
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "GPU capability probing unavailable on this backend"));
    }

    [[nodiscard]] virtual Result<core::FrameDebugCapture> capture_frame_debug(
        const scene::SceneDocument& doc,
        ecs::World& world,
        assets::AssetRegistry& assets,
        ui::UiContext* ui_ctx,
        const FrameDebugMcpRequest& req) {
        (void)doc;
        (void)world;
        (void)assets;
        (void)ui_ctx;
        (void)req;
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "GPU frame debug capture unavailable on this backend"));
    }

    [[nodiscard]] virtual Result<core::MemoryDebugSnapshot> capture_gpu_memory_snapshot(
        const scene::SceneDocument& doc,
        ecs::World& world,
        assets::AssetRegistry& assets,
        ui::UiContext* ui_ctx,
        uint32_t width,
        uint32_t height,
        bool nextgen,
        const rhi::VkDeviceSelection& device_selection,
        std::string_view label) {
        (void)doc;
        (void)world;
        (void)assets;
        (void)ui_ctx;
        (void)width;
        (void)height;
        (void)nextgen;
        (void)device_selection;
        (void)label;
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "GPU memory snapshot unavailable on this backend"));
    }

    [[nodiscard]] virtual Result<render::HardwareRenderValidationReport> validate_hardware(
        const render::HardwareRenderValidationConfig& config) {
        (void)config;
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "GPU hardware rendering validation unavailable on this backend"));
    }
};

// --- AuthoringSession (owns scene state, UndoStack, checkpoints, isolated Play mode, and all 14 tools) ---

enum class SessionDiskBaseState : uint8_t {
    Unbound = 0,       // No bound scene_path on disk
    Absent = 1,        // Bound to a scene_path that did not exist when opened -> MustBeAbsent
    KnownRevision = 2  // Bound to a scene_path with a known canonical base_revision_ -> ExpectedRevision
};

struct AuthoringSessionConfig {
    std::filesystem::path project_dir;
    std::filesystem::path scene_path;
    std::filesystem::path recovery_dir;
    bool auto_save = false;
    bool headless = true;
    bool allow_missing_scene = false;
    bool attach_recovery_journal = false;
};

class AuthoringSession {
public:
    AuthoringSession() = default;
    ~AuthoringSession() { shutdown(); }

    AuthoringSession(const AuthoringSession&) = delete;
    AuthoringSession& operator=(const AuthoringSession&) = delete;

    [[nodiscard]] Status init(const AuthoringSessionConfig& cfg = {});
    void shutdown() noexcept;

    void set_gpu_backend(std::unique_ptr<IMcpGpuBackend> backend) noexcept {
        gpu_backend_ = std::move(backend);
    }
    [[nodiscard]] bool has_gpu_backend() const noexcept { return gpu_backend_ != nullptr; }

    void set_world_streamer(const runtime::WorldStreamer* streamer) noexcept {
        world_streamer_ = streamer;
    }
    [[nodiscard]] const runtime::WorldStreamer* world_streamer() const noexcept {
        return world_streamer_;
    }

    void set_sequence_player(const runtime::SequencePlayer* player) noexcept {
        sequence_player_ = player;
    }
    [[nodiscard]] const runtime::SequencePlayer* sequence_player() const noexcept {
        return sequence_player_;
    }

    void set_plugin_manager(plugin::PluginManager* mgr) noexcept {
        plugin_manager_ = mgr;
    }
    [[nodiscard]] plugin::PluginManager* plugin_manager() noexcept {
        return plugin_manager_;
    }
    [[nodiscard]] const plugin::PluginManager* plugin_manager() const noexcept {
        return plugin_manager_;
    }

    // Dispatches built-in 14 tools plus any dynamically registered plugin MCP tools.
    [[nodiscard]] std::vector<ToolDefinition> all_tool_definitions() const;
    [[nodiscard]] bool is_known_tool_in_session(std::string_view tool_name) const noexcept;

    [[nodiscard]] Status load_scene(const std::filesystem::path& path);
    [[nodiscard]] Status load_scene_document(const scene::SceneDocument& doc,
                                             const std::filesystem::path& base_dir = {});
    [[nodiscard]] Status save_scene(const std::filesystem::path& path = {},
                                    std::string_view expected_disk_rev = {},
                                    bool force = false);
    [[nodiscard]] Status save_scene(const std::filesystem::path& path,
                                    const scene::SceneWriteCondition& condition,
                                    scene::SaveConflictInfo* out_conflict = nullptr);
    [[nodiscard]] Result<scene::SceneMergeResult> merge_with_disk_and_save(
        const std::filesystem::path& path = {});

    // Dispatches any of the 14 structured authoring & debugging tools.
    [[nodiscard]] Result<scene::JsonValue> call_tool(std::string_view tool_name,
                                                     const scene::JsonValue& args);

    [[nodiscard]] static std::vector<ToolDefinition> tool_definitions();
    [[nodiscard]] static bool is_known_tool(std::string_view tool_name) noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool is_playing() const noexcept { return play_.active; }
    [[nodiscard]] const std::filesystem::path& project_dir() const noexcept { return project_dir_; }
    [[nodiscard]] const std::filesystem::path& scene_path() const noexcept { return scene_path_; }
    [[nodiscard]] const scene::SceneDocument& scene_doc() const noexcept { return doc_; }
    [[nodiscard]] scene::SceneRevision current_revision() const {
        return scene::compute_scene_revision(doc_);
    }
    [[nodiscard]] const scene::SceneRevision& base_revision() const noexcept { return base_revision_; }
    [[nodiscard]] SessionDiskBaseState disk_base_state() const noexcept { return disk_base_state_; }
    [[nodiscard]] bool expect_disk_absent() const noexcept {
        return disk_base_state_ == SessionDiskBaseState::Absent;
    }
    [[nodiscard]] const editor::UndoStack& undo_stack() const noexcept { return undo_stack_; }
    [[nodiscard]] const ui::UiContext& ui() const noexcept {
        return (play_.active && play_.session.ui_context() != nullptr) ? *play_.session.ui_context() : edit_ui_;
    }
    [[nodiscard]] runtime::SimulationSession* play_session() noexcept {
        return play_.active ? &play_.session : nullptr;
    }
    [[nodiscard]] const runtime::SimulationSession* play_session() const noexcept {
        return play_.active ? &play_.session : nullptr;
    }
    [[nodiscard]] const ecs::World& edit_world() const noexcept { return edit_world_; }
    [[nodiscard]] assets::AssetRegistry& edit_assets() noexcept { return edit_assets_; }
    [[nodiscard]] const assets::AssetRegistry& edit_assets() const noexcept { return edit_assets_; }
    [[nodiscard]] const physics::PhysicsWorld& edit_physics() const noexcept { return edit_physics_; }
    [[nodiscard]] const std::vector<UiWidgetSpec>& ui_specs() const noexcept { return ui_specs_; }
    [[nodiscard]] uint64_t compute_edit_state_hash() const noexcept {
        return runtime::compute_simulation_state_hash(edit_world_, edit_physics_);
    }
    void set_auto_save(bool enable) noexcept { auto_save_ = enable; }
    [[nodiscard]] bool auto_save() const noexcept { return auto_save_; }
    void set_lock_options(const scene::SceneLockOptions& opts) noexcept { lock_options_ = opts; }
    [[nodiscard]] const scene::SceneLockOptions& lock_options() const noexcept { return lock_options_; }
    [[nodiscard]] editor::RecoveryJournal& recovery_journal() noexcept { return recovery_journal_; }
    [[nodiscard]] const editor::RecoveryJournal& recovery_journal() const noexcept { return recovery_journal_; }
    [[nodiscard]] bool has_pending_recovery() const noexcept { return pending_recovery_plan_.has_value(); }

private:
    struct CheckpointSnapshot {
        scene::SceneDocument doc{};
        std::vector<UiWidgetSpec> ui_specs;
        bool verify_external_deps = true;
    };

    struct RecordedPhysicsEvent {
        uint64_t tick = 0;
        physics::ContactEventType type = physics::ContactEventType::Enter;
        physics::BodyHandle body_a = physics::kInvalidBody;
        physics::BodyHandle body_b = physics::kInvalidBody;
        std::string entity_a;
        std::string entity_b;
        Vec3 normal{0.0f, 1.0f, 0.0f};
        Vec3 point{0.0f, 0.0f, 0.0f};
        float impulse = 0.0f;
        bool is_trigger = false;
    };

    struct PlaySession {
        bool active = false;
        bool paused = false;
        double time_scale = 1.0;
        scene::SceneDocument authoring_snapshot{};
        runtime::SimulationSession session{};
        std::vector<RecordedPhysicsEvent> events;
        runtime::ReplayRecorder replay_recorder{};
        runtime::ReplayPlayer replay_player{};
        std::filesystem::path replay_path;
        bool playing_replay = false;

        void reset() noexcept;
    };

    [[nodiscard]] std::filesystem::path resolve_base_dir() const;
    [[nodiscard]] scene::SceneWriteCondition default_write_condition_for_path(
        const std::filesystem::path& target,
        std::string_view explicit_expected_rev = {},
        bool force = false) const;
    void ensure_asset_database();
    void reset_session_state() noexcept;
    [[nodiscard]] editor::EditorCommandContext make_command_context();
    [[nodiscard]] Status rebuild_edit_world_from_doc(const scene::SceneDocument& next_doc,
                                                     bool verify_external_deps = true);
    void sync_edit_physics_from_world();
    void rebuild_ui_context(ui::UiContext& ctx,
                            assets::AssetRegistry& assets,
                            const std::vector<UiWidgetSpec>& specs,
                            uint32_t width = 640u,
                            uint32_t height = 480u);
    [[nodiscard]] std::string entity_name_for(const ecs::World& world,
                                              ecs::Entity e) const;

    // 14 exact tool handlers
    [[nodiscard]] Result<scene::JsonValue> tool_scene_query(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_scene_patch(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_scene_diff(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_scene_rollback(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_asset_import(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_asset_export_gltf(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_asset_reimport_diff(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_asset_query(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_runtime_play(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_runtime_step(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_runtime_inspect(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_runtime_assert(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_render_capture(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_render_capabilities(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_render_validate_hardware(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_physics_debug(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_profiler_capture(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_profiler_frame_capture(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_memory_snapshot(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_editor_undo(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_editor_journal_status(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_editor_recover(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_project_package(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_blueprint_inspect(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_blueprint_edit(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_blueprint_compile(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_material_inspect(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_material_debug(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_sequence_inspect(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_sequence_edit(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_vfx_inspect(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_vfx_edit(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_debug_trace_entity(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_debug_timeline_query(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_debug_state_diff(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_debug_why_failed(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_debug_repro_bundle(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_schema_components(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_diagnostic_snapshot(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_world_lease_acquire(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_world_lease_release(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_world_lease_status(const scene::JsonValue& args);
    [[nodiscard]] Result<scene::JsonValue> tool_world_layer_commit(const scene::JsonValue& args);

    bool initialized_ = false;
    bool auto_save_ = false;
    bool headless_ = true;
    bool attach_recovery_journal_ = false;
    bool edit_verify_external_deps_ = true;
    scene::SceneLockOptions lock_options_{};
    std::filesystem::path project_dir_;
    std::filesystem::path scene_path_;
    std::filesystem::path recovery_dir_;
    editor::RecoveryJournal recovery_journal_{};
    std::optional<editor::RecoveryPlan> pending_recovery_plan_;

    scene::SceneDocument doc_{};
    scene::SceneDocument base_doc_{};
    scene::SceneRevision base_revision_{};
    bool has_base_doc_ = false;
    SessionDiskBaseState disk_base_state_ = SessionDiskBaseState::Unbound;
    ecs::World edit_world_{};
    assets::AssetDatabase asset_db_{};
    assets::AssetRegistry edit_assets_{};
    scene::EntityMap edit_entity_map_{};
    physics::PhysicsWorld edit_physics_{};
    ui::UiContext edit_ui_{};
    std::vector<UiWidgetSpec> ui_specs_;

    editor::UndoStack undo_stack_{};
    std::unordered_map<std::string, CheckpointSnapshot> checkpoints_;
    std::unordered_map<std::string, core::MemoryDebugSnapshot> memory_snapshots_;
    PlaySession play_{};
    std::unique_ptr<IMcpGpuBackend> gpu_backend_;
    const runtime::WorldStreamer* world_streamer_ = nullptr;
    const runtime::SequencePlayer* sequence_player_ = nullptr;
    scene::SequenceDocument active_sequence_doc_{};
    std::filesystem::path active_sequence_path_;
    plugin::PluginManager* plugin_manager_ = nullptr;
};

} // namespace stratum::mcp
