#pragma once

#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_ui.hpp"
#include "stratum/editor/editor_viewport.hpp"
#include "stratum/editor/gizmo.hpp"
#include "stratum/editor/scene_sync.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/scene.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace stratum::editor {

struct EditorConfig {
    bool headless = true;
    uint32_t width = 1280;
    uint32_t height = 720;
    std::filesystem::path scene_path;
    bool enable_validation = false;
    bool auto_save = true;
    bool poll_disk = true;
    bool nextgen_rendering = false;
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

    [[nodiscard]] Status save_scene();
    [[nodiscard]] Result<bool> poll_disk_changes();

    [[nodiscard]] Status add_entity(const scene::SceneEntity& desc);
    [[nodiscard]] Status remove_selected_entity();
    [[nodiscard]] Status reparent_entity(std::string_view child, std::string_view new_parent);
    [[nodiscard]] Status commit_inspector_mutation();

    void select_entity(std::string_view name);
    void select_entity(ecs::Entity entity);
    void clear_selection() noexcept;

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
    [[nodiscard]] assets::EvictionReport evict_unused_assets(uint32_t* out_evicted_gpu_textures = nullptr);
    [[nodiscard]] assets::AssetDatabase& asset_database() noexcept { return asset_db_; }
    [[nodiscard]] const assets::AssetDatabase& asset_database() const noexcept { return asset_db_; }
    [[nodiscard]] UiRect asset_browser_rect() const noexcept;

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
    [[nodiscard]] bool sim_running() const noexcept { return initialized_ && !runtime_.clock().is_paused(); }
    void set_sim_running(bool running);

private:
    static void overlay_callback(const render::OverlayRenderContext& ctx, void* user_data);
    void render_overlay(const render::OverlayRenderContext& ctx);

    void build_ui();
    void build_toolbar_ui();
    void build_hierarchy_ui();
    void build_inspector_ui();
    void build_asset_browser_ui();
    void handle_viewport_interaction(float dt);
    void resolve_selection_after_reconcile();
    void ensure_editor_camera();
    [[nodiscard]] UiRect viewport_rect() const noexcept;
    [[nodiscard]] scene::SceneEntity* find_doc_entity(std::string_view name) noexcept;

    EditorConfig config_{};
    assets::AssetDatabase asset_db_{};
    runtime::EngineRuntime runtime_{};
    EditorViewport viewport_{};
    TransformGizmo gizmo_{};
    UiCanvas ui_{};
    LiveSceneSync sync_{};

    ecs::Entity editor_camera_entity_ = ecs::Entity::null();
    ecs::Entity selected_entity_ = ecs::Entity::null();
    std::string selected_entity_name_;
    std::unordered_set<std::string> collapsed_nodes_;
    std::string new_entity_name_ = "Entity";
    std::string status_message_ = "Ready";

    // Asset Browser UI state
    std::filesystem::path asset_root_dir_;
    std::optional<assets::AssetType> asset_filter_;
    std::string asset_search_query_;
    assets::AssetUuid selected_asset_uuid_{};
    assets::TextureCompression asset_reimport_compression_ = assets::TextureCompression::None;
    bool asset_reimport_srgb_ = true;
    float asset_browser_scroll_y_ = 0.0f;

    float hierarchy_scroll_y_ = 0.0f;
    float inspector_scroll_y_ = 0.0f;
    uint64_t frame_count_ = 0;
    uint32_t current_frame_slot_ = 0;
    bool initialized_ = false;
};

} // namespace stratum::editor
