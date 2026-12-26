#include "stratum/editor/editor_app.hpp"
#include "stratum/core/log.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>

namespace stratum::editor {

EditorApp::~EditorApp() {
    shutdown();
}

Status EditorApp::init(const EditorConfig& config) {
    shutdown();

    if (config.width == 0 || config.height == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "EditorApp dimensions must be non-zero"));
    }

    config_ = config;

    runtime::RuntimeConfig rcfg{};
    rcfg.headless = config_.headless;
    rcfg.enable_renderer = true;
    rcfg.width = config_.width;
    rcfg.height = config_.height;
    rcfg.title = "Stratum Editor";
    rcfg.resizable = true;
    rcfg.enable_validation = config_.enable_validation;
    rcfg.nextgen = config_.nextgen_rendering;
    rcfg.enable_audio = false;
    rcfg.enable_animation = true;
    rcfg.enable_scripts = true;
    rcfg.start_paused = true;
    rcfg.defer_input_begin_frame = true;
    rcfg.quit_on_escape = false;
    rcfg.scene_path = config_.scene_path;

    runtime::RuntimeHooks hooks{};
    hooks.on_frame_input = [this](runtime::EngineRuntime& rt, float raw_dt) {
        build_ui();
        handle_viewport_interaction(raw_dt);
        viewport_.sync_to_camera_entity(rt.world(), editor_camera_entity_);
    };
    hooks.on_variable_update = [this](runtime::EngineRuntime& rt, float /*raw_dt*/, float /*alpha*/) {
        if (rt.clock().last_substeps() > 0) {
            for (scene::SceneEntity& se : rt.scene_doc().entities) {
                auto it = rt.entity_map().entities.find(se.name);
                if (it != rt.entity_map().entities.end()) {
                    LiveSceneSync::sync_ecs_transform_to_doc(rt.world(), it->second, se);
                }
            }
        }
        current_frame_slot_ = static_cast<uint32_t>(
            rt.renderer().frame_index() % render::Renderer::kMaxFramesInFlight);
    };

    if (auto st = runtime_.init(rcfg, std::move(hooks)); !st) {
        shutdown();
        return st;
    }

    if (config_.scene_path.empty()) {
        scene::SceneDocument default_doc{};
        default_doc.name = "EditorScene";
        scene::SceneCamera cam{};
        cam.name = "EditorCamera";
        cam.pos = Float3{6.0f, 5.0f, 10.0f};
        cam.look_at = Float3{0.0f, 0.0f, 0.0f};
        cam.primary = true;
        default_doc.cameras.push_back(cam);

        scene::SceneLight sun{};
        sun.name = "Sun";
        default_doc.lights.push_back(sun);

        if (auto st = runtime_.load_scene_document(default_doc); !st) {
            shutdown();
            return st;
        }
    }

    runtime_.renderer().set_overlay_callback(&EditorApp::overlay_callback, this);

    // Initialize viewport from primary SceneCamera (if present) and bind editor camera entity
    for (const scene::SceneCamera& sc : runtime_.scene_doc().cameras) {
        if (sc.primary) {
            viewport_.sync_from_scene_camera(sc);
            break;
        }
    }
    ensure_editor_camera();
    viewport_.sync_to_camera_entity(runtime_.world(), editor_camera_entity_);

    auto* vk_ctx = const_cast<rhi::VkContext*>(&runtime_.renderer().context());
    const VkFormat color_fmt = config_.headless ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_B8G8R8A8_UNORM;
    if (auto st = ui_.init(vk_ctx, color_fmt); !st) {
        shutdown();
        return st;
    }
    if (auto st = gizmo_.init(vk_ctx, color_fmt, VK_FORMAT_D32_SFLOAT); !st) {
        shutdown();
        return st;
    }

    if (!config_.scene_path.empty()) {
        (void)sync_.bind_file(config_.scene_path);
    }

    selected_entity_ = ecs::Entity::null();
    selected_entity_name_.clear();
    frame_count_ = 0;
    status_message_ = "Ready";
    initialized_ = true;
    return {};
}

void EditorApp::ensure_editor_camera() {
    auto& world = runtime_.world();
    ecs::Entity found_primary = ecs::Entity::null();
    ecs::Entity found_any = ecs::Entity::null();
    world.each<ecs::CameraComponent, ecs::TransformComponent>(
        [&](ecs::Entity e, const ecs::CameraComponent& cc, const ecs::TransformComponent&) {
            if (!found_any.is_valid()) {
                found_any = e;
            }
            if (cc.primary && !found_primary.is_valid()) {
                found_primary = e;
            }
        });

    if (found_primary.is_valid()) {
        editor_camera_entity_ = found_primary;
        return;
    }
    if (found_any.is_valid()) {
        if (auto* cc = world.get<ecs::CameraComponent>(found_any)) {
            cc->primary = true;
        }
        editor_camera_entity_ = found_any;
        return;
    }

    editor_camera_entity_ = world.create_entity();
    ecs::NameComponent nc{};
    nc.set_name("__EditorCamera");
    world.add_component(editor_camera_entity_, nc);
    world.add_component(editor_camera_entity_, ecs::TransformComponent{});
    ecs::CameraComponent cc{};
    cc.primary = true;
    world.add_component(editor_camera_entity_, cc);
}

UiRect EditorApp::viewport_rect() const noexcept {
    const float w = static_cast<float>(config_.width);
    const float h = static_cast<float>(config_.height);
    const float vx = std::min(kHierarchyWidth, w * 0.25f);
    const float vw = std::max(1.0f, w - vx - std::min(kInspectorWidth, w * 0.30f));
    const float vy = std::min(kToolbarHeight, h * 0.1f);
    const float vh = std::max(1.0f, h - vy);
    return UiRect{vx, vy, vw, vh};
}

scene::SceneEntity* EditorApp::find_doc_entity(std::string_view name) noexcept {
    for (scene::SceneEntity& se : runtime_.scene_doc().entities) {
        if (se.name == name) {
            return &se;
        }
    }
    return nullptr;
}

void EditorApp::select_entity(std::string_view name) {
    auto it = runtime_.entity_map().entities.find(std::string(name));
    if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
        selected_entity_ = it->second;
        selected_entity_name_ = std::string(name);
    } else {
        clear_selection();
    }
}

void EditorApp::select_entity(ecs::Entity entity) {
    if (!runtime_.world().is_alive(entity)) {
        clear_selection();
        return;
    }
    for (const auto& [name, ent] : runtime_.entity_map().entities) {
        if (ent == entity) {
            selected_entity_ = entity;
            selected_entity_name_ = name;
            return;
        }
    }
    if (const auto* nc = runtime_.world().get<ecs::NameComponent>(entity)) {
        selected_entity_ = entity;
        selected_entity_name_ = std::string(nc->view());
        return;
    }
    clear_selection();
}

void EditorApp::clear_selection() noexcept {
    selected_entity_ = ecs::Entity::null();
    selected_entity_name_.clear();
    gizmo_.end_drag();
}

void EditorApp::resolve_selection_after_reconcile() {
    if (selected_entity_name_.empty()) {
        clear_selection();
        return;
    }
    auto it = runtime_.entity_map().entities.find(selected_entity_name_);
    if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
        selected_entity_ = it->second;
    } else {
        clear_selection();
    }
}

Status EditorApp::save_scene() {
    if (config_.scene_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No scene_path configured for EditorApp"));
    }
    if (auto st = scene::validate_scene(runtime_.scene_doc()); !st) {
        status_message_ = "Invalid scene: " + st.error().message;
        return st;
    }
    Status st = sync_.save_atomic(config_.scene_path, runtime_.scene_doc());
    status_message_ = st ? "Saved scene" : ("Save failed: " + st.error().message);
    return st;
}

Result<bool> EditorApp::poll_disk_changes() {
    if (config_.scene_path.empty()) {
        return false;
    }
    auto res = sync_.poll_disk_changes(runtime_, scene::ReconcileOptions{true, true});
    if (!res) {
        status_message_ = "Reload failed: " + res.error().message;
        log_warn("Editor", "{}", status_message_);
        return res;
    }
    if (*res) {
        resolve_selection_after_reconcile();
        ensure_editor_camera();
        status_message_ = "Reloaded from disk";
    } else if (sync_.last_failed_hash() == 0 && status_message_.starts_with("Reload failed:")) {
        status_message_ = "Ready";
    }
    return res;
}

Status EditorApp::add_entity(const scene::SceneEntity& desc) {
    Status st = LiveSceneSync::add_entity(
        runtime_.scene_doc(), runtime_.world(), runtime_.assets(), runtime_.entity_map(),
        desc, config_.scene_path.parent_path());
    if (!st) {
        status_message_ = st.error().message;
        return st;
    }
    select_entity(desc.name);
    if (config_.auto_save && !config_.scene_path.empty()) {
        return save_scene();
    }
    sync_.mark_dirty();
    return {};
}

Status EditorApp::remove_selected_entity() {
    if (selected_entity_name_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    const std::string target = selected_entity_name_;
    clear_selection();
    Status st = LiveSceneSync::remove_entity(
        runtime_.scene_doc(), runtime_.world(), runtime_.entity_map(), target);
    if (!st) {
        status_message_ = st.error().message;
        return st;
    }
    if (config_.auto_save && !config_.scene_path.empty()) {
        return save_scene();
    }
    sync_.mark_dirty();
    return {};
}

Status EditorApp::reparent_entity(std::string_view child, std::string_view new_parent) {
    Status st = LiveSceneSync::reparent_entity(
        runtime_.scene_doc(), runtime_.world(), runtime_.entity_map(), child, new_parent);
    if (!st) {
        status_message_ = st.error().message;
        return st;
    }
    if (config_.auto_save && !config_.scene_path.empty()) {
        return save_scene();
    }
    sync_.mark_dirty();
    return {};
}

Status EditorApp::commit_inspector_mutation() {
    return sync_.apply_editor_mutation(
        runtime_.scene_doc(), runtime_.world(), runtime_.assets(), runtime_.entity_map(),
        config_.scene_path, config_.scene_path.parent_path(),
        config_.auto_save && !config_.scene_path.empty());
}

void EditorApp::build_toolbar_ui() {
    const float w = static_cast<float>(config_.width);
    ui_.register_blocker_rect(0.0f, 0.0f, w, kToolbarHeight);
    ui_.add_rect_filled(0.0f, 0.0f, w, kToolbarHeight, pack_rgba(30, 34, 42, 245));
    ui_.add_rect_border(0.0f, 0.0f, w, kToolbarHeight, 1.0f, pack_rgba(62, 70, 86, 255));

    float x = 8.0f;
    if (ui_.button("tb_move", "Move", x, 4.0f, 62.0f, 24.0f, gizmo_.mode == GizmoMode::Translate)) {
        gizmo_.mode = GizmoMode::Translate;
    }
    x += 68.0f;
    if (ui_.button("tb_rot", "Rotate", x, 4.0f, 68.0f, 24.0f, gizmo_.mode == GizmoMode::Rotate)) {
        gizmo_.mode = GizmoMode::Rotate;
    }
    x += 74.0f;
    if (ui_.button("tb_scale", "Scale", x, 4.0f, 64.0f, 24.0f, gizmo_.mode == GizmoMode::Scale)) {
        gizmo_.mode = GizmoMode::Scale;
    }
    x += 76.0f;
    if (ui_.button("tb_snap", gizmo_.snap_enabled ? "Snap:ON" : "Snap:OFF", x, 4.0f, 80.0f, 24.0f, gizmo_.snap_enabled)) {
        gizmo_.snap_enabled = !gizmo_.snap_enabled;
    }
    x += 88.0f;
    const bool running = sim_running();
    if (ui_.button("tb_sim", running ? "Pause" : "Play", x, 4.0f, 64.0f, 24.0f, running)) {
        set_sim_running(!running);
    }
    x += 72.0f;
    if (ui_.button("tb_save", "Save", x, 4.0f, 60.0f, 24.0f, sync_.is_dirty())) {
        (void)save_scene();
    }
    x += 72.0f;
    ui_.add_text(x, 12.0f, status_message_, pack_rgba(180, 195, 215, 255), 1.0f);
}

void EditorApp::build_hierarchy_ui() {
    const float h = static_cast<float>(config_.height);
    const float panel_h = std::max(64.0f, h - kToolbarHeight);
    ui_.begin_panel("Hierarchy", 0.0f, kToolbarHeight, kHierarchyWidth, panel_h);

    float y = kToolbarHeight + 30.0f;
    (void)ui_.text_input("hier_new_name", "New", 8.0f, y, 134.0f, 22.0f, new_entity_name_);
    if (ui_.button("hier_add", "+Add", 148.0f, y, 42.0f, 22.0f)) {
        std::string unique = new_entity_name_.empty() ? std::string("Entity") : new_entity_name_;
        int suffix = 1;
        while (find_doc_entity(unique) != nullptr) {
            unique = std::format("{}_{}", new_entity_name_.empty() ? "Entity" : new_entity_name_, suffix++);
        }
        scene::SceneEntity ne{};
        ne.name = unique;
        ne.mesh = "proc://cube";
        ne.material = scene::SceneMaterial{};
        (void)add_entity(ne);
    }
    if (ui_.button("hier_del", "Del", 194.0f, y, 38.0f, 22.0f)) {
        (void)remove_selected_entity();
    }

    y += 28.0f;
    const float list_h = std::max(32.0f, (kToolbarHeight + panel_h) - y - 6.0f);

    struct TreeEntry {
        const scene::SceneEntity* entity = nullptr;
        uint32_t depth = 0;
        bool has_children = false;
    };
    const auto& doc = runtime_.scene_doc();
    std::vector<TreeEntry> rows;
    rows.reserve(doc.entities.size());

    auto has_child_fn = [&](std::string_view name) {
        for (const scene::SceneEntity& se : doc.entities) {
            if (se.parent == name) return true;
        }
        return false;
    };

    auto append_children = [&](auto& self, std::string_view parent_name, uint32_t depth) -> void {
        for (const scene::SceneEntity& se : doc.entities) {
            if (se.parent != parent_name) continue;
            const bool hc = has_child_fn(se.name);
            rows.push_back(TreeEntry{&se, depth, hc});
            if (hc && collapsed_nodes_.find(se.name) == collapsed_nodes_.end()) {
                self(self, se.name, depth + 1);
            }
        }
    };
    append_children(append_children, "", 0);

    const float row_h = 22.0f;
    const float content_h = static_cast<float>(rows.size()) * row_h;
    ui_.begin_scroll_region("hier_scroll", 4.0f, y, kHierarchyWidth - 8.0f, list_h,
                            hierarchy_scroll_y_, content_h);

    float ry = y - hierarchy_scroll_y_;
    for (const TreeEntry& row : rows) {
        if (ry + row_h >= y && ry <= y + list_h) {
            bool expanded = (collapsed_nodes_.find(row.entity->name) == collapsed_nodes_.end());
            const bool was_expanded = expanded;
            const bool sel = (row.entity->name == selected_entity_name_);
            const std::string row_id = "tree_" + row.entity->name;
            if (ui_.tree_row(row_id, row.entity->name, row.depth, sel, row.has_children,
                             expanded, 6.0f, ry, kHierarchyWidth - 16.0f, row_h)) {
                select_entity(row.entity->name);
            }
            if (expanded != was_expanded) {
                if (expanded) {
                    collapsed_nodes_.erase(row.entity->name);
                } else {
                    collapsed_nodes_.insert(row.entity->name);
                }
            }
        }
        ry += row_h;
    }

    ui_.end_scroll_region();
    ui_.end_panel();
}

void EditorApp::build_inspector_ui() {
    const float w = static_cast<float>(config_.width);
    const float h = static_cast<float>(config_.height);
    const float px = std::max(0.0f, w - kInspectorWidth);
    const float panel_h = std::max(64.0f, h - kToolbarHeight);

    ui_.begin_panel("Inspector", px, kToolbarHeight, kInspectorWidth, panel_h);

    if (selected_entity_name_.empty()) {
        ui_.add_text(px + 12.0f, kToolbarHeight + 36.0f, "No entity selected",
                     pack_rgba(155, 165, 185, 255), 1.0f);
        ui_.end_panel();
        return;
    }

    scene::SceneEntity* se = find_doc_entity(selected_entity_name_);
    if (!se) {
        ui_.add_text(px + 12.0f, kToolbarHeight + 36.0f, "Selected entity missing",
                     pack_rgba(220, 140, 140, 255), 1.0f);
        ui_.end_panel();
        return;
    }

    const float view_y = kToolbarHeight + 28.0f;
    const float view_h = std::max(32.0f, (kToolbarHeight + panel_h) - view_y - 6.0f);
    const float content_h = 460.0f;
    ui_.begin_scroll_region("insp_scroll", px + 4.0f, view_y, kInspectorWidth - 8.0f, view_h,
                            inspector_scroll_y_, content_h);

    bool mutated = false;
    float y = view_y + 4.0f - inspector_scroll_y_;
    const float x = px + 10.0f;
    const float full_w = kInspectorWidth - 24.0f;
    const float col_w = (full_w - 8.0f) / 3.0f;

    ui_.add_text(x, y, "Entity: " + se->name, pack_rgba(240, 245, 255, 255), 1.0f);
    y += 18.0f;
    if (!se->parent.empty()) {
        ui_.add_text(x, y, "Parent: " + se->parent, pack_rgba(175, 190, 210, 255), 1.0f);
        y += 16.0f;
    }

    // Transform
    ui_.add_text(x, y, "Transform", pack_rgba(160, 200, 255, 255), 1.0f);
    y += 14.0f;
    mutated |= ui_.drag_float("pos_x", "X", x, y, col_w, 22.0f, se->pos.x, 0.05f, 0.0f, 0.0f);
    mutated |= ui_.drag_float("pos_y", "Y", x + col_w + 4.0f, y, col_w, 22.0f, se->pos.y, 0.05f, 0.0f, 0.0f);
    mutated |= ui_.drag_float("pos_z", "Z", x + 2.0f * (col_w + 4.0f), y, col_w, 22.0f, se->pos.z, 0.05f, 0.0f, 0.0f);
    y += 26.0f;

    mutated |= ui_.drag_float("rot_x", "RX", x, y, col_w, 22.0f, se->rot.x, 0.5f, -360.0f, 360.0f);
    mutated |= ui_.drag_float("rot_y", "RY", x + col_w + 4.0f, y, col_w, 22.0f, se->rot.y, 0.5f, -360.0f, 360.0f);
    mutated |= ui_.drag_float("rot_z", "RZ", x + 2.0f * (col_w + 4.0f), y, col_w, 22.0f, se->rot.z, 0.5f, -360.0f, 360.0f);
    y += 26.0f;

    mutated |= ui_.drag_float("scl_x", "SX", x, y, col_w, 22.0f, se->scale.x, 0.02f, 0.01f, 100.0f);
    mutated |= ui_.drag_float("scl_y", "SY", x + col_w + 4.0f, y, col_w, 22.0f, se->scale.y, 0.02f, 0.01f, 100.0f);
    mutated |= ui_.drag_float("scl_z", "SZ", x + 2.0f * (col_w + 4.0f), y, col_w, 22.0f, se->scale.z, 0.02f, 0.01f, 100.0f);
    y += 28.0f;

    mutated |= ui_.checkbox("insp_vis", "Visible", x, y, full_w, 22.0f, se->visible);
    y += 28.0f;

    // Material
    if (se->material) {
        ui_.add_text(x, y, "Material", pack_rgba(160, 200, 255, 255), 1.0f);
        y += 14.0f;
        mutated |= ui_.slider_float("mat_r", "Albedo R", x, y, full_w, 20.0f, se->material->albedo.x, 0.0f, 1.0f);
        y += 24.0f;
        mutated |= ui_.slider_float("mat_g", "Albedo G", x, y, full_w, 20.0f, se->material->albedo.y, 0.0f, 1.0f);
        y += 24.0f;
        mutated |= ui_.slider_float("mat_b", "Albedo B", x, y, full_w, 20.0f, se->material->albedo.z, 0.0f, 1.0f);
        y += 24.0f;
        mutated |= ui_.slider_float("mat_met", "Metallic", x, y, full_w, 20.0f, se->material->metallic, 0.0f, 1.0f);
        y += 24.0f;
        mutated |= ui_.slider_float("mat_rgh", "Roughness", x, y, full_w, 20.0f, se->material->roughness, 0.01f, 1.0f);
        y += 24.0f;
        mutated |= ui_.slider_float("mat_emi", "Emissive", x, y, full_w, 20.0f, se->material->emissive, 0.0f, 10.0f);
        y += 28.0f;
    }

    // Physics
    if (se->physics) {
        ui_.add_text(x, y, "Physics", pack_rgba(160, 200, 255, 255), 1.0f);
        y += 14.0f;
        const char* body_lbl = (se->physics->body == ecs::BodyType::Static)
            ? "Body: Static"
            : (se->physics->body == ecs::BodyType::Dynamic ? "Body: Dynamic" : "Body: Kinematic");
        if (ui_.button("phys_body", body_lbl, x, y, full_w, 22.0f)) {
            const uint8_t next = (static_cast<uint8_t>(se->physics->body) + 1u) % 3u;
            se->physics->body = static_cast<ecs::BodyType>(next);
            mutated = true;
        }
        y += 26.0f;
        const float min_mass = (se->physics->body == ecs::BodyType::Dynamic) ? 0.01f : 0.0f;
        mutated |= ui_.drag_float("phys_mass", "Mass", x, y, full_w, 22.0f, se->physics->mass, 0.1f, min_mass, 10000.0f);
        y += 26.0f;
        mutated |= ui_.slider_float("phys_fric", "Friction", x, y, full_w, 20.0f, se->physics->friction, 0.0f, 2.0f);
        y += 24.0f;
        mutated |= ui_.slider_float("phys_rest", "Restit", x, y, full_w, 20.0f, se->physics->restitution, 0.0f, 1.0f);
    }

    if (mutated) {
        (void)commit_inspector_mutation();
    }

    ui_.end_scroll_region();
    ui_.end_panel();
}

void EditorApp::build_ui() {
    ui_.begin_frame(config_.width, config_.height, runtime_.input(), &runtime_.window());
    build_toolbar_ui();
    build_hierarchy_ui();
    build_inspector_ui();
    ui_.end_frame();
}

void EditorApp::handle_viewport_interaction(float dt) {
    auto& input = runtime_.input();
    auto& world = runtime_.world();

    const UiRect vp = viewport_rect();
    const Float2 mpos = input.mouse_position();
    const bool in_vp = vp.contains(mpos.x, mpos.y);
    const bool vp_hovered = in_vp && !ui_.wants_mouse();

    const Ray ray = viewport_.screen_to_ray(mpos.x, mpos.y, config_.width, config_.height);

    // Update gizmo hover / drag
    if (gizmo_.dragging) {
        if (input.is_mouse_button_pressed(1)) {
            if (gizmo_.update_drag(ray, world, selected_entity_)) {
                if (scene::SceneEntity* se = find_doc_entity(selected_entity_name_)) {
                    LiveSceneSync::sync_ecs_transform_to_doc(world, selected_entity_, *se);
                }
            }
        }
        if (input.just_mouse_button_released(1) || !input.is_mouse_button_pressed(1)) {
            gizmo_.end_drag();
            if (scene::SceneEntity* se = find_doc_entity(selected_entity_name_)) {
                LiveSceneSync::sync_ecs_transform_to_doc(world, selected_entity_, *se);
                (void)commit_inspector_mutation();
            }
        }
    } else {
        gizmo_.hovered_axis = GizmoAxis::None;
        if (vp_hovered && selected_entity_.is_valid() && world.is_alive(selected_entity_)) {
            if (const auto* tf = world.get<ecs::TransformComponent>(selected_entity_)) {
                const Mat4 wm = tf->dirty
                    ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
                    : tf->world_matrix;
                const Vec3 gpos = wm.cols[3].xyz();
                const float gscale = gizmo_.compute_scale(gpos, viewport_.camera_position());
                gizmo_.hovered_axis = gizmo_.hit_test(ray, gpos, tf->rotation, gscale);
            }
        }

        if (vp_hovered && input.just_mouse_button_pressed(1)) {
            bool started_gizmo = false;
            if (selected_entity_.is_valid() && world.is_alive(selected_entity_)) {
                started_gizmo = gizmo_.begin_drag(ray, world, selected_entity_, viewport_.camera_position());
            }
            if (!started_gizmo) {
                const PickResult pick = viewport_.pick_entity(world, ray);
                if (pick.hit) {
                    select_entity(pick.entity);
                } else {
                    clear_selection();
                }
            }
        }
    }

    viewport_.update(input, dt, vp_hovered, ui_.wants_mouse() || gizmo_.dragging);
}

void EditorApp::set_sim_running(bool running) {
    const bool currently_running = !runtime_.clock().is_paused();
    if (currently_running == running) {
        return;
    }
    runtime_.clock().set_paused(!running);
    runtime_.physics().reset_accumulator();
    if (running) {
        runtime_.physics().sync_from_ecs(runtime_.world());
    }
}

Result<render::FrameStats> EditorApp::step_frame(float dt) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }

    if (config_.poll_disk && !config_.scene_path.empty()) {
        // Keep the editor alive on failed external disk reloads: poll_disk_changes()
        // preserves the undamaged scene/selection, sets the "Reload failed: ..." status
        // banner, and latches last_failed_hash_ for anti-thrash.
        (void)poll_disk_changes();
    }

    auto rres = runtime_.step_frame(dt);
    if (!rres) {
        return std::unexpected(rres.error());
    }

    ++frame_count_;
    return rres;
}

Status EditorApp::run() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }

    const float fixed_dt = runtime_.clock().fixed_dt_f32();
    auto prev_tick = std::chrono::steady_clock::now();
    while (!runtime_.window().should_close()) {
        if (runtime_.input().is_pressed(platform::ActionId::Quit)) {
            break;
        }
        float frame_dt = fixed_dt;
        if (!config_.headless) {
            const auto now = std::chrono::steady_clock::now();
            frame_dt = std::clamp(
                std::chrono::duration<float>(now - prev_tick).count(),
                0.0f,
                runtime_.clock().max_frame_dt());
            prev_tick = now;
        }
        auto rres = step_frame(frame_dt);
        if (!rres) {
            return std::unexpected(rres.error());
        }
        if (config_.headless) {
            break;
        }
    }
    return {};
}

Status EditorApp::dump_ppm(const std::filesystem::path& out_path) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    return runtime_.dump_ppm(out_path);
}

void EditorApp::overlay_callback(const render::OverlayRenderContext& ctx, void* user_data) {
    if (auto* self = static_cast<EditorApp*>(user_data)) {
        self->render_overlay(ctx);
    }
}

void EditorApp::render_overlay(const render::OverlayRenderContext& ctx) {
    auto& world = runtime_.world();
    auto& renderer = runtime_.renderer();

    bool drew_gizmo = false;
    if (selected_entity_.is_valid() && world.is_alive(selected_entity_)) {
        if (const auto* tf = world.get<ecs::TransformComponent>(selected_entity_)) {
            const Mat4 wm = tf->dirty
                ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
                : tf->world_matrix;
            const Vec3 gpos = wm.cols[3].xyz();
            if (auto st = gizmo_.render(ctx, gpos, tf->rotation, viewport_.camera_position(), current_frame_slot_); st) {
                drew_gizmo = (gizmo_.last_vertex_count() > 0);
            }
        }
    }

    if (drew_gizmo && renderer.context().is_initialized()) {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        mb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        renderer.context().vk().cmd_pipeline_barrier2(ctx.cmd, &dep);
    }

    (void)ui_.render(ctx, current_frame_slot_);
}

void EditorApp::shutdown() noexcept {
    if (runtime_.renderer().is_initialized() && runtime_.renderer().context().is_initialized() &&
        runtime_.renderer().context().vk().device_wait_idle) {
        runtime_.renderer().context().vk().device_wait_idle(runtime_.renderer().context().device());
    }

    // Destroy GPU resources owned by gizmo & UI BEFORE EngineRuntime destroys VkDevice
    gizmo_.shutdown();
    ui_.shutdown();
    if (runtime_.renderer().is_initialized()) {
        runtime_.renderer().set_overlay_callback(nullptr, nullptr);
    }

    runtime_.shutdown();
    sync_.reset();

    collapsed_nodes_.clear();
    selected_entity_ = ecs::Entity::null();
    selected_entity_name_.clear();
    editor_camera_entity_ = ecs::Entity::null();
    new_entity_name_ = "Entity";
    status_message_ = "Ready";
    hierarchy_scroll_y_ = 0.0f;
    inspector_scroll_y_ = 0.0f;
    frame_count_ = 0;
    current_frame_slot_ = 0;
    initialized_ = false;
}

} // namespace stratum::editor
