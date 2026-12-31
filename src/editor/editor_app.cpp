#include "stratum/editor/editor_app.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene_transaction.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <format>

namespace stratum::editor {

namespace {

std::filesystem::path resolve_editor_asset_root(const std::filesystem::path& scene_path) {
    if (scene_path.empty()) {
        return {};
    }
    std::error_code ec;
    std::filesystem::path base = scene_path.has_parent_path()
        ? scene_path.parent_path()
        : std::filesystem::current_path(ec);
    const std::filesystem::path canon = std::filesystem::weakly_canonical(base, ec);
    if (!ec) {
        base = canon;
    }
    const std::filesystem::path tmp_root = std::filesystem::weakly_canonical(
        std::filesystem::temp_directory_path(ec), ec);
    if (base.filename() == "scenes" && base.has_parent_path()) {
        const std::filesystem::path parent = base.parent_path();
        if (parent != parent.root_path() && parent != tmp_root) {
            return parent;
        }
    }
    return base;
}

std::string to_lower_copy(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

const char* component_kind_label(ComponentKind kind) noexcept {
    switch (kind) {
        case ComponentKind::Mesh:     return "Mesh";
        case ComponentKind::Material: return "Material";
        case ComponentKind::Physics:  return "Physics";
        case ComponentKind::Audio:    return "Audio";
        case ComponentKind::Script:   return "Script";
        case ComponentKind::Skeleton: return "Skeleton";
        case ComponentKind::Network:  return "Network";
    }
    return "Component";
}

// Bit-exact match with scene::StagedScene camera instantiation so Editor Play mode
// restores exact authored camera transforms when entering Play mode.
Quat authored_camera_look_at_rotation(Float3 pos, Float3 target) noexcept {
    Vec3 fwd = Vec3(target) - Vec3(pos);
    if (length_sq(fwd) <= 1e-12f) {
        return Quat::identity();
    }
    fwd = normalize(fwd);
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.999f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_up = cross(right, fwd);
    const Vec3 col0 = right;
    const Vec3 col1 = cam_up;
    const Vec3 col2 = -fwd;
    const float m00 = col0.x, m01 = col1.x, m02 = col2.x;
    const float m10 = col0.y, m11 = col1.y, m12 = col2.y;
    const float m20 = col0.z, m21 = col1.z, m22 = col2.z;
    const float trace = m00 + m11 + m22;
    Quat q;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    return q.normalized();
}

} // namespace

EditorApp::~EditorApp() {
    shutdown();
}

std::filesystem::path EditorApp::scene_base_dir() const {
    return config_.scene_path.empty() ? asset_root_dir_ : config_.scene_path.parent_path();
}

Status EditorApp::init(const EditorConfig& config) {
    shutdown();

    if (config.width == 0 || config.height == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "EditorApp dimensions must be non-zero"));
    }

    config_ = config;

    asset_db_.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
        return scene::extract_scene_dependencies(sp);
    });
    asset_db_.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
        return scene::extract_prefab_dependencies(pp);
    });
    asset_db_.set_material_dependency_extractor([](const std::filesystem::path& mp) {
        return scene::extract_material_dependencies(mp);
    });
    asset_root_dir_ = resolve_editor_asset_root(config_.scene_path);
    if (!asset_root_dir_.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(asset_root_dir_, ec) && std::filesystem::is_directory(asset_root_dir_, ec)) {
            (void)asset_db_.scan(asset_root_dir_, false);
        }
    }
    runtime_.assets().set_asset_database(&asset_db_);

    runtime::RuntimeConfig rcfg{};
    rcfg.headless = config_.headless;
    rcfg.enable_renderer = true;
    rcfg.width = config_.width;
    rcfg.height = config_.height;
    rcfg.title = "Stratum Editor";
    rcfg.resizable = true;
    rcfg.enable_validation = config_.enable_validation;
    rcfg.nextgen = config_.nextgen_rendering;
    rcfg.enable_cloth_hair = config_.enable_cloth_hair;
    // Enable headless audio mixer in Editor so AI hearing stimuli & voices match Standalone & MCP identically
    rcfg.enable_audio = true;
    rcfg.headless_audio = true;
    rcfg.enable_animation = true;
    rcfg.enable_ai = true;
    rcfg.enable_scripts = true;
    rcfg.enable_particles = true;
    rcfg.auto_step_character_controllers = config_.auto_step_character_controllers;
    rcfg.start_paused = true;
    rcfg.defer_input_begin_frame = true;
    rcfg.quit_on_escape = false;
    bool opening_missing_scene = false;
    if (!config_.scene_path.empty() && config_.allow_missing_scene) {
        std::error_code missing_ec;
        const auto missing_sym = std::filesystem::symlink_status(config_.scene_path, missing_ec);
        const bool is_enoent =
            (missing_ec == std::errc::no_such_file_or_directory) ||
            (!missing_ec && missing_sym.type() == std::filesystem::file_type::not_found);
        if (missing_ec && !is_enoent) {
            shutdown();
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed inspecting scene path '" + config_.scene_path.string() + "': " + missing_ec.message()));
        }
        opening_missing_scene = is_enoent;
    }

    rcfg.scene_path = opening_missing_scene ? std::filesystem::path{} : config_.scene_path;
    rcfg.plugin_paths = config_.plugin_paths;

    runtime::RuntimeHooks hooks{};
    hooks.on_frame_input = [this](runtime::EngineRuntime& rt, float raw_dt) {
        build_ui();
        handle_shortcuts();
        if (!is_in_play_mode()) {
            handle_viewport_interaction(raw_dt);
            if (!rt.sequence_player().camera_overridden()) {
                viewport_.sync_to_camera_entity(rt.world(), editor_camera_entity_);
            }
        }
    };
    hooks.on_variable_update = [this](runtime::EngineRuntime& rt, float /*raw_dt*/, float /*alpha*/) {
        // Strict Play/Stop isolation: NEVER copy simulated ECS transforms back into
        // authoring `runtime_.scene_doc()` during Play!
        current_frame_slot_ = static_cast<uint32_t>(
            rt.renderer().frame_index() % render::Renderer::kMaxFramesInFlight);
        rt.renderer().set_debug_view_mode(debug_view_mode_);
        update_debug_draw_overlays();
    };

    if (auto st = runtime_.init(rcfg, std::move(hooks)); !st) {
        shutdown();
        return st;
    }

    if (config_.scene_path.empty() || opening_missing_scene) {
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

    sync_.set_asset_database(&asset_db_);
    pending_recovery_plan_.reset();
    pending_recovery_doc_.reset();
    cached_recovery_status_ = RecoveryStatus{};
    if (!config_.scene_path.empty()) {
        if (opening_missing_scene) {
            (void)sync_.bind_new_file(config_.scene_path, runtime_.scene_doc());
        } else {
            (void)sync_.bind_loaded_document(config_.scene_path, runtime_.scene_doc());
        }
        if (config_.enable_recovery_journal) {
            RecoveryJournalOptions rj_opts{};
            rj_opts.scene_path = config_.scene_path;
            rj_opts.recovery_dir = config_.recovery_dir;
            rj_opts.autosave_interval_sec = config_.autosave_interval_sec;
            rj_opts.autosave_edit_threshold = config_.autosave_edit_threshold;
            RecoveryPlan prior_plan{};
            const Status rj_st = recovery_journal_.open(
                rj_opts,
                runtime_.scene_doc(),
                sync_.base_revision(),
                opening_missing_scene,
                &prior_plan);
            if (rj_st) {
                cached_recovery_status_ = prior_plan.status;
                if (prior_plan.status.unclean_shutdown && prior_plan.status.recovery_available) {
                    pending_recovery_plan_ = std::move(prior_plan);
                }
            } else if (rj_st.error().code == ErrorCode::Conflict) {
                // Another live Editor/peer process owns the recovery lock: do NOT flag crash!
                if (auto st_res = RecoveryJournal::inspect(rj_opts)) {
                    cached_recovery_status_ = std::move(*st_res);
                } else {
                    cached_recovery_status_.scene_path = config_.scene_path;
                    cached_recovery_status_.recovery_dir = RecoveryJournal::resolve_recovery_dir(rj_opts);
                    cached_recovery_status_.live_peer_active = true;
                }
            }
        }
        if (!pending_recovery_plan_.has_value() && !cached_recovery_status_.live_peer_active) {
            if (auto rec = LiveSceneSync::detect_pending_autosave(config_.scene_path); rec && rec->has_value()) {
                pending_recovery_doc_ = std::move(**rec);
            }
        }
    }
    if (!sync_.has_base_document()) {
        sync_.sync_base_snapshot(runtime_.scene_doc());
    }

    clear_selection();
    undo_stack_.clear();
    undo_stack_.set_locked(false);
    clipboard_.clear();
    play_state_ = EditorPlayState::Edit;
    play_snapshot_ = PlayModeSnapshot{};
    frame_count_ = 0;
    if (pending_recovery_plan_.has_value()) {
        status_message_ = pending_recovery_plan_->status.external_revision_changed
            ? "Crash recovery available (disk changed)"
            : "Crash recovery available";
    } else if (pending_recovery_doc_.has_value()) {
        status_message_ = "Autosave recovery available";
    } else {
        status_message_ = "Ready";
    }
    if (!core::is_crash_reporter_installed()) {
        core::CrashReporterConfig crcfg{};
        if (core::install_crash_reporter(crcfg).has_value()) {
            crash_reporter_owned_ = true;
        }
    }
    core::set_crash_breadcrumb(
        core::CrashBreadcrumbField::ScenePath,
        !config_.scene_path.empty() ? config_.scene_path.string() : runtime_.scene_doc().name);
    core::set_crash_breadcrumb(
        core::CrashBreadcrumbField::Backend,
        runtime_.renderer().is_initialized() ? runtime_.renderer().active_backend_name() : std::string_view("none"));
    core::set_crash_breadcrumb(core::CrashBreadcrumbField::LastAction, "editor.init");
    core::set_crash_breadcrumb_frame(0ULL);
    initialized_ = true;
    if (config_.open_frame_debugger) {
        set_frame_debugger_visible(true);
    }
    if (config_.open_memory_visualizer) {
        set_memory_visualizer_visible(true);
    }
    if (!config_.open_material_path.empty()) {
        material_editor_visible_ = true;
        material_shader_debug_visible_ = config_.open_shader_debug;
        (void)open_material_graph(config_.open_material_path);
    } else if (config_.open_material_editor) {
        material_shader_debug_visible_ = config_.open_shader_debug;
        set_material_editor_visible(true);
    }
    if (!config_.open_sequence_path.empty()) {
        timeline_editor_visible_ = true;
        timeline_state_.curve_editor_open = config_.open_curve_editor;
        (void)open_sequence(config_.open_sequence_path);
        if (config_.initial_timeline_time_sec >= 0.0f) {
            (void)scrub_sequence_time(config_.initial_timeline_time_sec);
        }
    } else if (config_.open_timeline) {
        timeline_state_.curve_editor_open = config_.open_curve_editor;
        set_timeline_editor_visible(true);
        if (config_.initial_timeline_time_sec >= 0.0f) {
            (void)scrub_sequence_time(config_.initial_timeline_time_sec);
        }
    }
    if (!config_.open_vfx_path.empty()) {
        vfx_inspector_visible_ = true;
        (void)load_vfx_asset_for_inspector(config_.open_vfx_path);
    } else if (config_.open_vfx_inspector) {
        vfx_inspector_visible_ = true;
    }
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

UiRect EditorApp::asset_browser_rect() const noexcept {
    const float w = static_cast<float>(config_.width);
    const float h = static_cast<float>(config_.height);
    const float bh = std::min(kAssetBrowserHeight, h * 0.30f);
    return UiRect{0.0f, std::max(kToolbarHeight, h - bh), w, bh};
}

UiRect EditorApp::viewport_rect() const noexcept {
    const float w = static_cast<float>(config_.width);
    const float h = static_cast<float>(config_.height);
    const float vx = std::min(kHierarchyWidth, w * 0.25f);
    const float vw = std::max(1.0f, w - vx - std::min(kInspectorWidth, w * 0.30f));
    const float vy = std::min(kToolbarHeight, h * 0.1f);
    const float bh = std::min(kAssetBrowserHeight, h * 0.30f);
    const float vh = std::max(1.0f, h - vy - bh);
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

std::string EditorApp::lookup_entity_name(ecs::Entity entity) const {
    if (!runtime_.world().is_alive(entity)) {
        return {};
    }
    for (const auto& [name, ent] : runtime_.entity_map().entities) {
        if (ent == entity) {
            return name;
        }
    }
    if (const auto* nc = runtime_.world().get<ecs::NameComponent>(entity)) {
        return std::string(nc->view());
    }
    return {};
}

std::vector<ecs::Entity> EditorApp::resolve_selected_entities() const {
    std::vector<ecs::Entity> out;
    out.reserve(selected_names_.size());
    for (const std::string& name : selected_names_) {
        auto it = runtime_.entity_map().entities.find(name);
        if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
            out.push_back(it->second);
        }
    }
    return out;
}

void EditorApp::sync_primary_selection_from_list() {
    selected_set_.clear();
    std::vector<std::string> clean;
    clean.reserve(selected_names_.size());
    for (const std::string& name : selected_names_) {
        auto it = runtime_.entity_map().entities.find(name);
        if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
            if (selected_set_.insert(name).second) {
                clean.push_back(name);
            }
        }
    }
    selected_names_ = std::move(clean);

    if (selected_names_.empty()) {
        selected_entity_ = ecs::Entity::null();
        selected_entity_name_.clear();
        return;
    }

    if (selected_entity_name_.empty() || !selected_set_.contains(selected_entity_name_)) {
        selected_entity_name_ = selected_names_.back();
    }
    auto it = runtime_.entity_map().entities.find(selected_entity_name_);
    selected_entity_ = (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second))
        ? it->second
        : ecs::Entity::null();
}

void EditorApp::select_entity(std::string_view name) {
    auto it = runtime_.entity_map().entities.find(std::string(name));
    if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
        selected_names_.clear();
        selected_set_.clear();
        selected_names_.emplace_back(name);
        selected_set_.insert(std::string(name));
        selected_entity_ = it->second;
        selected_entity_name_ = std::string(name);
    } else {
        clear_selection();
    }
}

void EditorApp::select_entity(ecs::Entity entity) {
    const std::string name = lookup_entity_name(entity);
    if (!name.empty()) {
        select_entity(name);
    } else {
        clear_selection();
    }
}

void EditorApp::toggle_select_entity(std::string_view name) {
    const std::string key(name);
    auto it = runtime_.entity_map().entities.find(key);
    if (it == runtime_.entity_map().entities.end() || !runtime_.world().is_alive(it->second)) {
        return;
    }
    if (selected_set_.contains(key)) {
        selected_set_.erase(key);
        std::erase(selected_names_, key);
        if (selected_entity_name_ == key) {
            selected_entity_name_.clear();
        }
    } else {
        selected_set_.insert(key);
        selected_names_.push_back(key);
        selected_entity_name_ = key;
    }
    sync_primary_selection_from_list();
}

void EditorApp::toggle_select_entity(ecs::Entity entity) {
    const std::string name = lookup_entity_name(entity);
    if (!name.empty()) {
        toggle_select_entity(name);
    }
}

void EditorApp::set_selection(const std::vector<std::string>& names, std::string_view primary) {
    selected_names_ = names;
    selected_entity_name_ = std::string(primary);
    sync_primary_selection_from_list();
}

void EditorApp::select_entities_in_rect(float x0, float y0, float x1, float y1, bool additive) {
    const auto hits = viewport_.pick_entities_in_rect(
        runtime_.world(), x0, y0, x1, y1, config_.width, config_.height);
    if (!additive) {
        selected_names_.clear();
        selected_set_.clear();
        selected_entity_name_.clear();
    }
    for (ecs::Entity e : hits) {
        const std::string name = lookup_entity_name(e);
        if (!name.empty() && selected_set_.insert(name).second) {
            selected_names_.push_back(name);
            selected_entity_name_ = name;
        }
    }
    sync_primary_selection_from_list();
}

void EditorApp::cancel_active_gizmo_drag() noexcept {
    if (!gizmo_.dragging && gizmo_drag_before_.empty() && gizmo_drag_merge_token_ == 0 &&
        !gizmo_drag_pushed_ && !gizmo_drag_tx_.has_value() && !gizmo_drag_sync_snapshot_.has_value()) {
        return;
    }
    gizmo_.end_drag();
    undo_stack_.end_merge_group();
    if (gizmo_drag_tx_.has_value()) {
        gizmo_drag_tx_->commit();
        gizmo_drag_tx_.reset();
    }
    gizmo_drag_sync_snapshot_.reset();
    gizmo_drag_before_.clear();
    gizmo_drag_merge_token_ = 0;
    gizmo_drag_pushed_ = false;
}

void EditorApp::clear_selection() noexcept {
    selected_entity_ = ecs::Entity::null();
    selected_entity_name_.clear();
    selected_names_.clear();
    selected_set_.clear();
    cancel_active_gizmo_drag();
}

void EditorApp::resolve_selection_after_reconcile() {
    sync_primary_selection_from_list();
    if (selected_names_.empty()) {
        cancel_active_gizmo_drag();
    }
}

EditorCommandContext EditorApp::make_command_context() {
    EditorCommandContext ctx{};
    ctx.doc = &runtime_.scene_doc();
    ctx.world = &runtime_.world();
    ctx.assets = &runtime_.assets();
    ctx.entity_map = &runtime_.entity_map();
    ctx.base_dir = scene_base_dir();
    ctx.selected_names = &selected_names_;
    ctx.commit_doc = [this](const scene::SceneDocument& next_doc) -> Status {
        return runtime_.load_scene_document_transactional(
            next_doc,
            scene_base_dir(),
            runtime::SceneTransitionMode::ReconcileInPlace,
            scene::ReconcileOptions{true, true});
    };
    ctx.on_terrain_edited = [this](ecs::Entity ent, const AABB& dirty_aabb) {
        if (auto* tc = runtime_.world().get<ecs::TerrainComponent>(ent)) {
            auto td = terrain::terrain_data_from_component(*tc);
            if (tc->physics_body_handle != UINT32_MAX) {
                runtime_.physics().refresh_heightfield_body(tc->physics_body_handle, &dirty_aabb);
                if (td) tc->synced_physics_revision = td->revision();
            } else {
                runtime_.physics().sync_from_ecs(runtime_.world());
            }
        }
    };
    return ctx;
}

Status EditorApp::finalize_authoring_mutation(bool write_disk_or_autosave) {
    sync_primary_selection_from_list();
    ensure_editor_camera();
    sync_.mark_dirty();

    if (write_disk_or_autosave && !config_.scene_path.empty()) {
        if (config_.auto_save) {
            return save_scene();
        }
        (void)LiveSceneSync::write_autosave(config_.scene_path, runtime_.scene_doc());
    }
    return {};
}

Status EditorApp::execute_undoable(std::unique_ptr<IEditorCommand> cmd,
                                   std::string_view success_msg) {
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot mutate authoring scene during Play mode"));
    }
    if (!cmd) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null command"));
    }
    cancel_active_gizmo_drag();
    const std::string fallback_label = cmd->label();
    const scene::SceneDocument before_doc = runtime_.scene_doc();
    const std::vector<std::string> prev_selected = selected_names_;
    const std::string prev_primary = selected_entity_name_;
    const LiveSceneSync::StateSnapshot prev_sync = sync_.snapshot_state();
    const uint64_t active_merge_tok = undo_stack_.active_merge_token();

    EditorCommandContext ctx = make_command_context();
    auto undo_tx = undo_stack_.begin_transaction(&ctx);
    if (auto st = undo_tx.execute_and_push(std::move(cmd), ctx); !st) {
        undo_tx.rollback();
        set_selection(prev_selected, prev_primary);
        status_message_ = st.error().message;
        return st;
    }
    if (auto st = finalize_authoring_mutation(true); !st) {
        undo_tx.rollback();
        set_selection(prev_selected, prev_primary);
        ensure_editor_camera();
        sync_.restore_state(prev_sync);
        return st;
    }
    undo_tx.commit();
    if (recovery_journal_.is_open() && !config_.auto_save) {
        if (pending_recovery_plan_.has_value()) {
            pending_recovery_plan_.reset();
            cached_recovery_status_.recovery_available = false;
        }
        const std::string wal_label = !success_msg.empty()
            ? std::string(success_msg)
            : fallback_label;
        (void)recovery_journal_.record_execute(
            wal_label,
            before_doc,
            runtime_.scene_doc(),
            prev_selected,
            selected_names_,
            active_merge_tok,
            undo_stack_.undo_count(),
            undo_stack_.redo_count());
    }
    if (!success_msg.empty()) {
        status_message_ = std::string(success_msg);
    } else if (!fallback_label.empty()) {
        status_message_ = fallback_label;
    }
    return {};
}

Status EditorApp::undo() {
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Undo is locked during Play mode"));
    }
    cancel_active_gizmo_drag();
    inspector_active_widget_ = 0;
    inspector_merge_token_ = 0;
    undo_stack_.end_merge_group();
    const std::string lbl = undo_stack_.undo_label();
    const std::vector<std::string> prev_selected = selected_names_;
    const std::string prev_primary = selected_entity_name_;
    const LiveSceneSync::StateSnapshot prev_sync = sync_.snapshot_state();

    EditorCommandContext ctx = make_command_context();
    auto undo_tx = undo_stack_.begin_transaction(&ctx);
    if (auto st = undo_tx.undo(ctx); !st) {
        undo_tx.rollback();
        set_selection(prev_selected, prev_primary);
        status_message_ = st.error().message;
        return st;
    }
    if (auto st = finalize_authoring_mutation(true); !st) {
        undo_tx.rollback();
        set_selection(prev_selected, prev_primary);
        ensure_editor_camera();
        sync_.restore_state(prev_sync);
        return st;
    }
    undo_tx.commit();
    if (recovery_journal_.is_open() && !config_.auto_save) {
        (void)recovery_journal_.record_undo(
            1u, runtime_.scene_doc(), undo_stack_.undo_count(), undo_stack_.redo_count());
    }
    status_message_ = "Undo: " + lbl;
    return {};
}

Status EditorApp::redo() {
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Redo is locked during Play mode"));
    }
    cancel_active_gizmo_drag();
    inspector_active_widget_ = 0;
    inspector_merge_token_ = 0;
    undo_stack_.end_merge_group();
    const std::string lbl = undo_stack_.redo_label();
    const std::vector<std::string> prev_selected = selected_names_;
    const std::string prev_primary = selected_entity_name_;
    const LiveSceneSync::StateSnapshot prev_sync = sync_.snapshot_state();

    EditorCommandContext ctx = make_command_context();
    auto undo_tx = undo_stack_.begin_transaction(&ctx);
    if (auto st = undo_tx.redo(ctx); !st) {
        undo_tx.rollback();
        set_selection(prev_selected, prev_primary);
        status_message_ = st.error().message;
        return st;
    }
    if (auto st = finalize_authoring_mutation(true); !st) {
        undo_tx.rollback();
        set_selection(prev_selected, prev_primary);
        ensure_editor_camera();
        sync_.restore_state(prev_sync);
        return st;
    }
    undo_tx.commit();
    if (recovery_journal_.is_open() && !config_.auto_save) {
        (void)recovery_journal_.record_redo(
            1u, runtime_.scene_doc(), undo_stack_.undo_count(), undo_stack_.redo_count());
    }
    status_message_ = "Redo: " + lbl;
    return {};
}

Status EditorApp::enter_play_mode() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    if (play_state_ == EditorPlayState::Playing) {
        return {};
    }
    if (play_state_ == EditorPlayState::Paused) {
        runtime_.clock().set_paused(false);
        play_state_ = EditorPlayState::Playing;
        status_message_ = "Playing (isolated)";
        return {};
    }

    // Transition Edit -> Playing: snapshot exact authoring state before starting simulation
    if (timeline_preview_playing_ || runtime_.sequence_player().camera_overridden()) {
        stop_sequence();
    }
    cancel_active_gizmo_drag();
    inspector_active_widget_ = 0;
    inspector_merge_token_ = 0;
    undo_stack_.end_merge_group();
    marquee_pending_ = false;
    marquee_active_ = false;
    dragged_entity_name_.clear();
    hierarchy_dragging_ = false;

    play_snapshot_ = PlayModeSnapshot{};
    play_snapshot_.authoring_doc = runtime_.scene_doc();
    for (const auto& [ename, ent] : runtime_.entity_map().entities) {
        if (!runtime_.world().is_alive(ent)) continue;
        if (auto* tc = runtime_.world().get<ecs::TerrainComponent>(ent)) {
            if (auto td = terrain::terrain_data_from_component(*tc); td && td->is_valid()) {
                play_snapshot_.terrain_snapshots.emplace(ename, td->clone());
                tc->terrain_data = td->clone();
                tc->synced_physics_revision = 0u;
            }
        }
        if (auto* fc = runtime_.world().get<ecs::FoliageComponent>(ent)) {
            if (auto fd = terrain::foliage_data_from_component(*fc)) {
                play_snapshot_.foliage_snapshots.emplace(ename, fd->clone());
                fc->foliage_data = fd->clone();
            }
        }
    }
    play_snapshot_.selected_names = selected_names_;
    play_snapshot_.primary_selected = selected_entity_name_;
    play_snapshot_.material_graph = material_graph_;
    play_snapshot_.material_graph_path = material_graph_path_;
    play_snapshot_.material_preview_entity = material_preview_entity_;
    play_snapshot_.material_graph_loaded = material_graph_loaded_;
    play_snapshot_.anim_graph = anim_graph_;
    play_snapshot_.anim_graph_path = anim_graph_path_;
    play_snapshot_.anim_preview_entity = anim_preview_entity_;
    play_snapshot_.anim_graph_loaded = anim_graph_loaded_;
    play_snapshot_.anim_scrub_time_sec = anim_scrub_time_sec_;
    play_snapshot_.timeline_sequence = timeline_sequence_;
    play_snapshot_.timeline_path = timeline_path_;
    play_snapshot_.timeline_loaded = timeline_loaded_;
    play_snapshot_.timeline_scrub_time_sec = timeline_scrub_time_sec_;
    play_snapshot_.blueprint_graph = blueprint_graph_;
    play_snapshot_.blueprint_path = blueprint_path_;
    play_snapshot_.blueprint_preview_entity = blueprint_preview_entity_;
    play_snapshot_.blueprint_graph_loaded = blueprint_graph_loaded_;
    play_snapshot_.vp_target = viewport_.target;
    play_snapshot_.vp_yaw = viewport_.yaw;
    play_snapshot_.vp_pitch = viewport_.pitch;
    play_snapshot_.vp_dist = viewport_.distance;
    play_snapshot_.was_dirty = sync_.is_dirty();
    play_snapshot_.active = true;

    blueprint_debugger_.reset_trace();
    if (blueprint_graph_loaded_) {
        (void)compile_and_bind_blueprint(blueprint_graph_);
    }
    if (runtime_.scripts()) {
        runtime_.scripts()->set_debugger(&blueprint_debugger_);
    }

    undo_stack_.set_locked(true);

    // Restore authored camera transforms from SceneDocument so Editor Play mode starts with
    // bit-identical camera ECS state as Standalone EngineRuntime and MCP (rather than orbit pose).
    for (const scene::SceneCamera& cam : runtime_.scene_doc().cameras) {
        if (auto it = runtime_.entity_map().cameras.find(cam.name);
            it != runtime_.entity_map().cameras.end() && runtime_.world().is_alive(it->second)) {
            if (auto* tf = runtime_.world().get<ecs::TransformComponent>(it->second)) {
                tf->position = cam.pos;
                tf->rotation = authored_camera_look_at_rotation(cam.pos, cam.look_at);
                tf->scale = Float3{1.0f, 1.0f, 1.0f};
                tf->dirty = true;
            }
        }
    }
    ecs::propagate_transforms(runtime_.world());

    runtime_.physics().reset_accumulator();
    runtime_.physics().sync_from_ecs(runtime_.world());
    runtime_.sim_session().reset_simulation_for_play();
    if (runtime_.renderer().is_initialized()) {
        runtime_.renderer().reset_particles();
    }
    runtime_.sim_session().wire_ai_and_audio_callbacks();
    play_state_ = EditorPlayState::Playing;
    status_message_ = "Playing (isolated)";
    return {};
}

void EditorApp::pause_play_mode() noexcept {
    if (!initialized_ || play_state_ != EditorPlayState::Playing) {
        return;
    }
    runtime_.clock().set_paused(true);
    play_state_ = EditorPlayState::Paused;
    status_message_ = "Paused";
}

Status EditorApp::step_play_tick() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    if (play_state_ == EditorPlayState::Edit) {
        if (auto st = enter_play_mode(); !st) {
            return st;
        }
        pause_play_mode();
    } else if (play_state_ == EditorPlayState::Playing) {
        pause_play_mode();
    }
    runtime_.clock().step_single_tick();
    status_message_ = "Stepped 1 tick";
    return {};
}

Status EditorApp::stop_play_mode() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    if (play_state_ == EditorPlayState::Edit) {
        return {};
    }

    cancel_active_gizmo_drag();
    inspector_active_widget_ = 0;
    inspector_merge_token_ = 0;
    stop_play_replay();

    runtime_.clock().set_paused(true);
    runtime_.clock().reset_accumulator();
    runtime_.physics().reset_accumulator();
    if (runtime_.scripts()) {
        runtime_.scripts()->set_debugger(nullptr);
    }
    blueprint_debugger_.reset_trace();

    PlayModeSnapshot snap = std::move(play_snapshot_);
    play_snapshot_ = PlayModeSnapshot{};
    play_state_ = EditorPlayState::Edit;
    undo_stack_.set_locked(false);

    if (snap.active) {
        // Full ReplaceWorld teardown destroys transient physics bodies/velocities, stops all
        // audio voices, resets script VM/module state & animation clocks, and restores exact
        // pre-Play authoring SceneDocument, ECS entities, transforms, and hierarchy.
        auto st = runtime_.load_scene_document_transactional(
            snap.authoring_doc,
            scene_base_dir(),
            runtime::SceneTransitionMode::ReplaceWorld);
        if (!st) {
            status_message_ = "Stop restore failed: " + st.error().message;
            return st;
        }

        if (!snap.terrain_snapshots.empty()) {
            for (const auto& [ename, saved_td] : snap.terrain_snapshots) {
                auto it = runtime_.entity_map().entities.find(ename);
                if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
                    if (auto* tc = runtime_.world().get<ecs::TerrainComponent>(it->second)) {
                        tc->terrain_data = saved_td->clone();
                        tc->synced_physics_revision = 0u;
                    }
                }
            }
            runtime_.physics().sync_from_ecs(runtime_.world());
        }

        if (!snap.foliage_snapshots.empty()) {
            for (const auto& [ename, saved_fd] : snap.foliage_snapshots) {
                auto it = runtime_.entity_map().entities.find(ename);
                if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
                    if (auto* fc = runtime_.world().get<ecs::FoliageComponent>(it->second)) {
                        fc->foliage_data = saved_fd->clone();
                    }
                }
            }
        }

        viewport_.target = snap.vp_target;
        viewport_.yaw = snap.vp_yaw;
        viewport_.pitch = snap.vp_pitch;
        viewport_.distance = snap.vp_dist;
        ensure_editor_camera();
        viewport_.sync_to_camera_entity(runtime_.world(), editor_camera_entity_);

        set_selection(snap.selected_names, snap.primary_selected);
        sync_.set_dirty(snap.was_dirty);

        material_graph_ = std::move(snap.material_graph);
        material_graph_path_ = std::move(snap.material_graph_path);
        material_preview_entity_ = std::move(snap.material_preview_entity);
        material_graph_loaded_ = snap.material_graph_loaded;
        if (material_graph_loaded_) {
            (void)compile_and_preview_material_graph(material_graph_);
        }

        anim_graph_ = std::move(snap.anim_graph);
        anim_graph_path_ = std::move(snap.anim_graph_path);
        anim_preview_entity_ = std::move(snap.anim_preview_entity);
        anim_graph_loaded_ = snap.anim_graph_loaded;
        anim_scrub_time_sec_ = snap.anim_scrub_time_sec;
        if (anim_graph_loaded_) {
            (void)compile_and_preview_anim_graph(anim_graph_);
        }

        timeline_preview_playing_ = false;
        timeline_sequence_ = std::move(snap.timeline_sequence);
        timeline_path_ = std::move(snap.timeline_path);
        timeline_loaded_ = snap.timeline_loaded;
        timeline_scrub_time_sec_ = snap.timeline_scrub_time_sec;
        if (timeline_loaded_) {
            (void)sync_timeline_to_runtime(false);
        }

        blueprint_graph_ = std::move(snap.blueprint_graph);
        blueprint_path_ = std::move(snap.blueprint_path);
        blueprint_preview_entity_ = std::move(snap.blueprint_preview_entity);
        blueprint_graph_loaded_ = snap.blueprint_graph_loaded;
    }

    status_message_ = "Stopped Play mode";
    return {};
}

void EditorApp::stop_play_replay() noexcept {
    if (play_replay_recording_) {
        play_replay_recorder_.finish();
    }
    runtime_.set_replay_recorder(nullptr);
    runtime_.set_replay_player(nullptr);
    play_replay_recording_ = false;
    play_replay_playing_ = false;
}

Status EditorApp::start_play_replay_recording(uint32_t checkpoint_interval) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    stop_play_replay();
    if (!is_in_play_mode()) {
        if (auto st = enter_play_mode(); !st) {
            return st;
        }
    }
    if (auto st = runtime_.start_replay_recording(&play_replay_recorder_, checkpoint_interval); !st) {
        status_message_ = "Replay record failed: " + st.error().message;
        return st;
    }
    play_replay_recording_ = true;
    status_message_ = "Recording replay";
    return {};
}

Status EditorApp::stop_play_replay_recording(const std::filesystem::path& out_path) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    if (!play_replay_recording_) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No active Editor replay recording"));
    }
    play_replay_recorder_.finish();
    runtime_.set_replay_recorder(nullptr);
    play_replay_recording_ = false;
    if (!out_path.empty()) {
        if (auto st = play_replay_recorder_.save(out_path); !st) {
            status_message_ = "Save replay failed: " + st.error().message;
            return st;
        }
        play_replay_path_ = out_path;
        status_message_ = "Saved replay";
    } else {
        status_message_ = "Stopped replay recording";
    }
    return {};
}

Status EditorApp::start_play_replay_playback(const std::filesystem::path& replay_path) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    runtime::ReplayPlayer staged;
    if (auto st = staged.load(replay_path); !st) {
        status_message_ = "Replay load failed: " + st.error().message;
        return st;
    }
    play_replay_path_ = replay_path;
    return start_play_replay_playback(staged.data());
}

Status EditorApp::start_play_replay_playback(runtime::ReplayData data) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    stop_play_replay();
    if (is_in_play_mode()) {
        if (auto st = stop_play_mode(); !st) {
            return st;
        }
    }
    if (auto st = enter_play_mode(); !st) {
        return st;
    }
    runtime_.clock().set_fixed_dt(data.header.fixed_dt);
    runtime_.set_rng_seed(data.header.seed);
    play_replay_player_.set_replay(std::move(data));
    if (auto st = runtime_.start_replay_playback(&play_replay_player_); !st) {
        play_replay_player_.clear();
        status_message_ = "Replay playback failed: " + st.error().message;
        return st;
    }
    play_replay_playing_ = true;
    status_message_ = "Playing replay";
    return {};
}

Status EditorApp::resume_play_replay_from_save(const std::filesystem::path& save_path,
                                               const std::filesystem::path& replay_path) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    stop_play_replay();
    runtime::ReplayPlayer staged;
    if (auto st = staged.load(replay_path); !st) {
        status_message_ = "Replay load failed: " + st.error().message;
        return st;
    }
    if (!is_in_play_mode()) {
        if (auto st = enter_play_mode(); !st) {
            return st;
        }
    }
    if (auto lres = runtime_.load_from_slot(save_path); !lres) {
        status_message_ = "Save load failed: " + lres.error().message;
        return std::unexpected(lres.error());
    }
    if (auto hst = staged.validate_header(
            runtime_.active_scene_hash(), runtime_.clock().fixed_dt(), runtime_.rng_seed()); !hst) {
        status_message_ = "Replay header mismatch: " + hst.error().message;
        return hst;
    }
    if (auto sst = staged.seek_for_resumed_session(
            runtime_.clock().fixed_tick(), runtime_.compute_simulation_state_hash()); !sst) {
        status_message_ = "Replay resume mismatch: " + sst.error().message;
        return sst;
    }
    play_replay_player_ = std::move(staged);
    play_replay_path_ = replay_path;
    if (auto pst = runtime_.start_replay_playback(&play_replay_player_); !pst) {
        play_replay_player_.clear();
        status_message_ = "Replay resume playback failed: " + pst.error().message;
        return pst;
    }
    play_replay_playing_ = true;
    status_message_ = "Resumed replay from save";
    return {};
}

Status EditorApp::verify_play_replay_complete(bool allow_empty_checkpoints) {
    if (!initialized_ || !play_replay_playing_) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "No active Editor replay playback"));
    }
    return runtime_.verify_active_replay_complete(allow_empty_checkpoints);
}

Status EditorApp::save_scene(bool force) {
    if (is_in_play_mode()) {
        status_message_ = "Stop Play mode before saving";
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot save scene during Play mode"));
    }
    if (config_.scene_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No scene_path configured for EditorApp"));
    }
    if (auto st = scene::validate_scene(runtime_.scene_doc()); !st) {
        status_message_ = "Invalid scene: " + st.error().message;
        return st;
    }
    Status st = sync_.save_cas(config_.scene_path, runtime_.scene_doc(), force);
    if (!st) {
        status_message_ = (st.error().code == ErrorCode::Conflict)
            ? "Save conflict: resolve banner or force save"
            : ("Save failed: " + st.error().message);
        return st;
    }
    if (recovery_journal_.is_open()) {
        (void)recovery_journal_.record_save_checkpoint(runtime_.scene_doc(), sync_.base_revision());
        pending_recovery_plan_.reset();
        pending_recovery_doc_.reset();
        cached_recovery_status_.recovery_available = false;
        cached_recovery_status_.unclean_shutdown = false;
    }
    status_message_ = force ? "Force-saved scene" : "Saved scene";
    return st;
}

Status EditorApp::resolve_conflict(ConflictResolution resolution) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot resolve sync conflict during Play mode"));
    }
    if (!sync_.has_conflict()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No active sync conflict to resolve"));
    }

    const SyncConflictState cs = sync_.conflict_state();
    const bool disk_doc_valid =
        !cs.disk_doc.name.empty() &&
        cs.disk_revision != "<missing>" &&
        cs.disk_revision != "<unparseable>";
    switch (resolution) {
        case ConflictResolution::KeepLocal: {
            const LiveSceneSync::StateSnapshot prev_sync = sync_.snapshot_state();
            if (disk_doc_valid) {
                sync_.accept_disk_as_base(cs.disk_doc, config_.scene_path, false);
            } else {
                sync_.clear_conflict();
                sync_.mark_dirty();
            }
            if (config_.auto_save && !config_.scene_path.empty()) {
                if (auto save_st = save_scene(!disk_doc_valid); !save_st) {
                    sync_.restore_state(prev_sync);
                    return save_st;
                }
            }
            status_message_ = "Resolved conflict: keeping local edits (unsaved)";
            if (config_.auto_save && !config_.scene_path.empty()) {
                status_message_ = "Resolved conflict: saved local edits";
            }
            return {};
        }
        case ConflictResolution::AcceptDisk: {
            if (!disk_doc_valid) {
                status_message_ = "Accept disk failed: disk scene is missing or unparseable";
                return std::unexpected(make_error(
                    ErrorCode::IoError,
                    "Cannot accept disk scene: file is missing or unparseable (" + cs.disk_revision + ")"));
            }
            auto st = runtime_.load_scene_document_transactional(
                cs.disk_doc,
                scene_base_dir(),
                runtime::SceneTransitionMode::ReconcileInPlace,
                scene::ReconcileOptions{true, true});
            if (!st) {
                status_message_ = "Accept disk failed: " + st.error().message;
                return st;
            }
            sync_.accept_disk_as_base(cs.disk_doc, config_.scene_path, true);
            if (!config_.scene_path.empty()) {
                LiveSceneSync::remove_autosave(config_.scene_path);
            }
            undo_stack_.clear();
            resolve_selection_after_reconcile();
            ensure_editor_camera();
            status_message_ = "Resolved conflict: accepted disk scene";
            return {};
        }
        case ConflictResolution::ApplyMerged: {
            if (auto vst = scene::validate_scene(cs.merged_doc); !vst) {
                status_message_ = "Merged scene invalid: " + vst.error().message;
                return vst;
            }
            const scene::SceneDocument prev_doc = runtime_.scene_doc();
            const std::vector<std::string> prev_selected = selected_names_;
            const std::string prev_primary = selected_entity_name_;
            const LiveSceneSync::StateSnapshot prev_sync = sync_.snapshot_state();

            auto st = runtime_.load_scene_document_transactional(
                cs.merged_doc,
                scene_base_dir(),
                runtime::SceneTransitionMode::ReconcileInPlace,
                scene::ReconcileOptions{true, true});
            if (!st) {
                status_message_ = "Apply merged failed: " + st.error().message;
                return st;
            }
            const bool clean_vs_disk =
                (scene::compute_scene_revision(runtime_.scene_doc()).token == cs.disk_revision);
            sync_.accept_disk_as_base(cs.disk_doc, config_.scene_path, clean_vs_disk);
            resolve_selection_after_reconcile();
            ensure_editor_camera();
            if (config_.auto_save && sync_.is_dirty() && !config_.scene_path.empty()) {
                if (auto save_st = save_scene(false); !save_st) {
                    // Roll back in-memory scene, selection, and complete LiveSceneSync state
                    // (base_doc_, base_revision_, hashes, dirty, conflict) if disk raced or lock timed out.
                    (void)runtime_.load_scene_document_transactional(
                        prev_doc,
                        scene_base_dir(),
                        runtime::SceneTransitionMode::ReconcileInPlace,
                        scene::ReconcileOptions{true, true});
                    set_selection(prev_selected, prev_primary);
                    ensure_editor_camera();
                    sync_.restore_state(prev_sync);
                    return save_st;
                }
            }
            undo_stack_.clear();
            status_message_ = "Resolved conflict: applied merged scene";
            return {};
        }
    }
    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unknown ConflictResolution"));
}

RecoveryStatus EditorApp::recovery_status() const {
    if (pending_recovery_plan_.has_value()) {
        return pending_recovery_plan_->status;
    }
    RecoveryStatus st = cached_recovery_status_;
    if (st.scene_path.empty()) {
        st.scene_path = config_.scene_path;
    }
    if (recovery_journal_.is_open()) {
        st.recovery_dir = recovery_journal_.recovery_dir();
        st.session_id = recovery_journal_.session_id();
        st.base_revision = recovery_journal_.base_revision().token;
        st.wal_last_seq = recovery_journal_.last_seq();
        st.undo_depth = static_cast<uint32_t>(undo_stack_.undo_count());
        st.redo_depth = static_cast<uint32_t>(undo_stack_.redo_count());
    }
    if (pending_recovery_doc_.has_value()) {
        st.recovery_available = true;
        st.autosave_present = true;
        st.autosave_valid = true;
        st.recovered_revision = scene::compute_scene_revision(*pending_recovery_doc_).token;
    }
    return st;
}

Status EditorApp::apply_recovery(bool merge_if_diverged, bool force_override) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot apply recovery during Play mode"));
    }
    if (pending_recovery_plan_.has_value()) {
        // Refresh against live disk state so external edits made between init() and apply_recovery()
        // are ALWAYS detected and never silently overwritten!
        RecoveryJournal::refresh_plan_against_disk(*pending_recovery_plan_);
        const RecoveryPlan plan = *pending_recovery_plan_;
        scene::SceneDocument target_doc{};
        bool used_merge = false;
        if (plan.status.external_revision_changed) {
            if (!merge_if_diverged && !force_override) {
                status_message_ = "Recovery blocked: canonical scene changed externally";
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    std::format("Canonical scene changed externally (base={}, disk={}); "
                                "use merge recovery or force override",
                                plan.status.base_revision,
                                plan.status.disk_revision)));
            }
            if (merge_if_diverged) {
                if (!plan.has_merged_doc) {
                    status_message_ = "Recovery merge unavailable";
                    return std::unexpected(make_error(
                        ErrorCode::Conflict,
                        "Cannot 3-way merge recovery: missing base or disk document"));
                }
                if (!plan.status.merge_clean && !force_override) {
                    status_message_ = std::format("Recovery merge has {} conflict(s)",
                                                  plan.status.merge_conflicts.size());
                    return std::unexpected(make_error(
                        ErrorCode::Conflict,
                        std::format("3-way recovery merge has {} overlapping conflict(s)",
                                    plan.status.merge_conflicts.size())));
                }
                target_doc = plan.merged_doc;
                used_merge = true;
            } else {
                target_doc = plan.recovered_doc;
            }
        } else {
            target_doc = plan.recovered_doc;
        }

        auto load_st = runtime_.load_scene_document_transactional(
            target_doc,
            scene_base_dir(),
            runtime::SceneTransitionMode::ReconcileInPlace,
            scene::ReconcileOptions{true, true});
        if (!load_st) {
            status_message_ = "Recovery failed: " + load_st.error().message;
            return load_st;
        }

        if (used_merge) {
            if (plan.has_disk_doc) {
                sync_.accept_disk_as_base(plan.disk_doc, config_.scene_path, false);
            } else {
                sync_.mark_dirty();
            }
            std::vector<std::unique_ptr<IEditorCommand>> ucmds;
            if (plan.has_disk_doc) {
                ucmds.push_back(std::make_unique<SceneSnapshotCommand>(
                    plan.disk_doc, target_doc, "Merged Crash Recovery"));
            }
            undo_stack_.restore_stacks(std::move(ucmds), {});
            resolve_selection_after_reconcile();
            ensure_editor_camera();
            if (recovery_journal_.is_open()) {
                std::vector<RecoveredUndoEntry> adopted_undo;
                if (plan.has_disk_doc) {
                    adopted_undo.push_back(RecoveredUndoEntry{
                        "Merged Crash Recovery", plan.disk_doc, target_doc, {}, selected_names_, 0u
                    });
                }
                const scene::SceneDocument new_base = plan.has_disk_doc ? plan.disk_doc : target_doc;
                const scene::SceneRevision new_base_rev = scene::compute_scene_revision(new_base);
                (void)recovery_journal_.adopt_recovered_state(
                    runtime_.scene_doc(), new_base, new_base_rev, false,
                    adopted_undo, {}, selected_names_);
            }
            status_message_ = "Recovered merged scene (unsaved)";
        } else {
            plan.populate_undo_stack(undo_stack_);
            if (!plan.recovered_selection.empty()) {
                set_selection(plan.recovered_selection);
            } else {
                resolve_selection_after_reconcile();
            }
            ensure_editor_camera();
            sync_.mark_dirty();
            if (recovery_journal_.is_open()) {
                const scene::SceneDocument new_base = plan.has_base_doc ? plan.base_doc : sync_.base_document();
                scene::SceneRevision new_base_rev = sync_.base_revision();
                bool adopted_base_absent = sync_.expect_disk_absent();
                if (plan.status.external_revision_changed) {
                    // Keep base_doc & base_revision matched (rev0) so a second crash before Save
                    // still detects external divergence against disk (rev1)!
                    adopted_base_absent = plan.status.base_absent;
                    if (plan.has_base_doc) {
                        new_base_rev = scene::compute_scene_revision(plan.base_doc);
                    } else if (!plan.status.base_revision.empty()) {
                        if (auto parsed_rev = scene::parse_scene_revision(plan.status.base_revision)) {
                            new_base_rev = *parsed_rev;
                        }
                    }
                }
                (void)recovery_journal_.adopt_recovered_state(
                    runtime_.scene_doc(), new_base, new_base_rev, adopted_base_absent,
                    plan.undo_entries, plan.redo_entries, selected_names_);
            }
            status_message_ = plan.status.truncated_tail_detected
                ? "Recovered crash WAL (truncated tail skipped; unsaved)"
                : "Recovered crash session (unsaved)";
        }

        pending_recovery_plan_.reset();
        pending_recovery_doc_.reset();
        cached_recovery_status_.recovery_available = false;
        cached_recovery_status_.unclean_shutdown = false;
        return {};
    }

    if (!pending_recovery_doc_.has_value()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No pending recovery available"));
    }

    const scene::SceneDocument recovered = *pending_recovery_doc_;
    const scene::SceneDocument before_doc = runtime_.scene_doc();
    auto st = runtime_.load_scene_document_transactional(
        recovered,
        scene_base_dir(),
        runtime::SceneTransitionMode::ReconcileInPlace,
        scene::ReconcileOptions{true, true});
    if (!st) {
        status_message_ = "Autosave recovery failed: " + st.error().message;
        return st;
    }

    pending_recovery_doc_.reset();
    cached_recovery_status_.recovery_available = false;
    undo_stack_.clear();
    resolve_selection_after_reconcile();
    ensure_editor_camera();
    sync_.mark_dirty();
    if (recovery_journal_.is_open()) {
        (void)recovery_journal_.record_execute(
            "Recovered Autosave", before_doc, runtime_.scene_doc(), {}, selected_names_, 0u, 0u, 0u);
    }
    status_message_ = "Recovered autosave (unsaved)";
    return {};
}

void EditorApp::discard_recovery() noexcept {
    pending_recovery_plan_.reset();
    pending_recovery_doc_.reset();
    cached_recovery_status_.recovery_available = false;
    cached_recovery_status_.unclean_shutdown = false;
    if (recovery_journal_.is_open()) {
        (void)recovery_journal_.discard_pending_and_start_fresh(
            runtime_.scene_doc(), sync_.base_revision(), sync_.expect_disk_absent());
    } else if (!config_.scene_path.empty()) {
        RecoveryJournalOptions opts{};
        opts.scene_path = config_.scene_path;
        opts.recovery_dir = config_.recovery_dir;
        (void)RecoveryJournal::discard(opts);
    }
    if (!config_.scene_path.empty()) {
        LiveSceneSync::remove_autosave(config_.scene_path);
    }
    if (status_message_.starts_with("Autosave recovery") ||
        status_message_.starts_with("Crash recovery")) {
        status_message_ = "Discarded recovery";
    }
}

Status EditorApp::write_autosave_now() {
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Autosave suspended during Play mode"));
    }
    if (pending_recovery_plan_.has_value()) {
        return std::unexpected(make_error(
            ErrorCode::Conflict,
            "Cannot write autosave while prior crash recovery is pending; apply or discard recovery first"));
    }
    if (config_.scene_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No scene_path configured for autosave"));
    }
    if (recovery_journal_.is_open()) {
        if (auto jst = recovery_journal_.write_autosave(
                runtime_.scene_doc(), undo_stack_.undo_count(), undo_stack_.redo_count()); !jst) {
            return jst;
        }
    }
    return LiveSceneSync::write_autosave(config_.scene_path, runtime_.scene_doc());
}

Status EditorApp::recover_autosave() {
    return apply_recovery(false, false);
}

void EditorApp::discard_autosave() noexcept {
    discard_recovery();
}

Result<bool> EditorApp::poll_disk_changes() {
    if (config_.scene_path.empty() || is_in_play_mode()) {
        return false;
    }
    auto res = sync_.poll_disk_changes(runtime_, scene::ReconcileOptions{true, true});
    if (!res) {
        if (res.error().code == ErrorCode::Conflict) {
            const size_t n = sync_.conflict_state().conflicts.size();
            status_message_ = (n == 0u)
                ? std::string("Disk changed (clean merge available)")
                : std::format("Sync conflict ({} conflict{})", n, n == 1u ? "" : "s");
        } else {
            status_message_ = "Reload failed: " + res.error().message;
        }
        log_warn("Editor", "{}", status_message_);
        return res;
    }
    if (*res) {
        if (!sync_.last_poll_merged()) {
            undo_stack_.clear();
            status_message_ = "Reloaded from disk";
        } else {
            status_message_ = "Merged external disk changes";
        }
        resolve_selection_after_reconcile();
        ensure_editor_camera();
    } else if (!sync_.has_conflict() && sync_.last_failed_hash() == 0 &&
               (status_message_.starts_with("Reload failed:") ||
                status_message_.starts_with("Sync conflict") ||
                status_message_.starts_with("Disk changed"))) {
        status_message_ = "Ready";
    }
    return res;
}

Status EditorApp::add_entity(const scene::SceneEntity& desc) {
    return execute_undoable(std::make_unique<AddEntityCommand>(desc));
}

Status EditorApp::remove_selected_entity() {
    return remove_selected_entities(false);
}

Status EditorApp::remove_selected_entities(bool include_descendants) {
    if (selected_names_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    auto names = selected_names_;
    return execute_undoable(std::make_unique<DeleteEntitiesCommand>(std::move(names), include_descendants));
}

Status EditorApp::reparent_entity(std::string_view child, std::string_view new_parent) {
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot reparent during Play mode"));
    }
    const scene::SceneEntity* se = find_doc_entity(child);
    if (!se) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Child entity not found: " + std::string(child)));
    }
    if (se->parent == new_parent) {
        return {};
    }
    return execute_undoable(
        std::make_unique<ReparentEntityCommand>(std::string(child), se->parent, std::string(new_parent)));
}

Status EditorApp::duplicate_selected_entities() {
    if (selected_names_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entities selected to duplicate"));
    }
    return execute_undoable(std::make_unique<DuplicateEntitiesCommand>(selected_names_));
}

void EditorApp::copy_selected_entities() {
    if (selected_names_.empty()) {
        return;
    }
    clipboard_ = collect_subtree_entities(runtime_.scene_doc(), selected_names_);
    status_message_ = std::format("Copied {} entit{}",
                                  clipboard_.size(), clipboard_.size() == 1 ? "y" : "ies");
}

Status EditorApp::paste_clipboard_entities() {
    if (clipboard_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Clipboard is empty"));
    }
    return execute_undoable(std::make_unique<PasteEntitiesCommand>(clipboard_));
}

Status EditorApp::add_component_to_selected(ComponentKind kind, std::string_view uri) {
    if (selected_entity_name_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    const scene::SceneEntity* cur = find_doc_entity(selected_entity_name_);
    if (!cur) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected entity missing"));
    }
    auto find_default_asset_uri = [&](assets::AssetType type) -> std::string {
        const auto list = asset_db_.list_all(type);
        if (list.empty()) {
            return {};
        }
        std::string res = list[0]->rel_path;
        if (!config_.scene_path.empty()) {
            std::error_code ec;
            const std::filesystem::path rel = std::filesystem::relative(
                list[0]->abs_path, config_.scene_path.parent_path(), ec);
            if (!ec && !rel.empty()) {
                res = rel.generic_string();
            }
        }
        return res;
    };

    scene::SceneEntity after = *cur;
    switch (kind) {
        case ComponentKind::Mesh:
            if (after.mesh.empty() || !uri.empty()) {
                after.mesh = uri.empty() ? "proc://cube" : std::string(uri);
            }
            break;
        case ComponentKind::Material:
            if (!after.material) after.material = scene::SceneMaterial{};
            break;
        case ComponentKind::Physics:
            if (!after.physics) after.physics = scene::ScenePhysics{};
            break;
        case ComponentKind::Audio:
            if (!after.audio) {
                scene::SceneAudio au{};
                au.uri = uri.empty() ? "audio://sine/440" : std::string(uri);
                au.playing = false;
                after.audio = std::move(au);
            }
            break;
        case ComponentKind::Script:
            if (!after.script) {
                std::string resolved = uri.empty()
                    ? find_default_asset_uri(assets::AssetType::Script)
                    : std::string(uri);
                if (resolved.empty()) {
                    status_message_ = "Assign a script asset or pass a script URI";
                    return std::unexpected(make_error(
                        ErrorCode::InvalidArgument,
                        "No script URI provided and no script asset found in project"));
                }
                scene::SceneScript sc{};
                sc.uri = std::move(resolved);
                sc.kind = "vm";
                sc.enabled = true;
                after.script = std::move(sc);
            }
            break;
        case ComponentKind::Skeleton:
            if (!after.skeleton) {
                std::string resolved = uri.empty()
                    ? find_default_asset_uri(assets::AssetType::Skeleton)
                    : std::string(uri);
                if (resolved.empty()) {
                    status_message_ = "Assign a skeleton asset or pass a skeleton URI";
                    return std::unexpected(make_error(
                        ErrorCode::InvalidArgument,
                        "No skeleton URI provided and no skeleton asset found in project"));
                }
                scene::SceneSkeleton sk{};
                sk.uri = std::move(resolved);
                sk.playing = true;
                after.skeleton = std::move(sk);
            }
            break;
        case ComponentKind::Network:
            if (!after.network) after.network = scene::SceneNetwork{};
            break;
    }
    if (after == *cur) {
        return {};
    }
    return execute_undoable(
        std::make_unique<ModifyEntityCommand>(
            cur->name, *cur, std::move(after),
            std::string("Add ") + component_kind_label(kind)));
}

Status EditorApp::remove_component_from_selected(ComponentKind kind) {
    if (selected_entity_name_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    const scene::SceneEntity* cur = find_doc_entity(selected_entity_name_);
    if (!cur) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected entity missing"));
    }
    scene::SceneEntity after = *cur;
    switch (kind) {
        case ComponentKind::Mesh:     after.mesh.clear(); break;
        case ComponentKind::Material: after.material.reset(); break;
        case ComponentKind::Physics:  after.physics.reset(); break;
        case ComponentKind::Audio:    after.audio.reset(); break;
        case ComponentKind::Script:   after.script.reset(); break;
        case ComponentKind::Skeleton: after.skeleton.reset(); break;
        case ComponentKind::Network:  after.network.reset(); break;
    }
    if (after == *cur) {
        return {};
    }
    return execute_undoable(
        std::make_unique<ModifyEntityCommand>(
            cur->name, *cur, std::move(after),
            std::string("Remove ") + component_kind_label(kind)));
}

Status EditorApp::reset_selected_transform() {
    if (selected_names_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    std::vector<EntityTransformDelta> deltas;
    deltas.reserve(selected_names_.size());
    for (const std::string& name : selected_names_) {
        if (const scene::SceneEntity* se = find_doc_entity(name)) {
            deltas.push_back(EntityTransformDelta{
                se->name,
                se->pos, se->rot, se->scale,
                Float3{0.0f, 0.0f, 0.0f}, Float3{0.0f, 0.0f, 0.0f}, Float3{1.0f, 1.0f, 1.0f}
            });
        }
    }
    if (deltas.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected entities missing"));
    }
    return execute_undoable(
        std::make_unique<TransformCommand>(std::move(deltas), 0u, "Reset Transform"));
}

Status EditorApp::reset_selected_component(ComponentKind kind) {
    if (selected_entity_name_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    const scene::SceneEntity* cur = find_doc_entity(selected_entity_name_);
    if (!cur) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected entity missing"));
    }
    scene::SceneEntity after = *cur;
    switch (kind) {
        case ComponentKind::Mesh:
            after.mesh = "proc://cube";
            break;
        case ComponentKind::Material:
            if (after.material) after.material = scene::SceneMaterial{};
            break;
        case ComponentKind::Physics:
            if (after.physics) after.physics = scene::ScenePhysics{};
            break;
        case ComponentKind::Audio:
            if (after.audio) {
                const std::string uri = after.audio->uri;
                after.audio = scene::SceneAudio{};
                after.audio->uri = uri;
            }
            break;
        case ComponentKind::Script:
            if (after.script) {
                const std::string uri = after.script->uri;
                const std::string k = after.script->kind;
                after.script = scene::SceneScript{};
                after.script->uri = uri;
                after.script->kind = k;
            }
            break;
        case ComponentKind::Skeleton:
            if (after.skeleton) {
                const std::string uri = after.skeleton->uri;
                after.skeleton = scene::SceneSkeleton{};
                after.skeleton->uri = uri;
            }
            break;
        case ComponentKind::Network:
            if (after.network) after.network = scene::SceneNetwork{};
            break;
    }
    if (after == *cur) {
        return {};
    }
    return execute_undoable(
        std::make_unique<ModifyEntityCommand>(
            cur->name, *cur, std::move(after),
            std::string("Reset ") + component_kind_label(kind)));
}

std::vector<std::shared_ptr<const ecs::ComponentTypeDesc>> EditorApp::inspected_reflected_components() const {
    std::vector<std::shared_ptr<const ecs::ComponentTypeDesc>> out;
    if (selected_entity_name_.empty()) {
        return out;
    }
    const auto& ents = runtime_.scene_doc().entities;
    const scene::SceneEntity* se = nullptr;
    for (const auto& e : ents) {
        if (e.name == selected_entity_name_) {
            se = &e;
            break;
        }
    }
    if (!se) {
        return out;
    }

    const auto all = ecs::TypeRegistry::instance().all_types();
    // Place attached plugin components first for prominent visibility, followed by built-ins
    for (const auto& desc : all) {
        if (desc && desc->is_plugin_component &&
            scene::entity_has_reflected_component(*se, desc->name)) {
            out.push_back(desc);
        }
    }
    for (const auto& desc : all) {
        if (desc && !desc->is_plugin_component &&
            desc->name != "NameComponent" &&
            scene::entity_has_reflected_component(*se, desc->name)) {
            out.push_back(desc);
        }
    }
    return out;
}

Status EditorApp::attach_reflected_component_to_selected(std::string_view component_name) {
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::EditorError, "Cannot edit components during Play mode"));
    }
    if (selected_entity_name_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    const scene::SceneEntity* cur = find_doc_entity(selected_entity_name_);
    if (!cur) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected entity missing"));
    }
    scene::SceneEntity after = *cur;
    if (auto st = scene::attach_entity_reflected_component(after, component_name); !st) {
        return st;
    }
    if (after == *cur) {
        return {};
    }
    return execute_undoable(
        std::make_unique<ModifyEntityCommand>(
            cur->name, *cur, std::move(after),
            "Attach " + std::string(component_name)));
}

Status EditorApp::detach_reflected_component_from_selected(std::string_view component_name) {
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::EditorError, "Cannot edit components during Play mode"));
    }
    if (selected_entity_name_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    const scene::SceneEntity* cur = find_doc_entity(selected_entity_name_);
    if (!cur) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected entity missing"));
    }
    scene::SceneEntity after = *cur;
    if (auto st = scene::remove_entity_reflected_component(after, component_name); !st) {
        return st;
    }
    if (after == *cur) {
        return {};
    }
    return execute_undoable(
        std::make_unique<ModifyEntityCommand>(
            cur->name, *cur, std::move(after),
            "Detach " + std::string(component_name)));
}

Result<scene::JsonValue> EditorApp::get_selected_reflected_property(
    std::string_view component_name,
    std::string_view property_name) const {
    if (selected_entity_name_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    for (const auto& e : runtime_.scene_doc().entities) {
        if (e.name == selected_entity_name_) {
            return scene::get_entity_reflected_property(e, component_name, property_name);
        }
    }
    return std::unexpected(make_error(ErrorCode::NotFound, "Selected entity missing"));
}

Status EditorApp::set_selected_reflected_property(std::string_view component_name,
                                                  std::string_view property_name,
                                                  const scene::JsonValue& value,
                                                  uint64_t merge_token) {
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::EditorError, "Cannot edit properties during Play mode"));
    }
    if (selected_entity_name_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    const scene::SceneEntity* cur = find_doc_entity(selected_entity_name_);
    if (!cur) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected entity missing"));
    }
    scene::SceneEntity after = *cur;
    if (auto st = scene::set_entity_reflected_property(
            after, component_name, property_name, value, ecs::RangePolicy::Clamp); !st) {
        return st;
    }
    if (after == *cur) {
        return {};
    }
    return execute_undoable(
        std::make_unique<ModifyEntityCommand>(
            cur->name, *cur, std::move(after),
            std::format("Set {}.{}", component_name, property_name),
            merge_token));
}

Status EditorApp::reset_selected_reflected_property(std::string_view component_name,
                                                    std::string_view property_name) {
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::EditorError, "Cannot reset properties during Play mode"));
    }
    if (selected_entity_name_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    const scene::SceneEntity* cur = find_doc_entity(selected_entity_name_);
    if (!cur) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected entity missing"));
    }
    scene::SceneEntity after = *cur;
    if (auto st = scene::reset_entity_reflected_property(after, component_name, property_name); !st) {
        return st;
    }
    if (after == *cur) {
        return {};
    }
    return execute_undoable(
        std::make_unique<ModifyEntityCommand>(
            cur->name, *cur, std::move(after),
            std::format("Reset {}.{}", component_name, property_name)));
}

Status EditorApp::reset_selected_reflected_component(std::string_view component_name) {
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::EditorError, "Cannot reset component during Play mode"));
    }
    if (selected_entity_name_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No entity selected"));
    }
    const scene::SceneEntity* cur = find_doc_entity(selected_entity_name_);
    if (!cur) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected entity missing"));
    }
    scene::SceneEntity after = *cur;
    if (auto st = scene::reset_entity_reflected_component(after, component_name); !st) {
        return st;
    }
    if (after == *cur) {
        return {};
    }
    return execute_undoable(
        std::make_unique<ModifyEntityCommand>(
            cur->name, *cur, std::move(after),
            "Reset " + std::string(component_name)));
}

Status EditorApp::add_scene_camera(const scene::SceneCamera& cam) {
    auto after_cams = runtime_.scene_doc().cameras;
    scene::SceneCamera added = cam;
    if (added.name.empty()) {
        auto cam_exists = [&](std::string_view n) {
            return std::any_of(after_cams.begin(), after_cams.end(),
                               [&](const scene::SceneCamera& c) { return c.name == n; });
        };
        uint32_t suffix = 1;
        do {
            added.name = std::format("Camera_{}", suffix++);
        } while (cam_exists(added.name));
    }
    after_cams.push_back(std::move(added));
    return execute_undoable(
        std::make_unique<ModifySceneExtrasCommand>(
            runtime_.scene_doc().cameras, std::move(after_cams),
            runtime_.scene_doc().lights, runtime_.scene_doc().lights,
            "Add Camera"));
}

Status EditorApp::remove_scene_camera(std::string_view name) {
    auto after_cams = runtime_.scene_doc().cameras;
    const size_t n = std::erase_if(after_cams, [&](const scene::SceneCamera& c) { return c.name == name; });
    if (n == 0) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Camera not found: " + std::string(name)));
    }
    return execute_undoable(
        std::make_unique<ModifySceneExtrasCommand>(
            runtime_.scene_doc().cameras, std::move(after_cams),
            runtime_.scene_doc().lights, runtime_.scene_doc().lights,
            "Remove Camera"));
}

Status EditorApp::add_scene_light(const scene::SceneLight& light) {
    auto after_lights = runtime_.scene_doc().lights;
    scene::SceneLight added = light;
    if (added.name.empty()) {
        auto light_exists = [&](std::string_view n) {
            return std::any_of(after_lights.begin(), after_lights.end(),
                               [&](const scene::SceneLight& l) { return l.name == n; });
        };
        uint32_t suffix = 1;
        do {
            added.name = std::format("Light_{}", suffix++);
        } while (light_exists(added.name));
    }
    after_lights.push_back(std::move(added));
    return execute_undoable(
        std::make_unique<ModifySceneExtrasCommand>(
            runtime_.scene_doc().cameras, runtime_.scene_doc().cameras,
            runtime_.scene_doc().lights, std::move(after_lights),
            "Add Light"));
}

Status EditorApp::remove_scene_light(std::string_view name) {
    auto after_lights = runtime_.scene_doc().lights;
    const size_t n = std::erase_if(after_lights, [&](const scene::SceneLight& l) { return l.name == name; });
    if (n == 0) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Light not found: " + std::string(name)));
    }
    return execute_undoable(
        std::make_unique<ModifySceneExtrasCommand>(
            runtime_.scene_doc().cameras, runtime_.scene_doc().cameras,
            runtime_.scene_doc().lights, std::move(after_lights),
            "Remove Light"));
}

Status EditorApp::add_prefab_instance(const scene::ScenePrefabInstance& instance) {
    scene::ScenePrefabInstance inst = instance;
    if (inst.name.empty()) {
        inst.name = generate_unique_entity_name(runtime_.scene_doc(), "PrefabInstance");
    }
    return execute_undoable(std::make_unique<AddPrefabInstanceCommand>(std::move(inst)));
}

Status EditorApp::remove_prefab_instance(std::string_view instance_name) {
    return execute_undoable(
        std::make_unique<DeletePrefabInstancesCommand>(
            std::vector<std::string>{std::string(instance_name)}));
}

Status EditorApp::set_prefab_override(std::string_view instance_name,
                                      const scene::PrefabOverride& ov) {
    const auto& pis = runtime_.scene_doc().prefab_instances;
    auto it = std::find_if(pis.begin(), pis.end(),
                           [&](const scene::ScenePrefabInstance& p) { return p.name == instance_name; });
    if (it == pis.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Prefab instance not found: " + std::string(instance_name)));
    }
    scene::ScenePrefabInstance after = *it;
    bool replaced = false;
    for (scene::PrefabOverride& cur : after.overrides) {
        const bool same_target =
            (ov.target_local_id.is_valid() && cur.target_local_id == ov.target_local_id) ||
            (!ov.target_local_id.is_valid() && !cur.target_local_id.is_valid() &&
             cur.target_path == ov.target_path);
        if (same_target && cur.field_path == ov.field_path) {
            cur = ov;
            replaced = true;
            break;
        }
    }
    if (!replaced) {
        after.overrides.push_back(ov);
    }
    return execute_undoable(
        std::make_unique<ModifyPrefabInstanceCommand>(
            it->name, *it, std::move(after), "Override Prefab"));
}

Status EditorApp::clear_prefab_override(std::string_view instance_name,
                                        std::string_view target_path,
                                        std::string_view field_path) {
    const auto& pis = runtime_.scene_doc().prefab_instances;
    auto it = std::find_if(pis.begin(), pis.end(),
                           [&](const scene::ScenePrefabInstance& p) { return p.name == instance_name; });
    if (it == pis.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Prefab instance not found: " + std::string(instance_name)));
    }
    scene::ScenePrefabInstance after = *it;
    const size_t removed = std::erase_if(after.overrides, [&](const scene::PrefabOverride& cur) {
        return cur.target_path == target_path && cur.field_path == field_path;
    });
    if (removed == 0) {
        return {};
    }
    return execute_undoable(
        std::make_unique<ModifyPrefabInstanceCommand>(
            it->name, *it, std::move(after), "Clear Prefab Override"));
}

Status EditorApp::commit_inspector_mutation() {
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot commit inspector mutation during Play mode"));
    }
    const scene::SceneDocument before_doc = runtime_.scene_doc();
    Status st = sync_.apply_editor_mutation(
        runtime_.scene_doc(), runtime_.world(), runtime_.assets(), runtime_.entity_map(),
        config_.scene_path, config_.scene_path.parent_path(),
        config_.auto_save && !config_.scene_path.empty());
    if (st && !config_.auto_save && !config_.scene_path.empty()) {
        (void)LiveSceneSync::write_autosave(config_.scene_path, runtime_.scene_doc());
        if (recovery_journal_.is_open()) {
            if (pending_recovery_plan_.has_value()) {
                pending_recovery_plan_.reset();
                cached_recovery_status_.recovery_available = false;
            }
            (void)recovery_journal_.record_execute(
                "Inspector Edit",
                before_doc,
                runtime_.scene_doc(),
                selected_names_,
                selected_names_,
                0u,
                undo_stack_.undo_count(),
                undo_stack_.redo_count());
        }
    }
    return st;
}

Status EditorApp::refresh_asset_browser() {
    if (asset_root_dir_.empty()) {
        asset_root_dir_ = resolve_editor_asset_root(config_.scene_path);
    }
    if (asset_root_dir_.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "No project directory configured for Asset Browser"));
    }
    auto st = asset_db_.scan(asset_root_dir_, false);
    if (!st) {
        status_message_ = "Asset scan failed: " + st.error().message;
        return st;
    }
    if (selected_asset_uuid_.is_valid() && !asset_db_.find_by_uuid(selected_asset_uuid_)) {
        selected_asset_uuid_ = {};
    }
    status_message_ = std::format("Assets: {}", asset_db_.asset_count());
    return {};
}

std::vector<const assets::AssetRecord*> EditorApp::filtered_assets() const {
    auto all = asset_db_.list_all(asset_filter_);
    if (asset_search_query_.empty()) {
        return all;
    }
    const std::string needle = to_lower_copy(asset_search_query_);
    std::vector<const assets::AssetRecord*> out;
    out.reserve(all.size());
    for (const assets::AssetRecord* rec : all) {
        const std::string path_l = to_lower_copy(rec->rel_path);
        const std::string uuid_l = to_lower_copy(rec->uuid.to_string());
        if (path_l.find(needle) != std::string::npos || uuid_l.find(needle) != std::string::npos) {
            out.push_back(rec);
        }
    }
    return out;
}

void EditorApp::select_asset(const assets::AssetUuid& uuid) {
    if (const assets::AssetRecord* rec = asset_db_.find_by_uuid(uuid)) {
        selected_asset_uuid_ = uuid;
        if (rec->type == assets::AssetType::Texture) {
            asset_reimport_compression_ = rec->meta.texture.compression;
            asset_reimport_srgb_ = rec->meta.texture.srgb;
        }
    } else {
        selected_asset_uuid_ = {};
    }
}

Status EditorApp::assign_selected_asset_to_entity() {
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot assign assets during Play mode"));
    }
    if (!selected_asset_uuid_.is_valid()) {
        status_message_ = "No asset selected";
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No asset selected in Asset Browser"));
    }
    const assets::AssetRecord* rec = asset_db_.find_by_uuid(selected_asset_uuid_);
    if (!rec) {
        status_message_ = "Selected asset missing";
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected asset no longer in AssetDatabase"));
    }
    if (selected_entity_name_.empty()) {
        status_message_ = "Select an entity first";
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No entity selected for asset assignment"));
    }

    const scene::SceneEntity* cur = find_doc_entity(selected_entity_name_);
    if (!cur) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected entity missing from SceneDocument"));
    }

    scene::SceneEntity after = *cur;
    std::string assigned_uri = rec->rel_path;
    if (!config_.scene_path.empty()) {
        std::error_code ec;
        const std::filesystem::path rel = std::filesystem::relative(rec->abs_path, config_.scene_path.parent_path(), ec);
        if (!ec && !rel.empty()) {
            assigned_uri = rel.generic_string();
        }
    }

    switch (rec->type) {
        case assets::AssetType::Mesh:
            after.mesh = assigned_uri;
            break;
        case assets::AssetType::Texture:
            if (!after.material) {
                after.material = scene::SceneMaterial{};
            }
            if (rec->meta.texture.is_normal_map ||
                rec->meta.texture.compression == assets::TextureCompression::BC5) {
                after.material->normal_tex = assigned_uri;
            } else {
                after.material->albedo_tex = assigned_uri;
            }
            break;
        case assets::AssetType::Audio: {
            scene::SceneAudio au = after.audio.value_or(scene::SceneAudio{});
            au.uri = assigned_uri;
            after.audio = std::move(au);
            break;
        }
        case assets::AssetType::Script: {
            scene::SceneScript sc = after.script.value_or(scene::SceneScript{});
            sc.uri = assigned_uri;
            after.script = std::move(sc);
            break;
        }
        case assets::AssetType::Skeleton: {
            scene::SceneSkeleton sk = after.skeleton.value_or(scene::SceneSkeleton{});
            sk.uri = assigned_uri;
            after.skeleton = std::move(sk);
            break;
        }
        case assets::AssetType::Material:
            after.material_graph_uri = assigned_uri;
            break;
        case assets::AssetType::AnimGraph: {
            if (!after.skeleton) {
                status_message_ = "Entity needs a Skeleton before assigning AnimGraph";
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Target entity has no skeleton component for AnimGraph"));
            }
            after.skeleton->anim_graph_uri = assigned_uri;
            break;
        }
        default:
            status_message_ = "Cannot assign this asset type";
            return std::unexpected(make_error(ErrorCode::Unsupported,
                                              "Cannot assign asset of type: " +
                                              std::string(assets::asset_type_to_string(rec->type))));
    }

    const std::string msg = "Assigned " + rec->abs_path.filename().string() + " -> " + selected_entity_name_;
    auto st = execute_undoable(
        std::make_unique<ModifyEntityCommand>(cur->name, *cur, std::move(after), "Assign Asset"),
        msg);
    if (!st) {
        status_message_ = "Assign failed: " + st.error().message;
    }
    return st;
}

Status EditorApp::reimport_selected_asset(assets::TextureCompression compression, bool srgb) {
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot reimport assets during Play mode"));
    }
    if (!selected_asset_uuid_.is_valid()) {
        status_message_ = "No asset selected";
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No asset selected for reimport"));
    }
    const assets::AssetRecord* rec = asset_db_.find_by_uuid(selected_asset_uuid_);
    if (!rec) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Selected asset missing"));
    }

    if (rec->type == assets::AssetType::Texture) {
        assets::TextureImportSettings tset = rec->meta.texture;
        tset.compression = compression;
        tset.srgb = (compression == assets::TextureCompression::BC5) ? false : srgb;
        if (auto st = asset_db_.reimport(rec->uuid, tset); !st) {
            status_message_ = "Reimport failed: " + st.error().message;
            return st;
        }

        auto reload_if_cached = [&](std::string_view uri, bool cs) {
            if (auto id = runtime_.assets().find_texture_id(uri, {}, cs)) {
                (void)runtime_.assets().unload_texture(*id);
                (void)runtime_.renderer().invalidate_texture(*id);
                (void)runtime_.assets().load_texture(uri, {}, cs);
            }
        };
        const std::string abs_str = rec->abs_path.generic_string();
        const std::string uuid_uri = rec->uuid.to_uri();
        reload_if_cached(abs_str, true);
        reload_if_cached(abs_str, false);
        reload_if_cached(uuid_uri, true);
        reload_if_cached(uuid_uri, false);

        if (runtime_.has_scene()) {
            (void)runtime_.load_scene_document_transactional(
                runtime_.scene_doc(),
                scene_base_dir(),
                runtime::SceneTransitionMode::ReconcileInPlace,
                scene::ReconcileOptions{true, true});
            resolve_selection_after_reconcile();
            ensure_editor_camera();
        }

        asset_reimport_compression_ = tset.compression;
        asset_reimport_srgb_ = tset.srgb;
        status_message_ = std::format("Reimported {} ({}, {})",
                                      rec->abs_path.filename().string(),
                                      assets::texture_compression_to_string(tset.compression),
                                      tset.srgb ? "sRGB" : "linear");
        return {};
    }

    if (rec->type == assets::AssetType::Mesh) {
        std::string ext = rec->abs_path.extension().string();
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (ext == ".glb" || ext == ".gltf") {
            scene::GltfImportOptions gopts{};
            gopts.preserve_authored_overrides = true;
            gopts.compression = compression;
            auto gres = reimport_gltf_asset(rec->abs_path, gopts);
            if (!gres) return std::unexpected(gres.error());
            return {};
        }
        assets::MeshImportSettings mset = rec->meta.mesh;
        if (auto st = asset_db_.reimport(rec->uuid, mset); !st) {
            status_message_ = "Reimport failed: " + st.error().message;
            return st;
        }
        status_message_ = "Reimported mesh " + rec->abs_path.filename().string();
        return {};
    }

    if ((rec->type == assets::AssetType::Scene || rec->type == assets::AssetType::Prefab) &&
        !rec->meta.import_source_path.empty()) {
        std::filesystem::path src_p(rec->meta.import_source_path);
        if (src_p.is_relative() && !asset_root_dir_.empty()) {
            src_p = asset_root_dir_ / src_p;
        }
        std::error_code ec;
        if (std::filesystem::exists(src_p, ec) && !ec) {
            scene::GltfImportOptions gopts{};
            gopts.preserve_authored_overrides = true;
            gopts.compression = compression;
            auto gres = reimport_gltf_asset(src_p, gopts);
            if (!gres) return std::unexpected(gres.error());
            return {};
        }
    }

    auto rres = asset_db_.reimport(rec->uuid.to_string(), std::nullopt, std::nullopt);
    if (!rres) {
        status_message_ = "Reimport failed: " + rres.error().message;
        return std::unexpected(rres.error());
    }
    status_message_ = "Reimported " + rec->abs_path.filename().string();
    return {};
}

Result<assets::GltfExportResult> EditorApp::export_selection_to_glb(
    const std::filesystem::path& out_path,
    bool include_colliders) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp is not initialized"));
    }
    assets::GltfExportOptions opts{};
    opts.base_dir = scene_base_dir();
    opts.entity_filter = selected_names_;
    opts.include_colliders = include_colliders;
    opts.embed_textures = true;
    opts.include_cameras = selected_names_.empty();
    opts.include_lights = selected_names_.empty();
    opts.include_stratum_extras = true;

    auto res = assets::export_scene_to_glb(runtime_.scene_doc(), out_path, opts);
    if (!res) {
        status_message_ = "Export GLB failed: " + res.error().message;
        return std::unexpected(res.error());
    }
    pending_reimport_glb_path_ = res->output_path;
    status_message_ = std::format("Exported {} ({} nodes, {} meshes, {} cols, {} B)",
                                  res->output_path.filename().string(),
                                  res->node_count,
                                  res->mesh_count,
                                  res->collider_count,
                                  static_cast<unsigned long long>(res->bytes_written));
    return res;
}

Result<scene::GltfReimportDiff> EditorApp::preview_gltf_reimport_diff(
    const std::filesystem::path& glb_path,
    const scene::GltfImportOptions& options) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp is not initialized"));
    }
    scene::GltfImportOptions eff = options;
    eff.target = scene::GltfImportTarget::Scene;
    if (eff.out_dir.empty()) {
        eff.out_dir = scene_base_dir();
    }
    if (eff.target_document_path.empty() && !config_.scene_path.empty()) {
        eff.target_document_path = config_.scene_path;
    }

    auto diff_res = scene::preview_gltf_reimport_diff(glb_path, runtime_.scene_doc(), eff);
    if (!diff_res) {
        status_message_ = "GLB diff preview failed: " + diff_res.error().message;
        return std::unexpected(diff_res.error());
    }
    last_reimport_diff_ = *diff_res;
    pending_reimport_glb_path_ = glb_path;
    reimport_diff_visible_ = true;
    reimport_diff_scroll_y_ = 0.0f;
    status_message_ = std::format("GLB Diff: +{} ~{} -{} | cols:{} mats:{} kept:{}",
                                  diff_res->added_entities.size(),
                                  diff_res->updated_entities.size(),
                                  diff_res->removed_entities.size(),
                                  diff_res->collider_changes,
                                  diff_res->material_changes,
                                  diff_res->preserved_override_count);
    return diff_res;
}

Result<scene::GltfImportResult> EditorApp::reimport_gltf_asset(
    const std::filesystem::path& glb_path,
    const scene::GltfImportOptions& options) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp is not initialized"));
    }
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot reimport GLB during Play mode"));
    }

    scene::GltfImportOptions eff = options;
    eff.target = scene::GltfImportTarget::Scene;
    if (eff.out_dir.empty()) {
        eff.out_dir = scene_base_dir();
    }
    if (eff.target_document_path.empty() && !config_.scene_path.empty()) {
        eff.target_document_path = config_.scene_path;
    }

    const scene::SceneDocument before_doc = runtime_.scene_doc();
    const std::vector<std::string> before_sel = selected_names_;

    auto merged_res = scene::import_gltf_into_scene_document(glb_path, before_doc, eff);
    if (!merged_res) {
        status_message_ = "GLB reimport failed: " + merged_res.error().message;
        return std::unexpected(merged_res.error());
    }

    const std::filesystem::path base = scene_base_dir();
    auto reload_cb = [this, base](const scene::SceneDocument& target_doc) -> Status {
        std::unordered_set<std::string> mesh_uris;
        std::unordered_set<std::string> srgb_tex_uris;
        std::unordered_set<std::string> lin_tex_uris;
        for (const auto& e : target_doc.entities) {
            if (!e.mesh.empty() && !e.mesh.starts_with("proc://")) {
                mesh_uris.insert(e.mesh);
            }
            if (e.material) {
                if (!e.material->albedo_tex.empty() && !e.material->albedo_tex.starts_with("tex://")) {
                    srgb_tex_uris.insert(e.material->albedo_tex);
                }
                if (!e.material->emissive_tex.empty() && !e.material->emissive_tex.starts_with("tex://")) {
                    srgb_tex_uris.insert(e.material->emissive_tex);
                }
                if (!e.material->normal_tex.empty() && !e.material->normal_tex.starts_with("tex://")) {
                    lin_tex_uris.insert(e.material->normal_tex);
                }
                if (!e.material->orm_tex.empty() && !e.material->orm_tex.starts_with("tex://")) {
                    lin_tex_uris.insert(e.material->orm_tex);
                }
            }
        }
        for (const std::string& uri : mesh_uris) {
            if (auto id = runtime_.assets().find_id(uri, base)) {
                (void)runtime_.assets().reload_mesh(uri, base);
                (void)runtime_.renderer().invalidate_mesh(*id);
            }
        }
        for (const std::string& uri : srgb_tex_uris) {
            if (auto id = runtime_.assets().find_texture_id(uri, base, true)) {
                (void)runtime_.assets().reload_texture(uri, base, true);
                (void)runtime_.renderer().invalidate_texture(*id);
            }
        }
        for (const std::string& uri : lin_tex_uris) {
            if (auto id = runtime_.assets().find_texture_id(uri, base, false)) {
                (void)runtime_.assets().reload_texture(uri, base, false);
                (void)runtime_.renderer().invalidate_texture(*id);
            }
        }
        return {};
    };

    const std::string cmd_label = "Reimport " + glb_path.filename().string();
    const std::string ok_msg = std::format(
        "Reimported {} (+{} ~{} -{}, kept {} overrides)",
        glb_path.filename().string(),
        merged_res->import_result.diff.added_entities.size(),
        merged_res->import_result.diff.updated_entities.size(),
        merged_res->import_result.diff.removed_entities.size(),
        merged_res->import_result.diff.preserved_override_count);

    auto cmd = std::make_unique<ReimportGltfCommand>(
        before_doc,
        std::move(merged_res->merged_doc),
        before_sel,
        before_sel,
        merged_res->import_result.diff,
        cmd_label,
        std::move(reload_cb));

    if (auto st = execute_undoable(std::move(cmd), ok_msg); !st) {
        status_message_ = "GLB reimport commit failed: " + st.error().message;
        return std::unexpected(st.error());
    }

    // Update output .stmeta source path + hash if scene path exists
    if (eff.write_meta && !config_.scene_path.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(config_.scene_path, ec) && !ec) {
            const std::filesystem::path mp = assets::meta_path_for(config_.scene_path);
            assets::AssetMeta meta{};
            if (auto existing_meta = assets::load_asset_meta(mp)) {
                meta = *existing_meta;
            } else {
                meta.uuid = assets::AssetUuid::generate_v4();
                meta.asset_type = assets::AssetType::Scene;
                meta.source_path = config_.scene_path.filename().generic_string();
            }
            meta.import_source_path = glb_path.lexically_normal().generic_string();
            meta.import_source_hash = merged_res->import_result.source_hash;
            if (auto h = assets::hash_file_fnv1a(config_.scene_path)) {
                meta.content_hash = *h;
            }
            meta.settings_hash = meta.compute_settings_hash();
            (void)assets::save_asset_meta(mp, meta);
            merged_res->import_result.output_uuid = meta.uuid;
        }
    }

    last_reimport_diff_ = merged_res->import_result.diff;
    pending_reimport_glb_path_ = glb_path;
    reimport_diff_visible_ = false;
    (void)refresh_asset_browser();
    return std::move(merged_res->import_result);
}

assets::EvictionReport EditorApp::evict_unused_assets(uint32_t* out_evicted_gpu_textures) {
    std::unordered_set<uint64_t> keep_meshes;
    std::unordered_set<uint64_t> keep_textures;
    scene::collect_world_asset_refs(runtime_.world(), keep_meshes, keep_textures);

    const assets::EvictionReport report = runtime_.assets().evict_unused(keep_meshes, keep_textures);
    const uint32_t gpu_evicted_tex = runtime_.renderer().evict_unused_textures(runtime_.assets());
    const uint32_t gpu_evicted_mesh = runtime_.renderer().evict_unused_meshes(runtime_.assets());
    runtime_.renderer().sync_residency_gpu_usage(runtime_.assets());
    if (out_evicted_gpu_textures) {
        *out_evicted_gpu_textures = gpu_evicted_tex;
    }

    status_message_ = std::format("Evicted {}M/{}T ({} GPU T/{} M, {} B)",
                                  report.evicted_meshes,
                                  report.evicted_textures,
                                  gpu_evicted_tex,
                                  gpu_evicted_mesh,
                                  static_cast<unsigned long long>(report.freed_bytes));
    return report;
}

void EditorApp::build_toolbar_ui() {
    const float w = static_cast<float>(config_.width);
    ui_.register_blocker_rect(0.0f, 0.0f, w, kToolbarHeight);
    ui_.add_rect_filled(0.0f, 0.0f, w, kToolbarHeight, pack_rgba(30, 34, 42, 245));
    ui_.add_rect_border(0.0f, 0.0f, w, kToolbarHeight, 1.0f, pack_rgba(62, 70, 86, 255));

    // Preserve exact left coordinates for Move/Rotate/Scale/Snap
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
    x += 86.0f;

    // Isolated Play | Pause | Step | Stop controls (preserve original positions & widths)
    const bool playing = (play_state_ == EditorPlayState::Playing);
    const bool paused = (play_state_ == EditorPlayState::Paused);
    if (ui_.button("tb_play", "Play", x, 4.0f, 48.0f, 24.0f, playing)) {
        (void)enter_play_mode();
    }
    x += 52.0f;
    if (ui_.button("tb_pause", "Pause", x, 4.0f, 52.0f, 24.0f, paused)) {
        if (playing) {
            pause_play_mode();
        } else if (paused) {
            (void)enter_play_mode();
        }
    }
    x += 56.0f;
    if (ui_.button("tb_step", "Step", x, 4.0f, 46.0f, 24.0f, false)) {
        (void)step_play_tick();
    }
    x += 50.0f;
    if (ui_.button("tb_stop", "Stop", x, 4.0f, 46.0f, 24.0f, is_in_play_mode())) {
        (void)stop_play_mode();
    }
    x += 54.0f;

    // Undo / Redo / Save buttons (preserve original positions & widths)
    if (ui_.button("tb_undo", "Undo", x, 4.0f, 48.0f, 24.0f, can_undo())) {
        (void)undo();
    }
    x += 52.0f;
    if (ui_.button("tb_redo", "Redo", x, 4.0f, 48.0f, 24.0f, can_redo())) {
        (void)redo();
    }
    x += 52.0f;
    if (ui_.button("tb_save", "Save", x, 4.0f, 48.0f, 24.0f, sync_.is_dirty() && !is_in_play_mode())) {
        (void)save_scene();
    }
    x += 54.0f;
    const bool compact_tb = (w < 1060.0f);
    const float tb_gap = compact_tb ? 2.0f : 4.0f;
    const float w_prof = compact_tb ? 26.0f : 42.0f;
    const float w_fdbg = compact_tb ? 24.0f : 74.0f;
    const float w_mem  = compact_tb ? 26.0f : 58.0f;
    const float w_mat  = compact_tb ? 24.0f : 36.0f;
    const float w_anim = compact_tb ? 24.0f : 42.0f;
    const float w_time = compact_tb ? 24.0f : 42.0f;
    const float w_bp   = compact_tb ? 24.0f : 28.0f;
    const float w_vfx  = compact_tb ? 30.0f : 34.0f;
    if (ui_.button("tb_prof", compact_tb ? "Prf" : "Prof", x, 4.0f, w_prof, 24.0f, profiler_overlay_visible_)) {
        set_profiler_overlay_visible(!profiler_overlay_visible_);
    }
    x += w_prof + tb_gap;
    if (ui_.button("tb_fdbg", compact_tb ? "FD" : "FrameDbg", x, 4.0f, w_fdbg, 24.0f, frame_debugger_visible_)) {
        set_frame_debugger_visible(!frame_debugger_visible_);
    }
    x += w_fdbg + tb_gap;
    if (ui_.button("tb_mem", compact_tb ? "Mm" : "Memory", x, 4.0f, w_mem, 24.0f, memory_visualizer_visible_)) {
        set_memory_visualizer_visible(!memory_visualizer_visible_);
    }
    x += w_mem + tb_gap;
    if (ui_.button("tb_mat", compact_tb ? "Mt" : "Mat", x, 4.0f, w_mat, 24.0f, material_editor_visible_)) {
        set_material_editor_visible(!material_editor_visible_);
    }
    x += w_mat + tb_gap;
    if (ui_.button("tb_anim", compact_tb ? "An" : "Anim", x, 4.0f, w_anim, 24.0f, anim_graph_editor_visible_)) {
        set_anim_graph_editor_visible(!anim_graph_editor_visible_);
    }
    x += w_anim + tb_gap;
    if (ui_.button("tb_timeline", compact_tb ? "Tm" : "Time", x, 4.0f, w_time, 24.0f, timeline_editor_visible_)) {
        set_timeline_editor_visible(!timeline_editor_visible_);
    }
    x += w_time + tb_gap;
    if (ui_.button("tb_blueprint", "BP", x, 4.0f, w_bp, 24.0f, blueprint_editor_visible_)) {
        set_blueprint_editor_visible(!blueprint_editor_visible_);
    }
    x += w_bp + tb_gap;
    tb_vfx_rect_ = UiRect{x, 4.0f, w_vfx, 24.0f};
    if (ui_.button("tb_vfx", "VFX", x, 4.0f, w_vfx, 24.0f, vfx_inspector_visible_)) {
        vfx_inspector_visible_ = !vfx_inspector_visible_;
    }
    x += w_vfx + tb_gap;

    const bool debug_active = debug_toolbar_visible_ ||
                              debug_view_mode_ != DebugViewMode::Lit ||
                              debug_overlay_flags_ != DebugOverlayFlags::None ||
                              scheduler_dag_visible_ ||
                              entity_watch_visible_;
    if (ui_.button("tb_debug", "Debug", x, 4.0f, 48.0f, 24.0f, debug_active)) {
        debug_toolbar_visible_ = !debug_toolbar_visible_;
        if (!debug_toolbar_visible_) {
            scheduler_dag_visible_ = false;
            entity_watch_visible_ = false;
        }
    }
    x += 52.0f;

    // Deterministic Play-mode Replay recording & playback controls
    if (ui_.button("tb_replay_rec", play_replay_recording_ ? "Rec*" : "Rec", x, 4.0f, 36.0f, 24.0f, play_replay_recording_)) {
        if (play_replay_recording_) {
            (void)stop_play_replay_recording();
        } else {
            (void)start_play_replay_recording(1u);
        }
    }
    x += 40.0f;
    if (ui_.button("tb_replay_play", "Replay", x, 4.0f, 54.0f, 24.0f, play_replay_playing_)) {
        if (play_replay_playing_) {
            stop_play_replay();
            status_message_ = "Stopped replay playback";
        } else if (!play_replay_recorder_.data().ticks.empty()) {
            (void)start_play_replay_playback(play_replay_recorder_.data());
        } else if (!play_replay_path_.empty()) {
            (void)start_play_replay_playback(play_replay_path_);
        }
    }
    x += 58.0f;

    // Crash-safe autosave recovery banner controls
    if (has_pending_recovery() && !is_in_play_mode()) {
        if (ui_.button("tb_rec", "Recover", x, 4.0f, 68.0f, 24.0f, true)) {
            (void)apply_recovery(false, false);
        }
        x += 72.0f;
        if (ui_.button("tb_disc", "Discard", x, 4.0f, 68.0f, 24.0f, false)) {
            discard_recovery();
        }
        x += 74.0f;
    }

    const float rem_w = w - x - 8.0f;
    if (rem_w >= 24.0f) {
        const size_t max_chars = static_cast<size_t>(std::floor(rem_w / 8.0f));
        std::string clipped = status_message_;
        if (clipped.size() > max_chars) {
            clipped = (max_chars > 2u) ? (clipped.substr(0u, max_chars - 2u) + "..") : clipped.substr(0u, max_chars);
        }
        ui_.add_text(x, 12.0f, clipped, pack_rgba(180, 195, 215, 255), 1.0f);
    }
}

void EditorApp::build_hierarchy_ui() {
    const UiRect ab = asset_browser_rect();
    const float panel_h = std::max(64.0f, ab.y - kToolbarHeight);
    ui_.begin_panel("Hierarchy", 0.0f, kToolbarHeight, kHierarchyWidth, panel_h);

    const auto& input = runtime_.input();
    const Float2 mpos = input.mouse_position();
    const bool lmb_down = input.is_mouse_button_pressed(1);
    const bool lmb_pressed = input.just_mouse_button_pressed(1);
    const bool lmb_released = input.just_mouse_button_released(1);
    const bool ctrl_held = input.has_mod(platform::KeyMod_Ctrl);

    if (!dragged_entity_name_.empty() && (lmb_down || lmb_released) &&
        std::abs(mpos.y - hierarchy_drag_start_y_) > 4.0f) {
        hierarchy_dragging_ = true;
    }

    const UiRect root_drop_rect{0.0f, kToolbarHeight, kHierarchyWidth, 26.0f};
    if (hierarchy_dragging_ && root_drop_rect.contains(mpos.x, mpos.y)) {
        ui_.add_rect_border(2.0f, kToolbarHeight + 2.0f, kHierarchyWidth - 4.0f, 22.0f, 2.0f,
                            pack_rgba(95, 190, 255, 255));
    }

    float y = kToolbarHeight + 30.0f;
    (void)ui_.text_input("hier_new_name", "New", 8.0f, y, 134.0f, 22.0f, new_entity_name_);
    if (ui_.button("hier_add", "+Add", 148.0f, y, 42.0f, 22.0f)) {
        const std::string unique = generate_unique_entity_name(
            runtime_.scene_doc(), new_entity_name_.empty() ? "Entity" : new_entity_name_);
        scene::SceneEntity ne{};
        ne.name = unique;
        ne.mesh = "proc://cube";
        ne.material = scene::SceneMaterial{};
        (void)add_entity(ne);
    }
    if (ui_.button("hier_del", "Del", 194.0f, y, 38.0f, 22.0f)) {
        (void)remove_selected_entities(false);
    }

    y += 28.0f;
    const float list_h = std::max(32.0f, (kToolbarHeight + panel_h) - y - 6.0f);

    struct TreeEntry {
        std::string name;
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
            rows.push_back(TreeEntry{se.name, depth, hc});
            if (hc && !collapsed_nodes_.contains(se.name)) {
                self(self, se.name, depth + 1);
            }
        }
    };
    append_children(append_children, "", 0);

    const float row_h = 22.0f;
    const float content_h = static_cast<float>(rows.size()) * row_h;
    ui_.begin_scroll_region("hier_scroll", 4.0f, y, kHierarchyWidth - 8.0f, list_h,
                            hierarchy_scroll_y_, content_h);

    std::string pending_drop_target;
    bool dropped_on_row = false;

    float ry = y - hierarchy_scroll_y_;
    for (const TreeEntry& row : rows) {
        if (ry + row_h >= y && ry <= y + list_h) {
            const UiRect row_rect{6.0f, ry, kHierarchyWidth - 16.0f, row_h};
            const bool row_hovered = row_rect.contains(mpos.x, mpos.y) &&
                                     mpos.y >= y && mpos.y <= y + list_h;

            if (!is_in_play_mode() && lmb_pressed && row_hovered) {
                dragged_entity_name_ = row.name;
                hierarchy_drag_start_y_ = mpos.y;
                hierarchy_dragging_ = false;
            }
            if (hierarchy_dragging_ && row_hovered && row.name != dragged_entity_name_) {
                ui_.add_rect_border(row_rect.x, row_rect.y, row_rect.w, row_rect.h, 1.5f,
                                    pack_rgba(95, 190, 255, 255));
                if (lmb_released) {
                    pending_drop_target = row.name;
                    dropped_on_row = true;
                }
            }

            bool expanded = !collapsed_nodes_.contains(row.name);
            const bool was_expanded = expanded;
            const bool sel = is_entity_selected(row.name);
            const std::string row_id = "tree_" + row.name;
            if (ui_.tree_row(row_id, row.name, row.depth, sel, row.has_children,
                             expanded, row_rect.x, row_rect.y, row_rect.w, row_rect.h)) {
                if (!hierarchy_dragging_) {
                    if (ctrl_held) {
                        toggle_select_entity(row.name);
                    } else {
                        select_entity(row.name);
                    }
                }
            }
            if (expanded != was_expanded) {
                if (expanded) {
                    collapsed_nodes_.erase(row.name);
                } else {
                    collapsed_nodes_.insert(row.name);
                }
            }
        }
        ry += row_h;
    }

    if (!dragged_entity_name_.empty()) {
        if (lmb_released || !lmb_down) {
            const std::string dragged = dragged_entity_name_;
            const bool was_drag = hierarchy_dragging_;
            dragged_entity_name_.clear();
            hierarchy_dragging_ = false;

            if (was_drag && !is_in_play_mode()) {
                if (dropped_on_row && pending_drop_target != dragged) {
                    (void)reparent_entity(dragged, pending_drop_target);
                } else if (root_drop_rect.contains(mpos.x, mpos.y)) {
                    (void)reparent_entity(dragged, "");
                }
            }
        }
    }

    ui_.end_scroll_region();
    ui_.end_panel();
}

void EditorApp::build_inspector_ui() {
    const float w = static_cast<float>(config_.width);
    const UiRect ab = asset_browser_rect();
    const float px = std::max(0.0f, w - kInspectorWidth);
    const float panel_h = std::max(64.0f, ab.y - kToolbarHeight);

    ui_.begin_panel("Inspector", px, kToolbarHeight, kInspectorWidth, panel_h);

    if (is_in_play_mode()) {
        ui_.add_text(px + 12.0f, kToolbarHeight + 36.0f, "Play Mode (Read-Only)",
                     pack_rgba(245, 200, 95, 255), 1.0f);
        ui_.add_text(px + 12.0f, kToolbarHeight + 54.0f, "Stop Play to edit scene",
                     pack_rgba(165, 180, 200, 255), 1.0f);
        ui_.end_panel();
        return;
    }

    if (selected_entity_name_.empty()) {
        // Scene-level Camera & Light authoring controls when no entity is selected
        const float view_y = kToolbarHeight + 28.0f;
        const float view_h = std::max(32.0f, (kToolbarHeight + panel_h) - view_y - 6.0f);
        const auto& doc = runtime_.scene_doc();
        const float extras_content_h = 96.0f +
            static_cast<float>(doc.cameras.size() + doc.lights.size()) * 24.0f;
        ui_.begin_scroll_region("insp_extras_scroll", px + 4.0f, view_y, kInspectorWidth - 8.0f, view_h,
                                inspector_scroll_y_, extras_content_h);

        float y = view_y + 4.0f - inspector_scroll_y_;
        const float x = px + 10.0f;
        const float full_w = kInspectorWidth - 24.0f;
        ui_.add_text(x, y, "Scene Cameras & Lights", pack_rgba(160, 200, 255, 255), 1.0f);
        y += 18.0f;
        if (ui_.button("insp_add_cam", "+Add Camera", x, y, full_w * 0.48f, 22.0f)) {
            scene::SceneCamera cam{};
            cam.name.clear();
            cam.primary = doc.cameras.empty();
            (void)add_scene_camera(cam);
            ui_.end_scroll_region();
            ui_.end_panel();
            return;
        }
        if (ui_.button("insp_add_lgt", "+Add Light", x + full_w * 0.52f, y, full_w * 0.48f, 22.0f)) {
            scene::SceneLight lgt{};
            lgt.name.clear();
            (void)add_scene_light(lgt);
            ui_.end_scroll_region();
            ui_.end_panel();
            return;
        }
        y += 28.0f;

        ui_.add_text(x, y, std::format("Cameras ({})", doc.cameras.size()),
                     pack_rgba(175, 195, 220, 255), 1.0f);
        y += 18.0f;
        for (size_t i = 0; i < doc.cameras.size(); ++i) {
            const std::string cam_name = doc.cameras[i].name;
            ui_.add_text(x + 4.0f, y + 4.0f, cam_name, pack_rgba(225, 232, 245, 255), 1.0f);
            if (ui_.button(std::format("insp_rm_cam_{}", i), "Remove", x + full_w - 56.0f, y, 56.0f, 18.0f)) {
                (void)remove_scene_camera(cam_name);
                ui_.end_scroll_region();
                ui_.end_panel();
                return;
            }
            y += 22.0f;
        }

        y += 6.0f;
        ui_.add_text(x, y, std::format("Lights ({})", doc.lights.size()),
                     pack_rgba(175, 195, 220, 255), 1.0f);
        y += 18.0f;
        for (size_t i = 0; i < doc.lights.size(); ++i) {
            const std::string lgt_name = doc.lights[i].name;
            ui_.add_text(x + 4.0f, y + 4.0f, lgt_name, pack_rgba(225, 232, 245, 255), 1.0f);
            if (ui_.button(std::format("insp_rm_lgt_{}", i), "Remove", x + full_w - 56.0f, y, 56.0f, 18.0f)) {
                (void)remove_scene_light(lgt_name);
                ui_.end_scroll_region();
                ui_.end_panel();
                return;
            }
            y += 22.0f;
        }

        ui_.end_scroll_region();
        ui_.end_panel();
        return;
    }

    const scene::SceneEntity* se_ptr = find_doc_entity(selected_entity_name_);
    if (!se_ptr) {
        ui_.add_text(px + 12.0f, kToolbarHeight + 36.0f, "Selected entity missing",
                     pack_rgba(220, 140, 140, 255), 1.0f);
        ui_.end_panel();
        return;
    }

    const scene::SceneEntity before = *se_ptr;
    scene::SceneEntity edited = before;

    // Gather reflected components attached to this entity + unattached plugin components
    const auto reflected_comps = inspected_reflected_components();
    std::vector<std::shared_ptr<const ecs::ComponentTypeDesc>> unattached_plugins;
    for (const auto& desc : ecs::TypeRegistry::instance().plugin_types()) {
        if (desc && !scene::entity_has_reflected_component(edited, desc->name)) {
            unattached_plugins.push_back(desc);
        }
    }

    auto estimate_reflected_height = [&]() -> float {
        float h = 32.0f; // "Reflected Properties" divider + header
        for (const auto& desc : reflected_comps) {
            if (!desc) continue;
            h += 24.0f; // Component header bar
            for (const ecs::PropertyMeta& pm : desc->properties) {
                if (!pm.inspectable) continue;
                const bool effectively_ro =
                    pm.read_only || !scene::is_entity_reflected_property_writable(desc->name, pm.name);
                if (effectively_ro) {
                    h += 22.0f;
                } else if (pm.type == ecs::PropertyType::Float2 ||
                           pm.type == ecs::PropertyType::Float3) {
                    h += 42.0f;
                } else if (pm.type == ecs::PropertyType::Float4 ||
                           pm.type == ecs::PropertyType::Quat) {
                    h += 66.0f;
                } else {
                    h += 24.0f;
                }
            }
            h += 8.0f;
        }
        if (!unattached_plugins.empty()) {
            h += 24.0f + static_cast<float>(unattached_plugins.size()) * 24.0f + 8.0f;
        }
        return h;
    };

    float base_top_h = 330.0f;
    if (!edited.parent.empty()) base_top_h += 16.0f;
    if (edited.material) base_top_h += 148.0f;
    if (edited.physics) base_top_h += 104.0f;

    const float view_y = kToolbarHeight + 28.0f;
    const float view_h = std::max(32.0f, (kToolbarHeight + panel_h) - view_y - 6.0f);
    const float content_h = std::max(680.0f, base_top_h + estimate_reflected_height() + 24.0f);
    inspector_last_content_h_ = content_h;
    inspector_reflected_prop_count_ = 0u;
    ui_.begin_scroll_region("insp_scroll", px + 4.0f, view_y, kInspectorWidth - 8.0f, view_h,
                            inspector_scroll_y_, content_h);

    if (runtime_.input().just_mouse_button_pressed(1)) {
        inspector_active_widget_ = 0;
        inspector_merge_token_ = 0;
        undo_stack_.end_merge_group();
    }

    bool continuous_mutated = false;
    bool discrete_mutated = false;
    float y = view_y + 4.0f - inspector_scroll_y_;
    const float x = px + 10.0f;
    const float full_w = kInspectorWidth - 24.0f;
    const float col_w = (full_w - 8.0f) / 3.0f;

    const std::string header = (selected_names_.size() > 1)
        ? std::format("Entity: {} (+{})", edited.name, selected_names_.size() - 1)
        : ("Entity: " + edited.name);
    ui_.add_text(x, y, header, pack_rgba(240, 245, 255, 255), 1.0f);
    y += 18.0f;
    if (!edited.parent.empty()) {
        ui_.add_text(x, y, "Parent: " + edited.parent, pack_rgba(175, 190, 210, 255), 1.0f);
        y += 16.0f;
    }

    // Transform section + Reset button
    ui_.add_text(x, y + 4.0f, "Transform", pack_rgba(160, 200, 255, 255), 1.0f);
    if (ui_.button("rst_tf", "Reset", x + full_w - 54.0f, y, 54.0f, 18.0f)) {
        (void)reset_selected_transform();
        ui_.end_scroll_region();
        ui_.end_panel();
        return;
    }
    y += 22.0f;
    continuous_mutated |= ui_.drag_float("pos_x", "X", x, y, col_w, 22.0f, edited.pos.x, 0.05f, 0.0f, 0.0f);
    continuous_mutated |= ui_.drag_float("pos_y", "Y", x + col_w + 4.0f, y, col_w, 22.0f, edited.pos.y, 0.05f, 0.0f, 0.0f);
    continuous_mutated |= ui_.drag_float("pos_z", "Z", x + 2.0f * (col_w + 4.0f), y, col_w, 22.0f, edited.pos.z, 0.05f, 0.0f, 0.0f);
    y += 26.0f;

    continuous_mutated |= ui_.drag_float("rot_x", "RX", x, y, col_w, 22.0f, edited.rot.x, 0.5f, -360.0f, 360.0f);
    continuous_mutated |= ui_.drag_float("rot_y", "RY", x + col_w + 4.0f, y, col_w, 22.0f, edited.rot.y, 0.5f, -360.0f, 360.0f);
    continuous_mutated |= ui_.drag_float("rot_z", "RZ", x + 2.0f * (col_w + 4.0f), y, col_w, 22.0f, edited.rot.z, 0.5f, -360.0f, 360.0f);
    y += 26.0f;

    continuous_mutated |= ui_.drag_float("scl_x", "SX", x, y, col_w, 22.0f, edited.scale.x, 0.02f, 0.01f, 100.0f);
    continuous_mutated |= ui_.drag_float("scl_y", "SY", x + col_w + 4.0f, y, col_w, 22.0f, edited.scale.y, 0.02f, 0.01f, 100.0f);
    continuous_mutated |= ui_.drag_float("scl_z", "SZ", x + 2.0f * (col_w + 4.0f), y, col_w, 22.0f, edited.scale.z, 0.02f, 0.01f, 100.0f);
    y += 28.0f;

    discrete_mutated |= ui_.checkbox("insp_vis", "Visible", x, y, full_w, 22.0f, edited.visible);
    y += 28.0f;

    // Component Add/Remove quick bar
    auto comp_row = [&](const char* title, const char* id_pfx, bool present, ComponentKind kind) -> bool {
        ui_.add_text(x, y + 4.0f, title, pack_rgba(160, 200, 255, 255), 1.0f);
        if (present) {
            if (ui_.button(std::string(id_pfx) + "_rst", "Reset", x + full_w - 112.0f, y, 52.0f, 18.0f)) {
                (void)reset_selected_component(kind);
                return true;
            }
            if (ui_.button(std::string(id_pfx) + "_rm", "Remove", x + full_w - 56.0f, y, 56.0f, 18.0f)) {
                (void)remove_component_from_selected(kind);
                return true;
            }
        } else {
            if (ui_.button(std::string(id_pfx) + "_add", "+Add", x + full_w - 56.0f, y, 56.0f, 18.0f)) {
                (void)add_component_to_selected(kind);
                return true;
            }
        }
        y += 22.0f;
        return false;
    };

    if (comp_row("Mesh", "cmp_mesh", !edited.mesh.empty(), ComponentKind::Mesh)) {
        ui_.end_scroll_region();
        ui_.end_panel();
        return;
    }

    if (comp_row("Material", "cmp_mat", edited.material.has_value(), ComponentKind::Material)) {
        ui_.end_scroll_region();
        ui_.end_panel();
        return;
    }
    if (edited.material) {
        continuous_mutated |= ui_.slider_float("mat_r", "Albedo R", x, y, full_w, 20.0f, edited.material->albedo.x, 0.0f, 1.0f);
        y += 24.0f;
        continuous_mutated |= ui_.slider_float("mat_g", "Albedo G", x, y, full_w, 20.0f, edited.material->albedo.y, 0.0f, 1.0f);
        y += 24.0f;
        continuous_mutated |= ui_.slider_float("mat_b", "Albedo B", x, y, full_w, 20.0f, edited.material->albedo.z, 0.0f, 1.0f);
        y += 24.0f;
        continuous_mutated |= ui_.slider_float("mat_met", "Metallic", x, y, full_w, 20.0f, edited.material->metallic, 0.0f, 1.0f);
        y += 24.0f;
        continuous_mutated |= ui_.slider_float("mat_rgh", "Roughness", x, y, full_w, 20.0f, edited.material->roughness, 0.01f, 1.0f);
        y += 24.0f;
        continuous_mutated |= ui_.slider_float("mat_emi", "Emissive", x, y, full_w, 20.0f, edited.material->emissive, 0.0f, 10.0f);
        y += 28.0f;
    }

    if (comp_row("Physics", "cmp_phys", edited.physics.has_value(), ComponentKind::Physics)) {
        ui_.end_scroll_region();
        ui_.end_panel();
        return;
    }
    if (edited.physics) {
        const char* body_lbl = (edited.physics->body == ecs::BodyType::Static)
            ? "Body: Static"
            : (edited.physics->body == ecs::BodyType::Dynamic ? "Body: Dynamic" : "Body: Kinematic");
        if (ui_.button("phys_body", body_lbl, x, y, full_w, 22.0f)) {
            const uint8_t next = (static_cast<uint8_t>(edited.physics->body) + 1u) % 3u;
            edited.physics->body = static_cast<ecs::BodyType>(next);
            discrete_mutated = true;
        }
        y += 26.0f;
        const float min_mass = (edited.physics->body == ecs::BodyType::Dynamic) ? 0.01f : 0.0f;
        continuous_mutated |= ui_.drag_float("phys_mass", "Mass", x, y, full_w, 22.0f, edited.physics->mass, 0.1f, min_mass, 10000.0f);
        y += 26.0f;
        continuous_mutated |= ui_.slider_float("phys_fric", "Friction", x, y, full_w, 20.0f, edited.physics->friction, 0.0f, 2.0f);
        y += 24.0f;
        continuous_mutated |= ui_.slider_float("phys_rest", "Restit", x, y, full_w, 20.0f, edited.physics->restitution, 0.0f, 1.0f);
        y += 28.0f;
    }

    if (comp_row("Audio", "cmp_aud", edited.audio.has_value(), ComponentKind::Audio) ||
        comp_row("Script", "cmp_scr", edited.script.has_value(), ComponentKind::Script) ||
        comp_row("Skeleton", "cmp_skl", edited.skeleton.has_value(), ComponentKind::Skeleton) ||
        comp_row("Network", "cmp_net", edited.network.has_value(), ComponentKind::Network)) {
        ui_.end_scroll_region();
        ui_.end_panel();
        return;
    }

    // --- Rank 11 Reflection-Driven Inspector Section (Plugin + Built-In Reflected Components) ---
    auto fit_label = [](std::string_view text, float max_px) -> std::string {
        const size_t max_chars = static_cast<size_t>(std::max(1.0f, std::floor(max_px / 8.0f)));
        if (text.size() <= max_chars) {
            return std::string(text);
        }
        if (max_chars <= 2u) {
            return std::string(text.substr(0u, max_chars));
        }
        return std::string(text.substr(0u, max_chars - 2u)) + "..";
    };

    y += 6.0f;
    ui_.add_rect_filled(x, y, full_w, 1.0f, pack_rgba(72, 84, 106, 220));
    y += 6.0f;
    ui_.add_text(x, y, fit_label(std::format("Reflected ({})", reflected_comps.size()), full_w),
                 pack_rgba(155, 220, 255, 255), 1.0f);
    y += 18.0f;

    const float rst_btn_w = 24.0f;
    const float field_gap = 4.0f;
    const float field_w = full_w - rst_btn_w - field_gap;

    for (const auto& desc : reflected_comps) {
        if (!desc) continue;
        const std::string& cname = desc->name;
        const bool is_plug = desc->is_plugin_component;

        // Component header bar with [Rst] and optional [X] buttons (budgeted width -> 0 clipping)
        const uint32_t hdr_bg = is_plug ? pack_rgba(44, 58, 86, 235) : pack_rgba(36, 44, 58, 225);
        ui_.add_rect_filled(x, y, full_w, 20.0f, hdr_bg);
        const float btns_w = is_plug ? 66.0f : 40.0f;
        const std::string hdr_title = is_plug ? ("[P] " + desc->display_name) : desc->display_name;
        ui_.add_text(x + 4.0f, y + 6.0f, fit_label(hdr_title, full_w - btns_w - 8.0f),
                     is_plug ? pack_rgba(145, 235, 255, 255) : pack_rgba(210, 225, 245, 255), 1.0f);
        if (is_plug) {
            if (ui_.button("refl_rst_" + cname, "Rst", x + full_w - 64.0f, y + 1.0f, 36.0f, 18.0f)) {
                (void)reset_selected_reflected_component(cname);
                ui_.end_scroll_region();
                ui_.end_panel();
                return;
            }
            if (ui_.button("refl_rm_" + cname, "X", x + full_w - 24.0f, y + 1.0f, 22.0f, 18.0f)) {
                (void)detach_reflected_component_from_selected(cname);
                ui_.end_scroll_region();
                ui_.end_panel();
                return;
            }
        } else {
            if (ui_.button("refl_rst_" + cname, "Rst", x + full_w - 38.0f, y + 1.0f, 36.0f, 18.0f)) {
                (void)reset_selected_reflected_component(cname);
                ui_.end_scroll_region();
                ui_.end_panel();
                return;
            }
        }
        y += 24.0f;

        for (const ecs::PropertyMeta& pm : desc->properties) {
            if (!pm.inspectable) continue;
            ++inspector_reflected_prop_count_;

            auto val_res = scene::get_entity_reflected_property(edited, cname, pm.name);
            const scene::JsonValue cur_val = val_res ? *val_res : scene::JsonValue::make_null();
            const std::string wid = "refl_" + cname + "_" + pm.name;

            const bool effectively_ro =
                pm.read_only || !scene::is_entity_reflected_property_writable(cname, pm.name);
            if (effectively_ro) {
                ui_.add_rect_filled(x, y, full_w, 19.0f, pack_rgba(30, 34, 42, 210));
                std::string val_txt;
                if (cur_val.is_bool()) val_txt = cur_val.bool_val ? "true" : "false";
                else if (cur_val.is_string()) val_txt = cur_val.string_val;
                else if (cur_val.is_number()) val_txt = std::format("{:.3g}", cur_val.number_val);
                else val_txt = scene::dump_json(cur_val, 0);
                const std::string line = "[RO] " + pm.display_name + ": " + val_txt;
                ui_.add_text(x + 4.0f, y + 5.0f, fit_label(line, full_w - 8.0f),
                             pack_rgba(155, 165, 182, 255), 1.0f);
                y += 22.0f;
                continue;
            }

            if (pm.type == ecs::PropertyType::Bool) {
                bool bval = cur_val.is_bool() ? cur_val.bool_val : false;
                if (ui_.checkbox(wid, fit_label(pm.display_name, field_w - 28.0f), x, y, field_w, 20.0f, bval)) {
                    if (scene::set_entity_reflected_property(edited, cname, pm.name, scene::JsonValue(bval), ecs::RangePolicy::Clamp)) {
                        discrete_mutated = true;
                    }
                }
                if (ui_.button(wid + "_r", "R", x + field_w + field_gap, y, rst_btn_w, 20.0f)) {
                    (void)reset_selected_reflected_property(cname, pm.name);
                    ui_.end_scroll_region();
                    ui_.end_panel();
                    return;
                }
                y += 24.0f;
            } else if (pm.type == ecs::PropertyType::Float || pm.type == ecs::PropertyType::Double) {
                float fval = cur_val.is_number() ? static_cast<float>(cur_val.number_val) : 0.0f;
                bool changed = false;
                const std::string lbl = fit_label(pm.display_name, field_w * 0.56f);
                if (pm.has_range) {
                    changed = ui_.slider_float(wid, lbl, x, y, field_w, 20.0f, fval,
                                               static_cast<float>(pm.min_val), static_cast<float>(pm.max_val));
                } else {
                    changed = ui_.drag_float(wid, lbl, x, y, field_w, 20.0f, fval,
                                             static_cast<float>(pm.step), 0.0f, 0.0f);
                }
                if (changed) {
                    if (scene::set_entity_reflected_property(edited, cname, pm.name, scene::JsonValue(static_cast<double>(fval)), ecs::RangePolicy::Clamp)) {
                        continuous_mutated = true;
                    }
                }
                if (ui_.button(wid + "_r", "R", x + field_w + field_gap, y, rst_btn_w, 20.0f)) {
                    (void)reset_selected_reflected_property(cname, pm.name);
                    ui_.end_scroll_region();
                    ui_.end_panel();
                    return;
                }
                y += 24.0f;
            } else if (pm.type == ecs::PropertyType::Int32 || pm.type == ecs::PropertyType::UInt32 ||
                       pm.type == ecs::PropertyType::Int64 || pm.type == ecs::PropertyType::UInt64) {
                float fval = cur_val.is_number() ? static_cast<float>(cur_val.number_val) : 0.0f;
                const float min_v = pm.has_range ? static_cast<float>(pm.min_val) : 0.0f;
                const float max_v = pm.has_range ? static_cast<float>(pm.max_val) : 0.0f;
                const float spd = static_cast<float>(std::max(0.25, pm.step));
                if (ui_.drag_float(wid, fit_label(pm.display_name, field_w * 0.56f), x, y, field_w, 20.0f, fval, spd, min_v, max_v)) {
                    const double rounded = std::round(static_cast<double>(fval));
                    if (scene::set_entity_reflected_property(edited, cname, pm.name, scene::JsonValue(rounded), ecs::RangePolicy::Clamp)) {
                        continuous_mutated = true;
                    }
                }
                if (ui_.button(wid + "_r", "R", x + field_w + field_gap, y, rst_btn_w, 20.0f)) {
                    (void)reset_selected_reflected_property(cname, pm.name);
                    ui_.end_scroll_region();
                    ui_.end_panel();
                    return;
                }
                y += 24.0f;
            } else if (pm.type == ecs::PropertyType::Enum) {
                std::string cur_en = cur_val.is_string() ? cur_val.string_val : std::string("0");
                if (cur_val.is_number() && std::isfinite(cur_val.number_val) &&
                    cur_val.number_val >= -0x1p63 && cur_val.number_val < 0x1p63) {
                    const auto ev = static_cast<int64_t>(std::round(cur_val.number_val));
                    const std::string_view nm = pm.enum_name_for(ev);
                    cur_en = nm.empty() ? std::to_string(ev) : std::string(nm);
                }
                const std::string btn_lbl = fit_label(pm.display_name + ": " + cur_en, field_w - 8.0f);
                if (ui_.button(wid, btn_lbl, x, y, field_w, 20.0f) && !pm.enum_entries.empty()) {
                    size_t next_idx = 0u;
                    for (size_t ei = 0u; ei < pm.enum_entries.size(); ++ei) {
                        if (pm.enum_entries[ei].name == cur_en) {
                            next_idx = (ei + 1u) % pm.enum_entries.size();
                            break;
                        }
                    }
                    if (scene::set_entity_reflected_property(
                            edited, cname, pm.name,
                            scene::JsonValue(pm.enum_entries[next_idx].name),
                            ecs::RangePolicy::Clamp)) {
                        discrete_mutated = true;
                    }
                }
                if (ui_.button(wid + "_r", "R", x + field_w + field_gap, y, rst_btn_w, 20.0f)) {
                    (void)reset_selected_reflected_property(cname, pm.name);
                    ui_.end_scroll_region();
                    ui_.end_panel();
                    return;
                }
                y += 24.0f;
            } else if (pm.type == ecs::PropertyType::Float2 || pm.type == ecs::PropertyType::Float3 ||
                       pm.type == ecs::PropertyType::Float4 || pm.type == ecs::PropertyType::Quat) {
                const size_t ncomp = (pm.type == ecs::PropertyType::Float2) ? 2u
                    : ((pm.type == ecs::PropertyType::Float3) ? 3u : 4u);
                float vals[4]{0.0f, 0.0f, 0.0f, 1.0f};
                if (cur_val.is_array()) {
                    for (size_t ci = 0u; ci < std::min(ncomp, cur_val.array_val.size()); ++ci) {
                        if (cur_val.array_val[ci].is_number()) {
                            vals[ci] = static_cast<float>(cur_val.array_val[ci].number_val);
                        }
                    }
                }
                ui_.add_text(x + 2.0f, y + 4.0f, fit_label(pm.display_name, field_w - 4.0f),
                             pack_rgba(185, 200, 220, 255), 1.0f);
                if (ui_.button(wid + "_r", "R", x + field_w + field_gap, y, rst_btn_w, 16.0f)) {
                    (void)reset_selected_reflected_property(cname, pm.name);
                    ui_.end_scroll_region();
                    ui_.end_panel();
                    return;
                }
                y += 18.0f;
                const float cell_gap = 4.0f;
                const float min_v = pm.has_range ? static_cast<float>(pm.min_val) : 0.0f;
                const float max_v = pm.has_range ? static_cast<float>(pm.max_val) : 0.0f;
                static constexpr const char* kAxisLbl[4] = {"X", "Y", "Z", "W"};
                bool vec_changed = false;
                if (ncomp == 4u) {
                    const float cell_w = (full_w - cell_gap) * 0.5f;
                    for (size_t ci = 0u; ci < 2u; ++ci) {
                        const float cx = x + static_cast<float>(ci) * (cell_w + cell_gap);
                        vec_changed |= ui_.drag_float(wid + "_" + std::to_string(ci), kAxisLbl[ci],
                                                      cx, y, cell_w, 20.0f, vals[ci],
                                                      static_cast<float>(pm.step), min_v, max_v);
                    }
                    y += 24.0f;
                    for (size_t ci = 2u; ci < 4u; ++ci) {
                        const float cx = x + static_cast<float>(ci - 2u) * (cell_w + cell_gap);
                        vec_changed |= ui_.drag_float(wid + "_" + std::to_string(ci), kAxisLbl[ci],
                                                      cx, y, cell_w, 20.0f, vals[ci],
                                                      static_cast<float>(pm.step), min_v, max_v);
                    }
                    y += 24.0f;
                } else {
                    const float cell_w = (full_w - cell_gap * static_cast<float>(ncomp - 1u)) / static_cast<float>(ncomp);
                    for (size_t ci = 0u; ci < ncomp; ++ci) {
                        const float cx = x + static_cast<float>(ci) * (cell_w + cell_gap);
                        vec_changed |= ui_.drag_float(wid + "_" + std::to_string(ci), kAxisLbl[ci],
                                                      cx, y, cell_w, 20.0f, vals[ci],
                                                      static_cast<float>(pm.step), min_v, max_v);
                    }
                    y += 24.0f;
                }
                if (vec_changed) {
                    scene::JsonValue arr = scene::JsonValue::make_array();
                    for (size_t ci = 0u; ci < ncomp; ++ci) arr.push_back(vals[ci]);
                    if (scene::set_entity_reflected_property(edited, cname, pm.name, arr, ecs::RangePolicy::Clamp)) {
                        continuous_mutated = true;
                    }
                }
            } else if (pm.type == ecs::PropertyType::String || pm.type == ecs::PropertyType::AssetUri) {
                std::string sval = cur_val.is_string() ? cur_val.string_val : std::string{};
                if (ui_.text_input(wid, fit_label(pm.display_name, field_w * 0.42f), x, y, field_w, 20.0f, sval)) {
                    if (scene::set_entity_reflected_property(edited, cname, pm.name, scene::JsonValue(sval), ecs::RangePolicy::Clamp)) {
                        discrete_mutated = true;
                    }
                }
                if (ui_.button(wid + "_r", "R", x + field_w + field_gap, y, rst_btn_w, 20.0f)) {
                    (void)reset_selected_reflected_property(cname, pm.name);
                    ui_.end_scroll_region();
                    ui_.end_panel();
                    return;
                }
                y += 24.0f;
            } else {
                // Flags bitmask
                const uint64_t mask = (cur_val.is_number() && std::isfinite(cur_val.number_val) &&
                                       cur_val.number_val >= 0.0 && cur_val.number_val < 0x1p64)
                    ? static_cast<uint64_t>(std::round(cur_val.number_val))
                    : 0ULL;
                ui_.add_rect_filled(x, y, field_w, 20.0f, pack_rgba(32, 37, 47, 230));
                const std::string fline = std::format("{}: 0x{:X}", pm.display_name, mask);
                ui_.add_text(x + 4.0f, y + 6.0f, fit_label(fline, field_w - 8.0f),
                             pack_rgba(215, 222, 235, 255), 1.0f);
                if (ui_.button(wid + "_r", "R", x + field_w + field_gap, y, rst_btn_w, 20.0f)) {
                    (void)reset_selected_reflected_property(cname, pm.name);
                    ui_.end_scroll_region();
                    ui_.end_panel();
                    return;
                }
                y += 24.0f;
            }
        }
        y += 8.0f;
    }

    if (!unattached_plugins.empty()) {
        ui_.add_text(x, y + 2.0f, "Add Plugin Component", pack_rgba(145, 235, 255, 255), 1.0f);
        y += 20.0f;
        for (const auto& pdesc : unattached_plugins) {
            if (!pdesc) continue;
            const std::string lbl = fit_label("+ " + pdesc->display_name, full_w - 10.0f);
            if (ui_.button("refl_add_plug_" + pdesc->name, lbl, x, y, full_w, 20.0f)) {
                (void)attach_reflected_component_to_selected(pdesc->name);
                ui_.end_scroll_region();
                ui_.end_panel();
                return;
            }
            y += 24.0f;
        }
    }

    // Discrete click edits (checkbox / body-type cycle button) NEVER coalesce; continuous
    // slider/drag widgets coalesce ONLY within a single continuous LMB gesture.
    if (discrete_mutated && edited != before) {
        inspector_active_widget_ = 0;
        inspector_merge_token_ = 0;
        undo_stack_.end_merge_group();
        (void)execute_undoable(
            std::make_unique<ModifyEntityCommand>(
                before.name, before, std::move(edited), "Edit Inspector", 0u));
    } else if (continuous_mutated && edited != before) {
        const uint64_t active_w = ui_.active_id();
        if (inspector_merge_token_ == 0 || (active_w != 0 && active_w != inspector_active_widget_)) {
            inspector_active_widget_ = active_w;
            inspector_merge_token_ = undo_stack_.begin_merge_group();
        }
        (void)execute_undoable(
            std::make_unique<ModifyEntityCommand>(
                before.name, before, std::move(edited), "Edit Inspector", inspector_merge_token_));
    } else if (ui_.active_id() == 0) {
        inspector_active_widget_ = 0;
        inspector_merge_token_ = 0;
    }

    ui_.end_scroll_region();
    ui_.end_panel();
}

namespace {

[[nodiscard]] std::string fit_editor_label(std::string_view text, float max_px) {
    const size_t max_chars = static_cast<size_t>(std::max(1.0f, std::floor(max_px / 8.0f)));
    if (text.size() <= max_chars) {
        return std::string(text);
    }
    if (max_chars <= 2u) {
        return std::string(text.substr(0u, max_chars));
    }
    return std::string(text.substr(0u, max_chars - 2u)) + "..";
}

} // namespace

void EditorApp::build_asset_browser_ui() {
    const UiRect r = asset_browser_rect();
    ui_.begin_panel("Asset Browser", r.x, r.y, r.w, r.h, pack_rgba(22, 25, 32, 240));

    const float bar_y = r.y + 26.0f;
    float x = r.x + 8.0f;

    auto filter_btn = [&](std::string_view id, std::string_view label, float bw,
                          std::optional<assets::AssetType> target) {
        const bool active = (asset_filter_ == target);
        if (ui_.button(id, label, x, bar_y, bw, 22.0f, active)) {
            asset_filter_ = target;
        }
        x += bw + 4.0f;
    };

    filter_btn("ab_f_all", "All", 36.0f, std::nullopt);
    filter_btn("ab_f_mesh", "Mesh", 46.0f, assets::AssetType::Mesh);
    filter_btn("ab_f_tex", "Tex", 40.0f, assets::AssetType::Texture);
    filter_btn("ab_f_aud", "Audio", 50.0f, assets::AssetType::Audio);
    filter_btn("ab_f_scr", "Script", 54.0f, assets::AssetType::Script);

    // Reserve space for action buttons + unclipped Blender/GLB round-trip group inside the panel body
    constexpr float kGlbExpW = 92.0f;
    constexpr float kGlbDiffW = 76.0f;
    constexpr float kGlbReimpW = 108.0f;
    constexpr float kGlbGroupW = kGlbExpW + 4.0f + kGlbDiffW + 4.0f + kGlbReimpW; // 284px
    const bool glb_inline = (r.w >= 1000.0f);
    const float reserved_right = glb_inline ? (372.0f + kGlbGroupW + 16.0f) : 372.0f;
    const float search_w = std::clamp(r.w - x - reserved_right, 68.0f, 180.0f);
    (void)ui_.text_input("ab_search", "Find", x, bar_y, search_w, 22.0f, asset_search_query_);
    x += search_w + 8.0f;

    if (ui_.button("ab_assign", "Assign", x, bar_y, 58.0f, 22.0f, false)) {
        (void)assign_selected_asset_to_entity();
    }
    x += 62.0f;

    const std::string cmp_lbl = std::format("BC:{}", assets::texture_compression_to_string(asset_reimport_compression_));
    if (ui_.button("ab_cmp", cmp_lbl, x, bar_y, 64.0f, 22.0f,
                   asset_reimport_compression_ != assets::TextureCompression::None)) {
        const uint8_t next = (static_cast<uint8_t>(asset_reimport_compression_) + 1u) % 4u;
        asset_reimport_compression_ = static_cast<assets::TextureCompression>(next);
    }
    x += 68.0f;

    if (ui_.button("ab_srgb", asset_reimport_srgb_ ? "sRGB" : "Lin", x, bar_y, 44.0f, 22.0f, asset_reimport_srgb_)) {
        asset_reimport_srgb_ = !asset_reimport_srgb_;
    }
    x += 48.0f;

    if (ui_.button("ab_reimp", "Reimport", x, bar_y, 68.0f, 22.0f, false)) {
        (void)reimport_selected_asset(asset_reimport_compression_, asset_reimport_srgb_);
    }
    x += 72.0f;

    if (ui_.button("ab_evict", "Evict", x, bar_y, 48.0f, 22.0f, false)) {
        (void)evict_unused_assets();
    }
    x += 52.0f;

    if (ui_.button("ab_ref", "Refresh", x, bar_y, 62.0f, 22.0f, false)) {
        (void)refresh_asset_browser();
    }
    x += 70.0f;

    auto draw_glb_buttons = [&](float gx, float gy, float gh) {
        if (ui_.button("ab_exp_glb", "Export GLB", gx, gy, kGlbExpW, gh, false)) {
            const std::string stem = runtime_.scene_doc().name.empty()
                ? std::string("scene")
                : runtime_.scene_doc().name;
            const std::filesystem::path dst = scene_base_dir() / (stem + "_blender.glb");
            (void)export_selection_to_glb(dst, true);
        }
        gx += kGlbExpW + 4.0f;
        const bool has_glb = !pending_reimport_glb_path_.empty();
        if (ui_.button("ab_diff_glb", "Diff GLB", gx, gy, kGlbDiffW, gh, reimport_diff_visible_)) {
            if (reimport_diff_visible_) {
                reimport_diff_visible_ = false;
            } else if (has_glb) {
                scene::GltfImportOptions gopts{};
                gopts.preserve_authored_overrides = true;
                (void)preview_gltf_reimport_diff(pending_reimport_glb_path_, gopts);
            } else if (selected_asset_uuid_.is_valid()) {
                if (const auto* rec = asset_db_.find_by_uuid(selected_asset_uuid_)) {
                    scene::GltfImportOptions gopts{};
                    gopts.preserve_authored_overrides = true;
                    (void)preview_gltf_reimport_diff(rec->abs_path, gopts);
                }
            }
        }
        gx += kGlbDiffW + 4.0f;
        if (ui_.button("ab_reimp_glb", "Reimport GLB", gx, gy, kGlbReimpW, gh, false)) {
            std::filesystem::path target_glb = pending_reimport_glb_path_;
            if (target_glb.empty() && selected_asset_uuid_.is_valid()) {
                if (const auto* rec = asset_db_.find_by_uuid(selected_asset_uuid_)) {
                    target_glb = rec->abs_path;
                }
            }
            if (!target_glb.empty()) {
                scene::GltfImportOptions gopts{};
                gopts.preserve_authored_overrides = true;
                (void)reimport_gltf_asset(target_glb, gopts);
            }
        }
    };

    if (glb_inline) {
        draw_glb_buttons(x, bar_y, 22.0f);
    }

    // Compact live Asset Residency telemetry strip (CPU/GPU budget, resident/pinned counts, evictions/thrash)
    const assets::ResidencyStats res_stats = runtime_.assets().residency_stats();
    const double res_cpu_mb = static_cast<double>(res_stats.cpu_used_bytes) / (1024.0 * 1024.0);
    const double res_gpu_mb = static_cast<double>(res_stats.gpu_used_bytes) / (1024.0 * 1024.0);
    const uint64_t cpu_cap = res_stats.cpu_hard_budget_bytes > 0ULL
        ? res_stats.cpu_hard_budget_bytes : res_stats.cpu_soft_budget_bytes;
    const uint64_t gpu_cap = res_stats.gpu_hard_budget_bytes > 0ULL
        ? res_stats.gpu_hard_budget_bytes : res_stats.gpu_soft_budget_bytes;
    const std::string cpu_cap_str = cpu_cap > 0ULL
        ? std::format("{:.1f}M", static_cast<double>(cpu_cap) / (1024.0 * 1024.0))
        : std::string("unlim");
    const std::string gpu_cap_str = gpu_cap > 0ULL
        ? std::format("{:.1f}M", static_cast<double>(gpu_cap) / (1024.0 * 1024.0))
        : std::string("unlim");
    const std::string res_line = std::format(
        "Residency: {} res ({} pin) | CPU {:.2f}M/{} | GPU {:.2f}M/{} | Ev:{} Rel:{} Thr:{}",
        res_stats.resident_count,
        res_stats.pinned_count,
        res_cpu_mb,
        cpu_cap_str,
        res_gpu_mb,
        gpu_cap_str,
        static_cast<unsigned long long>(res_stats.evictions_total),
        static_cast<unsigned long long>(res_stats.reloads_total),
        static_cast<unsigned long long>(res_stats.thrash_warnings));
    const float res_max_w = glb_inline ? (r.w - 16.0f) : std::max(80.0f, r.w - kGlbGroupW - 24.0f);
    ui_.add_text(r.x + 8.0f, bar_y + 27.0f, fit_editor_label(res_line, res_max_w),
                 res_stats.thrash_warnings > 0ULL
                     ? pack_rgba(245, 185, 85, 255)
                     : pack_rgba(155, 220, 200, 255),
                 1.0f);
    if (!glb_inline) {
        draw_glb_buttons(r.x + r.w - kGlbGroupW - 8.0f, bar_y + 24.0f, 18.0f);
    }

    const float list_y = bar_y + 44.0f;
    const float list_h = std::max(24.0f, (r.y + r.h) - list_y - 6.0f);
    const auto items = filtered_assets();

    const float row_h = 20.0f;
    const float content_h = static_cast<float>(items.size()) * row_h;
    ui_.begin_scroll_region("ab_scroll", r.x + 6.0f, list_y, r.w - 12.0f, list_h,
                            asset_browser_scroll_y_, content_h);

    float ry = list_y - asset_browser_scroll_y_;
    for (const assets::AssetRecord* rec : items) {
        if (ry + row_h >= list_y && ry <= list_y + list_h) {
            const bool is_sel = (rec->uuid == selected_asset_uuid_);
            const std::string short_uuid = rec->uuid.to_string().substr(0, 8);
            const std::string comp_str = (rec->type == assets::AssetType::Texture)
                ? std::format(" [{}]", assets::texture_compression_to_string(rec->meta.texture.compression))
                : std::string{};
            const std::string row_label = std::format("[{}] {} | {} | deps:{}{}",
                                                      assets::asset_type_to_string(rec->type),
                                                      rec->rel_path,
                                                      short_uuid,
                                                      rec->dependencies.size(),
                                                      comp_str);
            bool dummy_exp = false;
            if (ui_.tree_row("ab_row_" + rec->uuid.to_string(), row_label, 0, is_sel, false,
                             dummy_exp, r.x + 8.0f, ry, r.w - 20.0f, row_h)) {
                select_asset(rec->uuid);
            }
        }
        ry += row_h;
    }

    ui_.end_scroll_region();
    ui_.end_panel();
}

void EditorApp::build_reimport_diff_ui() {
    if (!reimport_diff_visible_ || !last_reimport_diff_.has_value()) {
        return;
    }
    const UiRect vp = viewport_rect();
    const float pw = std::min(480.0f, std::max(260.0f, vp.w - 32.0f));
    const float ph = std::min(280.0f, std::max(160.0f, vp.h - 32.0f));
    const float px = vp.x + (vp.w - pw) * 0.5f;
    const float py = vp.y + (vp.h - ph) * 0.5f;

    const scene::GltfReimportDiff& d = *last_reimport_diff_;
    ui_.begin_panel("GLB Reimport Diff Preview", px, py, pw, ph, pack_rgba(24, 28, 38, 248));

    const std::string hdr = std::format(
        "{} | +{} ~{} -{} | cols:{} mats:{} kept:{}",
        d.source_path.filename().string(),
        d.added_entities.size(),
        d.updated_entities.size(),
        d.removed_entities.size(),
        d.collider_changes,
        d.material_changes,
        d.preserved_override_count);
    ui_.add_text(px + 10.0f, py + 28.0f, fit_editor_label(hdr, pw - 20.0f), pack_rgba(180, 225, 255, 255), 1.0f);

    std::vector<std::string> lines;
    for (const auto& a : d.added_entities) {
        lines.push_back("+ ADD  " + a);
    }
    for (const auto& u : d.updated_entities) {
        std::string cf;
        for (size_t i = 0; i < u.changed_fields.size(); ++i) {
            if (i > 0) cf += ",";
            cf += u.changed_fields[i];
        }
        lines.push_back(std::format("~ UPD  {} [{}] (kept:{})",
                                    u.entity_name,
                                    cf.empty() ? "unchanged" : cf,
                                    u.preserved_overrides.size()));
    }
    for (const auto& rname : d.removed_entities) {
        lines.push_back("- REM  " + rname);
    }
    for (const auto& kname : d.preserved_stratum_only_entities) {
        lines.push_back("= KEEP " + kname + " (Stratum-only)");
    }

    const float list_y = py + 48.0f;
    const float list_h = std::max(40.0f, ph - 88.0f);
    const float row_h = 18.0f;
    ui_.begin_scroll_region("glb_diff_scroll", px + 8.0f, list_y, pw - 16.0f, list_h,
                            reimport_diff_scroll_y_, static_cast<float>(lines.size()) * row_h);
    float ry = list_y - reimport_diff_scroll_y_;
    for (const std::string& line : lines) {
        if (ry + row_h >= list_y && ry <= list_y + list_h) {
            uint32_t col = pack_rgba(210, 218, 232, 255);
            if (line.starts_with("+")) col = pack_rgba(130, 235, 160, 255);
            else if (line.starts_with("-")) col = pack_rgba(245, 130, 130, 255);
            else if (line.starts_with("~")) col = pack_rgba(245, 210, 120, 255);
            ui_.add_text(px + 12.0f, ry + 2.0f, fit_editor_label(line, pw - 28.0f), col, 1.0f);
        }
        ry += row_h;
    }
    ui_.end_scroll_region();

    const float btn_y = py + ph - 30.0f;
    if (ui_.button("glb_diff_apply", "Apply Reimport", px + pw - 216.0f, btn_y, 124.0f, 22.0f, true)) {
        if (!pending_reimport_glb_path_.empty()) {
            scene::GltfImportOptions gopts{};
            gopts.preserve_authored_overrides = true;
            (void)reimport_gltf_asset(pending_reimport_glb_path_, gopts);
        }
    }
    if (ui_.button("glb_diff_close", "Close", px + pw - 86.0f, btn_y, 76.0f, 22.0f, false)) {
        reimport_diff_visible_ = false;
    }

    ui_.end_panel();
}

void EditorApp::set_profiler_overlay_visible(bool visible) noexcept {
    profiler_overlay_visible_ = visible;
    if (visible) {
        if (!core::Profiler::is_enabled()) {
            core::Profiler::set_enabled(true);
            core::Profiler::set_thread_name("EditorMain");
            profiler_owned_enable_ = true;
            profiler_used_by_editor_ = true;
        }
        status_message_ = "Profiler overlay ON (F3)";
    } else {
        if (profiler_owned_enable_) {
            core::Profiler::set_enabled(false);
            profiler_owned_enable_ = false;
        }
        status_message_ = "Profiler overlay OFF";
    }
}

Status EditorApp::export_profiler_trace(const std::filesystem::path& out_path) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    if (runtime_.renderer().is_initialized()) {
        render::FrameStats fs{};
        (void)runtime_.flush_and_readback_stats(fs);
    }
    if (auto st = core::Profiler::export_chrome_trace_json(out_path); !st) {
        status_message_ = "Trace export failed: " + st.error().message;
        return st;
    }
    last_profiler_trace_path_ = out_path;
    status_message_ = "Exported trace: " + out_path.filename().string();
    return {};
}

Result<core::DiagnosticSnapshotResult> EditorApp::capture_diagnostic_snapshot(
    const std::filesystem::path& out_path,
    std::string_view reason) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    std::filesystem::path target = out_path;
    if (target.empty()) {
        const std::filesystem::path base = !config_.scene_path.empty()
            ? config_.scene_path.parent_path()
            : core::crash_reporter_dir();
        const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        target = base / ("editor_snapshot_" + std::to_string(static_cast<uint64_t>(now_ms)) +
                         "_" + std::to_string(core::os_pid()) + ".stcrash.json");
    }
    core::set_crash_breadcrumb(
        core::CrashBreadcrumbField::ScenePath,
        !config_.scene_path.empty() ? config_.scene_path.string() : runtime_.scene_doc().name);
    core::set_crash_breadcrumb(core::CrashBreadcrumbField::LastAction, "editor.diagnostic_snapshot");
    core::set_crash_breadcrumb_frame(frame_count_);
    core::set_crash_breadcrumb_tick(runtime_.clock().fixed_tick());

    auto res = core::capture_diagnostic_snapshot(target, reason);
    if (!res) {
        status_message_ = "Snapshot failed: " + res.error().message;
        return std::unexpected(res.error());
    }
    last_diagnostic_snapshot_path_ = res->output_path;
    status_message_ = "Captured snapshot: " + res->output_path.filename().string();
    return res;
}

Status EditorApp::apply_terrain_brush(std::string_view entity_name,
                                      Vec3 world_hit_pos,
                                      const terrain::TerrainBrushParams& params,
                                      uint64_t merge_token) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::EditorError,
                                          "Cannot sculpt terrain during Play mode"));
    }
    auto it = runtime_.entity_map().entities.find(std::string(entity_name));
    if (it == runtime_.entity_map().entities.end() || !runtime_.world().is_alive(it->second)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Terrain entity not found: " + std::string(entity_name)));
    }
    ecs::Entity ent = it->second;
    auto* tc = runtime_.world().get<ecs::TerrainComponent>(ent);
    auto* tf = runtime_.world().get<ecs::TransformComponent>(ent);
    if (!tc) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Entity has no TerrainComponent: " + std::string(entity_name)));
    }
    auto td = terrain::terrain_data_from_component(*tc);
    if (!td || !td->is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid TerrainData"));
    }

    const Vec3 origin = tf ? Vec3(tf->position) : Vec3::zero();
    terrain::TerrainBrushDelta delta{};
    if (!terrain::apply_terrain_brush(*td, origin, world_hit_pos, params, &delta)) {
        return {};
    }
    // Revert to pre-stroke state so execute_undoable() applies forward through UndoStack uniformly
    terrain::apply_terrain_delta(*td, delta, false);

    const char* mode_lbl = "Terrain Sculpt";
    switch (params.mode) {
        case terrain::TerrainBrushMode::Raise:      mode_lbl = "Terrain Raise"; break;
        case terrain::TerrainBrushMode::Lower:      mode_lbl = "Terrain Lower"; break;
        case terrain::TerrainBrushMode::Smooth:     mode_lbl = "Terrain Smooth"; break;
        case terrain::TerrainBrushMode::Flatten:    mode_lbl = "Terrain Flatten"; break;
        case terrain::TerrainBrushMode::SplatPaint: mode_lbl = "Terrain Paint"; break;
    }
    return execute_undoable(
        std::make_unique<TerrainBrushCommand>(
            std::string(entity_name), std::move(delta), merge_token, mode_lbl),
        mode_lbl);
}

Status EditorApp::apply_foliage_brush(std::string_view entity_name,
                                      Vec3 world_hit_pos,
                                      const terrain::FoliageBrushParams& params,
                                      uint64_t merge_token) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::EditorError,
                                          "Cannot paint/erase foliage during Play mode"));
    }
    auto it = runtime_.entity_map().entities.find(std::string(entity_name));
    if (it == runtime_.entity_map().entities.end() || !runtime_.world().is_alive(it->second)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Foliage entity not found: " + std::string(entity_name)));
    }
    ecs::Entity ent = it->second;
    auto* fc = runtime_.world().get<ecs::FoliageComponent>(ent);
    if (!fc) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Entity has no FoliageComponent: " + std::string(entity_name)));
    }
    auto fd = terrain::foliage_data_from_component(*fc);
    if (!fd || params.layer_index >= fd->layer_count()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Invalid FoliageData or layer index"));
    }

    // Resolve bound terrain entity (explicit name -> same entity -> first valid terrain in world)
    const terrain::TerrainData* bound_td = nullptr;
    Vec3 terrain_origin = Vec3::zero();
    auto try_bind_terrain = [&](ecs::Entity te) {
        if (bound_td != nullptr || !runtime_.world().is_alive(te)) return;
        if (const auto* tc = runtime_.world().get<ecs::TerrainComponent>(te)) {
            if (auto td = terrain::terrain_data_from_component(*tc); td && td->is_valid()) {
                bound_td = td.get();
                if (const auto* ttf = runtime_.world().get<ecs::TransformComponent>(te)) {
                    terrain_origin = Vec3(ttf->position);
                }
            }
        }
    };
    if (!fc->terrain_entity_name.empty()) {
        if (auto tit = runtime_.entity_map().entities.find(fc->terrain_entity_name);
            tit != runtime_.entity_map().entities.end()) {
            try_bind_terrain(tit->second);
        }
    }
    try_bind_terrain(ent);
    if (bound_td == nullptr) {
        runtime_.world().each<ecs::TerrainComponent>([&](ecs::Entity te, const ecs::TerrainComponent&) {
            try_bind_terrain(te);
        });
    }

    terrain::FoliageBrushDelta delta{};
    if (!terrain::apply_foliage_brush(*fd, bound_td, terrain_origin, world_hit_pos, params, &delta)) {
        return {};
    }
    // Revert to pre-stroke state so execute_undoable() applies forward through UndoStack uniformly
    terrain::apply_foliage_delta(*fd, delta, false);

    const char* mode_lbl = (params.mode == terrain::FoliageBrushMode::Erase)
        ? "Foliage Erase"
        : "Foliage Paint";
    return execute_undoable(
        std::make_unique<FoliageBrushCommand>(
            std::string(entity_name), std::move(delta), merge_token, mode_lbl),
        mode_lbl);
}

namespace {

[[nodiscard]] std::string fit_overlay_label(std::string_view text, float max_px) {
    const size_t max_chars = static_cast<size_t>(std::max(1.0f, std::floor(max_px / 8.0f)));
    if (text.size() <= max_chars) {
        return std::string(text);
    }
    if (max_chars <= 2u) {
        return std::string(text.substr(0u, max_chars));
    }
    return std::string(text.substr(0u, max_chars - 2u)) + "..";
}

struct ViewportOverlayLayout {
    UiRect profiler{};
    UiRect dag{};
    UiRect watch{};
};

namespace {

constexpr float kDebugStripTwoRowThreshold = 768.0f;

[[nodiscard]] const char* compact_upscaler_backend_label(render::UpscalerBackend b) noexcept {
    switch (b) {
        case render::UpscalerBackend::Auto:      return "Up:Auto";
        case render::UpscalerBackend::NativeTsr: return "Up:TSR";
        case render::UpscalerBackend::Dlss:      return "Up:DLSS";
        case render::UpscalerBackend::Fsr:       return "Up:FSR";
        case render::UpscalerBackend::Xess:      return "Up:XeSS";
        case render::UpscalerBackend::Plugin:    return "Up:Plug";
    }
    return "Up:Auto";
}

[[nodiscard]] const char* compact_upscaler_quality_label(render::UpscalerQuality q) noexcept {
    switch (q) {
        case render::UpscalerQuality::NativeAA:         return "Q:NatAA";
        case render::UpscalerQuality::UltraQuality:     return "Q:UQual";
        case render::UpscalerQuality::Quality:          return "Q:Qual";
        case render::UpscalerQuality::Balanced:         return "Q:Bal";
        case render::UpscalerQuality::Performance:      return "Q:Perf";
        case render::UpscalerQuality::UltraPerformance: return "Q:UPerf";
    }
    return "Q:Qual";
}

} // namespace

[[nodiscard]] ViewportOverlayLayout compute_viewport_overlay_layout(
    const UiRect& vp,
    bool strip_visible,
    bool profiler_visible,
    bool dag_visible,
    bool watch_visible) noexcept {
    ViewportOverlayLayout out{};
    const float pad = 8.0f;
    const float gap = 6.0f;
    const float strip_w = std::max(220.0f, vp.w - 2.0f * pad);
    const bool strip_two_rows = (strip_w < kDebugStripTwoRowThreshold);
    // Viewport Debug Strip occupies [vp.y + 6, vp.y + 6 + (two_rows ? 54 : 28)]
    const float top_y = vp.y + (strip_visible ? (strip_two_rows ? 66.0f : 40.0f) : pad);
    const float avail_w = std::max(220.0f, vp.w - 2.0f * pad);
    const float avail_h = std::max(140.0f, (vp.y + vp.h - pad) - top_y);

    if (profiler_visible) {
        const bool has_left = dag_visible || watch_visible;
        if (has_left && avail_w >= 460.0f) {
            const float prof_w = std::min(390.0f, std::max(240.0f, std::floor(avail_w * 0.52f)));
            const float left_w = std::max(200.0f, avail_w - prof_w - gap);
            const float prof_h = std::min(430.0f, avail_h);
            out.profiler = UiRect{vp.x + vp.w - pad - prof_w, top_y, prof_w, prof_h};

            if (dag_visible && watch_visible) {
                const float dag_h = std::max(100.0f, std::floor((avail_h - gap) * 0.5f));
                const float watch_h = std::max(100.0f, avail_h - gap - dag_h);
                out.dag = UiRect{vp.x + pad, top_y, left_w, dag_h};
                out.watch = UiRect{vp.x + pad, top_y + dag_h + gap, left_w, watch_h};
            } else if (dag_visible) {
                out.dag = UiRect{vp.x + pad, top_y, left_w, std::min(360.0f, avail_h)};
            } else if (watch_visible) {
                out.watch = UiRect{vp.x + pad, top_y, left_w, std::min(360.0f, avail_h)};
            }
        } else if (has_left) {
            const int count = 1 + (dag_visible ? 1 : 0) + (watch_visible ? 1 : 0);
            const float slot_h = std::max(90.0f, std::floor((avail_h - gap * static_cast<float>(count - 1)) /
                                                            static_cast<float>(count)));
            float cy = top_y;
            if (dag_visible) {
                out.dag = UiRect{vp.x + pad, cy, avail_w, slot_h};
                cy += slot_h + gap;
            }
            if (watch_visible) {
                out.watch = UiRect{vp.x + pad, cy, avail_w, slot_h};
                cy += slot_h + gap;
            }
            out.profiler = UiRect{vp.x + pad, cy, avail_w, std::max(90.0f, (top_y + avail_h) - cy)};
        } else {
            const float prof_w = std::min(430.0f, avail_w);
            const float prof_h = std::min(430.0f, avail_h);
            out.profiler = UiRect{vp.x + vp.w - pad - prof_w, top_y, prof_w, prof_h};
        }
        return out;
    }

    if (dag_visible && watch_visible) {
        if (avail_w >= 520.0f) {
            const float half_w = std::min(368.0f, std::floor((avail_w - gap) * 0.5f));
            const float ph = std::min(340.0f, avail_h);
            out.dag = UiRect{vp.x + pad, top_y, half_w, ph};
            out.watch = UiRect{vp.x + vp.w - pad - half_w, top_y, half_w, ph};
        } else {
            const float dag_h = std::max(100.0f, std::floor((avail_h - gap) * 0.5f));
            const float watch_h = std::max(100.0f, avail_h - gap - dag_h);
            out.dag = UiRect{vp.x + pad, top_y, avail_w, dag_h};
            out.watch = UiRect{vp.x + pad, top_y + dag_h + gap, avail_w, watch_h};
        }
    } else if (dag_visible) {
        const float pw = std::min(430.0f, avail_w);
        const float ph = std::min(340.0f, avail_h);
        out.dag = UiRect{vp.x + pad, top_y, pw, ph};
    } else if (watch_visible) {
        const float pw = std::min(380.0f, avail_w);
        const float ph = std::min(340.0f, avail_h);
        out.watch = UiRect{vp.x + vp.w - pad - pw, top_y, pw, ph};
    }
    return out;
}

} // namespace

void EditorApp::build_profiler_overlay_ui() {
    if (!profiler_overlay_visible_) {
        return;
    }

    const UiRect vp = viewport_rect();
    const bool strip_vis = debug_toolbar_visible_ ||
                           debug_view_mode_ != DebugViewMode::Lit ||
                           debug_overlay_flags_ != DebugOverlayFlags::None ||
                           scheduler_dag_visible_ ||
                           entity_watch_visible_;
    const ViewportOverlayLayout layout = compute_viewport_overlay_layout(
        vp, strip_vis, profiler_overlay_visible_, scheduler_dag_visible_, entity_watch_visible_);
    const float px = layout.profiler.x;
    const float py = layout.profiler.y;
    const float pw = layout.profiler.w;
    const float ph = layout.profiler.h;

    ui_.begin_panel(fit_overlay_label("Profiler (CPU / GPU / Memory)", pw - 16.0f),
                    px, py, pw, ph, pack_rgba(18, 22, 30, 240));

    float y = py + 28.0f;
    const float inner_x = px + 8.0f;
    const float inner_w = pw - 16.0f;

    // Action row: [Export Trace] [Clear] [Snapshot] ... [X]
    if (ui_.button("prof_export", "Export Trace", inner_x, y, 108.0f, 22.0f, false)) {
        const std::filesystem::path base = !config_.scene_path.empty()
            ? config_.scene_path.parent_path()
            : core::os_temp_dir();
        (void)export_profiler_trace(base / "stratum_profile.json");
    }
    if (ui_.button("prof_clear", "Clear", inner_x + 114.0f, y, 52.0f, 22.0f, false)) {
        core::Profiler::clear();
        status_message_ = "Profiler history cleared";
    }
    const float snap_x = inner_x + 172.0f;
    const float close_x = px + pw - 30.0f;
    if (snap_x + 76.0f + 4.0f <= close_x) {
        if (ui_.button("prof_snap", "Snapshot", snap_x, y, 76.0f, 22.0f, false)) {
            const std::filesystem::path base = !config_.scene_path.empty()
                ? config_.scene_path.parent_path()
                : core::crash_reporter_dir();
            (void)capture_diagnostic_snapshot(base / "stratum_diagnostic.stcrash.json",
                                              "editor_profiler_snapshot");
        }
    }
    if (ui_.button("prof_close", "X", close_x, y, 22.0f, 22.0f, false)) {
        set_profiler_overlay_visible(false);
    }
    y += 26.0f;

    // Dedicated summary stats row below buttons (no overlap with [X])
    const core::ProfilerSnapshot snap = core::Profiler::snapshot(60u);
    char hdr_buf[128]{};
    std::snprintf(hdr_buf, sizeof(hdr_buf), "Avg %.2fms | P95 %.2fms | Frames: %llu",
                  snap.avg_frame_ms, snap.p95_frame_ms,
                  static_cast<unsigned long long>(snap.total_frames_recorded));
    ui_.add_text(inner_x, y, fit_overlay_label(hdr_buf, inner_w), pack_rgba(175, 225, 255, 255), 1.0f);
    y += 16.0f;

    // 1. Frame-time history bar graph
    const float graph_h = 44.0f;
    ui_.add_rect_filled(inner_x, y, inner_w, graph_h, pack_rgba(12, 15, 22, 235));
    ui_.add_rect_border(inner_x, y, inner_w, graph_h, 1.0f, pack_rgba(52, 62, 82, 255));
    if (!snap.frames.empty()) {
        const size_t n = snap.frames.size();
        const float max_scale_ms = std::max(16.67f, static_cast<float>(snap.max_frame_ms) * 1.1f);
        const float bar_w = std::max(2.0f, (inner_w - 4.0f) / static_cast<float>(std::max<size_t>(n, 30u)));
        for (size_t i = 0u; i < n; ++i) {
            const float ms = static_cast<float>(snap.frames[i].frame_ms);
            const float bh = std::clamp((ms / max_scale_ms) * (graph_h - 4.0f), 2.0f, graph_h - 4.0f);
            const uint32_t col = (ms < 16.67f)
                ? pack_rgba(65, 215, 130, 235)
                : ((ms < 33.33f) ? pack_rgba(240, 190, 65, 235) : pack_rgba(235, 80, 75, 235));
            const float bx = inner_x + 2.0f + static_cast<float>(i) * bar_w;
            ui_.add_rect_filled(bx, y + graph_h - 2.0f - bh, std::max(1.0f, bar_w - 1.0f), bh, col);
        }
    }
    y += graph_h + 6.0f;

    // 2. Top CPU zones (inclusive / self ms + calls)
    if (y + 14.0f < py + ph - 114.0f) {
        ui_.add_text(inner_x, y, fit_overlay_label("CPU Zones (Inc / Self / Calls)", inner_w),
                     pack_rgba(245, 220, 125, 255), 1.0f);
        y += 14.0f;
        const size_t max_cpu_rows = std::min<size_t>(snap.cpu_zones.size(), 5u);
        for (size_t i = 0u; i < max_cpu_rows && (y + 13.0f) < (py + ph - 128.0f); ++i) {
            const auto& z = snap.cpu_zones[i];
            char row[128]{};
            std::snprintf(row, sizeof(row), "%-22.22s %5.2f / %5.2fms (%llu)",
                          z.name.c_str(), z.avg_inclusive_ms, z.avg_exclusive_ms,
                          static_cast<unsigned long long>(z.call_count));
            ui_.add_text(inner_x + 2.0f, y, fit_overlay_label(row, inner_w - 2.0f),
                         pack_rgba(205, 220, 240, 255), 1.0f);
            y += 13.0f;
        }
        if (max_cpu_rows == 0u && (y + 13.0f) < (py + ph - 128.0f)) {
            ui_.add_text(inner_x + 2.0f, y, fit_overlay_label("(collecting CPU scopes...)", inner_w - 2.0f),
                         pack_rgba(140, 155, 175, 255), 1.0f);
            y += 13.0f;
        }
        y += 4.0f;
    }

    // 3. GPU Pass Timestamps
    if (y + 14.0f < py + ph - 66.0f) {
        ui_.add_text(inner_x, y, fit_overlay_label("GPU Passes (Vulkan Timestamps)", inner_w),
                     pack_rgba(125, 225, 255, 255), 1.0f);
        y += 14.0f;
        const size_t max_gpu_rows = std::min<size_t>(snap.gpu_passes.size(), 4u);
        for (size_t i = 0u; i < max_gpu_rows && (y + 13.0f) < (py + ph - 66.0f); ++i) {
            const auto& gp = snap.gpu_passes[i];
            const float frac = std::clamp(static_cast<float>(gp.avg_ms) / 4.0f, 0.02f, 1.0f);
            ui_.add_rect_filled(inner_x, y, inner_w * 0.45f * frac, 11.0f, pack_rgba(45, 125, 195, 120));
            char row[128]{};
            std::snprintf(row, sizeof(row), "%-16.16s avg %5.3fms max %5.3fms",
                          gp.name.c_str(), gp.avg_ms, gp.max_ms);
            ui_.add_text(inner_x + 2.0f, y + 1.0f, fit_overlay_label(row, inner_w - 2.0f),
                         pack_rgba(195, 235, 255, 255), 1.0f);
            y += 13.0f;
        }
        if (max_gpu_rows == 0u && (y + 13.0f) < (py + ph - 66.0f)) {
            const auto& fs = runtime_.last_frame_stats();
            char row[128]{};
            std::snprintf(row, sizeof(row), "GPU %.3fms (PBR %.3f Shd %.3f TM %.3f)",
                          static_cast<double>(fs.total_gpu_ms),
                          static_cast<double>(fs.pbr_ms),
                          static_cast<double>(fs.shadow_ms),
                          static_cast<double>(fs.tonemap_ms));
            ui_.add_text(inner_x + 2.0f, y, fit_overlay_label(row, inner_w - 2.0f),
                         pack_rgba(170, 215, 240, 255), 1.0f);
            y += 13.0f;
        }
        y += 4.0f;
    }

    // 4. MemoryTracker + VRAM + Process RSS + Asset Residency + Pipeline/Shader Cache
    const rhi::VramStats vram = runtime_.renderer().is_initialized()
        ? runtime_.renderer().vram_stats()
        : rhi::VramStats{};
    const platform::ProcessMemoryStats pmem = platform::query_process_memory();
    const double live_mb = static_cast<double>(MemoryTracker::total_live_bytes()) / (1024.0 * 1024.0);
    const double vram_mb = static_cast<double>(vram.tracked_used_bytes) / (1024.0 * 1024.0);
    const double rss_mb = static_cast<double>(pmem.rss_bytes) / (1024.0 * 1024.0);
    char mem_buf[128]{};
    std::snprintf(mem_buf, sizeof(mem_buf), "Mem: Tracked %.2fMB | VRAM %.1fMB | RSS %.1fMB",
                  live_mb, vram_mb, rss_mb);
    ui_.add_text(inner_x, py + ph - 60.0f, fit_overlay_label(mem_buf, inner_w),
                 pack_rgba(165, 245, 195, 255), 1.0f);

    const assets::ResidencyStats rstats = runtime_.assets().residency_stats();
    const double r_cpu_mb = static_cast<double>(rstats.cpu_used_bytes) / (1024.0 * 1024.0);
    const double r_gpu_mb = static_cast<double>(rstats.gpu_used_bytes) / (1024.0 * 1024.0);
    const uint64_t r_cpu_lim = rstats.cpu_hard_budget_bytes > 0ULL
        ? rstats.cpu_hard_budget_bytes : rstats.cpu_soft_budget_bytes;
    const uint64_t r_gpu_lim = rstats.gpu_hard_budget_bytes > 0ULL
        ? rstats.gpu_hard_budget_bytes : rstats.gpu_soft_budget_bytes;
    const std::string r_cpu_lim_s = r_cpu_lim > 0ULL
        ? std::format("{:.1f}M", static_cast<double>(r_cpu_lim) / (1024.0 * 1024.0))
        : std::string("inf");
    const std::string r_gpu_lim_s = r_gpu_lim > 0ULL
        ? std::format("{:.1f}M", static_cast<double>(r_gpu_lim) / (1024.0 * 1024.0))
        : std::string("inf");
    const std::string res_buf = [&]() {
        std::string base = std::format(
            "Res: {}({}p) C:{:.1f}M/{} G:{:.1f}M/{} Ev:{} Th:{}",
            rstats.resident_count,
            rstats.pinned_count,
            r_cpu_mb,
            r_cpu_lim_s,
            r_gpu_mb,
            r_gpu_lim_s,
            static_cast<unsigned long long>(rstats.evictions_total),
            static_cast<unsigned long long>(rstats.thrash_warnings));
        if (const runtime::WorldStreamer* ws = runtime_.world_streamer(); ws && ws->is_initialized()) {
            const runtime::WorldStreamerStats ss = ws->stats();
            base += std::format(" | Strm L:{}/{} J:{} H:{} X:{}",
                                ss.loaded_cells,
                                ss.total_cells,
                                ws->pending_job_count(),
                                ss.hlod_cells,
                                static_cast<unsigned long long>(ss.total_loads_cancelled));
        }
        return base;
    }();
    ui_.add_text(inner_x, py + ph - 46.0f, fit_overlay_label(res_buf, inner_w),
                 rstats.thrash_warnings > 0ULL
                     ? pack_rgba(245, 185, 85, 255)
                     : pack_rgba(160, 225, 240, 255),
                 1.0f);

    {
        const render::FrameStats& fstats = runtime_.last_frame_stats();
        const rhi::ShaderCacheStats scs = rhi::global_shader_cache().stats();
        const bool pc_warm = runtime_.renderer().is_initialized()
            ? runtime_.renderer().pipeline_cache_stats().warm_loaded
            : fstats.pipeline_cache_warm;
        const uint64_t pc_bytes = fstats.pipeline_cache_bytes > 0u
            ? fstats.pipeline_cache_bytes
            : (runtime_.renderer().is_initialized()
                ? std::max(runtime_.renderer().pipeline_cache_stats().loaded_bytes,
                           runtime_.renderer().pipeline_cache_stats().live_bytes)
                : 0u);
        const double pc_kb = static_cast<double>(pc_bytes) / 1024.0;
        const std::string cache_buf = std::format(
            "Cache: PC {} {:.1f}KB | SC h:{} m:{}",
            pc_warm ? "warm" : "cold",
            pc_kb,
            static_cast<unsigned long long>(scs.hits),
            static_cast<unsigned long long>(scs.misses));
        ui_.add_text(inner_x, py + ph - 32.0f, fit_overlay_label(cache_buf, inner_w),
                     pc_warm ? pack_rgba(145, 240, 175, 255) : pack_rgba(215, 210, 165, 255),
                     1.0f);
    }

    static constexpr const char* kTagNames[] = {
        "Core", "ECS", "Render", "Phys", "Assets", "Scene", "Temp", "Anim",
        "Editor", "Audio", "Script", "Net", "UI", "Nav", "Part", "Terr",
        "AI", "Plugin"
    };
    static_assert(std::size(kTagNames) == static_cast<size_t>(MemoryTag::Count));
    const uint64_t total_live = std::max<uint64_t>(1ULL, MemoryTracker::total_live_bytes());
    std::string tag_summary = "Tags:";
    for (uint8_t t = 0u; t < static_cast<uint8_t>(MemoryTag::Count); ++t) {
        const uint64_t bytes = MemoryTracker::stats(static_cast<MemoryTag>(t)).current_bytes;
        if (bytes > 0ULL && tag_summary.size() < 60u) {
            char tb[32]{};
            std::snprintf(tb, sizeof(tb), " %s:%u%%", kTagNames[t],
                          static_cast<unsigned int>((bytes * 100ULL) / total_live));
            tag_summary += tb;
        }
    }
    ui_.add_text(inner_x, py + ph - 18.0f, fit_overlay_label(tag_summary, inner_w),
                 pack_rgba(150, 175, 200, 255), 1.0f);

    ui_.end_panel();
}

void EditorApp::set_frame_debugger_visible(bool visible) noexcept {
    frame_debugger_visible_ = visible;
    if (visible && !has_frame_capture_) {
        frame_debug_capture_pending_ = true;
    }
}

Status EditorApp::capture_debug_frame(const core::FrameDebugCaptureOptions& opts) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    auto res = runtime_.capture_frame_debug(opts, 1.0f / 60.0f);
    if (!res) {
        status_message_ = "Frame capture failed: " + res.error().message;
        return std::unexpected(res.error());
    }
    last_frame_capture_ = std::move(*res);
    has_frame_capture_ = true;
    if (frame_debugger_selected_pass_ >= last_frame_capture_.passes.size()) {
        frame_debugger_selected_pass_ = 0u;
    }
    // Prefer selecting PBR pass on initial capture so draws/barriers are immediately visible
    for (uint32_t i = 0u; i < static_cast<uint32_t>(last_frame_capture_.passes.size()); ++i) {
        if (last_frame_capture_.passes[i].name == "PBR" && !last_frame_capture_.passes[i].culled) {
            frame_debugger_selected_pass_ = i;
            break;
        }
    }
    if (last_frame_capture_.memory.cpu_total_live_bytes > 0ULL || last_frame_capture_.memory.gpu_available) {
        last_memory_snapshot_ = last_frame_capture_.memory;
    }
    (void)select_frame_debug_preview(frame_debug_preview_attachment_);
    status_message_ = std::format("Captured F#{} ({} passes, {:.2f}ms GPU)",
                                  static_cast<unsigned long long>(last_frame_capture_.frame_index),
                                  last_frame_capture_.passes.size(),
                                  last_frame_capture_.gpu_frame_ms);
    return {};
}

Status EditorApp::select_frame_debug_preview(std::string_view attachment_name) {
    if (!initialized_ || !runtime_.renderer().is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Editor renderer not initialized"));
    }
    frame_debug_preview_attachment_ = std::string(attachment_name);
    std::vector<uint8_t> rgba8;
    uint32_t pw = 0u, ph = 0u;
    auto st = runtime_.renderer().readback_attachment_preview_rgba8(
        attachment_name, 256u, rgba8, pw, ph);
    if (!st) {
        return st;
    }
    return ui_.set_preview_texture(rgba8.data(), pw, ph);
}

void EditorApp::set_memory_visualizer_visible(bool visible) noexcept {
    memory_visualizer_visible_ = visible;
    if (visible && initialized_) {
        refresh_memory_snapshot();
    }
}

void EditorApp::refresh_memory_snapshot() {
    if (!initialized_) return;
    last_memory_snapshot_ = runtime_.capture_memory_snapshot("live");
}

void EditorApp::capture_memory_baseline() {
    if (!initialized_) return;
    refresh_memory_snapshot();
    memory_baseline_snapshot_ = last_memory_snapshot_;
    memory_baseline_snapshot_->label = "baseline";
    status_message_ = std::format("Memory baseline set @ F#{}",
                                  static_cast<unsigned long long>(memory_baseline_snapshot_->frame_index));
}

core::MemoryDiffReport EditorApp::last_memory_diff() const {
    if (!memory_baseline_snapshot_.has_value()) {
        return core::MemoryDiffReport{};
    }
    return core::diff_memory_snapshots(*memory_baseline_snapshot_, last_memory_snapshot_);
}

namespace {

std::string format_bytes_short(uint64_t bytes) {
    if (bytes >= 1024ULL * 1024ULL * 1024ULL) {
        return std::format("{:.2f}G", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    }
    if (bytes >= 1024ULL * 1024ULL) {
        return std::format("{:.1f}M", static_cast<double>(bytes) / (1024.0 * 1024.0));
    }
    if (bytes >= 1024ULL) {
        return std::format("{:.1f}K", static_cast<double>(bytes) / 1024.0);
    }
    return std::format("{}B", static_cast<unsigned long long>(bytes));
}

std::string format_delta_bytes_short(int64_t delta) {
    const char sign = (delta >= 0) ? '+' : '-';
    const uint64_t mag = (delta >= 0) ? static_cast<uint64_t>(delta) : static_cast<uint64_t>(-(delta + 1)) + 1ULL;
    return std::string(1u, sign) + format_bytes_short(mag);
}

struct FrameMemPanelRects {
    UiRect frame_dbg{};
    UiRect memory{};
};

FrameMemPanelRects compute_frame_mem_panel_rects(const UiRect& vp,
                                                 bool strip_visible,
                                                 bool frame_dbg_visible,
                                                 bool mem_visible) noexcept {
    FrameMemPanelRects out{};
    const float pad = 8.0f;
    const float gap = 6.0f;
    const float strip_w = std::max(220.0f, vp.w - 2.0f * pad);
    const bool strip_two_rows = (strip_w < kDebugStripTwoRowThreshold);
    const float top_y = vp.y + (strip_visible ? (strip_two_rows ? 66.0f : 40.0f) : pad);
    const float avail_w = std::max(220.0f, vp.w - 2.0f * pad);
    const float avail_h = std::max(200.0f, (vp.y + vp.h - pad) - top_y);

    if (frame_dbg_visible && mem_visible) {
        if (avail_w >= 420.0f) {
            const float half_w = std::floor((avail_w - gap) * 0.5f);
            out.frame_dbg = UiRect{vp.x + pad, top_y, half_w, avail_h};
            out.memory = UiRect{vp.x + pad + half_w + gap, top_y, avail_w - half_w - gap, avail_h};
        } else {
            const float half_h = std::floor((avail_h - gap) * 0.5f);
            out.frame_dbg = UiRect{vp.x + pad, top_y, avail_w, half_h};
            out.memory = UiRect{vp.x + pad, top_y + half_h + gap, avail_w, avail_h - half_h - gap};
        }
    } else if (frame_dbg_visible) {
        const float pw = std::min(560.0f, avail_w);
        out.frame_dbg = UiRect{vp.x + pad, top_y, pw, avail_h};
    } else if (mem_visible) {
        const float pw = std::min(460.0f, avail_w);
        out.memory = UiRect{vp.x + vp.w - pad - pw, top_y, pw, avail_h};
    }
    return out;
}

uint32_t flame_category_color(std::string_view cat) noexcept {
    if (cat == "render") return pack_rgba(52, 152, 219, 235);
    if (cat == "ecs") return pack_rgba(46, 184, 114, 235);
    if (cat == "physics") return pack_rgba(230, 148, 45, 235);
    if (cat == "editor") return pack_rgba(155, 102, 218, 235);
    if (cat == "ui") return pack_rgba(218, 98, 145, 235);
    return pack_rgba(88, 128, 178, 235);
}

} // namespace

void EditorApp::build_frame_debugger_ui() {
    if (!frame_debugger_visible_) {
        return;
    }

    const UiRect vp = viewport_rect();
    const bool strip_vis = debug_toolbar_visible_ ||
                           debug_view_mode_ != DebugViewMode::Lit ||
                           debug_overlay_flags_ != DebugOverlayFlags::None ||
                           scheduler_dag_visible_ ||
                           entity_watch_visible_;
    const FrameMemPanelRects rects = compute_frame_mem_panel_rects(
        vp, strip_vis, frame_debugger_visible_, memory_visualizer_visible_);
    const float px = rects.frame_dbg.x;
    const float py = rects.frame_dbg.y;
    const float pw = rects.frame_dbg.w;
    const float ph = rects.frame_dbg.h;

    ui_.begin_panel(fit_overlay_label("Frame Debug (RenderGraph + CPU)", pw - 16.0f),
                    px, py, pw, ph, pack_rgba(16, 20, 28, 244));

    const float ix = px + 8.0f;
    const float iw = pw - 16.0f;
    const float bottom_y = py + ph - 8.0f;
    float y = py + 28.0f;

    // Action + Tab Row (adaptive widths for narrow viewports like 960x600)
    const bool compact_bar = (iw < 252.0f);
    const float bgap = compact_bar ? 3.0f : 4.0f;
    const float w_cap = compact_bar ? 34.0f : 64.0f;
    const float w_pass = compact_bar ? 40.0f : 54.0f;
    const float w_flm = compact_bar ? 38.0f : 48.0f;
    const float w_res = compact_bar ? 30.0f : 36.0f;
    float bx = ix;
    if (ui_.button("fdbg_cap", compact_bar ? "Cap" : "Capture", bx, y, w_cap, 22.0f, frame_debug_capture_pending_)) {
        frame_debug_capture_pending_ = true;
    }
    bx += w_cap + bgap;
    if (ui_.button("fdbg_tab_pass", compact_bar ? "Pass" : "Passes", bx, y, w_pass, 22.0f, frame_debugger_tab_ == 0u)) {
        frame_debugger_tab_ = 0u;
    }
    bx += w_pass + bgap;
    if (ui_.button("fdbg_tab_flame", compact_bar ? "Flm" : "Flame", bx, y, w_flm, 22.0f, frame_debugger_tab_ == 1u)) {
        frame_debugger_tab_ = 1u;
    }
    bx += w_flm + bgap;
    if (ui_.button("fdbg_tab_res", "Res", bx, y, w_res, 22.0f, frame_debugger_tab_ == 2u)) {
        frame_debugger_tab_ = 2u;
    }
    if (ui_.button("fdbg_close", "X", px + pw - 28.0f, y, 20.0f, 22.0f, false)) {
        set_frame_debugger_visible(false);
    }
    y += 26.0f;

    if (!has_frame_capture_) {
        ui_.add_text(ix, y + 6.0f, fit_overlay_label("Click [Capture] to inspect RenderGraph & CPU.", iw),
                     pack_rgba(175, 200, 225, 255), 1.0f);
        ui_.end_panel();
        return;
    }

    const core::FrameDebugCapture& cap = last_frame_capture_;
    const std::string hdr = std::format(
        "F#{} {} {}x{} | G:{:.2f} C:{:.2f}ms D:{} T:{}",
        static_cast<unsigned long long>(cap.frame_index),
        cap.backend,
        cap.width, cap.height,
        cap.gpu_frame_ms, cap.cpu_frame_ms,
        cap.total_draw_calls,
        static_cast<unsigned long long>(cap.total_triangles));
    if (y + 13.0f <= bottom_y) {
        ui_.add_text(ix, y, fit_overlay_label(hdr, iw), pack_rgba(165, 225, 255, 255), 1.0f);
        y += 15.0f;
    }

    if (frame_debugger_tab_ == 0u) {
        // Tab 0: RenderGraph Pass Timeline + Selected Pass Details + Attachment Preview (height-adaptive, zero clipping)
        const float rem_h = std::max(0.0f, bottom_y - y);
        float preview_block_h = 0.0f;
        float detail_block_h = 0.0f;
        float list_h = rem_h;
        if (rem_h >= 360.0f) {
            preview_block_h = 128.0f;
            detail_block_h = 114.0f;
            list_h = std::max(68.0f, rem_h - preview_block_h - detail_block_h - 12.0f);
        } else if (rem_h >= 240.0f) {
            preview_block_h = 96.0f;
            detail_block_h = 76.0f;
            list_h = std::max(56.0f, rem_h - preview_block_h - detail_block_h - 12.0f);
        } else if (rem_h >= 120.0f) {
            preview_block_h = 0.0f;
            detail_block_h = std::floor((rem_h - 6.0f) * 0.46f);
            list_h = std::max(36.0f, rem_h - detail_block_h - 6.0f);
        }

        if (list_h >= 20.0f) {
            ui_.add_rect_filled(ix, y, iw, list_h, pack_rgba(11, 14, 21, 238));
            ui_.add_rect_border(ix, y, iw, list_h, 1.0f, pack_rgba(48, 60, 80, 255));

            double max_pass_ms = 0.05;
            for (const core::FrameDebugPass& p : cap.passes) {
                if (!p.culled) {
                    max_pass_ms = std::max(max_pass_ms, p.gpu_ms > 0.0 ? p.gpu_ms : p.cpu_submit_ms);
                }
            }

            const float row_h = 16.0f;
            const size_t max_rows = static_cast<size_t>(std::max(1.0f, std::floor((list_h - 4.0f) / row_h)));
            const float list_bottom = y + list_h - 2.0f;
            float ry = y + 2.0f;
            size_t drawn = 0u;
            for (uint32_t i = 0u; i < static_cast<uint32_t>(cap.passes.size()) && drawn < max_rows; ++i) {
                if (ry + row_h - 1.0f > list_bottom) break;
                const core::FrameDebugPass& p = cap.passes[i];
                if (p.culled) continue;
                const bool sel = (i == frame_debugger_selected_pass_);
                const double p_ms = p.gpu_ms > 0.0 ? p.gpu_ms : p.cpu_submit_ms;
                const float frac = std::clamp(static_cast<float>(p_ms / max_pass_ms), 0.03f, 1.0f);

                const std::string bid = std::format("fdbg_pass_{}", i);
                if (ui_.button(bid, "", ix + 2.0f, ry, iw - 4.0f, row_h - 1.0f, sel)) {
                    frame_debugger_selected_pass_ = i;
                }
                const uint32_t bar_col = (p.stage == "Graphics")
                    ? pack_rgba(48, 138, 210, 145)
                    : ((p.stage == "Compute") ? pack_rgba(52, 168, 128, 145) : pack_rgba(175, 130, 58, 145));
                ui_.add_rect_filled(ix + 3.0f, ry + 1.0f, (iw - 6.0f) * frac, row_h - 3.0f, bar_col);

                const std::string row_txt = (iw < 252.0f)
                    ? std::format("#{:02} {:<10.10s} {:>4.2f}ms", p.pass_index, p.name, p_ms)
                    : std::format("#{:02} {:<15.15s} {:>5.2f}ms D:{} B:{}",
                                  p.pass_index, p.name, p_ms, p.draw_calls, p.barriers.size());
                ui_.add_text(ix + 6.0f, ry + 3.0f, fit_overlay_label(row_txt, iw - 10.0f),
                             sel ? pack_rgba(255, 255, 255, 255) : pack_rgba(218, 232, 248, 255), 1.0f);
                ry += row_h;
                ++drawn;
            }
            y += list_h + 6.0f;
        }

        // Selected Pass Inspector Box (strictly bounded by detail_bottom <= bottom_y)
        if (detail_block_h >= 24.0f && y + detail_block_h <= bottom_y + 0.5f) {
            const float detail_bottom = y + detail_block_h - 3.0f;
            ui_.add_rect_filled(ix, y, iw, detail_block_h, pack_rgba(13, 17, 25, 240));
            ui_.add_rect_border(ix, y, iw, detail_block_h, 1.0f, pack_rgba(62, 92, 134, 255));
            if (frame_debugger_selected_pass_ < cap.passes.size()) {
                const core::FrameDebugPass& sp = cap.passes[frame_debugger_selected_pass_];
                float dy = y + 5.0f;
                std::string dep_str;
                for (size_t k = 0u; k < sp.depends_on.size(); ++k) {
                    if (k > 0u) dep_str += ",";
                    dep_str += std::to_string(sp.depends_on[k]);
                }
                const std::string l0 = std::format("Pass: {} [{}] deps:[{}]",
                                                   sp.name, sp.stage, dep_str.empty() ? "-" : dep_str);
                if (dy + 11.0f <= detail_bottom) {
                    ui_.add_text(ix + 6.0f, dy, fit_overlay_label(l0, iw - 12.0f), pack_rgba(245, 224, 135, 255), 1.0f);
                    dy += 14.0f;
                }

                const std::string l1 = std::format("Draws:{} Comp:{} Mesh:{} Tris:{} Binds:{}",
                                                   sp.draw_calls, sp.compute_dispatches, sp.meshlet_dispatches,
                                                   static_cast<unsigned long long>(sp.triangles), sp.pipeline_binds);
                if (dy + 11.0f <= detail_bottom) {
                    ui_.add_text(ix + 6.0f, dy, fit_overlay_label(l1, iw - 12.0f), pack_rgba(195, 232, 255, 255), 1.0f);
                    dy += 14.0f;
                }

                const std::string l2 = std::format("GPU:{:.3f}ms CPUsub:{:.3f}ms Inst:{}",
                                                   sp.gpu_ms, sp.cpu_submit_ms, sp.instances);
                if (dy + 11.0f <= detail_bottom) {
                    ui_.add_text(ix + 6.0f, dy, fit_overlay_label(l2, iw - 12.0f), pack_rgba(165, 235, 195, 255), 1.0f);
                    dy += 14.0f;
                }

                std::string rw_str = "R:";
                for (size_t k = 0u; k < std::min<size_t>(sp.reads.size(), 3u); ++k) {
                    if (k > 0u) rw_str += ",";
                    rw_str += sp.reads[k];
                }
                rw_str += " W:";
                for (size_t k = 0u; k < std::min<size_t>(sp.writes.size(), 3u); ++k) {
                    if (k > 0u) rw_str += ",";
                    rw_str += sp.writes[k];
                }
                if (dy + 11.0f <= detail_bottom) {
                    ui_.add_text(ix + 6.0f, dy, fit_overlay_label(rw_str, iw - 12.0f), pack_rgba(180, 198, 220, 255), 1.0f);
                    dy += 14.0f;
                }

                const size_t max_bars = std::min<size_t>(sp.barriers.size(), 3u);
                for (size_t k = 0u; k < max_bars && (dy + 11.0f) <= detail_bottom; ++k) {
                    const core::FrameDebugBarrier& b = sp.barriers[k];
                    const std::string bstr = std::format("Bar {}: {}->{} ({}->{})",
                                                         b.resource_name, b.src_layout, b.dst_layout,
                                                         b.src_stage, b.dst_stage);
                    ui_.add_text(ix + 6.0f, dy, fit_overlay_label(bstr, iw - 12.0f), pack_rgba(235, 185, 125, 255), 1.0f);
                    dy += 13.0f;
                }
                if (max_bars == 0u && (dy + 11.0f) <= detail_bottom) {
                    ui_.add_text(ix + 6.0f, dy, fit_overlay_label("Barriers: none emitted", iw - 12.0f),
                                 pack_rgba(135, 150, 172, 255), 1.0f);
                }
            }
            y += detail_block_h + 6.0f;
        }

        // Pass Attachment Preview Selector + Live GPU Thumbnail (only when space permits)
        if (preview_block_h > 0.0f && y + 52.0f <= bottom_y) {
            const bool compact_prev = (iw < 216.0f);
            const float pgap = compact_prev ? 3.0f : 4.0f;
            float sx = ix;
            auto prev_btn = [&](const char* id, const char* att_name, const char* lbl, float bw) {
                const bool active = (frame_debug_preview_attachment_ == att_name);
                if (ui_.button(id, lbl, sx, y, bw, 20.0f, active)) {
                    frame_debug_preview_pending_att_ = att_name;
                }
                sx += bw + pgap;
            };
            prev_btn("fdbg_p_ldr", "LDR", "LDR", compact_prev ? 34.0f : 38.0f);
            prev_btn("fdbg_p_hdr", "HDR", "HDR", compact_prev ? 34.0f : 38.0f);
            prev_btn("fdbg_p_dep", "Depth", compact_prev ? "Dep" : "Depth", compact_prev ? 36.0f : 48.0f);
            prev_btn("fdbg_p_shd", "Shadow", compact_prev ? "Shd" : "Shadow", compact_prev ? 36.0f : 56.0f);

            const float rem_prev_w = (ix + iw) - sx;
            if (rem_prev_w >= 48.0f) {
                const std::string dim_lbl = ui_.has_preview_texture()
                    ? std::format("{}x{}", ui_.preview_texture_width(), ui_.preview_texture_height())
                    : std::string("no prev");
                ui_.add_text(sx + 2.0f, y + 6.0f, fit_overlay_label(dim_lbl, rem_prev_w - 2.0f),
                             pack_rgba(155, 185, 215, 255), 1.0f);
            }
            y += 24.0f;

            const float thumb_h = std::max(0.0f, bottom_y - y);
            if (thumb_h >= 28.0f) {
                const float aspect = (ui_.has_preview_texture() && ui_.preview_texture_height() > 0u)
                    ? (static_cast<float>(ui_.preview_texture_width()) / static_cast<float>(ui_.preview_texture_height()))
                    : (16.0f / 9.0f);
                const float thumb_w = std::min(iw, thumb_h * aspect);
                ui_.add_rect_filled(ix, y, thumb_w, thumb_h, pack_rgba(10, 12, 18, 255));
                if (ui_.has_preview_texture()) {
                    ui_.add_preview_image(ix + 1.0f, y + 1.0f, thumb_w - 2.0f, thumb_h - 2.0f);
                } else {
                    ui_.add_text(ix + 8.0f, y + thumb_h * 0.45f,
                                 fit_overlay_label("Preview pending capture", thumb_w - 16.0f),
                                 pack_rgba(145, 160, 180, 255), 1.0f);
                }
                ui_.add_rect_border(ix, y, thumb_w, thumb_h, 1.0f, pack_rgba(78, 118, 162, 255));

                // Compact aliasing & barrier summary next to thumbnail if space permits
                const float side_x = ix + thumb_w + 8.0f;
                const float side_w = (ix + iw) - side_x;
                if (side_w >= 82.0f) {
                    float sy = y + 4.0f;
                    auto side_line = [&](const std::string& txt, uint32_t col) {
                        if (sy + 11.0f <= y + thumb_h) {
                            ui_.add_text(side_x, sy, fit_overlay_label(txt, side_w), col, 1.0f);
                            sy += 14.0f;
                        }
                    };
                    side_line("RenderGraph", pack_rgba(240, 215, 130, 255));
                    side_line(std::format("Passes:{}", cap.passes.size()), pack_rgba(195, 220, 245, 255));
                    side_line(std::format("Res:{}", cap.resources.size()), pack_rgba(195, 220, 245, 255));
                    side_line(std::format("BarBat:{}", cap.total_barrier_batches), pack_rgba(195, 220, 245, 255));
                    side_line("Saved:" + format_bytes_short(cap.alias_savings_bytes), pack_rgba(145, 240, 185, 255));
                }
            }
        }
    } else if (frame_debugger_tab_ == 1u) {
        // Tab 1: Hierarchical CPU Flame Graph (height-adaptive, zero clipping)
        if (y + 14.0f <= bottom_y) {
            ui_.add_text(ix, y, fit_overlay_label("CPU Flame Graph (Hierarchical Spans)", iw),
                         pack_rgba(245, 220, 125, 255), 1.0f);
            y += 14.0f;
        }

        // Flatten spans to compute timeline bounds and render depth lanes
        struct FlatSpan {
            const core::FrameDebugCpuNode* node = nullptr;
            uint32_t visual_depth = 0u;
        };
        std::vector<FlatSpan> flat;
        double min_us = 1e30;
        double max_us = 0.0;
        std::function<void(const core::FrameDebugCpuNode&, uint32_t)> walk =
            [&](const core::FrameDebugCpuNode& n, uint32_t vd) {
                flat.push_back(FlatSpan{&n, vd});
                min_us = std::min(min_us, n.start_us);
                max_us = std::max(max_us, n.end_us);
                for (const auto& c : n.children) walk(c, vd + 1u);
            };
        for (const auto& r : cap.cpu_flame_roots) walk(r, 0u);

        const float rem_h = std::max(0.0f, bottom_y - y);
        const float max_flame_h = std::min(168.0f, std::max(32.0f, rem_h - 32.0f));
        const float flame_h = std::min(rem_h, std::clamp(rem_h * 0.45f, std::min(44.0f, rem_h), max_flame_h));
        if (flame_h >= 24.0f) {
            ui_.add_rect_filled(ix, y, iw, flame_h, pack_rgba(11, 14, 21, 238));
            ui_.add_rect_border(ix, y, iw, flame_h, 1.0f, pack_rgba(52, 66, 88, 255));

            if (!flat.empty() && max_us > min_us) {
                const double inv_span = 1.0 / (max_us - min_us);
                const float lane_h = 18.0f;
                const uint32_t max_lanes = static_cast<uint32_t>(std::max(1.0f, std::floor((flame_h - 4.0f) / lane_h)));
                for (const FlatSpan& fs : flat) {
                    if (fs.visual_depth >= max_lanes) continue;
                    const float x0 = ix + 2.0f + static_cast<float>((fs.node->start_us - min_us) * inv_span) * (iw - 4.0f);
                    const float x1 = ix + 2.0f + static_cast<float>((fs.node->end_us - min_us) * inv_span) * (iw - 4.0f);
                    const float bw = std::max(3.0f, x1 - x0);
                    const float ly = y + 2.0f + static_cast<float>(fs.visual_depth) * lane_h;
                    ui_.add_rect_filled(x0, ly, std::min(bw, (ix + iw - 2.0f) - x0), lane_h - 2.0f,
                                        flame_category_color(fs.node->category));
                    if (bw >= 36.0f) {
                        ui_.add_text(x0 + 3.0f, ly + 4.0f, fit_overlay_label(fs.node->name, bw - 6.0f),
                                     pack_rgba(250, 252, 255, 255), 1.0f);
                    }
                }
            } else {
                ui_.add_text(ix + 8.0f, y + 8.0f, fit_overlay_label("(No CPU flame spans captured yet)", iw - 16.0f),
                             pack_rgba(155, 170, 190, 255), 1.0f);
            }
            y += flame_h + 6.0f;
        }

        if (y + 14.0f <= bottom_y) {
            ui_.add_text(ix, y, fit_overlay_label("Top Spans (Depth | Name | Inc / Self ms)", iw),
                         pack_rgba(145, 220, 255, 255), 1.0f);
            y += 14.0f;
            std::sort(flat.begin(), flat.end(), [](const FlatSpan& a, const FlatSpan& b) {
                return a.node->inclusive_ms > b.node->inclusive_ms;
            });
            for (size_t i = 0u; i < flat.size() && (y + 13.0f) <= bottom_y; ++i) {
                const auto* n = flat[i].node;
                const std::string row = std::format("D{} {:<18.18s} {:5.2f}/{:5.2f}ms T{}",
                                                    flat[i].visual_depth, n->name,
                                                    n->inclusive_ms, n->self_ms, n->tid);
                ui_.add_text(ix + 2.0f, y, fit_overlay_label(row, iw - 4.0f), pack_rgba(210, 226, 244, 255), 1.0f);
                y += 13.0f;
            }
        }
    } else {
        // Tab 2: RenderGraph Resource Lifetimes & Aliasing Gantt
        const std::string alias_hdr = std::format(
            "Transient Alias: {} -> {} (Saved {})",
            format_bytes_short(cap.total_unaliased_bytes),
            format_bytes_short(cap.total_aliased_bytes),
            format_bytes_short(cap.alias_savings_bytes));
        ui_.add_text(ix, y, fit_overlay_label(alias_hdr, iw), pack_rgba(145, 245, 188, 255), 1.0f);
        y += 15.0f;

        const uint32_t total_exec = std::max<uint32_t>(1u, static_cast<uint32_t>(cap.passes.size()));
        const float name_col_w = std::min(156.0f, iw * 0.45f);
        const float gantt_x = ix + name_col_w + 4.0f;
        const float gantt_w = std::max(40.0f, iw - name_col_w - 4.0f);

        for (size_t i = 0u; i < cap.resources.size() && (y + 15.0f) <= bottom_y; ++i) {
            const core::FrameDebugResource& r = cap.resources[i];
            if (!r.alive) continue;
            const std::string lbl = std::format("{:<12.12s} {}", r.name, format_bytes_short(r.size_bytes));
            ui_.add_text(ix, y + 3.0f, fit_overlay_label(lbl, name_col_w),
                         r.transient ? pack_rgba(185, 230, 255, 255) : pack_rgba(220, 210, 170, 255), 1.0f);

            ui_.add_rect_filled(gantt_x, y + 2.0f, gantt_w, 11.0f, pack_rgba(14, 18, 26, 230));
            const float f0 = static_cast<float>(std::min(r.first_pass, total_exec)) / static_cast<float>(total_exec);
            const float f1 = static_cast<float>(std::min(r.last_pass + 1u, total_exec)) / static_cast<float>(total_exec);
            const float bx0 = gantt_x + f0 * gantt_w;
            const float bw = std::max(4.0f, (f1 - f0) * gantt_w);
            const uint32_t col = r.transient ? pack_rgba(52, 165, 218, 225) : pack_rgba(185, 145, 65, 225);
            ui_.add_rect_filled(bx0, y + 3.0f, std::min(bw, (gantt_x + gantt_w) - bx0), 9.0f, col);
            y += 15.0f;
        }
    }

    ui_.end_panel();
}

void EditorApp::build_memory_visualizer_ui() {
    if (!memory_visualizer_visible_) {
        return;
    }

    const UiRect vp = viewport_rect();
    const bool strip_vis = debug_toolbar_visible_ ||
                           debug_view_mode_ != DebugViewMode::Lit ||
                           debug_overlay_flags_ != DebugOverlayFlags::None ||
                           scheduler_dag_visible_ ||
                           entity_watch_visible_;
    const FrameMemPanelRects rects = compute_frame_mem_panel_rects(
        vp, strip_vis, frame_debugger_visible_, memory_visualizer_visible_);
    const float px = rects.memory.x;
    const float py = rects.memory.y;
    const float pw = rects.memory.w;
    const float ph = rects.memory.h;

    ui_.begin_panel(fit_overlay_label("Memory (CPU / GPU / Residency)", pw - 16.0f),
                    px, py, pw, ph, pack_rgba(16, 21, 29, 244));

    const float ix = px + 8.0f;
    const float iw = pw - 16.0f;
    const float bottom_y = py + ph - 8.0f;
    float y = py + 28.0f;

    // Action Row (adaptive widths for narrow viewports like 960x600)
    const bool compact_mem_bar = (iw < 224.0f);
    const float mbgap = compact_mem_bar ? 3.0f : 4.0f;
    const float w_ref = compact_mem_bar ? 34.0f : 64.0f;
    const float w_base = compact_mem_bar ? 42.0f : 72.0f;
    const float w_diff = compact_mem_bar ? 38.0f : 44.0f;
    float bx = ix;
    if (ui_.button("mem_refresh", compact_mem_bar ? "Ref" : "Refresh", bx, y, w_ref, 22.0f, false)) {
        refresh_memory_snapshot();
    }
    bx += w_ref + mbgap;
    if (ui_.button("mem_base", compact_mem_bar ? "Base" : "Set Base", bx, y, w_base, 22.0f, memory_baseline_snapshot_.has_value())) {
        capture_memory_baseline();
    }
    bx += w_base + mbgap;
    if (ui_.button("mem_diff", "Diff", bx, y, w_diff, 22.0f, memory_diff_mode_)) {
        memory_diff_mode_ = !memory_diff_mode_;
        if (memory_diff_mode_ && !memory_baseline_snapshot_.has_value()) {
            capture_memory_baseline();
        }
    }
    if (ui_.button("mem_close", "X", px + pw - 28.0f, y, 20.0f, 22.0f, false)) {
        set_memory_visualizer_visible(false);
    }
    y += 26.0f;

    const core::MemoryDebugSnapshot& snap = last_memory_snapshot_;
    const std::string sum = std::format(
        "CPU {} | RSS {}/{} | VRAM {}",
        format_bytes_short(snap.cpu_total_live_bytes),
        format_bytes_short(snap.process.rss_bytes),
        format_bytes_short(snap.process.hwm_bytes),
        format_bytes_short(snap.gpu_tracked_used_bytes));
    if (y + 14.0f <= bottom_y) {
        ui_.add_text(ix, y, fit_overlay_label(sum, iw), pack_rgba(165, 242, 198, 255), 1.0f);
        y += 16.0f;
    }

    if (memory_diff_mode_) {
        if (!memory_baseline_snapshot_.has_value()) {
            if (y + 16.0f <= bottom_y) {
                ui_.add_text(ix, y + 4.0f, fit_overlay_label("Click [Set Base] to record baseline.", iw),
                             pack_rgba(175, 195, 220, 255), 1.0f);
            }
            ui_.end_panel();
            return;
        }
        const core::MemoryDiffReport diff = last_memory_diff();
        const std::string dhdr = std::format(
            "Base F#{}->F#{} | dCPU {} dVRAM {} dRSS {}",
            static_cast<unsigned long long>(diff.before_frame),
            static_cast<unsigned long long>(diff.after_frame),
            format_delta_bytes_short(diff.cpu_total_delta_bytes),
            format_delta_bytes_short(diff.gpu_used_delta_bytes),
            format_delta_bytes_short(diff.process_rss_delta_bytes));
        if (y + 14.0f <= bottom_y) {
            ui_.add_text(ix, y, fit_overlay_label(dhdr, iw), pack_rgba(245, 222, 130, 255), 1.0f);
            y += 15.0f;
        }

        const std::string leak_line = diff.suspected_leaks.empty()
            ? std::string("Status: 0 growing tags (clean)")
            : std::format("Growing ({}): {}", diff.suspected_leaks.size(), diff.suspected_leaks.front());
        if (y + 14.0f <= bottom_y) {
            ui_.add_text(ix, y, fit_overlay_label(leak_line, iw),
                         diff.suspected_leaks.empty() ? pack_rgba(120, 235, 155, 255) : pack_rgba(245, 120, 105, 255),
                         1.0f);
            y += 16.0f;
        }

        const float rem_diff = std::max(0.0f, bottom_y - y);
        const float gpu_diff_reserve = (!diff.gpu_category_deltas.empty() && rem_diff >= 68.0f)
            ? std::min(90.0f, rem_diff * 0.42f) : 0.0f;
        const float cpu_diff_limit = bottom_y - gpu_diff_reserve;

        if (y + 14.0f <= cpu_diff_limit) {
            ui_.add_text(ix, y, fit_overlay_label("CPU Tag Deltas (Before -> After | Delta)", iw),
                         pack_rgba(145, 215, 255, 255), 1.0f);
            y += 14.0f;
            for (const core::MemoryTagDelta& d : diff.cpu_tag_deltas) {
                if (y + 13.0f > cpu_diff_limit) break;
                const std::string row = std::format("{:<10.10s} {:>6s}->{:<6s} {:>8s}",
                                                    d.name, format_bytes_short(d.before_bytes),
                                                    format_bytes_short(d.after_bytes),
                                                    format_delta_bytes_short(d.delta_bytes));
                const uint32_t col = (d.delta_bytes > 0)
                    ? pack_rgba(245, 135, 115, 255)
                    : ((d.delta_bytes < 0) ? pack_rgba(130, 235, 165, 255) : pack_rgba(185, 200, 220, 255));
                ui_.add_text(ix + 2.0f, y, fit_overlay_label(row, iw - 4.0f), col, 1.0f);
                y += 13.0f;
            }
            y += 4.0f;
        }

        if (y + 26.0f <= bottom_y) {
            ui_.add_text(ix, y, fit_overlay_label("GPU Category Deltas", iw),
                         pack_rgba(145, 215, 255, 255), 1.0f);
            y += 14.0f;
            for (const core::MemoryTagDelta& d : diff.gpu_category_deltas) {
                if (y + 13.0f > bottom_y) break;
                const std::string row = std::format("{:<12.12s} {:>6s}->{:<6s} {:>8s}",
                                                    d.name, format_bytes_short(d.before_bytes),
                                                    format_bytes_short(d.after_bytes),
                                                    format_delta_bytes_short(d.delta_bytes));
                const uint32_t col = (d.delta_bytes > 0)
                    ? pack_rgba(245, 135, 115, 255)
                    : ((d.delta_bytes < 0) ? pack_rgba(130, 235, 165, 255) : pack_rgba(185, 200, 220, 255));
                ui_.add_text(ix + 2.0f, y, fit_overlay_label(row, iw - 4.0f), col, 1.0f);
                y += 13.0f;
            }
        }
        ui_.end_panel();
        return;
    }

    // Overview Mode: adaptive row budgets so short/narrow viewports NEVER render blank sections or clipped lines
    const float avail_ov = std::max(0.0f, bottom_y - y);
    const size_t max_cpu_rows = (avail_ov >= 360.0f) ? 6u : ((avail_ov >= 240.0f) ? 4u : 2u);
    const size_t max_cat_rows = (avail_ov >= 360.0f) ? 4u : ((avail_ov >= 240.0f) ? 3u : 2u);
    const size_t max_slab_rows = (avail_ov >= 360.0f) ? 4u : ((avail_ov >= 240.0f) ? 3u : 2u);

    // 1) CPU Subsystems Breakdown Bars
    if (y + 14.0f <= bottom_y) {
        ui_.add_text(ix, y, fit_overlay_label("CPU Subsystems (MemoryTracker)", iw),
                     pack_rgba(245, 220, 125, 255), 1.0f);
        y += 14.0f;

        std::vector<core::CpuMemoryTagEntry> active_cpu = snap.cpu_tags;
        std::sort(active_cpu.begin(), active_cpu.end(), [](const auto& a, const auto& b) {
            if (a.current_bytes != b.current_bytes) return a.current_bytes > b.current_bytes;
            return a.peak_bytes > b.peak_bytes;
        });
        const uint64_t cpu_denom = std::max<uint64_t>(1ULL, snap.cpu_total_live_bytes);
        size_t cpu_rows = 0u;
        for (const auto& t : active_cpu) {
            if (cpu_rows >= max_cpu_rows || y + 14.0f > bottom_y) break;
            if (t.current_bytes == 0ULL && t.peak_bytes == 0ULL) continue;
            const float frac = std::clamp(static_cast<float>(t.current_bytes) / static_cast<float>(cpu_denom), 0.02f, 1.0f);
            ui_.add_rect_filled(ix, y, iw, 12.0f, pack_rgba(12, 16, 24, 230));
            ui_.add_rect_filled(ix, y, iw * frac, 12.0f, pack_rgba(52, 148, 118, 155));
            const std::string row = (iw < 240.0f)
                ? std::format("{:<8.8s} {:>6s} {:>3}%",
                              t.name, format_bytes_short(t.current_bytes),
                              static_cast<unsigned int>((t.current_bytes * 100ULL) / cpu_denom))
                : std::format("{:<9.9s} {:>7s} (pk {:>6s}) {:>3}%",
                              t.name, format_bytes_short(t.current_bytes),
                              format_bytes_short(t.peak_bytes),
                              static_cast<unsigned int>((t.current_bytes * 100ULL) / cpu_denom));
            ui_.add_text(ix + 3.0f, y + 2.0f, fit_overlay_label(row, iw - 6.0f), pack_rgba(220, 240, 235, 255), 1.0f);
            y += 14.0f;
            ++cpu_rows;
        }
        y += 5.0f;
    }

    // 2) GPU VRAM Categories & Slab Utilization / Fragmentation Bars
    if (y + 14.0f <= bottom_y) {
        const std::string gpu_hdr = std::format(
            "GPU VRAM ({} / {} | Frag {:.1f}%)",
            format_bytes_short(snap.gpu_tracked_used_bytes),
            format_bytes_short(snap.gpu_driver_budget_bytes > 0ULL
                                   ? snap.gpu_driver_budget_bytes
                                   : snap.gpu_tracked_allocated_bytes),
            snap.gpu_overall_fragmentation_pct);
        ui_.add_text(ix, y, fit_overlay_label(gpu_hdr, iw), pack_rgba(125, 222, 255, 255), 1.0f);
        y += 14.0f;

        const uint64_t gpu_denom = std::max<uint64_t>(1ULL, snap.gpu_tracked_used_bytes);
        size_t cat_rows = 0u;
        for (const auto& c : snap.gpu_categories) {
            if (cat_rows >= max_cat_rows || y + 14.0f > bottom_y) break;
            const float frac = std::clamp(static_cast<float>(c.current_bytes) / static_cast<float>(gpu_denom), 0.02f, 1.0f);
            ui_.add_rect_filled(ix, y, iw, 12.0f, pack_rgba(12, 16, 24, 230));
            ui_.add_rect_filled(ix, y, iw * frac, 12.0f, pack_rgba(52, 125, 205, 160));
            const std::string row = (iw < 240.0f)
                ? std::format("{:<10.10s} {:>6s} ({})",
                              c.name, format_bytes_short(c.current_bytes),
                              static_cast<unsigned long long>(c.allocation_count))
                : std::format("{:<12.12s} {:>7s} ({} allocs)",
                              c.name, format_bytes_short(c.current_bytes),
                              static_cast<unsigned long long>(c.allocation_count));
            ui_.add_text(ix + 3.0f, y + 2.0f, fit_overlay_label(row, iw - 6.0f), pack_rgba(215, 236, 255, 255), 1.0f);
            y += 14.0f;
            ++cat_rows;
        }

        size_t slab_rows = 0u;
        for (const auto& s : snap.gpu_slabs) {
            if (slab_rows >= max_slab_rows || y + 14.0f > bottom_y) break;
            const float frac = std::clamp(static_cast<float>(s.utilization_pct * 0.01), 0.02f, 1.0f);
            ui_.add_rect_filled(ix, y, iw, 12.0f, pack_rgba(14, 17, 25, 230));
            const uint32_t scol = s.fragmentation_pct > 25.0
                ? pack_rgba(215, 145, 52, 165)
                : pack_rgba(78, 118, 195, 160);
            ui_.add_rect_filled(ix, y, iw * frac, 12.0f, scol);
            const std::string row = (iw < 240.0f)
                ? std::format("S#{} {}/{} {:.0f}% f:{:.0f}%",
                              s.slab_index,
                              s.host_visible ? "HST" : "DEV",
                              s.optimal_image ? "IMG" : "BUF",
                              s.utilization_pct,
                              s.fragmentation_pct)
                : std::format("S#{} {}/{} {}/{} {:.0f}% f:{:.0f}%",
                              s.slab_index,
                              s.host_visible ? "HST" : "DEV",
                              s.optimal_image ? "IMG" : "BUF",
                              format_bytes_short(s.used_bytes),
                              format_bytes_short(s.capacity_bytes),
                              s.utilization_pct,
                              s.fragmentation_pct);
            ui_.add_text(ix + 3.0f, y + 2.0f, fit_overlay_label(row, iw - 6.0f), pack_rgba(205, 224, 245, 255), 1.0f);
            y += 14.0f;
            ++slab_rows;
        }
        y += 5.0f;
    }

    // 3) Asset Residency Budgets & Top Resident Assets
    const auto& r = snap.residency;
    if (y + 26.0f <= bottom_y) {
        const std::string rhdr = std::format(
            "Residency: {}({}p) C:{}/{} G:{}/{}",
            r.resident_count, r.pinned_count,
            format_bytes_short(r.cpu_used_bytes),
            r.cpu_hard_budget_bytes > 0ULL ? format_bytes_short(r.cpu_hard_budget_bytes) : std::string("inf"),
            format_bytes_short(r.gpu_used_bytes),
            r.gpu_hard_budget_bytes > 0ULL ? format_bytes_short(r.gpu_hard_budget_bytes) : std::string("inf"));
        ui_.add_text(ix, y, fit_overlay_label(rhdr, iw), pack_rgba(165, 232, 245, 255), 1.0f);
        y += 14.0f;

        for (size_t i = 0u; i < r.top_assets.size() && (y + 13.0f) <= bottom_y; ++i) {
            const auto& a = r.top_assets[i];
            std::string short_uri;
            if (a.uri.empty()) {
                short_uri = std::format("#{:x}", static_cast<unsigned long long>(a.asset_id));
            } else if (a.uri.starts_with("proc://") || a.uri.starts_with("asset://") || a.uri.starts_with("tex://")) {
                short_uri = a.uri;
            } else {
                const std::string fn = std::filesystem::path(a.uri).filename().string();
                short_uri = fn.empty() ? a.uri : fn;
            }
            const std::string row = (iw < 240.0f)
                ? std::format("{:<12.12s} C:{:<5s} G:{}",
                              short_uri,
                              format_bytes_short(a.cpu_bytes),
                              format_bytes_short(a.gpu_bytes))
                : std::format("{:<4.4s} {:<16.16s} C:{:<6s} G:{}",
                              a.kind, short_uri,
                              format_bytes_short(a.cpu_bytes),
                              format_bytes_short(a.gpu_bytes));
            ui_.add_text(ix + 2.0f, y, fit_overlay_label(row, iw - 4.0f), pack_rgba(188, 212, 232, 255), 1.0f);
            y += 13.0f;
        }
        if (r.top_assets.empty() && (y + 13.0f) <= bottom_y) {
            ui_.add_text(ix + 2.0f, y, fit_overlay_label("(No tracked streaming assets yet)", iw - 4.0f),
                         pack_rgba(145, 160, 180, 255), 1.0f);
        }
    }

    ui_.end_panel();
}

void EditorApp::build_conflict_banner_ui() {
    if (!has_sync_conflict() || is_in_play_mode()) {
        return;
    }
    const SyncConflictState& cs = sync_.conflict_state();
    const UiRect vp = viewport_rect();
    const float bx = vp.x + 8.0f;
    const float by = vp.y + 8.0f;
    const float bw = std::max(340.0f, vp.w - 16.0f);
    const float bh = 52.0f;

    ui_.register_blocker_rect(bx, by, bw, bh);
    ui_.add_rect_filled(bx, by, bw, bh, pack_rgba(148, 38, 22, 242));
    ui_.add_rect_border(bx, by, bw, bh, 2.0f, pack_rgba(255, 196, 64, 255));

    const size_t n = cs.conflicts.size();
    std::string title;
    if (n == 0u) {
        title = "DISK CHANGED (clean merge available) - Local edits preserved";
    } else {
        const std::string detail = std::format(" [{}.{}]", cs.conflicts[0].entity_name, cs.conflicts[0].field);
        title = std::format(
            "SYNC CONFLICT ({} field{}){} - Local edits preserved",
            n,
            n == 1u ? "" : "s",
            detail);
    }
    ui_.add_text(bx + 10.0f, by + 7.0f, title, pack_rgba(255, 240, 210, 255), 1.0f);

    float btn_x = bx + 10.0f;
    const float btn_y = by + 24.0f;
    if (ui_.button("cb_keep_local", "Keep Local", btn_x, btn_y, 92.0f, 22.0f, true)) {
        (void)resolve_conflict(ConflictResolution::KeepLocal);
    }
    btn_x += 98.0f;
    if (ui_.button("cb_accept_disk", "Accept Disk", btn_x, btn_y, 98.0f, 22.0f, false)) {
        (void)resolve_conflict(ConflictResolution::AcceptDisk);
    }
    btn_x += 104.0f;
    if (ui_.button("cb_apply_merged", "Apply Merged", btn_x, btn_y, 108.0f, 22.0f, false)) {
        (void)resolve_conflict(ConflictResolution::ApplyMerged);
    }
}

void EditorApp::build_recovery_banner_ui() {
    if (!has_pending_recovery() || is_in_play_mode()) {
        return;
    }
    const RecoveryStatus st = recovery_status();
    const UiRect vp = viewport_rect();
    const float bx = vp.x + 8.0f;
    const float by = vp.y + 8.0f + (has_sync_conflict() ? 60.0f : 0.0f);
    const float max_w = std::max(280.0f, vp.w - 16.0f);
    const float bw = std::min(max_w, 600.0f);
    const float bh = 74.0f;

    ui_.register_blocker_rect(bx, by, bw, bh);
    const uint32_t bg = st.external_revision_changed
        ? pack_rgba(92, 42, 22, 244)
        : pack_rgba(24, 48, 82, 244);
    const uint32_t border = st.external_revision_changed
        ? pack_rgba(255, 138, 64, 255)
        : pack_rgba(255, 196, 68, 255);
    ui_.add_rect_filled(bx, by, bw, bh, bg);
    ui_.add_rect_border(bx, by, bw, bh, 2.0f, border);

    auto clip_text = [&](std::string s) {
        const size_t max_chars = static_cast<size_t>(std::max(12.0f, std::floor((bw - 20.0f) / 8.0f)));
        if (s.size() > max_chars) {
            s = (max_chars > 2u) ? (s.substr(0u, max_chars - 2u) + "..") : s.substr(0u, max_chars);
        }
        return s;
    };

    std::string title;
    if (st.unclean_shutdown) {
        title = st.external_revision_changed
            ? std::format("CRASH RECOVERY [DISK CHANGED] Undo:{} Redo:{}", st.undo_depth, st.redo_depth)
            : std::format("CRASH RECOVERY AVAILABLE (Undo:{} Redo:{})", st.undo_depth, st.redo_depth);
    } else {
        title = "UNSAVED AUTOSAVE RECOVERY AVAILABLE";
    }
    ui_.add_text(bx + 10.0f, by + 7.0f, clip_text(std::move(title)), pack_rgba(255, 242, 210, 255), 1.0f);

    std::string detail;
    if (st.truncated_tail_detected) {
        detail = std::format("WAL seq={} (tail truncated {}B) | Canonical untouched",
                             st.wal_last_seq, st.discarded_tail_bytes);
    } else if (st.external_revision_changed) {
        detail = st.merge_clean
            ? std::format("WAL seq={} | 3-way merge clean (0 conflicts)", st.wal_last_seq)
            : std::format("WAL seq={} | 3-way merge has {} conflict(s)",
                          st.wal_last_seq, st.merge_conflicts.size());
    } else if (st.used_autosave_fallback) {
        detail = "Restoring from atomic autosave snapshot | Canonical untouched";
    } else {
        detail = std::format("WAL seq={} ({} rec) | Canonical .stscene untouched",
                             st.wal_last_seq, st.wal_valid_records);
    }
    ui_.add_text(bx + 10.0f, by + 25.0f, clip_text(std::move(detail)), pack_rgba(195, 218, 242, 255), 1.0f);

    float btn_x = bx + 10.0f;
    const float btn_y = by + 44.0f;
    if (st.external_revision_changed) {
        if (ui_.button("rb_merge", "Merge & Recover", btn_x, btn_y, 134.0f, 22.0f, st.merge_clean)) {
            (void)apply_recovery(true, false);
        }
        btn_x += 140.0f;
        if (ui_.button("rb_force", "Force Recover", btn_x, btn_y, 118.0f, 22.0f, false)) {
            (void)apply_recovery(false, true);
        }
        btn_x += 124.0f;
        if (ui_.button("rb_discard", "Discard", btn_x, btn_y, 76.0f, 22.0f, false)) {
            discard_recovery();
        }
    } else {
        if (ui_.button("rb_recover", "Recover Session", btn_x, btn_y, 134.0f, 22.0f, true)) {
            (void)apply_recovery(false, false);
        }
        btn_x += 140.0f;
        if (ui_.button("rb_discard", "Discard", btn_x, btn_y, 82.0f, 22.0f, false)) {
            discard_recovery();
        }
    }
}

void EditorApp::build_ui() {
    STRATUM_PROFILE_CAT("EditorApp::build_ui", "editor");
    ui_.begin_frame(config_.width, config_.height, runtime_.input(), &runtime_.window());
    build_toolbar_ui();
    build_hierarchy_ui();
    build_inspector_ui();
    build_asset_browser_ui();
    build_material_graph_ui();
    build_anim_graph_ui();
    build_timeline_ui();
    build_blueprint_ui();
    build_plugin_panels_ui();
    build_debug_toolbar_ui();
    build_upscaling_panel_ui();
    build_scheduler_dag_ui();
    build_entity_watch_ui();
    build_profiler_overlay_ui();
    build_frame_debugger_ui();
    build_memory_visualizer_ui();
    build_vfx_inspector_ui();
    build_reimport_diff_ui();
    build_conflict_banner_ui();
    build_recovery_banner_ui();

    // Draw translucent marquee box selection rectangle over viewport
    if (marquee_active_) {
        const float rx = std::min(marquee_start_.x, marquee_end_.x);
        const float ry = std::min(marquee_start_.y, marquee_end_.y);
        const float rw = std::abs(marquee_end_.x - marquee_start_.x);
        const float rh = std::abs(marquee_end_.y - marquee_start_.y);
        ui_.add_rect_filled(rx, ry, rw, rh, pack_rgba(70, 145, 240, 55));
        ui_.add_rect_border(rx, ry, rw, rh, 1.5f, pack_rgba(110, 185, 255, 235));
    }

    ui_.end_frame();

    // Clear Inspector merge group once mouse button releases or active widget ends
    if (ui_.active_id() == 0 || !runtime_.input().is_mouse_button_pressed(1)) {
        inspector_active_widget_ = 0;
        inspector_merge_token_ = 0;
        if (!gizmo_.dragging) {
            undo_stack_.end_merge_group();
        }
    }
}

void EditorApp::handle_shortcuts() {
    if (ui_.wants_keyboard()) {
        return;
    }
    const auto& input = runtime_.input();
    const uint8_t mods = input.key_mods();
    const bool ctrl = (mods & platform::KeyMod_Ctrl) != 0;
    const bool shift = (mods & platform::KeyMod_Shift) != 0;

    if (ctrl && input.just_key_pressed(platform::scancode::kZ)) {
        if (shift) {
            (void)redo();
        } else {
            (void)undo();
        }
        return;
    }
    if (ctrl && input.just_key_pressed(platform::scancode::kY)) {
        (void)redo();
        return;
    }
    if (ctrl && input.just_key_pressed(platform::scancode::kD)) {
        (void)duplicate_selected_entities();
        return;
    }
    if (ctrl && input.just_key_pressed(platform::scancode::kC)) {
        copy_selected_entities();
        return;
    }
    if (ctrl && input.just_key_pressed(platform::scancode::kV)) {
        (void)paste_clipboard_entities();
        return;
    }
    if (ctrl && input.just_key_pressed(platform::scancode::kS)) {
        (void)save_scene();
        return;
    }
    if (!ctrl && input.just_key_pressed(platform::scancode::kDelete)) {
        (void)remove_selected_entities(false);
        return;
    }
    if (!ctrl && input.just_key_pressed(platform::scancode::kF3)) {
        set_profiler_overlay_visible(!profiler_overlay_visible_);
        return;
    }
    if (!ctrl && input.just_key_pressed(platform::scancode::kF4)) {
        cycle_debug_view_mode(shift ? -1 : 1);
        debug_toolbar_visible_ = true;
        return;
    }
    if (!ctrl && input.just_key_pressed(platform::scancode::kF5)) {
        set_frame_debugger_visible(!frame_debugger_visible_);
        return;
    }
    if (!ctrl && input.just_key_pressed(platform::scancode::kF6)) {
        set_memory_visualizer_visible(!memory_visualizer_visible_);
    }
}

void EditorApp::handle_viewport_interaction(float dt) {
    auto& input = runtime_.input();
    auto& world = runtime_.world();

    const UiRect vp = viewport_rect();
    const Float2 mpos = input.mouse_position();
    const bool in_vp = vp.contains(mpos.x, mpos.y);
    const bool vp_hovered = in_vp && !ui_.wants_mouse();
    const bool ctrl_held = input.has_mod(platform::KeyMod_Ctrl);

    const Ray ray = viewport_.screen_to_ray(mpos.x, mpos.y, config_.width, config_.height);
    const auto sel_entities = resolve_selected_entities();

    // Active gizmo drag (Edit mode only; coalesced into a single TransformCommand on UndoStack)
    if (gizmo_.dragging) {
        auto push_coalesced_drag_step = [&]() -> bool {
            if (gizmo_drag_before_.empty()) return false;
            std::vector<EntityTransformDelta> deltas;
            deltas.reserve(gizmo_drag_before_.size());
            bool any_changed = false;
            for (const GizmoDragSnapshot& snap : gizmo_drag_before_) {
                if (!world.is_alive(snap.entity)) continue;
                scene::SceneEntity tmp{};
                LiveSceneSync::sync_ecs_transform_to_doc(world, snap.entity, tmp);
                if (tmp.pos != snap.before_pos || tmp.rot != snap.before_rot || tmp.scale != snap.before_scale) {
                    any_changed = true;
                }
                deltas.push_back(EntityTransformDelta{
                    snap.name,
                    snap.before_pos, snap.before_rot, snap.before_scale,
                    tmp.pos, tmp.rot, tmp.scale
                });
            }
            if ((any_changed || gizmo_drag_pushed_) && !deltas.empty()) {
                EditorCommandContext ctx = make_command_context();
                auto cmd = std::make_unique<TransformCommand>(
                    std::move(deltas), gizmo_drag_merge_token_, "Gizmo Transform");
                const Status push_st = gizmo_drag_tx_.has_value()
                    ? gizmo_drag_tx_->execute_and_push(std::move(cmd), ctx)
                    : undo_stack_.execute_and_push(std::move(cmd), ctx);
                if (push_st) {
                    gizmo_drag_pushed_ = true;
                }
            }
            return any_changed;
        };

        if (input.is_mouse_button_pressed(1)) {
            if (gizmo_.update_drag_multi(ray, world)) {
                (void)push_coalesced_drag_step();
            }
        }
        if (input.just_mouse_button_released(1) || !input.is_mouse_button_pressed(1)) {
            const bool net_changed = push_coalesced_drag_step();
            std::optional<UndoStack::TransactionGuard> drag_tx = std::move(gizmo_drag_tx_);
            gizmo_drag_tx_.reset();
            const LiveSceneSync::StateSnapshot prev_sync =
                gizmo_drag_sync_snapshot_.has_value() ? *gizmo_drag_sync_snapshot_ : sync_.snapshot_state();
            gizmo_drag_sync_snapshot_.reset();
            cancel_active_gizmo_drag();
            if (!net_changed) {
                // Dragged back to exact origin: roll back transaction (restoring redo_stack_ & tokens too).
                if (drag_tx.has_value()) {
                    EditorCommandContext ctx = make_command_context();
                    drag_tx->rollback(&ctx);
                }
            } else {
                if (auto save_st = finalize_authoring_mutation(true); !save_st) {
                    // Roll back gizmo drag on auto-save Conflict or lock timeout
                    // (restoring transforms, undo_stack_, redo_stack_, and full LiveSceneSync state).
                    if (drag_tx.has_value()) {
                        EditorCommandContext ctx = make_command_context();
                        drag_tx->rollback(&ctx);
                    }
                    ensure_editor_camera();
                    sync_.restore_state(prev_sync);
                } else {
                    if (drag_tx.has_value()) {
                        drag_tx->commit();
                    }
                    if (recovery_journal_.is_open() && !config_.auto_save) {
                        if (pending_recovery_plan_.has_value()) {
                            pending_recovery_plan_.reset();
                            cached_recovery_status_.recovery_available = false;
                        }
                        (void)recovery_journal_.record_execute(
                            "Gizmo Transform",
                            gizmo_drag_before_doc_,
                            runtime_.scene_doc(),
                            selected_names_,
                            selected_names_,
                            0u,
                            undo_stack_.undo_count(),
                            undo_stack_.redo_count());
                    }
                }
            }
            gizmo_drag_before_doc_ = {};
        }
    } else if (marquee_pending_ || marquee_active_) {
        marquee_end_ = mpos;
        const float dx = marquee_end_.x - marquee_start_.x;
        const float dy = marquee_end_.y - marquee_start_.y;
        if (!marquee_active_ && (dx * dx + dy * dy) >= 16.0f) {
            marquee_active_ = true;
        }
        if (input.just_mouse_button_released(1) || !input.is_mouse_button_pressed(1)) {
            if (marquee_active_) {
                select_entities_in_rect(marquee_start_.x, marquee_start_.y,
                                        marquee_end_.x, marquee_end_.y,
                                        marquee_additive_);
            } else if (!marquee_additive_) {
                clear_selection();
            }
            marquee_pending_ = false;
            marquee_active_ = false;
            marquee_additive_ = false;
        }
    } else {
        gizmo_.hovered_axis = GizmoAxis::None;
        if (!is_in_play_mode() && vp_hovered && !sel_entities.empty()) {
            Vec3 gpos = Vec3::zero();
            Quat grot = Quat::identity();
            if (gizmo_.compute_selection_gizmo_pose(world, sel_entities, gpos, grot)) {
                const float gscale = gizmo_.compute_scale(gpos, viewport_.camera_position());
                gizmo_.hovered_axis = gizmo_.hit_test(ray, gpos, grot, gscale);
            }
        }

        if (vp_hovered && input.just_mouse_button_pressed(1)) {
            bool started_gizmo = false;
            if (!is_in_play_mode() && !sel_entities.empty()) {
                started_gizmo = gizmo_.begin_drag_multi(
                    ray, world, sel_entities, viewport_.camera_position());
                if (started_gizmo) {
                    gizmo_drag_before_.clear();
                    gizmo_drag_before_.reserve(selected_names_.size());
                    for (const std::string& name : selected_names_) {
                        const scene::SceneEntity* se = find_doc_entity(name);
                        auto it = runtime_.entity_map().entities.find(name);
                        if (se && it != runtime_.entity_map().entities.end() && world.is_alive(it->second)) {
                            gizmo_drag_before_.push_back(GizmoDragSnapshot{
                                name, it->second, se->pos, se->rot, se->scale
                            });
                        }
                    }
                    gizmo_drag_before_doc_ = runtime_.scene_doc();
                    gizmo_drag_sync_snapshot_ = sync_.snapshot_state();
                    gizmo_drag_tx_.emplace(undo_stack_.begin_transaction(nullptr));
                    gizmo_drag_merge_token_ = undo_stack_.begin_merge_group();
                    gizmo_drag_pushed_ = false;
                }
            }
            if (!started_gizmo) {
                const PickResult pick = viewport_.pick_entity(world, ray);
                if (pick.hit) {
                    if (ctrl_held) {
                        toggle_select_entity(pick.entity);
                    } else {
                        select_entity(pick.entity);
                    }
                } else {
                    marquee_pending_ = true;
                    marquee_active_ = false;
                    marquee_additive_ = ctrl_held;
                    marquee_start_ = mpos;
                    marquee_end_ = mpos;
                }
            }
        }
    }

    viewport_.update(input, dt, vp_hovered, ui_.wants_mouse() || gizmo_.dragging || marquee_active_);
}

void EditorApp::set_sim_running(bool running) {
    if (running) {
        (void)enter_play_mode();
    } else {
        (void)stop_play_mode();
    }
}

Result<render::FrameStats> EditorApp::step_frame(float dt) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }

    if (!is_in_play_mode() && config_.poll_disk && !config_.scene_path.empty()) {
        (void)poll_disk_changes();
    }
    if (!is_in_play_mode() && recovery_journal_.is_open() && !config_.auto_save) {
        (void)recovery_journal_.tick_autosave(
            dt,
            runtime_.scene_doc(),
            undo_stack_.undo_count(),
            undo_stack_.redo_count(),
            sync_.is_dirty());
    }

    if (!is_in_play_mode() && timeline_preview_playing_ && runtime_.sequence_player().is_active()) {
        runtime_.sequence_player().step(dt, runtime_.world(), runtime_.entity_map(), false, 1.0f);
        timeline_scrub_time_sec_ = runtime_.sequence_player().time_sec();
        ecs::propagate_transforms(runtime_.world());
        if (!runtime_.sequence_player().is_playing()) {
            timeline_preview_playing_ = false;
            ensure_editor_camera();
            viewport_.sync_to_camera_entity(runtime_.world(), editor_camera_entity_);
        }
    }

    auto rres = runtime_.step_frame(dt);
    if (!rres) {
        return std::unexpected(rres.error());
    }

    if (frame_debug_capture_pending_) {
        frame_debug_capture_pending_ = false;
        (void)capture_debug_frame();
    } else if (!frame_debug_preview_pending_att_.empty()) {
        std::string pending_att = std::move(frame_debug_preview_pending_att_);
        frame_debug_preview_pending_att_.clear();
        (void)select_frame_debug_preview(pending_att);
    }

    if (memory_visualizer_visible_) {
        refresh_memory_snapshot();
    }

    ++frame_count_;
    core::set_crash_breadcrumb_frame(frame_count_);
    core::set_crash_breadcrumb(
        core::CrashBreadcrumbField::LastAction,
        is_in_play_mode() ? std::string_view("editor.play_step") : std::string_view("editor.edit_step"));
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

Status EditorApp::dump_png(const std::filesystem::path& out_path) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    return runtime_.dump_png(out_path);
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
    if (!is_in_play_mode()) {
        const auto sel_entities = resolve_selected_entities();
        Vec3 gpos = Vec3::zero();
        Quat grot = Quat::identity();
        if (!sel_entities.empty() && gizmo_.compute_selection_gizmo_pose(world, sel_entities, gpos, grot)) {
            if (auto st = gizmo_.render(ctx, gpos, grot, viewport_.camera_position(), current_frame_slot_); st) {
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
    // Clean saved shutdown deletes any stale autosave sidecar; dirty unsaved shutdown leaves
    // `.autosave` intact on disk so crash/unsaved recovery can restore it on next launch.
    if (initialized_ && !config_.scene_path.empty() && !sync_.is_dirty() && !pending_recovery_doc_.has_value()) {
        LiveSceneSync::remove_autosave(config_.scene_path);
    }
    // Clean shutdown removes session.sentinel cleanly unless an unresolved prior crash is still pending.
    recovery_journal_.close(pending_recovery_plan_.has_value());
    pending_recovery_plan_.reset();
    cached_recovery_status_ = RecoveryStatus{};

    if (runtime_.renderer().is_initialized() && runtime_.renderer().context().is_initialized() &&
        runtime_.renderer().context().vk().device_wait_idle) {
        runtime_.renderer().context().vk().device_wait_idle(runtime_.renderer().context().device());
    }

    // Destroy GPU resources owned by gizmo & UI BEFORE EngineRuntime destroys VkDevice
    debug_draw_batch_.release_memory();
    watched_entity_names_.clear();
    debug_navmesh_ = nullptr;
    debug_view_mode_ = DebugViewMode::Lit;
    debug_overlay_flags_ = DebugOverlayFlags::None;
    debug_toolbar_visible_ = false;
    scheduler_dag_visible_ = false;
    entity_watch_visible_ = false;
    scheduler_dag_scroll_y_ = 0.0f;
    entity_watch_scroll_y_ = 0.0f;
    if (runtime_.renderer().is_initialized()) {
        runtime_.renderer().clear_debug_lines();
        runtime_.renderer().set_debug_view_mode(DebugViewMode::Lit);
    }
    gizmo_.shutdown();
    ui_.shutdown();
    if (runtime_.renderer().is_initialized()) {
        runtime_.renderer().set_overlay_callback(nullptr, nullptr);
    }

    stop_play_replay();
    play_replay_recorder_.clear();
    play_replay_player_.clear();
    play_replay_path_.clear();

    runtime_.assets().set_asset_database(nullptr);
    runtime_.shutdown();
    asset_db_.clear();
    sync_.reset();
    if (crash_reporter_owned_) {
        core::shutdown_crash_reporter();
        crash_reporter_owned_ = false;
    }
    last_diagnostic_snapshot_path_.clear();

    cancel_active_gizmo_drag();
    undo_stack_.clear();
    undo_stack_.set_locked(false);
    clipboard_.clear();
    play_snapshot_ = PlayModeSnapshot{};
    play_state_ = EditorPlayState::Edit;
    pending_recovery_doc_.reset();

    play_snapshot_.terrain_snapshots.clear();
    undo_stack_.clear();
    collapsed_nodes_.clear();
    selected_entity_ = ecs::Entity::null();
    selected_entity_name_.clear();
    selected_names_.clear();
    selected_set_.clear();
    editor_camera_entity_ = ecs::Entity::null();
    new_entity_name_ = "Entity";
    status_message_ = "Ready";
    dragged_entity_name_.clear();
    hierarchy_drag_start_y_ = 0.0f;
    hierarchy_dragging_ = false;
    marquee_pending_ = false;
    marquee_active_ = false;
    marquee_additive_ = false;
    gizmo_drag_before_.clear();
    gizmo_drag_merge_token_ = 0;
    gizmo_drag_pushed_ = false;
    inspector_active_widget_ = 0;
    inspector_merge_token_ = 0;
    asset_root_dir_.clear();
    asset_filter_.reset();
    asset_search_query_.clear();
    selected_asset_uuid_ = {};
    asset_reimport_compression_ = assets::TextureCompression::None;
    asset_reimport_srgb_ = true;
    asset_browser_scroll_y_ = 0.0f;
    hierarchy_scroll_y_ = 0.0f;
    inspector_scroll_y_ = 0.0f;
    frame_count_ = 0;
    current_frame_slot_ = 0;
    plugin_panels_drawn_count_ = 0ULL;
    if (profiler_owned_enable_) {
        core::Profiler::set_enabled(false);
        profiler_owned_enable_ = false;
    }
    if (profiler_used_by_editor_ && !core::Profiler::is_enabled()) {
        core::Profiler::clear();
    }
    profiler_used_by_editor_ = false;
    profiler_overlay_visible_ = false;
    upscaling_panel_visible_ = false;
    last_profiler_trace_path_.clear();
    frame_debugger_visible_ = false;
    frame_debug_capture_pending_ = false;
    has_frame_capture_ = false;
    frame_debugger_tab_ = 0u;
    frame_debugger_selected_pass_ = 0u;
    frame_debug_preview_attachment_ = "HDR";
    frame_debug_preview_pending_att_.clear();
    last_frame_capture_ = core::FrameDebugCapture{};
    memory_visualizer_visible_ = false;
    memory_diff_mode_ = false;
    last_memory_snapshot_ = core::MemoryDebugSnapshot{};
    memory_baseline_snapshot_.reset();
    material_editor_visible_ = false;
    material_graph_loaded_ = false;
    material_graph_ = scene::MaterialGraph{};
    material_graph_path_.clear();
    material_preview_entity_.clear();
    active_material_graph_id_ = 0u;
    material_graph_canvas_.reset_view();
    material_drag_merge_token_ = 0u;
    material_palette_category_ = 0u;
    material_solo_node_id_ = 0u;
    material_solo_false_color_ = false;
    material_shader_debug_visible_ = false;
    material_shader_debug_tab_ = 0u;
    last_material_used_fallback_ = false;
    last_compiled_material_ = scene::CompiledMaterialGraph{};
    last_material_diagnostics_.clear();
    last_material_complexity_ = rhi::ShaderComplexityStats{};
    last_material_disasm_.clear();
    material_live_param_overrides_.clear();
    anim_graph_editor_visible_ = false;
    anim_graph_loaded_ = false;
    anim_graph_ = animation::AnimGraph{};
    anim_graph_path_.clear();
    anim_preview_entity_.clear();
    active_anim_graph_id_ = 0u;
    anim_scrub_time_sec_ = 0.0f;
    anim_graph_canvas_.reset_view();
    anim_drag_merge_token_ = 0u;
    timeline_editor_visible_ = false;
    timeline_loaded_ = false;
    timeline_preview_playing_ = false;
    timeline_sequence_ = scene::SequenceDocument{};
    timeline_path_.clear();
    timeline_scrub_time_sec_ = 0.0f;
    timeline_state_ = TimelineEditorState{};
    blueprint_editor_visible_ = false;
    blueprint_graph_loaded_ = false;
    blueprint_graph_ = scripting::BlueprintGraph{};
    blueprint_path_.clear();
    blueprint_preview_entity_.clear();
    active_blueprint_script_id_ = 0u;
    blueprint_graph_canvas_.reset_view();
    blueprint_drag_merge_token_ = 0u;
    blueprint_debugger_.clear();
    initialized_ = false;
}

void EditorApp::set_material_editor_visible(bool visible) noexcept {
    material_editor_visible_ = visible;
    if (visible && !material_graph_loaded_) {
        (void)open_material_graph_from_selected();
    }
}

Status EditorApp::compile_and_preview_material_graph(const scene::MaterialGraph& graph) {
    scene::MaterialCompileOptions opts{};
    opts.bindless_textures = !runtime_.renderer().is_initialized() || runtime_.renderer().bindless_textures_active();
    opts.nextgen_outputs = true;
    opts.debug_preview_node_id = material_solo_node_id_;
    opts.debug_preview_false_color = material_solo_false_color_;

    // Validate solo node id still exists (e.g. after node deletion/undo)
    if (opts.debug_preview_node_id != 0u) {
        bool found_solo = false;
        for (const scene::MaterialNode& n : graph.nodes) {
            if (n.id == opts.debug_preview_node_id) {
                found_solo = true;
                break;
            }
        }
        if (!found_solo) {
            material_solo_node_id_ = 0u;
            opts.debug_preview_node_id = 0u;
        }
    }

    const uint64_t fallback_id = (active_material_graph_id_ != 0u)
        ? active_material_graph_id_
        : (scene::compute_material_graph_hash(graph) | 1ULL);

    auto live_res = runtime_.compile_and_register_material_graph_detailed(
        graph,
        opts,
        material_graph_path_.empty() ? "editor_live.stmat" : material_graph_path_.filename().string(),
        true,
        fallback_id);

    last_material_diagnostics_ = live_res.diagnostics;
    last_material_complexity_ = live_res.complexity;
    last_material_used_fallback_ = live_res.used_fallback;
    if (!live_res.compiled.glsl_fragment_source.empty()) {
        last_compiled_material_ = live_res.compiled;
    }
    if (!live_res.spv_words.empty()) {
        if (auto dis = rhi::disassemble_spirv(live_res.spv_words, false); dis) {
            last_material_disasm_ = std::move(*dis);
        } else {
            last_material_disasm_.clear();
        }
    } else {
        last_material_disasm_.clear();
    }

    // Bind live compiled custom material pipeline (or safe error fallback!) onto preview entity
    std::string target_name = material_preview_entity_;
    if (target_name.empty()) {
        target_name = selected_entity_name_;
    }

    if (!live_res.ok) {
        if (live_res.used_fallback && !target_name.empty()) {
            auto it = runtime_.entity_map().entities.find(target_name);
            if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
                ecs::MaterialComponent mc{};
                if (const auto* old = runtime_.world().get<ecs::MaterialComponent>(it->second)) {
                    mc = *old;
                }
                mc.custom_material_id = live_res.material_id;
                runtime_.world().add_component(it->second, mc);
                active_material_graph_id_ = live_res.material_id;
            }
        }
        status_message_ = (live_res.used_fallback ? "Material fallback active: " : "Material compile failed: ") +
                          live_res.error.message;
        return std::unexpected(live_res.error);
    }

    active_material_graph_id_ = live_res.material_id;

    if (!target_name.empty()) {
        auto it = runtime_.entity_map().entities.find(target_name);
        if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
            const ecs::Entity ent = it->second;
            const scene::SceneMaterial& bm = live_res.compiled.baked_material;
            ecs::MaterialComponent mc{};
            if (const auto* old = runtime_.world().get<ecs::MaterialComponent>(ent)) {
                mc = *old;
            }
            mc.base_color = bm.albedo;
            mc.metallic = bm.metallic;
            mc.roughness = bm.roughness;
            mc.emissive = bm.emissive;
            mc.clearcoat = bm.clearcoat;
            mc.clearcoat_roughness = bm.clearcoat_roughness;
            mc.sheen = bm.sheen;
            mc.sheen_color = bm.sheen_color;
            mc.subsurface = bm.subsurface;
            mc.subsurface_color = bm.subsurface_color;
            mc.alpha_mode = bm.alpha_mode;
            mc.alpha_cutoff = bm.alpha_cutoff;
            mc.custom_material_id = live_res.material_id;
            mc.param_overrides = material_live_param_overrides_;

            const std::filesystem::path mat_base = material_graph_path_.empty()
                ? scene_base_dir()
                : material_graph_path_.parent_path();
            auto bind_tex = [&](const std::string& uri, bool srgb, uint64_t& dst_id) {
                if (uri.empty()) {
                    dst_id = 0u;
                    return;
                }
                if (auto tid = runtime_.assets().load_texture(uri, mat_base, srgb)) {
                    dst_id = *tid;
                } else {
                    dst_id = 0u;
                }
            };
            bind_tex(bm.albedo_tex, live_res.compiled.texture_slot_srgb[0], mc.albedo_tex_id);
            bind_tex(bm.normal_tex, live_res.compiled.texture_slot_srgb[1], mc.normal_tex_id);
            bind_tex(bm.orm_tex, live_res.compiled.texture_slot_srgb[2], mc.orm_tex_id);
            bind_tex(bm.emissive_tex, live_res.compiled.texture_slot_srgb[3], mc.emissive_tex_id);
            runtime_.world().add_component(ent, mc);
        }
    }
    return {};
}

Status EditorApp::set_material_solo_node(uint32_t node_id, bool false_color) {
    if (!initialized_ || !material_graph_loaded_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No active material graph loaded"));
    }
    if (node_id != 0u) {
        bool exists = false;
        for (const scene::MaterialNode& n : material_graph_.nodes) {
            if (n.id == node_id) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            return std::unexpected(make_error(ErrorCode::NotFound, "Solo preview node id not found"));
        }
    }
    material_solo_node_id_ = node_id;
    material_solo_false_color_ = false_color;
    return compile_and_preview_material_graph(material_graph_);
}

Status EditorApp::set_material_param_override(std::string_view name, Float4 value) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    if (name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Parameter override name must not be empty"));
    }
    bool updated = false;
    for (auto& [k, v] : material_live_param_overrides_) {
        if (k == name) {
            v = value;
            updated = true;
            break;
        }
    }
    if (!updated) {
        material_live_param_overrides_.emplace_back(std::string(name), value);
    }

    // Push live directly to ECS MaterialComponent -> GPU MaterialParamBuffer with ZERO shader recompile!
    std::string target_name = material_preview_entity_;
    if (target_name.empty()) {
        target_name = selected_entity_name_;
    }
    if (!target_name.empty()) {
        auto it = runtime_.entity_map().entities.find(target_name);
        if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
            if (auto* mc = runtime_.world().get<ecs::MaterialComponent>(it->second)) {
                mc->param_overrides = material_live_param_overrides_;
            }
        }
    }
    return {};
}

Status EditorApp::reload_material_graph_from_disk() {
    if (!initialized_ || material_graph_path_.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No on-disk .stmat path loaded"));
    }
    auto loaded = scene::load_stmat(material_graph_path_);
    if (!loaded) {
        // Safe hot-reload fallback: preserve diagnostics and activate deterministic error checker pipeline!
        last_material_diagnostics_.clear();
        last_material_diagnostics_.push_back(scene::MaterialCompileDiagnostic{
            0u, "", 0u, scene::MaterialDiagnosticSeverity::Error, loaded.error().message
        });
        const uint64_t fb_id = (active_material_graph_id_ != 0u) ? active_material_graph_id_ : 0xBAD57A71ULL;
        if (runtime_.renderer().is_initialized()) {
            if (auto fb_st = runtime_.renderer().register_custom_material_fallback(
                    fb_id, material_graph_.alpha_mode == 2u); fb_st) {
                last_material_used_fallback_ = true;
                active_material_graph_id_ = fb_id;
                std::string target_name = material_preview_entity_.empty()
                    ? selected_entity_name_
                    : material_preview_entity_;
                if (!target_name.empty()) {
                    auto it = runtime_.entity_map().entities.find(target_name);
                    if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
                        ecs::MaterialComponent mc{};
                        if (const auto* old = runtime_.world().get<ecs::MaterialComponent>(it->second)) {
                            mc = *old;
                        }
                        mc.custom_material_id = fb_id;
                        runtime_.world().add_component(it->second, mc);
                    }
                }
            }
        }
        status_message_ = "Hot-reload fallback active: " + loaded.error().message;
        return std::unexpected(loaded.error());
    }
    material_graph_ = std::move(*loaded);
    material_graph_loaded_ = true;
    return compile_and_preview_material_graph(material_graph_);
}

Status EditorApp::open_material_graph(const std::filesystem::path& stmat_path,
                                      std::string_view preview_entity) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    auto loaded = scene::load_stmat(stmat_path);
    if (!loaded) {
        status_message_ = "Failed opening .stmat: " + loaded.error().message;
        return std::unexpected(loaded.error());
    }
    material_graph_ = std::move(*loaded);
    material_graph_path_ = stmat_path;
    material_preview_entity_ = preview_entity.empty() ? selected_entity_name_ : std::string(preview_entity);
    material_graph_loaded_ = true;
    material_graph_canvas_.reset_view();

    if (auto st = compile_and_preview_material_graph(material_graph_); !st) {
        return st;
    }
    status_message_ = "Opened material: " + material_graph_.name;
    return {};
}

Status EditorApp::open_material_graph_from_selected() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    if (!selected_entity_name_.empty()) {
        if (const scene::SceneEntity* se = find_doc_entity(selected_entity_name_)) {
            if (!se->material_graph_uri.empty()) {
                std::filesystem::path resolved;
                if (se->material_graph_uri.starts_with("asset://")) {
                    if (auto r = asset_db_.resolve_uri(se->material_graph_uri, scene_base_dir())) {
                        resolved = *r;
                    }
                } else {
                    std::string_view raw = se->material_graph_uri;
                    if (raw.starts_with("file://")) raw.remove_prefix(7);
                    resolved = std::filesystem::path(raw);
                    if (resolved.is_relative() && !scene_base_dir().empty()) {
                        resolved = scene_base_dir() / resolved;
                    }
                }
                if (!resolved.empty()) {
                    return open_material_graph(resolved, selected_entity_name_);
                }
            }
        }
    }

    material_graph_ = scene::make_default_material_graph(
        selected_entity_name_.empty() ? "DefaultMaterial" : (selected_entity_name_ + "_Mat"));
    if (!selected_entity_name_.empty()) {
        if (const scene::SceneEntity* se = find_doc_entity(selected_entity_name_); se && se->material) {
            for (scene::MaterialNode& n : material_graph_.nodes) {
                if (n.kind == scene::MaterialNodeKind::ConstantColor) {
                    n.vec4_val = se->material->albedo;
                } else if (n.kind == scene::MaterialNodeKind::MasterPBR) {
                    n.master_metallic = se->material->metallic;
                    n.master_roughness = se->material->roughness;
                    n.master_clearcoat = se->material->clearcoat;
                    n.master_sheen = se->material->sheen;
                    n.master_subsurface = se->material->subsurface;
                }
            }
        }
    }
    material_graph_path_.clear();
    material_preview_entity_ = selected_entity_name_;
    material_graph_loaded_ = true;
    material_graph_canvas_.reset_view();
    if (auto st = compile_and_preview_material_graph(material_graph_); !st) {
        return st;
    }
    status_message_ = "Material graph ready: " + material_graph_.name;
    return {};
}

Status EditorApp::apply_material_graph_edit(const scene::MaterialGraph& next_graph,
                                            std::string_view label,
                                            uint64_t merge_token) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot edit material graph during Play mode"));
    }
    if (!material_graph_loaded_) {
        material_graph_ = scene::make_default_material_graph();
        material_graph_loaded_ = true;
    }
    if (auto vst = scene::validate_material_graph(next_graph); !vst) {
        status_message_ = "Material graph rejected: " + vst.error().message;
        return vst;
    }

    auto cmd = std::make_unique<ModifyMaterialGraphCommand>(
        &material_graph_,
        material_graph_,
        next_graph,
        std::string(label),
        merge_token,
        [this](const scene::MaterialGraph& applied) -> Status {
            return compile_and_preview_material_graph(applied);
        });

    auto ctx = make_command_context();
    if (auto st = undo_stack_.execute_and_push(std::move(cmd), ctx); !st) {
        status_message_ = "Material edit failed: " + st.error().message;
        return st;
    }
    status_message_ = std::string(label);
    return {};
}

Status EditorApp::save_material_graph(const std::filesystem::path& out_path) {
    if (!initialized_ || !material_graph_loaded_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No active material graph loaded"));
    }
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot save material graph during Play mode"));
    }
    const std::filesystem::path dst = out_path.empty() ? material_graph_path_ : out_path;
    if (dst.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No target .stmat path specified"));
    }
    if (auto st = scene::save_stmat(dst, material_graph_); !st) {
        status_message_ = "Material save failed: " + st.error().message;
        return st;
    }
    material_graph_path_ = dst;
    status_message_ = "Saved " + dst.filename().string();
    return {};
}

void EditorApp::build_material_graph_ui() {
    if (!material_editor_visible_) {
        return;
    }
    if (!material_graph_loaded_) {
        (void)open_material_graph_from_selected();
    }

    const UiRect vp = viewport_rect();
    const float pw = std::max(280.0f, vp.w - 16.0f);
    const float ph = std::max(180.0f, vp.h * 0.56f);
    const float px = vp.x + 8.0f;
    const float py = vp.y + vp.h - ph - 8.0f;

    std::string title = std::format(
        "Material Graph: {} ({}N/{}L)",
        material_graph_.name, material_graph_.nodes.size(), material_graph_.links.size());
    if (material_solo_node_id_ != 0u) {
        title += std::format(" [SOLO #{}]", material_solo_node_id_);
    }
    if (last_material_used_fallback_) {
        title += " [FALLBACK]";
    } else if (last_material_complexity_.total_instructions > 0u) {
        title += std::format(" [{} {:.0f}%]",
                             rhi::shader_complexity_tier_name(last_material_complexity_.tier),
                             last_material_complexity_.normalized_heat * 100.0f);
    }
    ui_.begin_panel(fit_overlay_label(title, pw - 16.0f), px, py, pw, ph, pack_rgba(18, 22, 30, 246));

    const float bar_y = py + 26.0f;
    const float right_edge = px + pw - 8.0f;
    float bx = px + 8.0f;
    const bool locked = is_in_play_mode();
    const bool compact_bar = (pw < 700.0f);

    auto next_node_id = [&]() -> uint32_t {
        uint32_t mx = 0u;
        for (const scene::MaterialNode& n : material_graph_.nodes) {
            mx = std::max(mx, n.id);
        }
        return mx + 1u;
    };

    // Right-aligned control cluster (Close, Save, Dbg, Heat, Solo) computed first so left palette NEVER overlaps!
    const float w_close = 24.0f;
    const float w_save = !material_graph_path_.empty() ? 42.0f : 0.0f;
    const float w_dbg = compact_bar ? 42.0f : 62.0f;
    const float w_heat = compact_bar ? 40.0f : 52.0f;
    const float w_solo = compact_bar ? 42.0f : 54.0f;
    const float gap = 4.0f;

    float rx = right_edge - w_close;
    if (ui_.button("mg_close", "X", rx, bar_y, w_close, 20.0f)) {
        material_editor_visible_ = false;
        ui_.end_panel();
        return;
    }
    if (w_save > 0.0f) {
        rx -= (w_save + gap);
        if (ui_.button("mg_save", "Save", rx, bar_y, w_save, 20.0f) && !locked) {
            (void)save_material_graph();
        }
    }
    rx -= (w_dbg + gap);
    if (ui_.button("mg_dbg_toggle", compact_bar ? "Dbg" : "ShdrDbg", rx, bar_y, w_dbg, 20.0f, material_shader_debug_visible_)) {
        material_shader_debug_visible_ = !material_shader_debug_visible_;
    }
    rx -= (w_heat + gap);
    const bool heat_active = (debug_view_mode_ == DebugViewMode::ShaderComplexity);
    if (ui_.button("mg_heat_toggle", "Heat", rx, bar_y, w_heat, 20.0f, heat_active)) {
        set_debug_view_mode(heat_active ? DebugViewMode::Lit : DebugViewMode::ShaderComplexity);
    }
    rx -= (w_solo + gap);
    const bool solo_active = (material_solo_node_id_ != 0u);
    if (ui_.button("mg_solo_toggle", "Solo", rx, bar_y, w_solo, 20.0f, solo_active)) {
        if (solo_active) {
            (void)set_material_solo_node(0u, material_solo_false_color_);
        } else if (material_graph_canvas_.selected_nodes().size() == 1u) {
            const uint32_t sid = *material_graph_canvas_.selected_nodes().begin();
            (void)set_material_solo_node(sid, material_solo_false_color_);
        } else if (!material_graph_.nodes.empty()) {
            (void)set_material_solo_node(material_graph_.nodes.front().id, material_solo_false_color_);
        }
    }
    const float palette_max_x = rx - 6.0f;

    // Categorized .stmat v2 Node Palette (strictly bounded by palette_max_x)
    static constexpr const char* kPaletteCatLabels[5] = {
        "Core", "Proc", "UV/Geo", "Math", "Param"
    };
    const float w_cat = compact_bar ? 58.0f : 72.0f;
    if (bx + w_cat <= palette_max_x) {
        const std::string cat_lbl = std::format("[{}]", kPaletteCatLabels[material_palette_category_ % 5u]);
        if (ui_.button("mg_pal_cat", cat_lbl, bx, bar_y, w_cat, 20.0f, false)) {
            material_palette_category_ = (material_palette_category_ + 1u) % 5u;
        }
        bx += w_cat + gap;
    }

    auto add_quick_node = [&](const char* id, const char* lbl, scene::MaterialNodeKind kind) {
        const float text_w = static_cast<float>(std::strlen(lbl)) * 8.0f + 12.0f;
        const float bw = std::max(compact_bar ? 46.0f : 60.0f, text_w);
        if (bx + bw > palette_max_x) {
            return;
        }
        if (ui_.button(id, lbl, bx, bar_y, bw, 20.0f) && !locked) {
            scene::MaterialGraph next = material_graph_;
            scene::MaterialNode nn{};
            nn.id = next_node_id();
            nn.kind = kind;
            nn.name = std::string(scene::material_node_kind_name(kind)) + "_" + std::to_string(nn.id);
            nn.pos = Float2{110.0f + static_cast<float>((nn.id % 5u) * 35u),
                            70.0f + static_cast<float>((nn.id % 4u) * 35u)};
            switch (kind) {
                case scene::MaterialNodeKind::Fresnel:
                    nn.float_val = 3.0f; nn.float_val2 = 0.05f; break;
                case scene::MaterialNodeKind::ConstantColor:
                case scene::MaterialNodeKind::ColorParam:
                    nn.vec4_val = Float4{0.25f, 0.85f, 1.0f, 1.0f}; break;
                case scene::MaterialNodeKind::NormalMap:
                    nn.float_val = 1.0f; break;
                case scene::MaterialNodeKind::ValueNoise:
                case scene::MaterialNodeKind::VoronoiNoise:
                    nn.float_val = 6.0f; nn.float_val2 = 1.0f; break;
                case scene::MaterialNodeKind::FbmNoise:
                    nn.float_val = 4.0f; nn.float_val2 = 2.0f; nn.float_val3 = 0.5f; nn.noise_octaves = 4u; break;
                case scene::MaterialNodeKind::TriplanarSample:
                    nn.float_val = 1.0f; nn.float_val2 = 4.0f; break;
                case scene::MaterialNodeKind::ParallaxBump:
                    nn.float_val = 0.04f; nn.float_val2 = 2.0f; nn.noise_octaves = 6u; break;
                case scene::MaterialNodeKind::UvRotator:
                    nn.vec2_val = Float2{0.5f, 0.5f}; break;
                case scene::MaterialNodeKind::DepthFade:
                    nn.float_val = 2.0f; nn.float_val2 = 0.0f; break;
                case scene::MaterialNodeKind::Smoothstep:
                    nn.float_val = 0.2f; nn.float_val2 = 0.8f; nn.float_val3 = 0.5f; break;
                case scene::MaterialNodeKind::Remap:
                    nn.float_val = 0.0f; nn.float_val2 = 1.0f; nn.vec2_val = Float2{0.0f, 1.0f}; nn.float_val3 = 0.5f; break;
                case scene::MaterialNodeKind::ScalarParam:
                    nn.float_val = 0.5f; break;
                case scene::MaterialNodeKind::Vec3Param:
                    nn.vec3_val = Float3{0.4f, 0.7f, 1.0f}; break;
                default:
                    break;
            }
            next.nodes.push_back(std::move(nn));
            (void)apply_material_graph_edit(next, std::string("Add ") + lbl);
        }
        bx += bw + gap;
    };

    switch (material_palette_category_ % 5u) {
        case 0u:
            add_quick_node("mg_add_col", "+Color", scene::MaterialNodeKind::ConstantColor);
            add_quick_node("mg_add_flt", "+Float", scene::MaterialNodeKind::ConstantFloat);
            add_quick_node("mg_add_frn", "+Fres",  scene::MaterialNodeKind::Fresnel);
            add_quick_node("mg_add_tex", "+Tex",   scene::MaterialNodeKind::TextureSample);
            break;
        case 1u:
            add_quick_node("mg_add_vn",   "+Noise", scene::MaterialNodeKind::ValueNoise);
            add_quick_node("mg_add_fbm",  "+FBM",   scene::MaterialNodeKind::FbmNoise);
            add_quick_node("mg_add_voro", "+Voro",  scene::MaterialNodeKind::VoronoiNoise);
            add_quick_node("mg_add_trip", "+Trip",  scene::MaterialNodeKind::TriplanarSample);
            break;
        case 2u:
            add_quick_node("mg_add_pan",  "+Pan",   scene::MaterialNodeKind::UvPanner);
            add_quick_node("mg_add_rot",  "+Rot",   scene::MaterialNodeKind::UvRotator);
            add_quick_node("mg_add_pom",  "+POM",   scene::MaterialNodeKind::ParallaxBump);
            add_quick_node("mg_add_wpos", "+WPos",  scene::MaterialNodeKind::WorldPos);
            break;
        case 3u:
            add_quick_node("mg_add_lrp", "+Lerp",   scene::MaterialNodeKind::Lerp);
            add_quick_node("mg_add_sst", "+Smooth", scene::MaterialNodeKind::Smoothstep);
            add_quick_node("mg_add_rmp", "+Remap",  scene::MaterialNodeKind::Remap);
            add_quick_node("mg_add_1mx", "+1-x",    scene::MaterialNodeKind::OneMinus);
            break;
        case 4u:
        default:
            add_quick_node("mg_add_pf",  "+P.Flt",  scene::MaterialNodeKind::ScalarParam);
            add_quick_node("mg_add_pv3", "+P.Vec3", scene::MaterialNodeKind::Vec3Param);
            add_quick_node("mg_add_pco", "+P.Col",  scene::MaterialNodeKind::ColorParam);
            add_quick_node("mg_add_dfd", "+Depth",  scene::MaterialNodeKind::DepthFade);
            break;
    }

    if (bx + 42.0f <= palette_max_x &&
        ui_.button("mg_del_node", "-Del", bx, bar_y, 42.0f, 20.0f) && !locked &&
        !material_graph_canvas_.selected_nodes().empty()) {
        scene::MaterialGraph next = material_graph_;
        std::unordered_set<uint32_t> removed_ids;
        for (uint32_t sid : material_graph_canvas_.selected_nodes()) {
            for (const scene::MaterialNode& n : next.nodes) {
                if (n.id == sid && n.kind != scene::MaterialNodeKind::MasterPBR) {
                    removed_ids.insert(sid);
                    break;
                }
            }
        }
        if (!removed_ids.empty()) {
            std::erase_if(next.nodes, [&](const scene::MaterialNode& n) {
                return removed_ids.contains(n.id);
            });
            std::erase_if(next.links, [&](const scene::MaterialLink& l) {
                return removed_ids.contains(l.from_node) || removed_ids.contains(l.to_node);
            });
            material_graph_canvas_.clear_selection();
            (void)apply_material_graph_edit(next, "Delete Material Node");
        }
    }

    float cur_y = bar_y + 24.0f;

    // Compile Diagnostic / Safe Fallback Banner (attributes error directly to offending node + GLSL line!)
    std::unordered_set<uint32_t> error_node_ids;
    for (const scene::MaterialCompileDiagnostic& d : last_material_diagnostics_) {
        if (d.node_id != 0u && d.severity == scene::MaterialDiagnosticSeverity::Error) {
            error_node_ids.insert(d.node_id);
        }
    }
    if (!last_material_diagnostics_.empty() || last_material_used_fallback_) {
        const float bh = 20.0f;
        ui_.add_rect_filled(px + 8.0f, cur_y, pw - 16.0f, bh, pack_rgba(92, 24, 34, 242));
        ui_.add_rect_border(px + 8.0f, cur_y, pw - 16.0f, bh, 1.0f, pack_rgba(238, 78, 88, 255));
        std::string diag_str;
        if (!last_material_diagnostics_.empty()) {
            const auto& d0 = last_material_diagnostics_.front();
            diag_str = std::format("{} | Node #{} ({}) L{}: {}",
                                   last_material_used_fallback_ ? "FALLBACK" : "DIAG",
                                   d0.node_id,
                                   d0.node_name.empty() ? "shader" : d0.node_name,
                                   d0.glsl_line,
                                   d0.message);
        } else {
            diag_str = "FALLBACK SHADER ACTIVE (hot-reload error recovered safely)";
        }
        ui_.add_text(px + 14.0f, cur_y + 5.0f, fit_overlay_label(diag_str, pw - 28.0f),
                     pack_rgba(255, 215, 215, 255), 1.0f);
        cur_y += bh + 4.0f;
    }

    // Selected-node live parameter strip (strictly width-clamped, zero overflow)
    if (material_graph_canvas_.selected_nodes().size() == 1u) {
        const uint32_t sel_id = *material_graph_canvas_.selected_nodes().begin();
        size_t sel_idx = material_graph_.nodes.size();
        for (size_t i = 0; i < material_graph_.nodes.size(); ++i) {
            if (material_graph_.nodes[i].id == sel_id) {
                sel_idx = i;
                break;
            }
        }
        if (sel_idx < material_graph_.nodes.size()) {
            const float py_bar = cur_y;
            float sx = px + 8.0f;
            const float strip_max_x = px + pw - 8.0f;
            scene::MaterialGraph next = material_graph_;
            scene::MaterialNode& sn = next.nodes[sel_idx];
            bool param_changed = false;

            const std::string lbl = std::format("{}:", sn.name);
            const float lbl_w = std::min(112.0f, static_cast<float>(lbl.size()) * 6.5f + 6.0f);
            ui_.add_text(sx, py_bar + 5.0f, fit_overlay_label(lbl, lbl_w),
                         pack_rgba(220, 230, 248, 255), 0.9f);
            sx += lbl_w + 4.0f;

            auto try_slider = [&](const char* sid, const char* slbl, float w, float& val, float mn, float mx) -> bool {
                if (sx + w > strip_max_x) return false;
                const bool ch = ui_.slider_float(sid, slbl, sx, py_bar, w, 20.0f, val, mn, mx);
                sx += w + 6.0f;
                return ch;
            };

            switch (sn.kind) {
                case scene::MaterialNodeKind::ConstantFloat:
                case scene::MaterialNodeKind::OneMinus:
                case scene::MaterialNodeKind::Saturate:
                    param_changed |= try_slider("mg_p_val", "Val", 120.0f, sn.float_val, -4.0f, 4.0f);
                    break;
                case scene::MaterialNodeKind::ScalarParam: {
                    const std::string pname = !sn.param_name.empty() ? sn.param_name : sn.name;
                    float cur_v = sn.float_val;
                    for (const auto& [k, v] : material_live_param_overrides_) {
                        if (k == pname) { cur_v = v.x; break; }
                    }
                    if (try_slider("mg_p_sp", "Live", 128.0f, cur_v, -4.0f, 4.0f)) {
                        (void)set_material_param_override(pname, Float4{cur_v, cur_v, cur_v, 1.0f});
                    }
                    break;
                }
                case scene::MaterialNodeKind::ConstantColor:
                    param_changed |= try_slider("mg_p_r", "R", 92.0f, sn.vec4_val.x, 0.0f, 1.0f);
                    param_changed |= try_slider("mg_p_g", "G", 92.0f, sn.vec4_val.y, 0.0f, 1.0f);
                    param_changed |= try_slider("mg_p_b", "B", 92.0f, sn.vec4_val.z, 0.0f, 1.0f);
                    break;
                case scene::MaterialNodeKind::ColorParam: {
                    const std::string pname = !sn.param_name.empty() ? sn.param_name : sn.name;
                    Float4 cur_v = sn.vec4_val;
                    for (const auto& [k, v] : material_live_param_overrides_) {
                        if (k == pname) { cur_v = v; break; }
                    }
                    bool ch = false;
                    ch |= try_slider("mg_p_cr", "R", 92.0f, cur_v.x, 0.0f, 1.0f);
                    ch |= try_slider("mg_p_cg", "G", 92.0f, cur_v.y, 0.0f, 1.0f);
                    ch |= try_slider("mg_p_cb", "B", 92.0f, cur_v.z, 0.0f, 1.0f);
                    if (ch) {
                        (void)set_material_param_override(pname, cur_v);
                    }
                    break;
                }
                case scene::MaterialNodeKind::Fresnel:
                    param_changed |= try_slider("mg_p_fp", "Pow", 116.0f, sn.float_val, 0.25f, 8.0f);
                    param_changed |= try_slider("mg_p_fb", "Bias", 116.0f, sn.float_val2, 0.0f, 1.0f);
                    break;
                case scene::MaterialNodeKind::UVPan:
                case scene::MaterialNodeKind::UvPanner:
                    param_changed |= try_slider("mg_p_ux", "SpdX", 116.0f, sn.vec2_val.x, -4.0f, 4.0f);
                    param_changed |= try_slider("mg_p_uy", "SpdY", 116.0f, sn.vec2_val.y, -4.0f, 4.0f);
                    break;
                case scene::MaterialNodeKind::UvRotator:
                    param_changed |= try_slider("mg_p_ra", "Ang", 116.0f, sn.float_val, -6.28f, 6.28f);
                    param_changed |= try_slider("mg_p_rs", "Spd", 116.0f, sn.float_val2, -4.0f, 4.0f);
                    break;
                case scene::MaterialNodeKind::ValueNoise:
                case scene::MaterialNodeKind::VoronoiNoise:
                    param_changed |= try_slider("mg_p_ns", "Scale", 116.0f, sn.float_val, 0.5f, 32.0f);
                    if (sn.kind == scene::MaterialNodeKind::VoronoiNoise) {
                        param_changed |= try_slider("mg_p_nj", "Jit", 116.0f, sn.float_val2, 0.0f, 1.0f);
                    }
                    break;
                case scene::MaterialNodeKind::FbmNoise:
                    param_changed |= try_slider("mg_p_fs", "Scale", 104.0f, sn.float_val, 0.5f, 32.0f);
                    param_changed |= try_slider("mg_p_fl", "Lac", 104.0f, sn.float_val2, 1.0f, 4.0f);
                    param_changed |= try_slider("mg_p_fg", "Gain", 104.0f, sn.float_val3, 0.1f, 0.9f);
                    break;
                case scene::MaterialNodeKind::TriplanarSample:
                    param_changed |= try_slider("mg_p_ts", "Scale", 116.0f, sn.float_val, 0.1f, 16.0f);
                    param_changed |= try_slider("mg_p_tp", "Sharp", 116.0f, sn.float_val2, 0.5f, 16.0f);
                    break;
                case scene::MaterialNodeKind::ParallaxBump:
                    param_changed |= try_slider("mg_p_ph", "HScale", 116.0f, sn.float_val, 0.0f, 0.2f);
                    param_changed |= try_slider("mg_p_ps", "Str", 116.0f, sn.float_val2, 0.0f, 6.0f);
                    break;
                case scene::MaterialNodeKind::Smoothstep:
                    param_changed |= try_slider("mg_p_e0", "E0", 104.0f, sn.float_val, 0.0f, 1.0f);
                    param_changed |= try_slider("mg_p_e1", "E1", 104.0f, sn.float_val2, 0.0f, 1.0f);
                    break;
                case scene::MaterialNodeKind::Lerp:
                    param_changed |= try_slider("mg_p_lt", "T", 116.0f, sn.float_val3, 0.0f, 1.0f);
                    break;
                case scene::MaterialNodeKind::NormalMap:
                    param_changed |= try_slider("mg_p_nm", "Str", 116.0f, sn.float_val, 0.0f, 3.0f);
                    break;
                case scene::MaterialNodeKind::Math:
                    param_changed |= try_slider("mg_p_ma", "A", 104.0f, sn.float_val, -4.0f, 4.0f);
                    param_changed |= try_slider("mg_p_mb", "B", 104.0f, sn.float_val2, -4.0f, 4.0f);
                    break;
                case scene::MaterialNodeKind::MasterPBR:
                    param_changed |= try_slider("mg_p_mr", "Rough", 98.0f, sn.master_roughness, 0.045f, 1.0f);
                    param_changed |= try_slider("mg_p_mm", "Metal", 98.0f, sn.master_metallic, 0.0f, 1.0f);
                    param_changed |= try_slider("mg_p_mc", "Coat", 98.0f, sn.master_clearcoat, 0.0f, 1.0f);
                    param_changed |= try_slider("mg_p_ma", "Aniso", 98.0f, sn.master_anisotropy, -0.95f, 0.95f);
                    break;
                case scene::MaterialNodeKind::Custom:
                    param_changed |= try_slider("mg_p_ca", "A", 104.0f, sn.float_val, -4.0f, 4.0f);
                    param_changed |= try_slider("mg_p_cb", "B", 104.0f, sn.float_val2, -4.0f, 4.0f);
                    param_changed |= try_slider("mg_p_ct", "T", 104.0f, sn.float_val3, 0.0f, 1.0f);
                    break;
                default:
                    break;
            }
            if (param_changed && !locked) {
                (void)apply_material_graph_edit(next, "Edit Material Parameter");
            }
            cur_y += 24.0f;
        }
    }

    auto pin_color = [](scene::MaterialPinType t) -> uint32_t {
        switch (t) {
            case scene::MaterialPinType::Float:     return pack_rgba(135, 225, 165, 255);
            case scene::MaterialPinType::Vec2:      return pack_rgba(245, 210, 105, 255);
            case scene::MaterialPinType::Vec3:      return pack_rgba(120, 195, 255, 255);
            case scene::MaterialPinType::Vec4:      return pack_rgba(225, 145, 250, 255);
            case scene::MaterialPinType::Texture2D: return pack_rgba(255, 145, 95, 255);
        }
        return pack_rgba(200, 200, 200, 255);
    };

    auto header_color = [](scene::MaterialNodeKind k) -> uint32_t {
        switch (k) {
            case scene::MaterialNodeKind::MasterPBR:       return pack_rgba(150, 56, 68, 255);
            case scene::MaterialNodeKind::TextureSample:
            case scene::MaterialNodeKind::TriplanarSample:
            case scene::MaterialNodeKind::ParallaxBump:    return pack_rgba(158, 92, 42, 255);
            case scene::MaterialNodeKind::ValueNoise:
            case scene::MaterialNodeKind::FbmNoise:
            case scene::MaterialNodeKind::VoronoiNoise:    return pack_rgba(46, 134, 92, 255);
            case scene::MaterialNodeKind::Time:
            case scene::MaterialNodeKind::UVPan:
            case scene::MaterialNodeKind::UvPanner:
            case scene::MaterialNodeKind::UvRotator:
            case scene::MaterialNodeKind::WorldPos:
            case scene::MaterialNodeKind::WorldNormal:
            case scene::MaterialNodeKind::ViewDir:
            case scene::MaterialNodeKind::VertexColor:
            case scene::MaterialNodeKind::DepthFade:       return pack_rgba(52, 118, 128, 255);
            case scene::MaterialNodeKind::Fresnel:
            case scene::MaterialNodeKind::Lerp:
            case scene::MaterialNodeKind::Math:
            case scene::MaterialNodeKind::Smoothstep:
            case scene::MaterialNodeKind::Remap:
            case scene::MaterialNodeKind::OneMinus:
            case scene::MaterialNodeKind::Saturate:        return pack_rgba(78, 86, 152, 255);
            case scene::MaterialNodeKind::ScalarParam:
            case scene::MaterialNodeKind::Vec3Param:
            case scene::MaterialNodeKind::ColorParam:      return pack_rgba(148, 112, 38, 255);
            case scene::MaterialNodeKind::Custom:          return pack_rgba(128, 72, 168, 255);
            default:                                       return pack_rgba(54, 96, 138, 255);
        }
    };

    std::vector<NodeGraphNodeView> node_views;
    node_views.reserve(material_graph_.nodes.size());
    for (const scene::MaterialNode& n : material_graph_.nodes) {
        NodeGraphNodeView nv{};
        nv.id = n.id;
        nv.title = n.name;
        nv.subtitle = std::string(scene::material_node_kind_name(n.kind));
        nv.pos = n.pos;
        nv.header_color = header_color(n.kind);
        if (error_node_ids.contains(n.id)) {
            nv.border_color = pack_rgba(255, 68, 74, 255);
            nv.border_width = 2.5f;
        } else if (material_solo_node_id_ == n.id) {
            nv.border_color = pack_rgba(255, 206, 64, 255);
            nv.border_width = 2.5f;
        }
        const auto pins = scene::describe_material_node_pins(n.kind, n.math_op);
        for (const scene::MaterialPinDesc& p : pins) {
            NodeGraphPinView pv{};
            pv.name = std::string(p.name);
            pv.label = std::string(p.name);
            pv.type_id = static_cast<uint32_t>(p.type);
            pv.color = pin_color(p.type);
            pv.is_output = p.is_output;
            if (p.is_output) {
                nv.outputs.push_back(std::move(pv));
            } else {
                nv.inputs.push_back(std::move(pv));
            }
        }
        node_views.push_back(std::move(nv));
    }

    std::vector<NodeGraphLinkView> link_views;
    link_views.reserve(material_graph_.links.size());
    for (size_t i = 0; i < material_graph_.links.size(); ++i) {
        const scene::MaterialLink& lk = material_graph_.links[i];
        link_views.push_back(NodeGraphLinkView{
            static_cast<uint32_t>(i + 1u),
            lk.from_node,
            lk.from_pin,
            lk.to_node,
            lk.to_pin,
            pack_rgba(145, 215, 255, 235)
        });
    }

    NodeGraphCallbacks cbs{};
    cbs.can_connect = [this](uint32_t from_n, std::string_view from_p,
                             uint32_t to_n, std::string_view to_p) -> bool {
        if (scene::would_create_material_cycle(material_graph_, from_n, to_n)) {
            return false;
        }
        scene::MaterialGraph cand = material_graph_;
        std::erase_if(cand.links, [&](const scene::MaterialLink& l) {
            return l.to_node == to_n && l.to_pin == to_p;
        });
        cand.links.push_back(scene::MaterialLink{from_n, std::string(from_p), to_n, std::string(to_p)});
        return static_cast<bool>(scene::validate_material_graph(cand));
    };

    const float content_h = std::max(80.0f, (py + ph - 6.0f) - cur_y);
    const bool show_drawer = material_shader_debug_visible_;
    const bool side_by_side_drawer = show_drawer && (pw >= 520.0f);
    const bool full_width_drawer = show_drawer && !side_by_side_drawer;
    const float drawer_w = side_by_side_drawer ? std::clamp(pw * 0.41f, 220.0f, 380.0f)
                         : (full_width_drawer ? (pw - 12.0f) : 0.0f);
    const float canvas_w = side_by_side_drawer ? std::max(180.0f, pw - 18.0f - drawer_w)
                         : (full_width_drawer ? 0.0f : (pw - 12.0f));

    NodeGraphInteraction inter{};
    const UiRect canvas_rect{px + 6.0f, cur_y, canvas_w, content_h};
    if (!full_width_drawer) {
        inter = material_graph_canvas_.draw_and_update(
            ui_, runtime_.input(), canvas_rect, node_views, link_views, cbs, locked);
    }

    // Shader Debug Inspector Drawer (right split when wide, full content view on narrow viewports like 960x600)
    if (show_drawer) {
        const float dx = side_by_side_drawer ? (canvas_rect.x + canvas_rect.w + 6.0f) : (px + 6.0f);
        const float dy = cur_y;
        const float dw = drawer_w;
        const float dh = content_h;
        const float d_bottom = dy + dh - 6.0f;

        ui_.add_rect_filled(dx, dy, dw, dh, pack_rgba(12, 16, 23, 244));
        ui_.add_rect_border(dx, dy, dw, dh, 1.0f, pack_rgba(58, 86, 124, 255));

        const float ix = dx + 6.0f;
        const float iw = dw - 12.0f;
        float ly = dy + 6.0f;

        // Drawer Sub-tabs: [GLSL] [SPIR-V] [Params] + [FC]
        float tx = ix;
        if (ui_.button("mg_dbg_t0", "GLSL", tx, ly, 46.0f, 18.0f, material_shader_debug_tab_ == 0u)) {
            material_shader_debug_tab_ = 0u;
        }
        tx += 50.0f;
        if (ui_.button("mg_dbg_t1", "SPIR-V", tx, ly, 56.0f, 18.0f, material_shader_debug_tab_ == 1u)) {
            material_shader_debug_tab_ = 1u;
        }
        tx += 60.0f;
        if (ui_.button("mg_dbg_t2", "Params", tx, ly, 56.0f, 18.0f, material_shader_debug_tab_ == 2u)) {
            material_shader_debug_tab_ = 2u;
        }
        if (dx + dw - 34.0f > tx + 60.0f) {
            if (ui_.button("mg_dbg_fc", "FC", dx + dw - 34.0f, ly, 28.0f, 18.0f, material_solo_false_color_)) {
                material_solo_false_color_ = !material_solo_false_color_;
                if (material_solo_node_id_ != 0u) {
                    (void)compile_and_preview_material_graph(material_graph_);
                }
            }
        }
        ly += 22.0f;

        // Live SPIR-V Complexity Summary Strip + Heat Gauge Bar
        const auto& cpx = last_material_complexity_;
        const std::string cpx_line = std::format(
            "{} {:.0f}% Ops:{} ALU:{} Tex:{} Br:{}",
            rhi::shader_complexity_tier_name(cpx.tier),
            cpx.normalized_heat * 100.0f,
            cpx.total_instructions,
            cpx.alu_ops,
            cpx.texture_fetches,
            cpx.branch_ops);
        if (ly + 12.0f <= d_bottom) {
            ui_.add_text(ix, ly, fit_overlay_label(cpx_line, iw), pack_rgba(170, 228, 255, 255), 1.0f);
            ly += 13.0f;
        }
        if (ly + 8.0f <= d_bottom) {
            const Float3 hc = rhi::eval_shader_complexity_heatmap(cpx.normalized_heat);
            const uint32_t hcol = pack_rgba(
                static_cast<uint8_t>(std::clamp(hc.x, 0.0f, 1.0f) * 255.0f),
                static_cast<uint8_t>(std::clamp(hc.y, 0.0f, 1.0f) * 255.0f),
                static_cast<uint8_t>(std::clamp(hc.z, 0.0f, 1.0f) * 255.0f),
                240u);
            ui_.add_rect_filled(ix, ly, iw, 6.0f, pack_rgba(24, 30, 42, 255));
            ui_.add_rect_filled(ix, ly, std::max(3.0f, iw * std::clamp(cpx.normalized_heat, 0.0f, 1.0f)), 6.0f, hcol);
            ly += 10.0f;
        }

        if (material_shader_debug_tab_ == 0u) {
            // Line-Mapped GLSL Source Viewer centered around error line or selected/solo node
            uint32_t focus_node = material_solo_node_id_;
            if (focus_node == 0u && material_graph_canvas_.selected_nodes().size() == 1u) {
                focus_node = *material_graph_canvas_.selected_nodes().begin();
            }
            uint32_t start_line = 1u;
            if (!last_material_diagnostics_.empty() && last_material_diagnostics_.front().glsl_line > 0u) {
                start_line = (last_material_diagnostics_.front().glsl_line > 3u)
                    ? (last_material_diagnostics_.front().glsl_line - 3u) : 1u;
            } else if (focus_node != 0u) {
                for (const auto& lm : last_compiled_material_.line_map) {
                    if (lm.node_id == focus_node) {
                        start_line = (lm.glsl_line_start > 1u) ? (lm.glsl_line_start - 1u) : 1u;
                        break;
                    }
                }
            } else {
                // Jump straight to first authored node block in main()
                for (const auto& lm : last_compiled_material_.line_map) {
                    if (lm.node_id != 0u) {
                        start_line = lm.glsl_line_start;
                        break;
                    }
                }
            }

            const std::string& src = last_compiled_material_.glsl_fragment_source;
            uint32_t cur_ln = 1u;
            size_t pos = 0u;
            while (pos < src.size() && ly + 12.0f <= d_bottom) {
                size_t eol = src.find('\n', pos);
                if (eol == std::string::npos) eol = src.size();
                if (cur_ln >= start_line) {
                    const std::string_view lsv(src.data() + pos, eol - pos);
                    const auto* lme = scene::find_material_node_for_glsl_line(last_compiled_material_, cur_ln);
                    const std::string tag = (lme && lme->node_id != 0u)
                        ? std::format("L{:03} [N{}] ", cur_ln, lme->node_id)
                        : std::format("L{:03} [--] ", cur_ln);
                    uint32_t col = pack_rgba(182, 198, 218, 255);
                    if (lme && error_node_ids.contains(lme->node_id)) {
                        col = pack_rgba(255, 118, 120, 255);
                    } else if (lme && focus_node != 0u && lme->node_id == focus_node) {
                        col = pack_rgba(128, 238, 255, 255);
                    } else if (lme && lme->node_id != 0u) {
                        col = pack_rgba(210, 232, 248, 255);
                    }
                    ui_.add_text(ix, ly, fit_overlay_label(tag + std::string(lsv), iw), col, 1.0f);
                    ly += 12.0f;
                }
                pos = (eol < src.size()) ? (eol + 1u) : src.size();
                ++cur_ln;
            }
        } else if (material_shader_debug_tab_ == 1u) {
            // SPIR-V Complexity Bars + Disassembly Preview
            auto draw_stat_bar = [&](const char* name, uint32_t count, uint32_t max_ref, uint32_t col) {
                if (ly + 14.0f > d_bottom) return;
                const float frac = std::clamp(static_cast<float>(count) / static_cast<float>(std::max(max_ref, 1u)), 0.02f, 1.0f);
                const float bar_x = ix + 56.0f;
                const float bar_w = std::max(24.0f, iw - 56.0f);
                ui_.add_text(ix, ly + 1.0f, std::format("{:<4s}{:>3}", name, count), pack_rgba(205, 220, 238, 255), 1.0f);
                ui_.add_rect_filled(bar_x, ly + 2.0f, bar_w, 9.0f, pack_rgba(20, 25, 34, 255));
                ui_.add_rect_filled(bar_x, ly + 2.0f, bar_w * frac, 9.0f, col);
                ly += 14.0f;
            };
            const uint32_t ref_ops = std::max<uint32_t>(cpx.total_instructions, 32u);
            draw_stat_bar("ALU", cpx.alu_ops, ref_ops, pack_rgba(72, 178, 240, 225));
            draw_stat_bar("SFU", cpx.sfu_ops, std::max(16u, ref_ops / 3u), pack_rgba(240, 178, 68, 225));
            draw_stat_bar("TEX", cpx.texture_fetches, 16u, pack_rgba(238, 92, 92, 225));
            draw_stat_bar("BR",  cpx.branch_ops, 24u, pack_rgba(186, 118, 238, 225));
            ly += 3.0f;

            size_t pos = 0u;
            while (pos < last_material_disasm_.size() && ly + 12.0f <= d_bottom) {
                size_t eol = last_material_disasm_.find('\n', pos);
                if (eol == std::string::npos) eol = last_material_disasm_.size();
                const std::string_view lsv(last_material_disasm_.data() + pos, eol - pos);
                ui_.add_text(ix, ly, fit_overlay_label(std::string(lsv), iw), pack_rgba(168, 208, 198, 255), 1.0f);
                ly += 12.0f;
                pos = (eol < last_material_disasm_.size()) ? (eol + 1u) : last_material_disasm_.size();
            }
        } else {
            // Live Parameter Overrides (Zero-Recompile GPU SSBO updates)
            if (last_compiled_material_.parameter_slots.empty()) {
                if (ly + 14.0f <= d_bottom) {
                    ui_.add_text(ix, ly, fit_overlay_label("No ScalarParam/Vec3Param/ColorParam nodes.", iw),
                                 pack_rgba(165, 180, 200, 255), 1.0f);
                }
            } else {
                if (ly + 14.0f <= d_bottom) {
                    ui_.add_text(ix, ly, fit_overlay_label("Live GPU Param Overrides (0 recompiles):", iw),
                                 pack_rgba(145, 242, 188, 255), 1.0f);
                    ly += 15.0f;
                }
                for (const scene::MaterialParameterSlot& ps : last_compiled_material_.parameter_slots) {
                    if (ly + 22.0f > d_bottom) break;
                    Float4 cur_v = ps.default_value;
                    for (const auto& [k, v] : material_live_param_overrides_) {
                        if (k == ps.name) { cur_v = v; break; }
                    }
                    const std::string sid = std::format("mg_dp_{}", ps.slot_index);
                    if (ps.type == scene::MaterialPinType::Float) {
                        if (ui_.slider_float(sid, ps.name, ix, ly, iw, 18.0f, cur_v.x, -4.0f, 4.0f)) {
                            (void)set_material_param_override(ps.name, Float4{cur_v.x, cur_v.x, cur_v.x, 1.0f});
                        }
                        ly += 22.0f;
                    } else {
                        const float sw = std::max(44.0f, (iw - 8.0f) / 3.0f);
                        bool ch = false;
                        ch |= ui_.slider_float(sid + "_x", ps.name + ".x", ix, ly, sw, 18.0f, cur_v.x, 0.0f, 2.0f);
                        ch |= ui_.slider_float(sid + "_y", "y", ix + sw + 4.0f, ly, sw, 18.0f, cur_v.y, 0.0f, 2.0f);
                        ch |= ui_.slider_float(sid + "_z", "z", ix + (sw + 4.0f) * 2.0f, ly, sw, 18.0f, cur_v.z, 0.0f, 2.0f);
                        if (ch) {
                            (void)set_material_param_override(ps.name, cur_v);
                        }
                        ly += 22.0f;
                    }
                }
            }
        }
    }

    if (!locked) {
        if (inter.nodes_moved && !inter.moved_nodes.empty()) {
            if (material_drag_merge_token_ == 0u) {
                material_drag_merge_token_ = undo_stack_.begin_merge_group();
            }
            scene::MaterialGraph next = material_graph_;
            for (const auto& [nid, new_pos] : inter.moved_nodes) {
                for (scene::MaterialNode& n : next.nodes) {
                    if (n.id == nid) {
                        n.pos = new_pos;
                        break;
                    }
                }
            }
            (void)apply_material_graph_edit(next, "Move Material Node", material_drag_merge_token_);
        }
        if (inter.drag_finished) {
            material_drag_merge_token_ = 0u;
            undo_stack_.end_merge_group();
        }
        if (inter.link_created) {
            scene::MaterialGraph next = material_graph_;
            std::erase_if(next.links, [&](const scene::MaterialLink& l) {
                return l.to_node == inter.new_link_to_node && l.to_pin == inter.new_link_to_pin;
            });
            next.links.push_back(scene::MaterialLink{
                inter.new_link_from_node,
                inter.new_link_from_pin,
                inter.new_link_to_node,
                inter.new_link_to_pin
            });
            (void)apply_material_graph_edit(next, "Connect Material Wire");
        } else if (inter.link_rejected) {
            status_message_ = "Wire rejected (cycle or pin type mismatch)";
        } else if (inter.link_deleted && inter.deleted_link_id >= 1u &&
                   inter.deleted_link_id <= material_graph_.links.size()) {
            scene::MaterialGraph next = material_graph_;
            next.links.erase(next.links.begin() + static_cast<ptrdiff_t>(inter.deleted_link_id - 1u));
            (void)apply_material_graph_edit(next, "Disconnect Material Wire");
        }
    }

    ui_.end_panel();
}

void EditorApp::set_anim_graph_editor_visible(bool visible) noexcept {
    anim_graph_editor_visible_ = visible;
    if (visible && !anim_graph_loaded_) {
        (void)open_anim_graph_from_selected();
    }
}

ecs::Entity EditorApp::resolve_anim_preview_entity() const noexcept {
    const std::string& target = anim_preview_entity_.empty() ? selected_entity_name_ : anim_preview_entity_;
    if (!target.empty()) {
        auto it = runtime_.entity_map().entities.find(target);
        if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
            return it->second;
        }
    }
    for (const auto& b : runtime_.entity_map().skeleton_bindings) {
        if (runtime_.world().is_alive(b.entity)) {
            return b.entity;
        }
    }
    return ecs::Entity::null();
}

Status EditorApp::compile_and_preview_anim_graph(const animation::AnimGraph& graph) {
    if (auto vst = animation::validate_anim_graph(graph); !vst) {
        status_message_ = "AnimGraph invalid: " + vst.error().message;
        return vst;
    }
    uint64_t next_hash = animation::compute_anim_graph_hash(graph);

    const ecs::Entity ent = resolve_anim_preview_entity();
    if (ent.is_valid() && runtime_.animation()) {
        auto compiled = runtime_.compile_and_bind_anim_graph(ent, graph);
        if (!compiled) {
            status_message_ = "AnimGraph compile failed: " + compiled.error().message;
            return std::unexpected(compiled.error());
        }
        next_hash = compiled->graph_hash;
        (void)runtime_.animation()->scrub_anim_graph(ent, anim_scrub_time_sec_, runtime_.world());
    }
    active_anim_graph_id_ = next_hash;
    return {};
}

Status EditorApp::open_anim_graph(const std::filesystem::path& stanim_path,
                                  std::string_view preview_entity) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    auto loaded = animation::load_stanim(stanim_path);
    if (!loaded) {
        status_message_ = "Failed opening .stanim: " + loaded.error().message;
        return std::unexpected(loaded.error());
    }

    std::string next_preview_entity = preview_entity.empty() ? selected_entity_name_ : std::string(preview_entity);
    uint64_t next_hash = animation::compute_anim_graph_hash(*loaded);

    // Resolve candidate preview entity & compile/bind atomically BEFORE mutating any editor state
    ecs::Entity ent = ecs::Entity::null();
    if (!next_preview_entity.empty()) {
        auto it = runtime_.entity_map().entities.find(next_preview_entity);
        if (it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
            ent = it->second;
        }
    }
    if (!ent.is_valid()) {
        for (const auto& b : runtime_.entity_map().skeleton_bindings) {
            if (runtime_.world().is_alive(b.entity)) {
                ent = b.entity;
                break;
            }
        }
    }
    if (ent.is_valid() && runtime_.animation()) {
        auto compiled = runtime_.compile_and_bind_anim_graph(ent, *loaded);
        if (!compiled) {
            status_message_ = "AnimGraph compile failed: " + compiled.error().message;
            return std::unexpected(compiled.error());
        }
        next_hash = compiled->graph_hash;
        (void)runtime_.animation()->scrub_anim_graph(ent, 0.0f, runtime_.world());
    }

    anim_graph_ = std::move(*loaded);
    anim_graph_path_ = stanim_path;
    anim_preview_entity_ = std::move(next_preview_entity);
    anim_graph_loaded_ = true;
    anim_scrub_time_sec_ = 0.0f;
    active_anim_graph_id_ = next_hash;
    anim_graph_canvas_.reset_view();
    status_message_ = "Opened anim graph: " + anim_graph_.name;
    return {};
}

Status EditorApp::open_anim_graph_from_selected() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    auto try_open_entity = [&](const scene::SceneEntity& se) -> std::optional<Status> {
        if (se.skeleton && !se.skeleton->anim_graph_uri.empty()) {
            std::filesystem::path resolved;
            if (se.skeleton->anim_graph_uri.starts_with("asset://")) {
                if (auto r = asset_db_.resolve_uri(se.skeleton->anim_graph_uri, scene_base_dir())) {
                    resolved = *r;
                }
            } else {
                std::string_view raw = se.skeleton->anim_graph_uri;
                if (raw.starts_with("file://")) raw.remove_prefix(7);
                resolved = std::filesystem::path(raw);
                if (resolved.is_relative() && !scene_base_dir().empty()) {
                    resolved = (scene_base_dir() / resolved).lexically_normal();
                }
            }
            if (!resolved.empty()) {
                return open_anim_graph(resolved, se.name);
            }
        }
        return std::nullopt;
    };

    if (!selected_entity_name_.empty()) {
        if (const scene::SceneEntity* se = find_doc_entity(selected_entity_name_)) {
            if (auto st = try_open_entity(*se)) {
                return *st;
            }
        }
    }
    for (const scene::SceneEntity& se : runtime_.scene_doc().entities) {
        if (auto st = try_open_entity(se)) {
            return *st;
        }
    }

    std::string default_clip = "Idle";
    const ecs::Entity ent = resolve_anim_preview_entity();
    if (ent.is_valid() && runtime_.animation()) {
        if (const auto* sm = runtime_.world().get<ecs::SkinnedMeshComponent>(ent)) {
            if (const auto* sk = runtime_.animation()->get_skinned_asset(sm->skeleton_asset_id);
                sk && !sk->clips.empty() && !sk->clips[0].name.empty()) {
                default_clip = sk->clips[0].name;
            }
        }
    }

    animation::AnimGraph candidate = animation::make_default_anim_graph(
        selected_entity_name_.empty() ? "DefaultAnimGraph" : (selected_entity_name_ + "_Anim"),
        default_clip);
    uint64_t next_hash = animation::compute_anim_graph_hash(candidate);
    if (ent.is_valid() && runtime_.animation()) {
        auto compiled = runtime_.compile_and_bind_anim_graph(ent, candidate);
        if (!compiled) {
            status_message_ = "AnimGraph compile failed: " + compiled.error().message;
            return std::unexpected(compiled.error());
        }
        next_hash = compiled->graph_hash;
        (void)runtime_.animation()->scrub_anim_graph(ent, 0.0f, runtime_.world());
    }

    anim_graph_ = std::move(candidate);
    anim_graph_path_.clear();
    anim_preview_entity_ = selected_entity_name_;
    anim_graph_loaded_ = true;
    anim_scrub_time_sec_ = 0.0f;
    active_anim_graph_id_ = next_hash;
    anim_graph_canvas_.reset_view();
    status_message_ = "Anim graph ready: " + anim_graph_.name;
    return {};
}

Status EditorApp::apply_anim_graph_edit(const animation::AnimGraph& next_graph,
                                        std::string_view label,
                                        uint64_t merge_token) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorApp not initialized"));
    }
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot edit anim graph during Play mode"));
    }
    if (auto vst = animation::validate_anim_graph(next_graph); !vst) {
        status_message_ = "AnimGraph rejected: " + vst.error().message;
        return vst;
    }
    const bool prev_loaded = anim_graph_loaded_;
    const animation::AnimGraph prev_graph = prev_loaded ? anim_graph_ : animation::make_default_anim_graph();

    auto cmd = std::make_unique<ModifyAnimGraphCommand>(
        &anim_graph_,
        prev_graph,
        next_graph,
        std::string(label),
        merge_token,
        [this](const animation::AnimGraph& applied) -> Status {
            return compile_and_preview_anim_graph(applied);
        });

    auto ctx = make_command_context();
    if (auto st = undo_stack_.execute_and_push(std::move(cmd), ctx); !st) {
        if (!prev_loaded) {
            anim_graph_ = animation::AnimGraph{};
            anim_graph_loaded_ = false;
        }
        status_message_ = "AnimGraph edit failed: " + st.error().message;
        return st;
    }
    anim_graph_loaded_ = true;
    status_message_ = std::string(label);
    return {};
}

Status EditorApp::save_anim_graph(const std::filesystem::path& out_path) {
    if (!initialized_ || !anim_graph_loaded_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No active anim graph loaded"));
    }
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Cannot save anim graph during Play mode"));
    }
    const std::filesystem::path dst = out_path.empty() ? anim_graph_path_ : out_path;
    if (dst.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No target .stanim path specified"));
    }
    if (auto st = animation::save_stanim(dst, anim_graph_); !st) {
        status_message_ = "AnimGraph save failed: " + st.error().message;
        return st;
    }
    anim_graph_path_ = dst;
    status_message_ = "Saved " + dst.filename().string();
    return {};
}

bool EditorApp::set_anim_graph_float_param(std::string_view name, float value) noexcept {
    const ecs::Entity ent = resolve_anim_preview_entity();
    if (!ent.is_valid() || !runtime_.animation()) return false;
    auto* ag = runtime_.animation()->get_anim_graph(ent);
    if (!ag || !ag->set_float(name, value)) return false;
    if (!is_in_play_mode()) {
        runtime_.animation()->update(runtime_.world(), 1.0f / 60.0f);
    }
    return true;
}

bool EditorApp::set_anim_graph_bool_param(std::string_view name, bool value) noexcept {
    const ecs::Entity ent = resolve_anim_preview_entity();
    if (!ent.is_valid() || !runtime_.animation()) return false;
    auto* ag = runtime_.animation()->get_anim_graph(ent);
    if (!ag || !ag->set_bool(name, value)) return false;
    if (!is_in_play_mode()) {
        runtime_.animation()->update(runtime_.world(), 1.0f / 60.0f);
    }
    return true;
}

bool EditorApp::set_anim_graph_int_param(std::string_view name, int32_t value) noexcept {
    const ecs::Entity ent = resolve_anim_preview_entity();
    if (!ent.is_valid() || !runtime_.animation()) return false;
    auto* ag = runtime_.animation()->get_anim_graph(ent);
    if (!ag || !ag->set_int(name, value)) return false;
    if (!is_in_play_mode()) {
        runtime_.animation()->update(runtime_.world(), 1.0f / 60.0f);
    }
    return true;
}

bool EditorApp::trigger_anim_graph_param(std::string_view name) noexcept {
    const ecs::Entity ent = resolve_anim_preview_entity();
    if (!ent.is_valid() || !runtime_.animation()) return false;
    auto* ag = runtime_.animation()->get_anim_graph(ent);
    if (!ag || !ag->set_trigger(name)) return false;
    if (!is_in_play_mode()) {
        runtime_.animation()->update(runtime_.world(), 1.0f / 60.0f);
    }
    return true;
}

bool EditorApp::scrub_anim_graph_time(float time_sec) {
    if (!std::isfinite(time_sec)) return false;
    anim_scrub_time_sec_ = std::max(0.0f, time_sec);
    const ecs::Entity ent = resolve_anim_preview_entity();
    if (!ent.is_valid() || !runtime_.animation()) return false;
    return runtime_.animation()->scrub_anim_graph(ent, anim_scrub_time_sec_, runtime_.world());
}

std::string EditorApp::active_anim_graph_state() const {
    const ecs::Entity ent = resolve_anim_preview_entity();
    if (ent.is_valid() && runtime_.animation()) {
        if (const auto* ag = runtime_.animation()->get_anim_graph(ent)) {
            return std::string(ag->active_state_name());
        }
    }
    return {};
}

void EditorApp::build_anim_graph_ui() {
    if (!anim_graph_editor_visible_) {
        return;
    }
    if (!anim_graph_loaded_) {
        (void)open_anim_graph_from_selected();
    }

    const ecs::Entity preview_ent = resolve_anim_preview_entity();
    animation::AnimGraphInstance* live_inst =
        (preview_ent.is_valid() && runtime_.animation())
            ? runtime_.animation()->get_anim_graph(preview_ent)
            : nullptr;

    const UiRect vp = viewport_rect();
    const float pw = std::max(320.0f, vp.w - 16.0f);
    const float ph = std::max(210.0f, vp.h * 0.58f);
    const float px = vp.x + 8.0f;
    const float py = vp.y + vp.h - ph - 8.0f;

    const std::string cur_state = live_inst ? std::string(live_inst->active_state_name()) : std::string("None");
    const std::string title = std::format(
        "Anim Graph: {} | State: {} ({}N / {}L / {}T)",
        anim_graph_.name, cur_state,
        anim_graph_.nodes.size(), anim_graph_.links.size(), anim_graph_.transitions.size());
    ui_.begin_panel(title, px, py, pw, ph, pack_rgba(20, 24, 32, 244));

    const float bar_y = py + 26.0f;
    float bx = px + 8.0f;
    const bool locked = is_in_play_mode();

    auto next_node_id = [&]() -> uint32_t {
        uint32_t mx = 0u;
        for (const animation::AnimGraphNode& n : anim_graph_.nodes) {
            mx = std::max(mx, n.id);
        }
        return mx + 1u;
    };

    auto add_quick_node = [&](const char* id, const char* lbl, animation::AnimGraphNodeKind kind) {
        if (ui_.button(id, lbl, bx, bar_y, 62.0f, 20.0f) && !locked) {
            animation::AnimGraph next = anim_graph_;
            animation::AnimGraphNode nn{};
            nn.id = next_node_id();
            nn.kind = kind;
            nn.name = std::string(animation::anim_node_kind_name(kind)) + "_" + std::to_string(nn.id);
            nn.pos = Float2{110.0f + static_cast<float>((nn.id % 5u) * 40u),
                            70.0f + static_cast<float>((nn.id % 4u) * 35u)};
            nn.clip_index = 0u;
            next.nodes.push_back(std::move(nn));
            (void)apply_anim_graph_edit(next, std::string("Add ") + lbl);
        }
        bx += 66.0f;
    };

    add_quick_node("ag_add_st", "+State", animation::AnimGraphNodeKind::State);
    add_quick_node("ag_add_cl", "+Clip", animation::AnimGraphNodeKind::ClipSample);
    add_quick_node("ag_add_mk", "+Mask", animation::AnimGraphNodeKind::LayeredMask);
    add_quick_node("ag_add_ad", "+Add", animation::AnimGraphNodeKind::AdditiveBlend);
    add_quick_node("ag_add_ev", "+Event", animation::AnimGraphNodeKind::EventEmit);
    add_quick_node("ag_add_rm", "+RootM", animation::AnimGraphNodeKind::RootMotion);

    if (ui_.button("ag_del_node", "-Del", bx, bar_y, 46.0f, 20.0f) && !locked &&
        !anim_graph_canvas_.selected_nodes().empty()) {
        animation::AnimGraph next = anim_graph_;
        std::unordered_set<uint32_t> removed_ids;
        for (uint32_t sid : anim_graph_canvas_.selected_nodes()) {
            for (const animation::AnimGraphNode& n : next.nodes) {
                if (n.id == sid && n.kind != animation::AnimGraphNodeKind::OutputPose) {
                    removed_ids.insert(sid);
                    break;
                }
            }
        }
        if (!removed_ids.empty()) {
            std::erase_if(next.nodes, [&](const animation::AnimGraphNode& n) {
                return removed_ids.contains(n.id);
            });
            std::erase_if(next.links, [&](const animation::AnimGraphLink& l) {
                return removed_ids.contains(l.from_node) || removed_ids.contains(l.to_node);
            });
            std::erase_if(next.transitions, [&](const animation::AnimGraphTransition& t) {
                return removed_ids.contains(t.from_state_node) || removed_ids.contains(t.to_state_node);
            });
            anim_graph_canvas_.clear_selection();
            (void)apply_anim_graph_edit(next, "Delete Anim Node");
        }
    }

    if (!anim_graph_path_.empty() && ui_.button("ag_save", "Save", px + pw - 114.0f, bar_y, 50.0f, 20.0f) && !locked) {
        (void)save_anim_graph();
    }
    if (ui_.button("ag_close", "Close", px + pw - 58.0f, bar_y, 50.0f, 20.0f)) {
        anim_graph_editor_visible_ = false;
        ui_.end_panel();
        return;
    }

    // Live parameter sliders, checkboxes, int steppers, trigger buttons & timeline scrubber
    const float controls_h = 26.0f;
    const float param_y = bar_y + 24.0f;
    float sx = px + 8.0f;
    if (live_inst) {
        for (size_t i = 0; i < anim_graph_.params.size() && sx + 120.0f < px + pw - 210.0f; ++i) {
            const animation::AnimGraphParam& p = anim_graph_.params[i];
            const std::string wid = std::format("ag_param_{}", i);
            if (p.type == animation::AnimGraphParamType::Float) {
                float v = live_inst->get_float(p.name, p.float_val);
                if (ui_.slider_float(wid, p.name, sx, param_y, 126.0f, 20.0f, v, -1.0f, 2.0f)) {
                    (void)set_anim_graph_float_param(p.name, v);
                }
                sx += 132.0f;
            } else if (p.type == animation::AnimGraphParamType::Bool) {
                bool b = live_inst->get_bool(p.name, p.bool_val);
                if (ui_.checkbox(wid, p.name, sx, param_y, 92.0f, 20.0f, b)) {
                    (void)set_anim_graph_bool_param(p.name, b);
                }
                sx += 98.0f;
            } else if (p.type == animation::AnimGraphParamType::Int) {
                const int32_t iv = live_inst->get_int(p.name, p.int_val);
                if (ui_.button(wid, std::format("{}:{}", p.name, iv), sx, param_y, 84.0f, 20.0f)) {
                    (void)set_anim_graph_int_param(p.name, (iv + 1) % 4);
                }
                sx += 90.0f;
            } else if (p.type == animation::AnimGraphParamType::Trigger) {
                if (ui_.button(wid, p.name, sx, param_y, 76.0f, 20.0f, live_inst->is_trigger_pending(p.name))) {
                    (void)trigger_anim_graph_param(p.name);
                }
                sx += 82.0f;
            }
        }
    }

    // Live timeline scrubber slider on the right of the control bar
    float scrub_t = live_inst ? live_inst->state_time_sec() : anim_scrub_time_sec_;
    float scrub_max = 2.0f;
    if (live_inst && preview_ent.is_valid() && runtime_.animation()) {
        if (const auto* sm = runtime_.world().get<ecs::SkinnedMeshComponent>(preview_ent)) {
            if (const auto* sk = runtime_.animation()->get_skinned_asset(sm->skeleton_asset_id)) {
                scrub_max = std::max(0.25f, live_inst->state_duration_sec(sk->clips));
            }
        }
    }
    if (ui_.slider_float("ag_scrub", "Scrub", px + pw - 204.0f, param_y, 196.0f, 20.0f, scrub_t, 0.0f, scrub_max)) {
        (void)scrub_anim_graph_time(scrub_t);
    }

    const uint32_t active_state_nid = live_inst ? live_inst->active_state_node_id() : 0u;
    const uint32_t next_state_nid = live_inst ? live_inst->next_state_node_id() : 0u;

    auto header_color = [&](const animation::AnimGraphNode& n) -> uint32_t {
        if (n.id == active_state_nid && n.kind == animation::AnimGraphNodeKind::State) {
            return pack_rgba(44, 168, 92, 255); // Active state highlight
        }
        if (n.id == next_state_nid && n.kind == animation::AnimGraphNodeKind::State) {
            return pack_rgba(198, 148, 42, 255); // Crossfading target highlight
        }
        switch (n.kind) {
            case animation::AnimGraphNodeKind::OutputPose:    return pack_rgba(150, 56, 68, 255);
            case animation::AnimGraphNodeKind::State:         return pack_rgba(62, 108, 168, 255);
            case animation::AnimGraphNodeKind::BlendSpace1D:
            case animation::AnimGraphNodeKind::BlendSpace2D:
            case animation::AnimGraphNodeKind::MotionMatch:   return pack_rgba(52, 128, 132, 255);
            case animation::AnimGraphNodeKind::Inertialize:   return pack_rgba(92, 136, 174, 255);
            case animation::AnimGraphNodeKind::TwoBoneIK:
            case animation::AnimGraphNodeKind::FabrikIK:
            case animation::AnimGraphNodeKind::FootPlacementIK:
            case animation::AnimGraphNodeKind::AimIK:
            case animation::AnimGraphNodeKind::HandIK:        return pack_rgba(138, 84, 156, 255);
            case animation::AnimGraphNodeKind::LayeredMask:
            case animation::AnimGraphNodeKind::AdditiveBlend: return pack_rgba(156, 102, 46, 255);
            default:                                          return pack_rgba(68, 86, 118, 255);
        }
    };

    std::vector<NodeGraphNodeView> node_views;
    node_views.reserve(anim_graph_.nodes.size());
    for (const animation::AnimGraphNode& n : anim_graph_.nodes) {
        NodeGraphNodeView nv{};
        nv.id = n.id;
        nv.title = n.name;
        nv.subtitle = std::string(animation::anim_node_kind_name(n.kind));
        nv.pos = n.pos;
        nv.header_color = header_color(n);
        const auto pins = animation::describe_anim_node_pins(n.kind);
        for (const animation::AnimGraphPinDesc& p : pins) {
            NodeGraphPinView pv{};
            pv.name = std::string(p.name);
            pv.label = std::string(p.name);
            pv.type_id = 0u;
            pv.color = pack_rgba(135, 205, 255, 255);
            pv.is_output = p.is_output;
            if (p.is_output) nv.outputs.push_back(std::move(pv));
            else nv.inputs.push_back(std::move(pv));
        }
        if (n.kind == animation::AnimGraphNodeKind::State) {
            nv.inputs.push_back(NodeGraphPinView{"trans", "trans", 1u, pack_rgba(245, 195, 95, 255), false});
            nv.outputs.push_back(NodeGraphPinView{"trans", "trans", 1u, pack_rgba(245, 195, 95, 255), true});
        }
        node_views.push_back(std::move(nv));
    }

    std::vector<NodeGraphLinkView> link_views;
    link_views.reserve(anim_graph_.links.size() + anim_graph_.transitions.size());
    const uint32_t link_count = static_cast<uint32_t>(anim_graph_.links.size());
    for (size_t i = 0; i < anim_graph_.links.size(); ++i) {
        const animation::AnimGraphLink& lk = anim_graph_.links[i];
        link_views.push_back(NodeGraphLinkView{
            static_cast<uint32_t>(i + 1u),
            lk.from_node, lk.from_pin,
            lk.to_node, lk.to_pin,
            pack_rgba(135, 205, 255, 235)
        });
    }
    for (size_t i = 0; i < anim_graph_.transitions.size(); ++i) {
        const animation::AnimGraphTransition& tr = anim_graph_.transitions[i];
        const bool is_live_tr = (tr.from_state_node == active_state_nid && tr.to_state_node == next_state_nid);
        link_views.push_back(NodeGraphLinkView{
            link_count + static_cast<uint32_t>(i + 1u),
            tr.from_state_node, "trans",
            tr.to_state_node, "trans",
            is_live_tr ? pack_rgba(105, 245, 150, 255) : pack_rgba(245, 195, 95, 220)
        });
    }

    NodeGraphCallbacks cbs{};
    cbs.can_connect = [this](uint32_t from_n, std::string_view from_p,
                             uint32_t to_n, std::string_view to_p) -> bool {
        if (from_p == "trans" || to_p == "trans") {
            if (from_p != "trans" || to_p != "trans" || from_n == to_n) return false;
            animation::AnimGraph cand = anim_graph_;
            cand.transitions.push_back(animation::AnimGraphTransition{from_n, to_n, 0.2f, true, 1.0f, {}});
            return static_cast<bool>(animation::validate_anim_graph(cand));
        }
        if (animation::would_create_anim_cycle(anim_graph_, from_n, to_n)) {
            return false;
        }
        animation::AnimGraph cand = anim_graph_;
        std::erase_if(cand.links, [&](const animation::AnimGraphLink& l) {
            return l.to_node == to_n && l.to_pin == to_p;
        });
        cand.links.push_back(animation::AnimGraphLink{from_n, std::string(from_p), to_n, std::string(to_p)});
        return static_cast<bool>(animation::validate_anim_graph(cand));
    };

    const UiRect canvas_rect{px + 6.0f, bar_y + 26.0f + controls_h, pw - 12.0f, std::max(80.0f, ph - 58.0f - controls_h)};
    const NodeGraphInteraction inter = anim_graph_canvas_.draw_and_update(
        ui_, runtime_.input(), canvas_rect, node_views, link_views, cbs, locked);

    if (!locked) {
        if (inter.nodes_moved && !inter.moved_nodes.empty()) {
            if (anim_drag_merge_token_ == 0u) {
                anim_drag_merge_token_ = undo_stack_.begin_merge_group();
            }
            animation::AnimGraph next = anim_graph_;
            for (const auto& [nid, new_pos] : inter.moved_nodes) {
                for (animation::AnimGraphNode& n : next.nodes) {
                    if (n.id == nid) {
                        n.pos = new_pos;
                        break;
                    }
                }
            }
            (void)apply_anim_graph_edit(next, "Move Anim Node", anim_drag_merge_token_);
        }
        if (inter.drag_finished) {
            anim_drag_merge_token_ = 0u;
            undo_stack_.end_merge_group();
        }
        if (inter.link_created) {
            animation::AnimGraph next = anim_graph_;
            if (inter.new_link_from_pin == "trans" && inter.new_link_to_pin == "trans") {
                next.transitions.push_back(animation::AnimGraphTransition{
                    inter.new_link_from_node, inter.new_link_to_node, 0.2f, true, 1.0f, {}
                });
                (void)apply_anim_graph_edit(next, "Add Anim Transition");
            } else {
                std::erase_if(next.links, [&](const animation::AnimGraphLink& l) {
                    return l.to_node == inter.new_link_to_node && l.to_pin == inter.new_link_to_pin;
                });
                next.links.push_back(animation::AnimGraphLink{
                    inter.new_link_from_node, inter.new_link_from_pin,
                    inter.new_link_to_node, inter.new_link_to_pin
                });
                (void)apply_anim_graph_edit(next, "Connect Anim Wire");
            }
        } else if (inter.link_rejected) {
            status_message_ = "Anim wire rejected (cycle or pin mismatch)";
        } else if (inter.link_deleted && inter.deleted_link_id >= 1u) {
            animation::AnimGraph next = anim_graph_;
            if (inter.deleted_link_id <= link_count) {
                next.links.erase(next.links.begin() + static_cast<ptrdiff_t>(inter.deleted_link_id - 1u));
                (void)apply_anim_graph_edit(next, "Disconnect Anim Wire");
            } else {
                const uint32_t tidx = inter.deleted_link_id - link_count - 1u;
                if (tidx < next.transitions.size()) {
                    next.transitions.erase(next.transitions.begin() + static_cast<ptrdiff_t>(tidx));
                    (void)apply_anim_graph_edit(next, "Remove Anim Transition");
                }
            }
        }
    }

    ui_.end_panel();
}

void EditorApp::set_timeline_editor_visible(bool visible) noexcept {
    timeline_editor_visible_ = visible;
    if (visible && !timeline_loaded_) {
        (void)open_sequence_from_scene();
    }
}

Status EditorApp::sync_timeline_to_runtime(bool preserve_scrub_pose) {
    if (!initialized_ || !timeline_loaded_) {
        return {};
    }
    const bool was_overridden = runtime_.sequence_player().camera_overridden();
    const float prev_t = std::clamp(timeline_scrub_time_sec_, 0.0f, timeline_sequence_.duration_sec);
    if (auto st = runtime_.load_sequence_document(timeline_sequence_, timeline_path_.generic_string()); !st) {
        return st;
    }
    timeline_scrub_time_sec_ = prev_t;
    if (preserve_scrub_pose && was_overridden) {
        if (auto st = runtime_.seek_sequence(prev_t, false); !st) {
            return st;
        }
    }
    return {};
}

Status EditorApp::open_sequence(const std::filesystem::path& stseq_path) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    auto res = scene::load_stseq(stseq_path);
    if (!res) {
        status_message_ = "Sequence load failed: " + res.error().message;
        return std::unexpected(res.error());
    }
    stop_sequence();
    timeline_sequence_ = std::move(*res);
    timeline_path_ = stseq_path;
    timeline_loaded_ = true;
    timeline_scrub_time_sec_ = 0.0f;
    if (auto st = sync_timeline_to_runtime(false); !st) {
        return st;
    }
    status_message_ = "Opened sequence: " + timeline_sequence_.name;
    return {};
}

Status EditorApp::open_sequence_from_scene() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    if (!runtime_.scene_doc().settings.intro_sequence.empty()) {
        std::filesystem::path p(runtime_.scene_doc().settings.intro_sequence);
        if (p.is_relative() && !scene_base_dir().empty()) {
            p = scene_base_dir() / p;
        }
        std::error_code ec;
        if (std::filesystem::exists(p, ec) && std::filesystem::is_regular_file(p, ec)) {
            return open_sequence(p);
        }
    }
    // Create a clean default editable sequence if scene has no authored intro_sequence
    stop_sequence();
    scene::SequenceDocument def{};
    def.name = runtime_.scene_doc().name.empty() ? "EditorSequence" : (runtime_.scene_doc().name + "_Seq");
    def.duration_sec = 2.0f;
    def.loop = false;
    def.camera_rail = {
        scene::CameraRailKey{0.0f, Float3{-6.0f, 4.5f, 10.0f}, Float3{0.0f, 1.0f, 0.0f}, 56.0f},
        scene::CameraRailKey{2.0f, Float3{6.0f, 4.5f, 10.0f}, Float3{0.0f, 1.0f, 0.0f}, 56.0f}
    };
    timeline_sequence_ = std::move(def);
    timeline_path_.clear();
    timeline_loaded_ = true;
    timeline_scrub_time_sec_ = 0.0f;
    if (auto st = sync_timeline_to_runtime(false); !st) {
        return st;
    }
    status_message_ = "Created timeline sequence: " + timeline_sequence_.name;
    return {};
}

Status EditorApp::apply_sequence_edit(const scene::SequenceDocument& next_seq,
                                      std::string_view label,
                                      uint64_t merge_token) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::EditorError,
                                          "Cannot edit timeline sequence during Play mode"));
    }
    if (!timeline_loaded_) {
        if (auto st = open_sequence_from_scene(); !st) {
            return st;
        }
    }
    auto cmd = std::make_unique<ModifySequenceCommand>(
        &timeline_sequence_,
        timeline_sequence_,
        next_seq,
        std::string(label),
        merge_token,
        [this](const scene::SequenceDocument&) -> Status {
            return sync_timeline_to_runtime(true);
        });
    return execute_undoable(std::move(cmd), label);
}

Status EditorApp::save_sequence(const std::filesystem::path& out_path) {
    if (!initialized_ || !timeline_loaded_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "No timeline sequence loaded"));
    }
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::EditorError,
                                          "Stop Play mode before saving sequence"));
    }
    const std::filesystem::path dst = out_path.empty() ? timeline_path_ : out_path;
    if (dst.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No sequence file path specified"));
    }
    Status st = scene::save_stseq(dst, timeline_sequence_);
    if (st) {
        timeline_path_ = dst;
        status_message_ = "Saved sequence: " + dst.filename().string();
    } else {
        status_message_ = "Sequence save failed: " + st.error().message;
    }
    return st;
}

Status EditorApp::scrub_sequence_time(float time_sec) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    if (!timeline_loaded_) {
        if (auto st = open_sequence_from_scene(); !st) {
            return st;
        }
    }
    if (!std::isfinite(time_sec)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Scrub time must be finite"));
    }
    timeline_preview_playing_ = false;
    runtime_.pause_sequence();
    timeline_scrub_time_sec_ = std::clamp(time_sec, 0.0f, timeline_sequence_.duration_sec);
    if (!runtime_.sequence_player().is_loaded()) {
        if (auto st = sync_timeline_to_runtime(false); !st) {
            return st;
        }
    }
    runtime_.set_suppress_sequence_subtitles(!is_in_play_mode());
    return runtime_.seek_sequence(timeline_scrub_time_sec_, false);
}

Status EditorApp::play_sequence(bool restart_from_zero) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    if (!timeline_loaded_) {
        if (auto st = open_sequence_from_scene(); !st) {
            return st;
        }
    }
    if (!runtime_.sequence_player().is_loaded()) {
        if (auto st = sync_timeline_to_runtime(false); !st) {
            return st;
        }
    }
    if (!restart_from_zero && timeline_scrub_time_sec_ > 0.0f &&
        timeline_scrub_time_sec_ < timeline_sequence_.duration_sec) {
        (void)runtime_.seek_sequence(timeline_scrub_time_sec_, false);
    }
    if (auto st = runtime_.play_sequence(restart_from_zero); !st) {
        return st;
    }
    timeline_preview_playing_ = runtime_.sequence_player().is_playing();
    timeline_scrub_time_sec_ = runtime_.sequence_player().time_sec();
    status_message_ = "Playing timeline preview";
    return {};
}

void EditorApp::pause_sequence() noexcept {
    timeline_preview_playing_ = false;
    runtime_.pause_sequence();
    status_message_ = "Paused timeline preview";
}

void EditorApp::stop_sequence() noexcept {
    timeline_preview_playing_ = false;
    timeline_scrub_time_sec_ = 0.0f;
    if (initialized_) {
        runtime_.stop_sequence();
        if (!is_in_play_mode()) {
            ensure_editor_camera();
            viewport_.sync_to_camera_entity(runtime_.world(), editor_camera_entity_);
        }
    }
    status_message_ = "Stopped timeline preview";
}

void EditorApp::build_timeline_ui() {
    if (!timeline_editor_visible_) {
        return;
    }
    if (!timeline_loaded_) {
        (void)open_sequence_from_scene();
    }

    const UiRect vp = viewport_rect();
    const float pw = std::max(340.0f, vp.w - 12.0f);
    const float ph = std::clamp(
        vp.h * (timeline_state_.curve_editor_open ? 0.56f : 0.49f),
        196.0f,
        std::min(296.0f, std::max(196.0f, vp.h - 72.0f)));
    const float px = vp.x + 6.0f;
    const float py = vp.y + vp.h - ph - 6.0f;
    const bool compact = (pw < 560.0f);
    const bool locked = is_in_play_mode();
    const float dur = std::max(0.05f, timeline_sequence_.duration_sec);

    const float cur_t = runtime_.sequence_player().is_loaded()
        ? runtime_.sequence_player().time_sec()
        : timeline_scrub_time_sec_;

    // Validate current selection or auto-select first available keyframe for immediate Curve/Inspector display
    if (!is_timeline_selection_valid(timeline_sequence_, timeline_state_.selection)) {
        timeline_state_.selection = TimelineKeySelection{};
        if (!timeline_sequence_.camera_rig.empty()) {
            timeline_state_.selection = {TimelineTrackKind::CameraRig, 0u, 0u, true};
        } else if (!timeline_sequence_.post_process_keys.empty()) {
            timeline_state_.selection = {TimelineTrackKind::PostProcess, 0u, 0u, true};
        } else if (!timeline_sequence_.camera_rail.empty()) {
            timeline_state_.selection = {TimelineTrackKind::CameraRail, 0u, 0u, true};
        } else if (!timeline_sequence_.camera_cuts.empty()) {
            timeline_state_.selection = {TimelineTrackKind::CameraCut, 0u, 0u, true};
        } else if (!timeline_sequence_.subtitles.empty()) {
            timeline_state_.selection = {TimelineTrackKind::Subtitle, 0u, 0u, true};
        }
    }

    // -------------------------------------------------------------------------
    // 1. Viewport Letterbox, Safe-Frame Guides & Subtitle Preview Overlay
    //    (Clipped strictly to visible 3D viewport band ABOVE the Timeline panel!)
    // -------------------------------------------------------------------------
    if (timeline_state_.show_guides) {
        const float vis_x = vp.x;
        const float vis_y = vp.y;
        const float vis_w = vp.w;
        const float vis_h = std::max(48.0f, py - vp.y - 4.0f);
        if (vis_w > 60.0f && vis_h > 48.0f) {
            ui_.push_clip_rect(vis_x, vis_y, vis_w, vis_h);
            const scene::EvaluatedPostProcess pp = scene::evaluate_post_process_track(timeline_sequence_, cur_t);
            const float cur_aspect = vis_w / std::max(1.0f, vis_h);
            const float target_aspect = (pp.active && pp.letterbox_aspect > 0.0f) ? pp.letterbox_aspect : 0.0f;

            float frame_x = vis_x;
            float frame_y = vis_y;
            float frame_w = vis_w;
            float frame_h = vis_h;
            if (target_aspect > cur_aspect + 0.01f) {
                const float active_h = vis_w / target_aspect;
                const float bar_h = std::max(4.0f, (vis_h - active_h) * 0.5f);
                ui_.add_rect_filled(vis_x, vis_y, vis_w, bar_h, pack_rgba(6, 7, 10, 210));
                ui_.add_rect_filled(vis_x, vis_y + vis_h - bar_h, vis_w, bar_h, pack_rgba(6, 7, 10, 210));
                frame_y = vis_y + bar_h;
                frame_h = std::max(24.0f, vis_h - 2.0f * bar_h);
            } else if (target_aspect > 0.25f && target_aspect < cur_aspect - 0.01f) {
                const float active_w = vis_h * target_aspect;
                const float bar_w = std::max(4.0f, (vis_w - active_w) * 0.5f);
                ui_.add_rect_filled(vis_x, vis_y, bar_w, vis_h, pack_rgba(6, 7, 10, 210));
                ui_.add_rect_filled(vis_x + vis_w - bar_w, vis_y, bar_w, vis_h, pack_rgba(6, 7, 10, 210));
                frame_x = vis_x + bar_w;
                frame_w = std::max(40.0f, vis_w - 2.0f * bar_w);
            }

            // Action-safe (90%) and Title-safe (80%) framing guides
            const float ax = frame_x + frame_w * 0.05f;
            const float ay = frame_y + frame_h * 0.05f;
            const float aw = frame_w * 0.90f;
            const float ah = frame_h * 0.90f;
            ui_.add_rect_border(ax, ay, aw, ah, 1.0f, pack_rgba(88, 200, 245, 115));

            const float tx = frame_x + frame_w * 0.10f;
            const float ty = frame_y + frame_h * 0.10f;
            const float tw = frame_w * 0.80f;
            const float th = frame_h * 0.80f;
            ui_.add_rect_border(tx, ty, tw, th, 1.0f, pack_rgba(242, 204, 98, 100));

            // Compact framing readout pill in upper-right of viewport (avoids left-side plugin panels)
            const std::string badge = compact
                ? ((target_aspect > 0.0f)
                       ? std::format("{:.2f}:1 @{}f", target_aspect, timeline_state_.snap_fps)
                       : std::format("SAFE @{}f", timeline_state_.snap_fps))
                : ((target_aspect > 0.0f)
                       ? std::format("{:.2f}:1 | {} @{}f", target_aspect, format_timeline_timecode(cur_t, timeline_state_.snap_fps), timeline_state_.snap_fps)
                       : std::format("SAFE 90/80 | {} @{}f", format_timeline_timecode(cur_t, timeline_state_.snap_fps), timeline_state_.snap_fps));
            const float badge_w = std::min(vis_w - 16.0f, static_cast<float>(badge.size()) * 8.0f + 16.0f);
            const float badge_x = vis_x + vis_w - badge_w - 8.0f;
            ui_.add_rect_filled(badge_x, vis_y + 6.0f, badge_w, 20.0f, pack_rgba(12, 16, 24, 215));
            ui_.add_rect_border(badge_x, vis_y + 6.0f, badge_w, 20.0f, 1.0f, pack_rgba(88, 200, 245, 175));
            ui_.add_text(badge_x + 8.0f, vis_y + 12.0f, badge, pack_rgba(215, 236, 255, 255), 1.0f);

            // Live Subtitle Preview Banner centered cleanly above the Timeline panel
            runtime_.set_suppress_sequence_subtitles(!is_in_play_mode());
            const auto subs = scene::evaluate_sequence_subtitles(timeline_sequence_, cur_t);
            if (!subs.empty()) {
                std::string sub_line = subs[0].speaker.empty()
                    ? subs[0].text
                    : (subs[0].speaker + ": " + subs[0].text);
                const size_t max_chars = static_cast<size_t>(std::max(14.0f, std::floor((vis_w - 40.0f) / 8.0f)));
                if (sub_line.size() > max_chars && max_chars > 4u) {
                    sub_line.resize(max_chars - 3u);
                    sub_line += "...";
                }
                const float sub_h = 22.0f;
                const float sub_w = std::min(vis_w - 16.0f, std::max(120.0f, static_cast<float>(sub_line.size()) * 8.0f + 20.0f));
                const float sub_x = vis_x + (vis_w - sub_w) * 0.5f;
                const float sub_y = std::max(vis_y + 28.0f, vis_y + vis_h - sub_h - 6.0f);
                ui_.add_rect_filled(sub_x, sub_y, sub_w, sub_h, pack_rgba(10, 12, 18, 232));
                ui_.add_rect_border(sub_x, sub_y, sub_w, sub_h, 1.2f, pack_rgba(226, 192, 108, 235));
                const uint32_t scol = pack_rgba(
                    static_cast<uint8_t>(std::clamp(subs[0].color.x * 255.0f, 0.0f, 255.0f)),
                    static_cast<uint8_t>(std::clamp(subs[0].color.y * 255.0f, 0.0f, 255.0f)),
                    static_cast<uint8_t>(std::clamp(subs[0].color.z * 255.0f, 0.0f, 255.0f)),
                    255u);
                ui_.add_text(sub_x + 10.0f, sub_y + (sub_h - 8.0f) * 0.5f, sub_line, scol, 1.0f);
            }
            ui_.pop_clip_rect();
        }
    }

    // -------------------------------------------------------------------------
    // 2. Main Interactive Timeline & Curve Editor Panel
    // -------------------------------------------------------------------------
    const std::string cur_tc = format_timeline_timecode(cur_t, timeline_state_.snap_fps);
    const std::string dur_tc = format_timeline_timecode(timeline_sequence_.duration_sec, timeline_state_.snap_fps);
    std::string seq_label = timeline_sequence_.name;
    if (compact && seq_label.size() > 16u) {
        seq_label.resize(15u);
        seq_label += "~";
    }
    const std::string title = std::format("Timeline: {} | {} / {}", seq_label, cur_tc, dur_tc);
    ui_.begin_panel(title, px, py, pw, ph, pack_rgba(16, 20, 28, 248));

    // Row 1: Transport, FPS Snap, Curves toggle, Guides toggle, +Key, -Del, Save, Close
    const float r1_y = py + 24.0f;
    const float btn_h = 19.0f;
    float bx = px + 6.0f;
    const float gap = compact ? 3.0f : 4.0f;

    auto next_btn = [&](std::string_view id, std::string_view lbl_full, std::string_view lbl_cmp,
                        float w_full, float w_cmp, bool active = false) -> bool {
        const float bw = compact ? w_cmp : w_full;
        const bool clicked = ui_.button(id, compact ? lbl_cmp : lbl_full, bx, r1_y, bw, btn_h, active);
        bx += bw + gap;
        return clicked;
    };

    if (next_btn("tl_play", "Play", "Ply", 42.0f, 32.0f, timeline_preview_playing_)) {
        (void)play_sequence(false);
    }
    if (next_btn("tl_pause", "Pause", "Pau", 46.0f, 32.0f, runtime_.sequence_player().is_paused())) {
        pause_sequence();
    }
    if (next_btn("tl_stop", "Stop", "Stp", 40.0f, 32.0f)) {
        stop_sequence();
    }

    const std::string fps_lbl_full = std::format("{}fps", timeline_state_.snap_fps);
    const std::string fps_lbl_cmp = std::format("{}f", timeline_state_.snap_fps);
    if (next_btn("tl_fps", fps_lbl_full, fps_lbl_cmp, 46.0f, 30.0f, false)) {
        timeline_state_.snap_fps = next_timeline_snap_fps(timeline_state_.snap_fps);
    }
    if (next_btn("tl_snap", "Snap", "Snp", 42.0f, 32.0f, timeline_state_.snap_enabled)) {
        timeline_state_.snap_enabled = !timeline_state_.snap_enabled;
    }
    if (next_btn("tl_curves", "Curves", "Crv", 54.0f, 34.0f, timeline_state_.curve_editor_open)) {
        timeline_state_.curve_editor_open = !timeline_state_.curve_editor_open;
    }
    if (next_btn("tl_guides", "Guides", "Gde", 52.0f, 34.0f, timeline_state_.show_guides)) {
        timeline_state_.show_guides = !timeline_state_.show_guides;
    }
    if (next_btn("tl_add_key", "+Key", "+K", 40.0f, 26.0f) && !locked) {
        scene::SequenceDocument next = timeline_sequence_;
        const float kt = snap_timeline_time(cur_t, next.duration_sec, timeline_state_.snap_fps, timeline_state_.snap_enabled);
        if (!next.camera_rig.empty() || timeline_state_.selection.kind == TimelineTrackKind::CameraRig) {
            const scene::EvaluatedCamera cur_cam = scene::evaluate_sequence_camera(next, kt);
            scene::CameraRigKey nk{};
            nk.time_sec = kt;
            nk.mode = (!next.camera_rig.empty()) ? next.camera_rig.front().mode : scene::CameraRigMode::Rail;
            nk.pos = cur_cam.pos;
            nk.look_at = cur_cam.look_at;
            nk.fov_deg = std::clamp(cur_cam.fov_deg, 10.0f, 120.0f);
            nk.roll_deg = cur_cam.roll_deg;
            nk.tangent.mode = scene::TangentMode::ClampedAuto;
            nk.curve_mode = scene::CurveInterpMode::Hermite;
            auto it = std::upper_bound(next.camera_rig.begin(), next.camera_rig.end(), kt,
                                       [](float val, const scene::CameraRigKey& k) { return val < k.time_sec; });
            const size_t ins = static_cast<size_t>(std::distance(next.camera_rig.begin(), it));
            next.camera_rig.insert(it, nk);
            if (apply_sequence_edit(next, "Add Camera Rig Key")) {
                timeline_state_.selection = {TimelineTrackKind::CameraRig, 0u, ins, true};
            }
        } else {
            const scene::EvaluatedCamera cur_cam = scene::evaluate_sequence_camera(next, kt);
            scene::CameraRailKey nk{};
            nk.time_sec = kt;
            nk.pos = (cur_cam.mode == scene::EvaluatedCameraMode::Rail) ? cur_cam.pos : Float3{0.0f, 4.0f, 10.0f};
            nk.look_at = (cur_cam.mode == scene::EvaluatedCameraMode::Rail) ? cur_cam.look_at : Float3{0.0f, 1.0f, 0.0f};
            nk.fov_deg = (cur_cam.mode == scene::EvaluatedCameraMode::Rail) ? cur_cam.fov_deg : 56.0f;
            auto it = std::upper_bound(next.camera_rail.begin(), next.camera_rail.end(), kt,
                                       [](float val, const scene::CameraRailKey& k) { return val < k.time_sec; });
            const size_t ins = static_cast<size_t>(std::distance(next.camera_rail.begin(), it));
            next.camera_rail.insert(it, nk);
            if (apply_sequence_edit(next, "Add Camera Rail Key")) {
                timeline_state_.selection = {TimelineTrackKind::CameraRail, 0u, ins, true};
            }
        }
    }
    if (next_btn("tl_del_key", "-Del", "-D", 38.0f, 26.0f) && !locked) {
        scene::SequenceDocument next = timeline_sequence_;
        bool changed = false;
        if (is_timeline_selection_valid(next, timeline_state_.selection)) {
            changed = delete_timeline_key(next, timeline_state_.selection);
        } else if (!next.event_cues.empty()) {
            next.event_cues.pop_back();
            changed = true;
        } else if (next.camera_rail.size() > 1u) {
            next.camera_rail.pop_back();
            changed = true;
        }
        if (changed) {
            (void)apply_sequence_edit(next, "Delete Timeline Key");
            timeline_state_.selection.valid = false;
        }
    }

    const float close_w = compact ? 22.0f : 44.0f;
    const float save_w = compact ? 34.0f : 44.0f;
    if (!timeline_path_.empty() &&
        ui_.button("tl_save", compact ? "Sav" : "Save", px + pw - close_w - save_w - 10.0f, r1_y, save_w, btn_h) &&
        !locked) {
        (void)save_sequence();
    }
    if (ui_.button("tl_close", compact ? "X" : "Close", px + pw - close_w - 6.0f, r1_y, close_w, btn_h)) {
        stop_sequence();
        timeline_editor_visible_ = false;
        ui_.end_panel();
        return;
    }

    // Row 2: Timecode readout + Frame-Snapped Scrubber Slider
    const float r2_y = r1_y + 22.0f;
    const float r2_h = 20.0f;
    const std::string tc_readout = std::format("{} {}f", cur_tc, timeline_state_.snap_fps);
    const float tc_box_w = std::max(compact ? 108.0f : 114.0f, static_cast<float>(tc_readout.size()) * 8.0f + 12.0f);
    ui_.add_rect_filled(px + 6.0f, r2_y, tc_box_w, r2_h, pack_rgba(10, 14, 22, 240));
    ui_.add_rect_border(px + 6.0f, r2_y, tc_box_w, r2_h, 1.0f, pack_rgba(70, 95, 130, 210));
    ui_.add_text(px + 12.0f, r2_y + (r2_h - 8.0f) * 0.5f, tc_readout, pack_rgba(135, 225, 255, 255), 1.0f);
    float scrub_t = cur_t;
    if (ui_.slider_float("tl_scrub", compact ? "t" : "Scrub",
                         px + 10.0f + tc_box_w, r2_y, pw - tc_box_w - 16.0f, r2_h,
                         scrub_t, 0.0f, dur)) {
        const float snapped = snap_timeline_time(scrub_t, dur, timeline_state_.snap_fps, timeline_state_.snap_enabled);
        (void)scrub_sequence_time(snapped);
    }

    // Row 3: Keyframe Inspector Strip (Selection, Time, Tangent Mode, Value)
    const float r3_y = r2_y + 23.0f;
    const float r3_h = 22.0f;
    ui_.add_rect_filled(px + 6.0f, r3_y, pw - 12.0f, r3_h, pack_rgba(22, 27, 38, 235));
    ui_.add_rect_border(px + 6.0f, r3_y, pw - 12.0f, r3_h, 1.0f, pack_rgba(52, 66, 92, 210));
    float ix = px + 10.0f;
    if (is_timeline_selection_valid(timeline_sequence_, timeline_state_.selection)) {
        const auto& sel = timeline_state_.selection;
        const std::string sel_txt = std::format("{}#{}", timeline_track_kind_label(sel.kind), sel.key_index);
        ui_.add_text(ix, r3_y + (r3_h - 8.0f) * 0.5f, sel_txt, pack_rgba(245, 206, 102, 255), 1.0f);
        ix += std::max(compact ? 72.0f : 86.0f, static_cast<float>(sel_txt.size()) * 8.0f + 8.0f);

        float key_t = get_selected_key_time(timeline_sequence_, sel);
        const float t_w = compact ? 86.0f : 122.0f;
        if (ui_.drag_float("tl_k_time", "t", ix, r3_y + 2.0f, t_w, 18.0f, key_t, 0.01f, 0.0f, dur) && !locked) {
            scene::SequenceDocument next = timeline_sequence_;
            if (move_timeline_key_time(next, sel, key_t, timeline_state_.snap_fps, timeline_state_.snap_enabled)) {
                if (timeline_state_.drag_merge_token == 0u) {
                    timeline_state_.drag_merge_token = undo_stack_.begin_merge_group();
                }
                (void)apply_sequence_edit(next, "Move Keyframe Time", timeline_state_.drag_merge_token);
            }
        }
        ix += t_w + 4.0f;

        scene::SequenceDocument tmp_probe = timeline_sequence_;
        if (const scene::KeyTangent* kt = get_selected_key_tangent_mut(tmp_probe, sel)) {
            auto short_tan = [](scene::TangentMode m) noexcept -> std::string_view {
                switch (m) {
                    case scene::TangentMode::Auto:        return "auto";
                    case scene::TangentMode::ClampedAuto: return "clmp";
                    case scene::TangentMode::Linear:      return "lin";
                    case scene::TangentMode::Step:        return "step";
                    case scene::TangentMode::Broken:      return "brk";
                }
                return "auto";
            };
            const std::string tm_lbl = compact
                ? std::format("T:{}", short_tan(kt->mode))
                : std::format("Tan:{}", scene::tangent_mode_name(kt->mode).substr(0, 7u));
            const float tm_w = compact ? 64.0f : 108.0f;
            if (ui_.button("tl_k_tan", tm_lbl, ix, r3_y + 2.0f, tm_w, 18.0f, kt->mode != scene::TangentMode::Linear) && !locked) {
                scene::SequenceDocument next = timeline_sequence_;
                if (cycle_timeline_key_tangent_mode(next, sel)) {
                    (void)apply_sequence_edit(next, "Cycle Key Tangent Mode");
                }
            }
            ix += tm_w + 4.0f;
        }

        // Primary scalar value edit for the selected keyframe
        const float val_w = std::max(72.0f, std::min(compact ? 114.0f : 156.0f, (px + pw - 10.0f) - ix));
        if (val_w >= 72.0f && !locked) {
            if (sel.kind == TimelineTrackKind::CameraRig) {
                float fov = timeline_sequence_.camera_rig[sel.key_index].fov_deg;
                if (ui_.drag_float("tl_k_val", "FOV", ix, r3_y + 2.0f, val_w, 18.0f, fov, 0.25f, 15.0f, 120.0f)) {
                    scene::SequenceDocument next = timeline_sequence_;
                    next.camera_rig[sel.key_index].fov_deg = fov;
                    if (timeline_state_.drag_merge_token == 0u) timeline_state_.drag_merge_token = undo_stack_.begin_merge_group();
                    (void)apply_sequence_edit(next, "Edit Rig FOV", timeline_state_.drag_merge_token);
                }
            } else if (sel.kind == TimelineTrackKind::PostProcess) {
                float exp = timeline_sequence_.post_process_keys[sel.key_index].exposure;
                if (ui_.drag_float("tl_k_val", "Exp", ix, r3_y + 2.0f, val_w, 18.0f, exp, 0.02f, 0.05f, 8.0f)) {
                    scene::SequenceDocument next = timeline_sequence_;
                    next.post_process_keys[sel.key_index].exposure = exp;
                    if (timeline_state_.drag_merge_token == 0u) timeline_state_.drag_merge_token = undo_stack_.begin_merge_group();
                    (void)apply_sequence_edit(next, "Edit Post Exposure", timeline_state_.drag_merge_token);
                }
            } else if (sel.kind == TimelineTrackKind::CameraCut) {
                float bd = timeline_sequence_.camera_cuts[sel.key_index].blend_duration_sec;
                if (ui_.drag_float("tl_k_val", "Bld", ix, r3_y + 2.0f, val_w, 18.0f, bd, 0.02f, 0.0f, dur)) {
                    scene::SequenceDocument next = timeline_sequence_;
                    next.camera_cuts[sel.key_index].blend_duration_sec = bd;
                    if (timeline_state_.drag_merge_token == 0u) timeline_state_.drag_merge_token = undo_stack_.begin_merge_group();
                    (void)apply_sequence_edit(next, "Edit Cut Blend", timeline_state_.drag_merge_token);
                }
            } else if (sel.kind == TimelineTrackKind::MaterialParam) {
                float vx = timeline_sequence_.material_param_tracks[sel.track_index].keys[sel.key_index].value.x;
                if (ui_.drag_float("tl_k_val", "Val", ix, r3_y + 2.0f, val_w, 18.0f, vx, 0.02f, -10.0f, 10.0f)) {
                    scene::SequenceDocument next = timeline_sequence_;
                    next.material_param_tracks[sel.track_index].keys[sel.key_index].value.x = vx;
                    if (timeline_state_.drag_merge_token == 0u) timeline_state_.drag_merge_token = undo_stack_.begin_merge_group();
                    (void)apply_sequence_edit(next, "Edit MatParam Key", timeline_state_.drag_merge_token);
                }
            } else if (sel.kind == TimelineTrackKind::AnimBlend) {
                float lw = timeline_sequence_.anim_blend_tracks[sel.track_index].keys[sel.key_index].layer_weight;
                if (ui_.drag_float("tl_k_val", "Wgt", ix, r3_y + 2.0f, val_w, 18.0f, lw, 0.01f, 0.0f, 1.0f)) {
                    scene::SequenceDocument next = timeline_sequence_;
                    next.anim_blend_tracks[sel.track_index].keys[sel.key_index].layer_weight = lw;
                    if (timeline_state_.drag_merge_token == 0u) timeline_state_.drag_merge_token = undo_stack_.begin_merge_group();
                    (void)apply_sequence_edit(next, "Edit AnimBlend Weight", timeline_state_.drag_merge_token);
                }
            }
        }
    } else {
        ui_.add_text(ix, r3_y + (r3_h - 8.0f) * 0.5f, "Click any keyframe marker to inspect or drag", pack_rgba(145, 160, 185, 255), 1.0f);
    }

    // -------------------------------------------------------------------------
    // 3. Body: Curve Editor OR Expandable Dope-Sheet Lanes (clipped cleanly!)
    // -------------------------------------------------------------------------
    const float body_x = px + 6.0f;
    const float body_y = r3_y + r3_h + 4.0f;
    const float body_w = pw - 12.0f;
    const float body_h = std::max(64.0f, (py + ph - 6.0f) - body_y);

    const Float2 mpos = runtime_.input().mouse_position();
    const bool lmb_down = runtime_.input().is_mouse_button_pressed(1);
    const bool lmb_clicked = runtime_.input().just_mouse_button_pressed(1);
    if (!lmb_down) {
        timeline_state_.dragging_key = false;
        if (timeline_state_.drag_merge_token != 0u && ui_.active_id() == 0u) {
            timeline_state_.drag_merge_token = 0u;
            undo_stack_.end_merge_group();
        }
    }

    if (timeline_state_.curve_editor_open) {
        // ---- CURVE EDITOR VIEW ----
        const auto channels = collect_timeline_curve_channels(timeline_sequence_);
        if (!channels.empty()) {
            timeline_state_.curve_channel = std::min<uint32_t>(
                timeline_state_.curve_channel, static_cast<uint32_t>(channels.size() - 1u));
        }

        const float list_w = compact ? 96.0f : 136.0f;
        const float graph_x = body_x + list_w + 4.0f;
        const float graph_w = std::max(120.0f, body_w - list_w - 4.0f);

        // Left channel selector strip
        ui_.push_clip_rect(body_x, body_y, list_w, body_h);
        ui_.add_rect_filled(body_x, body_y, list_w, body_h, pack_rgba(12, 16, 24, 235));
        ui_.add_rect_border(body_x, body_y, list_w, body_h, 1.0f, pack_rgba(48, 60, 82, 220));
        float cy = body_y + 3.0f;
        const size_t max_c = static_cast<size_t>(std::max(6.0f, std::floor((list_w - 14.0f) / 8.0f)));
        for (size_t ci = 0u; ci < channels.size() && (cy + 17.0f) <= (body_y + body_h - 2.0f); ++ci) {
            std::string clbl = channels[ci].label;
            if (clbl.size() > max_c) {
                clbl.resize(max_c - 1u);
                clbl += "~";
            }
            const bool active_ch = (ci == timeline_state_.curve_channel);
            if (ui_.button(std::format("tl_ch_{}", ci), clbl, body_x + 3.0f, cy, list_w - 6.0f, 16.0f, active_ch)) {
                timeline_state_.curve_channel = static_cast<uint32_t>(ci);
            }
            cy += 18.0f;
        }
        ui_.pop_clip_rect();

        // Right spline canvas
        ui_.push_clip_rect(graph_x, body_y, graph_w, body_h);
        ui_.add_rect_filled(graph_x, body_y, graph_w, body_h, pack_rgba(11, 15, 22, 242));
        ui_.add_rect_border(graph_x, body_y, graph_w, body_h, 1.0f, pack_rgba(62, 82, 114, 230));

        // Grid lines (4 vertical time divisions, 4 horizontal value divisions)
        for (int g = 1; g < 4; ++g) {
            const float gx = graph_x + graph_w * (static_cast<float>(g) / 4.0f);
            const float gy = body_y + body_h * (static_cast<float>(g) / 4.0f);
            ui_.add_line(gx, body_y, gx, body_y + body_h, 1.0f, pack_rgba(34, 44, 62, 180));
            ui_.add_line(graph_x, gy, graph_x + graph_w, gy, 1.0f, pack_rgba(34, 44, 62, 180));
        }

        if (!channels.empty()) {
            const CurveChannelDescriptor& ch = channels[timeline_state_.curve_channel];
            const auto samples = sample_timeline_curve_channel(timeline_sequence_, ch, 64u);
            float vmin = ch.default_min;
            float vmax = ch.default_max;
            for (const auto& s : samples) {
                vmin = std::min(vmin, s.value);
                vmax = std::max(vmax, s.value);
            }
            if (vmax - vmin < 0.05f) {
                vmin -= 0.5f;
                vmax += 0.5f;
            }
            const float pad_v = (vmax - vmin) * 0.12f;
            vmin -= pad_v;
            vmax += pad_v;

            auto to_sx = [&](float t_sec) noexcept -> float {
                return graph_x + 8.0f + std::clamp(t_sec / dur, 0.0f, 1.0f) * (graph_w - 16.0f);
            };
            auto to_sy = [&](float val) noexcept -> float {
                const float u = std::clamp((val - vmin) / std::max(1e-4f, vmax - vmin), 0.0f, 1.0f);
                return (body_y + body_h - 10.0f) - u * (body_h - 20.0f);
            };

            // Draw smooth Hermite/Bezier/Catmull-Rom/Easing curve polyline
            const uint32_t curve_col = pack_rgba(90, 215, 255, 255);
            for (size_t i = 0u; i + 1u < samples.size(); ++i) {
                ui_.add_line(to_sx(samples[i].time_sec), to_sy(samples[i].value),
                             to_sx(samples[i + 1u].time_sec), to_sy(samples[i + 1u].value),
                             2.0f, curve_col);
            }

            // Draw channel keyframe points + tangent handles
            struct CurvePt { float t; float v; size_t kidx; scene::KeyTangent tan; };
            std::vector<CurvePt> pts;
            if (ch.kind == TimelineTrackKind::CameraRig) {
                for (size_t i = 0u; i < timeline_sequence_.camera_rig.size(); ++i) {
                    const auto& k = timeline_sequence_.camera_rig[i];
                    const float v = (ch.sub_channel == 0u) ? k.fov_deg :
                                    (ch.sub_channel == 1u) ? k.crane_yaw_deg :
                                    (ch.sub_channel == 2u) ? k.crane_arm_length : k.roll_deg;
                    pts.push_back({k.time_sec, v, i, k.tangent});
                }
            } else if (ch.kind == TimelineTrackKind::CameraRail) {
                for (size_t i = 0u; i < timeline_sequence_.camera_rail.size(); ++i) {
                    const auto& k = timeline_sequence_.camera_rail[i];
                    pts.push_back({k.time_sec, (ch.sub_channel == 0u) ? k.fov_deg : k.pos.y, i, {}});
                }
            } else if (ch.kind == TimelineTrackKind::PostProcess) {
                for (size_t i = 0u; i < timeline_sequence_.post_process_keys.size(); ++i) {
                    const auto& k = timeline_sequence_.post_process_keys[i];
                    const float v = (ch.sub_channel == 0u) ? k.exposure :
                                    (ch.sub_channel == 1u) ? k.dof_focus_dist : k.fade_rgba.w;
                    pts.push_back({k.time_sec, v, i, k.tangent});
                }
            } else if (ch.kind == TimelineTrackKind::MaterialParam &&
                       ch.track_index < timeline_sequence_.material_param_tracks.size()) {
                const auto& tr = timeline_sequence_.material_param_tracks[ch.track_index];
                for (size_t i = 0u; i < tr.keys.size(); ++i) {
                    pts.push_back({tr.keys[i].time_sec, tr.keys[i].value.x, i, tr.keys[i].tangent});
                }
            } else if (ch.kind == TimelineTrackKind::AnimBlend &&
                       ch.track_index < timeline_sequence_.anim_blend_tracks.size()) {
                const auto& tr = timeline_sequence_.anim_blend_tracks[ch.track_index];
                for (size_t i = 0u; i < tr.keys.size(); ++i) {
                    pts.push_back({tr.keys[i].time_sec, tr.keys[i].layer_weight, i, tr.keys[i].tangent});
                }
            } else if (ch.kind == TimelineTrackKind::Transform &&
                       ch.track_index < timeline_sequence_.transform_tracks.size()) {
                const auto& tr = timeline_sequence_.transform_tracks[ch.track_index];
                for (size_t i = 0u; i < tr.keys.size(); ++i) {
                    pts.push_back({tr.keys[i].time_sec, tr.keys[i].pos.y, i, tr.keys[i].tangent});
                }
            } else if (ch.kind == TimelineTrackKind::Material &&
                       ch.track_index < timeline_sequence_.material_tracks.size()) {
                const auto& tr = timeline_sequence_.material_tracks[ch.track_index];
                for (size_t i = 0u; i < tr.keys.size(); ++i) {
                    pts.push_back({tr.keys[i].time_sec, tr.keys[i].emissive, i, tr.keys[i].tangent});
                }
            }

            for (const CurvePt& pt : pts) {
                const float kx = to_sx(pt.t);
                const float ky = to_sy(pt.v);
                const TimelineKeySelection this_sel{ch.kind, ch.track_index, pt.kidx, true};
                const bool is_sel = (timeline_state_.selection == this_sel);

                // Click-select keyframe node inside curve canvas
                if (lmb_clicked && std::abs(mpos.x - kx) <= 7.0f && std::abs(mpos.y - ky) <= 7.0f) {
                    timeline_state_.selection = this_sel;
                    timeline_state_.dragging_key = !locked;
                }

                // Draw Bezier/Hermite tangent handles for selected keyframe
                if (is_sel) {
                    const float hdx = std::max(14.0f, (graph_w - 16.0f) * 0.08f);
                    const float dt_h = hdx / std::max(1.0f, graph_w - 16.0f) * dur;
                    const float out_y = to_sy(pt.v + pt.tan.out_tangent * dt_h);
                    const float in_y = to_sy(pt.v - pt.tan.in_tangent * dt_h);
                    ui_.add_line(kx, ky, kx + hdx, out_y, 1.5f, pack_rgba(255, 196, 68, 220));
                    ui_.add_rect_filled(kx + hdx - 2.5f, out_y - 2.5f, 5.0f, 5.0f, pack_rgba(255, 196, 68, 255));
                    ui_.add_line(kx, ky, kx - hdx, in_y, 1.5f, pack_rgba(255, 150, 88, 220));
                    ui_.add_rect_filled(kx - hdx - 2.5f, in_y - 2.5f, 5.0f, 5.0f, pack_rgba(255, 150, 88, 255));
                }

                const uint32_t kcol = is_sel ? pack_rgba(255, 220, 72, 255) : pack_rgba(235, 244, 255, 240);
                ui_.add_rect_filled(kx - 3.5f, ky - 3.5f, 7.0f, 7.0f, kcol);
                ui_.add_rect_border(kx - 3.5f, ky - 3.5f, 7.0f, 7.0f, 1.0f, pack_rgba(12, 16, 24, 255));
            }

            // Horizontal drag of selected keyframe time inside curve canvas
            if (timeline_state_.dragging_key && lmb_down && !locked &&
                mpos.x >= graph_x && mpos.x <= graph_x + graph_w &&
                mpos.y >= body_y && mpos.y <= body_y + body_h) {
                const float u = std::clamp((mpos.x - (graph_x + 8.0f)) / std::max(1.0f, graph_w - 16.0f), 0.0f, 1.0f);
                scene::SequenceDocument next = timeline_sequence_;
                if (move_timeline_key_time(next, timeline_state_.selection, u * dur,
                                           timeline_state_.snap_fps, timeline_state_.snap_enabled)) {
                    if (timeline_state_.drag_merge_token == 0u) {
                        timeline_state_.drag_merge_token = undo_stack_.begin_merge_group();
                    }
                    (void)apply_sequence_edit(next, "Drag Curve Keyframe", timeline_state_.drag_merge_token);
                }
            }

            // Value bounds pill label (native 1.0 bitmap scale for zero clipping)
            const std::string hdr = std::format("{} [{:.1f}..{:.1f}]", ch.label, vmin, vmax);
            const float hdr_w = std::min(graph_w - 12.0f, static_cast<float>(hdr.size()) * 8.0f + 10.0f);
            ui_.add_rect_filled(graph_x + 4.0f, body_y + 3.0f, hdr_w, 14.0f, pack_rgba(11, 15, 22, 215));
            ui_.add_text(graph_x + 8.0f, body_y + 6.0f, hdr, pack_rgba(186, 210, 238, 245), 1.0f);
        }

        // Playhead hairline inside curve canvas
        const float ph_x = graph_x + 8.0f + std::clamp(cur_t / dur, 0.0f, 1.0f) * (graph_w - 16.0f);
        ui_.add_line(ph_x, body_y, ph_x, body_y + body_h, 1.5f, pack_rgba(255, 76, 76, 240));
        ui_.pop_clip_rect();
    } else {
        // ---- EXPANDABLE TRACK LANES / DOPE-SHEET VIEW ----
        const float label_w = compact ? 104.0f : 138.0f;
        const float track_x = body_x + label_w + 6.0f;
        const float track_w = std::max(80.0f, body_w - label_w - 8.0f);
        const float lane_h = 19.0f;

        struct LaneSpec {
            std::string label;
            uint32_t color = 0xFFFFFFFFu;
            TimelineTrackKind kind = TimelineTrackKind::CameraRig;
            size_t track_index = 0u;
            int expand_bit = -1; // >= 0: expandable parent lane
            bool is_sublane = false;
            bool is_subtitle = false;
            std::vector<float> key_times;
            std::vector<float> span_ends; // For camera cut blends or subtitles
        };

        std::vector<LaneSpec> lanes;
        {
            LaneSpec l{"Cam Cuts", pack_rgba(255, 185, 85, 255), TimelineTrackKind::CameraCut, 0u, -1, false, false, {}, {}};
            for (const auto& c : timeline_sequence_.camera_cuts) {
                l.key_times.push_back(c.time_sec);
                l.span_ends.push_back(std::min(dur, c.time_sec + c.blend_duration_sec));
            }
            lanes.push_back(std::move(l));
        }
        if (!timeline_sequence_.camera_rig.empty()) {
            LaneSpec l{"Cam Rig", pack_rgba(92, 212, 255, 255), TimelineTrackKind::CameraRig, 0u, 0, false, false, {}, {}};
            for (const auto& k : timeline_sequence_.camera_rig) l.key_times.push_back(k.time_sec);
            const auto times_copy = l.key_times;
            lanes.push_back(std::move(l));
            if ((timeline_state_.expanded_mask & (1u << 0)) != 0u) {
                lanes.push_back({"  Crane/FOV", pack_rgba(128, 224, 255, 220), TimelineTrackKind::CameraRig, 0u, -1, true, false, times_copy, {}});
                lanes.push_back({"  Roll/Shake", pack_rgba(78, 178, 232, 220), TimelineTrackKind::CameraRig, 0u, -1, true, false, times_copy, {}});
            }
        } else {
            LaneSpec l{"Cam Rail", pack_rgba(95, 205, 255, 255), TimelineTrackKind::CameraRail, 0u, -1, false, false, {}, {}};
            for (const auto& k : timeline_sequence_.camera_rail) l.key_times.push_back(k.time_sec);
            lanes.push_back(std::move(l));
        }
        {
            LaneSpec l{"PostFX/Fade", pack_rgba(198, 136, 255, 255), TimelineTrackKind::PostProcess, 0u, 1, false, false, {}, {}};
            for (const auto& k : timeline_sequence_.post_process_keys) l.key_times.push_back(k.time_sec);
            const auto times_copy = l.key_times;
            lanes.push_back(std::move(l));
            if (!times_copy.empty() && (timeline_state_.expanded_mask & (1u << 1)) != 0u) {
                lanes.push_back({"  Exp/DOF", pack_rgba(176, 152, 255, 220), TimelineTrackKind::PostProcess, 0u, -1, true, false, times_copy, {}});
                lanes.push_back({"  Box/Fade", pack_rgba(224, 128, 238, 220), TimelineTrackKind::PostProcess, 0u, -1, true, false, times_copy, {}});
            }
        }
        if (!timeline_sequence_.anim_blend_tracks.empty()) {
            for (size_t i = 0u; i < timeline_sequence_.anim_blend_tracks.size(); ++i) {
                const auto& tr = timeline_sequence_.anim_blend_tracks[i];
                LaneSpec l{"Anim:" + tr.target_entity, pack_rgba(105, 240, 175, 255), TimelineTrackKind::AnimBlend, i, -1, false, false, {}, {}};
                for (const auto& k : tr.keys) l.key_times.push_back(k.time_sec);
                lanes.push_back(std::move(l));
            }
        }
        if (!timeline_sequence_.material_param_tracks.empty()) {
            for (size_t i = 0u; i < timeline_sequence_.material_param_tracks.size(); ++i) {
                const auto& tr = timeline_sequence_.material_param_tracks[i];
                LaneSpec l{"Prm:" + tr.param_name, pack_rgba(246, 122, 212, 255), TimelineTrackKind::MaterialParam, i, -1, false, false, {}, {}};
                for (const auto& k : tr.keys) l.key_times.push_back(k.time_sec);
                lanes.push_back(std::move(l));
            }
        }
        {
            LaneSpec l{"Subtitles", pack_rgba(246, 206, 92, 255), TimelineTrackKind::Subtitle, 0u, -1, false, true, {}, {}};
            for (const auto& s : timeline_sequence_.subtitles) {
                l.key_times.push_back(s.start_sec);
                l.span_ends.push_back(s.end_sec);
            }
            lanes.push_back(std::move(l));
        }
        if (!timeline_sequence_.transform_tracks.empty()) {
            LaneSpec l{"Transforms", pack_rgba(110, 235, 145, 255), TimelineTrackKind::Transform, 0u, -1, false, false, {}, {}};
            for (const auto& k : timeline_sequence_.transform_tracks[0].keys) l.key_times.push_back(k.time_sec);
            lanes.push_back(std::move(l));
        }
        {
            LaneSpec l{"Events/Cues", pack_rgba(255, 110, 110, 255), TimelineTrackKind::Event, 0u, -1, false, false, {}, {}};
            for (const auto& c : timeline_sequence_.event_cues) l.key_times.push_back(c.time_sec);
            lanes.push_back(std::move(l));
        }

        const float total_content_h = static_cast<float>(lanes.size()) * lane_h + 6.0f;
        ui_.begin_scroll_region("tl_lanes_scroll", body_x, body_y, body_w, body_h,
                                timeline_state_.lanes_scroll_y, total_content_h);

        float cur_ly = body_y - timeline_state_.lanes_scroll_y;
        for (size_t li = 0u; li < lanes.size(); ++li) {
            const LaneSpec& ln = lanes[li];
            if (cur_ly + lane_h >= body_y && cur_ly <= body_y + body_h) {
                const uint32_t row_bg = ln.is_sublane ? pack_rgba(20, 25, 36, 220) : pack_rgba(26, 32, 44, 232);
                ui_.add_rect_filled(body_x, cur_ly, body_w, lane_h - 2.0f, row_bg);

                float txt_x = body_x + 4.0f;
                if (ln.expand_bit >= 0) {
                    const bool exp = (timeline_state_.expanded_mask & (1u << ln.expand_bit)) != 0u;
                    if (ui_.button(std::format("tl_exp_{}", li), exp ? "-" : "+", body_x + 2.0f, cur_ly + 1.0f, 14.0f, lane_h - 4.0f)) {
                        timeline_state_.expanded_mask ^= (1u << ln.expand_bit);
                    }
                    txt_x += 16.0f;
                }
                std::string lbl = ln.label;
                const float avail_lbl_w = (body_x + label_w) - txt_x - 2.0f;
                const size_t max_lbl = static_cast<size_t>(std::max(5.0f, std::floor(avail_lbl_w / 8.0f)));
                if (lbl.size() > max_lbl) {
                    lbl.resize(max_lbl - 1u);
                    lbl += "~";
                }
                ui_.add_text(txt_x, cur_ly + (lane_h - 10.0f) * 0.5f, lbl,
                             ln.is_sublane ? pack_rgba(162, 182, 208, 255) : pack_rgba(204, 218, 238, 255), 1.0f);

                // Draw spans (camera cut blends or subtitle bars) + interactive keyframe markers
                for (size_t ki = 0u; ki < ln.key_times.size(); ++ki) {
                    const float u0 = std::clamp(ln.key_times[ki] / dur, 0.0f, 1.0f);
                    const float mx = track_x + u0 * (track_w - 8.0f);
                    const TimelineKeySelection ksel{ln.kind, ln.track_index, ki, true};
                    const bool is_sel = (timeline_state_.selection == ksel);

                    if (ki < ln.span_ends.size() && ln.span_ends[ki] > ln.key_times[ki] + 1e-4f) {
                        const float u1 = std::clamp(ln.span_ends[ki] / dur, 0.0f, 1.0f);
                        const float ex = track_x + u1 * (track_w - 8.0f);
                        const float sw = std::max(6.0f, ex - mx);
                        ui_.add_rect_filled(mx, cur_ly + 3.0f, sw, lane_h - 8.0f,
                                            ln.is_subtitle ? pack_rgba(218, 174, 62, 165) : pack_rgba(255, 185, 85, 110));
                        ui_.add_rect_border(mx, cur_ly + 3.0f, sw, lane_h - 8.0f, 1.0f,
                                            is_sel ? pack_rgba(255, 240, 140, 255) : ln.color);
                    }

                    const uint32_t mcol = is_sel ? pack_rgba(255, 235, 95, 255) : ln.color;
                    ui_.add_rect_filled(mx, cur_ly + 3.0f, 7.0f, lane_h - 8.0f, mcol);
                    if (is_sel) {
                        ui_.add_rect_border(mx - 1.0f, cur_ly + 2.0f, 9.0f, lane_h - 6.0f, 1.0f, pack_rgba(255, 255, 255, 255));
                    }

                    if (!ln.is_sublane && lmb_clicked &&
                        mpos.x >= mx - 3.0f && mpos.x <= mx + 10.0f &&
                        mpos.y >= cur_ly && mpos.y <= cur_ly + lane_h) {
                        timeline_state_.selection = ksel;
                        timeline_state_.dragging_key = !locked;
                    }
                }
            }
            cur_ly += lane_h;
        }

        // Handle horizontal keyframe dragging across the track strip with FPS snapping & UndoStack merge token
        if (timeline_state_.dragging_key && lmb_down && !locked &&
            mpos.x >= track_x && mpos.x <= track_x + track_w &&
            mpos.y >= body_y && mpos.y <= body_y + body_h) {
            const float u = std::clamp((mpos.x - track_x) / std::max(1.0f, track_w - 8.0f), 0.0f, 1.0f);
            scene::SequenceDocument next = timeline_sequence_;
            if (move_timeline_key_time(next, timeline_state_.selection, u * dur,
                                       timeline_state_.snap_fps, timeline_state_.snap_enabled)) {
                if (timeline_state_.drag_merge_token == 0u) {
                    timeline_state_.drag_merge_token = undo_stack_.begin_merge_group();
                }
                (void)apply_sequence_edit(next, "Drag Keyframe", timeline_state_.drag_merge_token);
            }
        }

        // Playhead hairline across all visible lanes
        const float ph_u = std::clamp(cur_t / dur, 0.0f, 1.0f);
        const float ph_x = track_x + ph_u * (track_w - 2.0f);
        ui_.add_rect_filled(ph_x, body_y, 2.0f, body_h, pack_rgba(255, 72, 72, 245));

        ui_.end_scroll_region();
    }

    ui_.end_panel();
}

void EditorApp::build_plugin_panels_ui() {
    const auto panels = runtime_.plugin_manager().editor_panels();
    if (panels.empty()) {
        return;
    }

    auto ui_add_rect = [](void* canvas_ctx, float x, float y, float w, float h, uint32_t rgba) {
        if (auto* c = static_cast<UiCanvas*>(canvas_ctx)) {
            c->add_rect_filled(x, y, w, h, rgba);
        }
    };
    auto ui_add_text = [](void* canvas_ctx, float x, float y, const char* text, uint32_t rgba, float scale) {
        if (auto* c = static_cast<UiCanvas*>(canvas_ctx); c && text) {
            c->add_text(x, y, text, rgba, scale);
        }
    };
    auto ui_button = [](void* canvas_ctx, const char* id, const char* label,
                        float x, float y, float w, float h) -> int32_t {
        if (auto* c = static_cast<UiCanvas*>(canvas_ctx); c && id && label) {
            return c->button(id, label, x, y, w, h) ? 1 : 0;
        }
        return 0;
    };

    const UiRect vp = viewport_rect();
    const float pw = std::min(250.0f, std::max(160.0f, vp.w - 20.0f));
    const float ph = 112.0f;
    float px = vp.x + 10.0f;
    float py = vp.y + 10.0f;

    for (const plugin::RegisteredEditorPanelInfo& panel : panels) {
        if (!panel.draw_fn) {
            continue;
        }
        ui_.begin_panel(panel.title, px, py, pw, ph, pack_rgba(24, 28, 40, 232));

        StratumPluginUiDrawApi api{};
        api.api_version = STRATUM_PLUGIN_API_VERSION;
        api.x = px + 8.0f;
        api.y = py + 28.0f;
        api.w = pw - 16.0f;
        api.h = ph - 36.0f;
        api.canvas_ctx = &ui_;
        api.add_rect_filled = ui_add_rect;
        api.add_text = ui_add_text;
        api.button = ui_button;

        panel.draw_fn(&api, panel.user_data);
        ui_.end_panel();
        ++plugin_panels_drawn_count_;

        py += ph + 8.0f;
        if (py + ph > vp.y + vp.h - 10.0f) {
            py = vp.y + 10.0f;
            px += pw + 8.0f;
        }
    }
}

Result<scene::JsonValue> EditorApp::query_scene_structured(const scene::JsonValue& args) const {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    return mcp::query_scene_document(scene_doc(), args, &world(), &entity_map());
}

Result<scene::JsonValue> EditorApp::apply_scene_patch(const scene::JsonValue& args) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::EditorError,
                                          "Cannot mutate authoring scene during Play mode"));
    }

    bool dry_run = false;
    if (const auto* dr = args.find("dry_run"); dr && dr->is_bool()) {
        dry_run = dr->bool_val;
    }

    if (const auto* exp_v = args.find("expected_revision")) {
        if (!exp_v->is_string()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid 'expected_revision' (expected string)"));
        }
        if (!exp_v->string_val.empty()) {
            auto parsed_rev = scene::parse_scene_revision(exp_v->string_val);
            if (!parsed_rev) {
                return std::unexpected(parsed_rev.error());
            }
            const scene::SceneRevision cur_rev = scene::compute_scene_revision(scene_doc());
            if (cur_rev.token != parsed_rev->token) {
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    "Scene revision conflict: expected " + parsed_rev->token + ", current " + cur_rev.token));
            }
        }
    }

    std::unique_ptr<IEditorCommand> cmd;
    auto built = mcp::build_scene_patch(scene_doc(), args, &cmd);
    if (!built) {
        return std::unexpected(built.error());
    }

    if (dry_run) {
        auto staged = scene::StagedScene::stage_document(built->candidate_doc, assets(), scene_base_dir(), true);
        if (!staged) {
            return std::unexpected(staged.error());
        }
        staged->rollback();
        scene::JsonValue out = scene::JsonValue::make_object();
        out.set("applied", false);
        out.set("dry_run", true);
        out.set("valid", true);
        out.set("ops_applied", built->ops_applied);
        out.set("label", built->label);
        out.set("diff", std::move(built->diff));
        return out;
    }

    if (auto st = execute_undoable(std::move(cmd), built->label); !st) {
        return std::unexpected(st.error());
    }

    scene::JsonValue out = scene::JsonValue::make_object();
    out.set("applied", true);
    out.set("dry_run", false);
    out.set("valid", true);
    out.set("ops_applied", built->ops_applied);
    out.set("label", built->label);
    out.set("undo_depth", static_cast<uint64_t>(undo_stack_.undo_count()));
    out.set("diff", std::move(built->diff));
    return out;
}

// ============================================================================
// Rank 34 Visual Gameplay Blueprint Editor Panel (`[Blueprint]`)
// ============================================================================

void EditorApp::set_blueprint_editor_visible(bool visible) noexcept {
    blueprint_editor_visible_ = visible;
    if (visible && !blueprint_graph_loaded_) {
        (void)open_blueprint_from_selected();
    }
}

ecs::Entity EditorApp::resolve_blueprint_preview_entity() const noexcept {
    if (!blueprint_preview_entity_.empty()) {
        if (auto it = runtime_.entity_map().entities.find(blueprint_preview_entity_);
            it != runtime_.entity_map().entities.end() && runtime_.world().is_alive(it->second)) {
            return it->second;
        }
    }
    if (selected_entity_.is_valid() && runtime_.world().is_alive(selected_entity_)) {
        return selected_entity_;
    }
    for (const auto& [name, e] : runtime_.entity_map().entities) {
        (void)name;
        if (runtime_.world().is_alive(e) && runtime_.world().get<ecs::ScriptComponent>(e) != nullptr) {
            return e;
        }
    }
    if (!runtime_.entity_map().entities.empty()) {
        const ecs::Entity first = runtime_.entity_map().entities.begin()->second;
        if (runtime_.world().is_alive(first)) return first;
    }
    return ecs::Entity::null();
}

Status EditorApp::compile_and_bind_blueprint(const scripting::BlueprintGraph& graph) {
    auto prog = scripting::compile_blueprint(graph);
    if (!prog) {
        status_message_ = "Blueprint compile failed: " + prog.error().message;
        return std::unexpected(prog.error());
    }
    scripting::ScriptSystem& scripts = runtime_.ensure_scripts();
    const std::string key = !blueprint_path_.empty() ? blueprint_path_.string() : ("bp://" + graph.name);
    const uint64_t sid = scripting::ScriptSystem::compute_script_id(key);
    const ecs::Entity target = resolve_blueprint_preview_entity();
    if (target.is_valid()) {
        scripts.unbind_entity(runtime_.world(), target);
    }
    if (scripts.get_vm_program(sid) != nullptr) {
        scripts.unload_script(sid);
    }
    auto rsid = scripts.register_script(key, std::move(*prog), blueprint_path_);
    if (!rsid) {
        return std::unexpected(rsid.error());
    }
    active_blueprint_script_id_ = *rsid;
    if (target.is_valid()) {
        if (auto st = scripts.bind_entity(runtime_.world(), target, active_blueprint_script_id_); !st) {
            return st;
        }
    }
    scripts.set_debugger(&blueprint_debugger_);
    return {};
}

Status EditorApp::open_blueprint(const std::filesystem::path& stbp_path, std::string_view entity_name) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    auto gres = scripting::load_stbp(stbp_path);
    if (!gres) {
        status_message_ = "Blueprint load failed: " + gres.error().message;
        return std::unexpected(gres.error());
    }
    if (auto vst = scripting::validate_blueprint_graph(*gres); !vst) {
        status_message_ = "Blueprint invalid: " + vst.error().message;
        return vst;
    }
    blueprint_graph_ = std::move(*gres);
    blueprint_path_ = stbp_path;
    blueprint_preview_entity_ = entity_name.empty() ? selected_entity_name_ : std::string(entity_name);
    blueprint_graph_loaded_ = true;
    blueprint_graph_canvas_.reset_view();
    if (is_in_play_mode()) {
        (void)compile_and_bind_blueprint(blueprint_graph_);
    }
    status_message_ = "Opened Blueprint: " + blueprint_graph_.name;
    return {};
}

Status EditorApp::open_blueprint_from_selected() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    // Try selected entity's attached .stbp script first
    const std::string target_name = selected_entity_name_;
    if (!target_name.empty()) {
        if (const scene::SceneEntity* se = find_doc_entity(target_name);
            se && se->script && !se->script->uri.empty()) {
            std::filesystem::path p(se->script->uri);
            if (!p.is_absolute()) {
                p = scene_base_dir() / p;
            }
            if (std::filesystem::exists(p) && p.extension() == ".stbp") {
                return open_blueprint(p, target_name);
            }
        }
    }
    // Fall back to any entity in the scene with a .stbp script
    for (const scene::SceneEntity& se : scene_doc().entities) {
        if (se.script && !se.script->uri.empty()) {
            std::filesystem::path p(se.script->uri);
            if (!p.is_absolute()) p = scene_base_dir() / p;
            if (std::filesystem::exists(p) && p.extension() == ".stbp") {
                return open_blueprint(p, se.name);
            }
        }
    }
    // Otherwise create an in-memory default Blueprint graph ready for visual editing
    blueprint_graph_ = scripting::make_default_blueprint_graph(
        target_name.empty() ? "SceneBlueprint" : (target_name + "_BP"));
    blueprint_path_.clear();
    blueprint_preview_entity_ = target_name;
    blueprint_graph_loaded_ = true;
    blueprint_graph_canvas_.reset_view();
    status_message_ = "Created Blueprint: " + blueprint_graph_.name;
    return {};
}

Status EditorApp::apply_blueprint_edit(const scripting::BlueprintGraph& next_graph,
                                       std::string_view label,
                                       uint64_t merge_token) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::EditorError, "EditorApp not initialized"));
    }
    if (is_in_play_mode()) {
        status_message_ = "Locked in Play mode";
        return std::unexpected(make_error(ErrorCode::EditorError,
                                          "Cannot edit Blueprint during Play mode"));
    }
    if (auto vst = scripting::validate_blueprint_graph(next_graph); !vst) {
        status_message_ = "Blueprint rejected: " + vst.error().message;
        return vst;
    }

    const bool prev_loaded = blueprint_graph_loaded_;
    const scripting::BlueprintGraph prev_graph = prev_loaded ? blueprint_graph_ : scripting::make_default_blueprint_graph();
    blueprint_graph_loaded_ = true;

    auto cmd = std::make_unique<ModifyBlueprintGraphCommand>(
        &blueprint_graph_,
        prev_graph,
        next_graph,
        std::string(label),
        merge_token,
        [](const scripting::BlueprintGraph& applied) -> Status {
            auto prog = scripting::compile_blueprint(applied);
            if (!prog) return std::unexpected(prog.error());
            return {};
        });

    auto ctx = make_command_context();
    if (auto st = undo_stack_.execute_and_push(std::move(cmd), ctx); !st) {
        if (!prev_loaded) {
            blueprint_graph_loaded_ = false;
            blueprint_graph_ = scripting::BlueprintGraph{};
        }
        status_message_ = "Blueprint edit failed: " + st.error().message;
        return st;
    }
    status_message_ = std::string(label);
    return {};
}

Status EditorApp::save_blueprint(const std::filesystem::path& out_path) {
    if (is_in_play_mode()) {
        return std::unexpected(make_error(ErrorCode::EditorError, "Cannot save Blueprint during Play mode"));
    }
    if (!blueprint_graph_loaded_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No Blueprint loaded"));
    }
    const std::filesystem::path target = out_path.empty() ? blueprint_path_ : out_path;
    if (target.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No Blueprint save path specified"));
    }
    if (auto st = scripting::save_stbp(target, blueprint_graph_); !st) {
        status_message_ = "Blueprint save failed: " + st.error().message;
        return st;
    }
    blueprint_path_ = target;
    status_message_ = "Saved Blueprint: " + target.filename().string();
    return {};
}

bool EditorApp::toggle_blueprint_breakpoint(uint32_t node_id) {
    const bool set = blueprint_debugger_.toggle_breakpoint(node_id);
    status_message_ = set ? ("Breakpoint set on N" + std::to_string(node_id))
                          : ("Breakpoint cleared on N" + std::to_string(node_id));
    return set;
}

void EditorApp::blueprint_resume() {
    blueprint_debugger_.resume();
    if (is_in_play_mode() && runtime_.scripts()) {
        runtime_.scripts()->continue_paused_instances(
            runtime_.world(), runtime_.physics(), runtime_.input(), runtime_.audio(), 1.0f / 60.0f);
    }
    status_message_ = "Blueprint resumed";
}

void EditorApp::blueprint_step_over() {
    blueprint_debugger_.step_over();
    if (is_in_play_mode() && runtime_.scripts()) {
        runtime_.scripts()->continue_paused_instances(
            runtime_.world(), runtime_.physics(), runtime_.input(), runtime_.audio(), 1.0f / 60.0f);
    }
    status_message_ = blueprint_debugger_.is_paused()
                          ? ("Blueprint paused @ N" + std::to_string(blueprint_debugger_.paused_node_id()))
                          : "Blueprint step completed";
}

std::vector<scripting::BlueprintWatchEntry> EditorApp::blueprint_variable_watch() const {
    if (!runtime_.scripts()) {
        return {};
    }
    const ecs::Entity ent = resolve_blueprint_preview_entity();
    if (!ent.is_valid()) {
        return {};
    }
    return runtime_.scripts()->inspect_entity_variables(runtime_.world(), ent);
}

void EditorApp::build_blueprint_ui() {
    if (!blueprint_editor_visible_) {
        return;
    }
    if (!blueprint_graph_loaded_) {
        (void)open_blueprint_from_selected();
    }

    const UiRect vp = viewport_rect();
    const float pw = std::max(380.0f, vp.w - 16.0f);
    const float ph = std::max(240.0f, vp.h * 0.62f);
    const float px = vp.x + 8.0f;
    const float py = vp.y + vp.h - ph - 8.0f;

    const char* mode_tag = blueprint_debugger_.is_paused()
                               ? "PAUSED"
                               : (is_in_play_mode() ? "LIVE" : "EDIT");
    const std::string title = std::format(
        "Blueprint: {} [{}] ({}N / {}L | Active: {} | BPs: {})",
        blueprint_graph_.name, mode_tag,
        blueprint_graph_.nodes.size(), blueprint_graph_.links.size(),
        blueprint_debugger_.active_nodes().size(),
        blueprint_debugger_.breakpoints().size());
    ui_.begin_panel(title, px, py, pw, ph, pack_rgba(16, 20, 28, 246));

    const float bar_y = py + 26.0f;
    float bx = px + 8.0f;
    const bool locked = is_in_play_mode();

    auto next_node_id = [&]() -> uint32_t {
        uint32_t mx = 0u;
        for (const scripting::BlueprintNode& n : blueprint_graph_.nodes) {
            mx = std::max(mx, n.id);
        }
        return mx + 1u;
    };

    auto add_quick_bp = [&](const char* id, const char* lbl, scripting::BlueprintNodeKind kind) {
        if (ui_.button(id, lbl, bx, bar_y, 64.0f, 20.0f) && !locked) {
            scripting::BlueprintGraph next = blueprint_graph_;
            scripting::BlueprintNode nn{};
            nn.id = next_node_id();
            nn.kind = kind;
            nn.title = std::string(scripting::blueprint_node_kind_name(kind));
            nn.pos = Float2{90.0f + static_cast<float>((nn.id % 5u) * 55u),
                            50.0f + static_cast<float>((nn.id % 4u) * 40u)};
            if (kind == scripting::BlueprintNodeKind::FloatMath) nn.op = "add";
            if (kind == scripting::BlueprintNodeKind::Compare) nn.op = "gt";
            if ((kind == scripting::BlueprintNodeKind::GetVar || kind == scripting::BlueprintNodeKind::SetVar) &&
                !next.variables.empty()) {
                nn.str_param = next.variables.front().name;
            }
            if (kind == scripting::BlueprintNodeKind::Log) nn.str_param = "Blueprint tick";
            next.nodes.push_back(std::move(nn));
            (void)apply_blueprint_edit(next, std::string("Add ") + lbl);
        }
        bx += 68.0f;
    };

    add_quick_bp("bp_add_br", "+Branch", scripting::BlueprintNodeKind::Branch);
    add_quick_bp("bp_add_ma", "+Math", scripting::BlueprintNodeKind::FloatMath);
    add_quick_bp("bp_add_gv", "+GetVar", scripting::BlueprintNodeKind::GetVar);
    add_quick_bp("bp_add_sv", "+SetVar", scripting::BlueprintNodeKind::SetVar);
    add_quick_bp("bp_add_lg", "+Log", scripting::BlueprintNodeKind::Log);

    if (ui_.button("bp_del", "-Del", bx, bar_y, 42.0f, 20.0f) && !locked &&
        !blueprint_graph_canvas_.selected_nodes().empty()) {
        scripting::BlueprintGraph next = blueprint_graph_;
        const auto removed = blueprint_graph_canvas_.selected_nodes();
        std::erase_if(next.nodes, [&](const scripting::BlueprintNode& n) { return removed.contains(n.id); });
        std::erase_if(next.links, [&](const scripting::BlueprintLink& l) {
            return removed.contains(l.from_node) || removed.contains(l.to_node);
        });
        blueprint_graph_canvas_.clear_selection();
        (void)apply_blueprint_edit(next, "Delete Blueprint Node");
    }
    bx += 48.0f;

    if (ui_.button("bp_toggle_bp", "BP", bx, bar_y, 34.0f, 20.0f, !blueprint_debugger_.breakpoints().empty())) {
        if (!blueprint_graph_canvas_.selected_nodes().empty()) {
            (void)toggle_blueprint_breakpoint(*blueprint_graph_canvas_.selected_nodes().begin());
        }
    }
    bx += 38.0f;

    if (ui_.button("bp_resume", "Resume", bx, bar_y, 56.0f, 20.0f, blueprint_debugger_.is_paused())) {
        blueprint_resume();
    }
    bx += 60.0f;

    if (ui_.button("bp_step", "Step", bx, bar_y, 44.0f, 20.0f, blueprint_debugger_.is_paused())) {
        blueprint_step_over();
    }

    if (!blueprint_path_.empty() && ui_.button("bp_save", "Save", px + pw - 114.0f, bar_y, 50.0f, 20.0f) && !locked) {
        (void)save_blueprint();
    }
    if (ui_.button("bp_close", "Close", px + pw - 58.0f, bar_y, 50.0f, 20.0f)) {
        blueprint_editor_visible_ = false;
        ui_.end_panel();
        return;
    }

    // Live Variable Watch strip
    const float watch_h = 22.0f;
    const float watch_y = bar_y + 24.0f;
    ui_.add_rect_filled(px + 6.0f, watch_y, pw - 12.0f, watch_h - 2.0f, pack_rgba(22, 28, 38, 240));
    std::string watch_line = "WATCH: ";
    const auto watch_entries = blueprint_variable_watch();
    if (watch_entries.empty()) {
        for (size_t i = 0; i < blueprint_graph_.variables.size() && i < 6u; ++i) {
            const auto& v = blueprint_graph_.variables[i];
            if (i > 0u) watch_line += " | ";
            if (v.type == scripting::BlueprintPinType::Bool) {
                watch_line += v.name + "=" + (v.default_value.bool_val ? "true" : "false");
            } else if (v.type == scripting::BlueprintPinType::Int) {
                watch_line += v.name + "=" + std::to_string(v.default_value.int_val);
            } else if (v.type == scripting::BlueprintPinType::Float) {
                watch_line += std::format("{}={:.2f}", v.name, v.default_value.float_val);
            } else {
                watch_line += v.name;
            }
        }
    } else {
        for (size_t i = 0; i < watch_entries.size() && i < 6u; ++i) {
            const auto& w = watch_entries[i];
            if (i > 0u) watch_line += " | ";
            if (w.type == scripting::BlueprintPinType::Bool) {
                watch_line += w.name + "=" + (w.bool_val ? "true" : "false");
            } else if (w.type == scripting::BlueprintPinType::Int) {
                watch_line += w.name + "=" + std::to_string(w.int_val);
            } else if (w.type == scripting::BlueprintPinType::Float) {
                watch_line += std::format("{}={:.2f}", w.name, w.float_val);
            } else if (w.type == scripting::BlueprintPinType::Vec3) {
                watch_line += std::format("{}=({:.1f},{:.1f},{:.1f})", w.name, w.vec3_val.x, w.vec3_val.y, w.vec3_val.z);
            } else {
                watch_line += w.name + "=" + w.string_val;
            }
        }
    }
    ui_.add_text(px + 12.0f, watch_y + 5.0f, watch_line, pack_rgba(165, 235, 210, 255), 0.95f);

    auto pin_color = [](scripting::BlueprintPinType pt) noexcept -> uint32_t {
        switch (pt) {
            case scripting::BlueprintPinType::Exec:   return pack_rgba(248, 250, 255, 255); // White Exec flow
            case scripting::BlueprintPinType::Bool:   return pack_rgba(235, 78, 88, 255);
            case scripting::BlueprintPinType::Int:    return pack_rgba(68, 215, 210, 255);
            case scripting::BlueprintPinType::Float:  return pack_rgba(95, 225, 118, 255);
            case scripting::BlueprintPinType::Vec3:   return pack_rgba(248, 196, 68, 255);
            case scripting::BlueprintPinType::String: return pack_rgba(232, 118, 215, 255);
            case scripting::BlueprintPinType::Entity: return pack_rgba(95, 162, 255, 255);
        }
        return pack_rgba(200, 210, 225, 255);
    };

    std::vector<NodeGraphNodeView> node_views;
    node_views.reserve(blueprint_graph_.nodes.size());
    for (const scripting::BlueprintNode& n : blueprint_graph_.nodes) {
        const bool is_active = blueprint_debugger_.was_node_executed(n.id);
        const bool is_paused_here = blueprint_debugger_.is_paused() && (blueprint_debugger_.paused_node_id() == n.id);
        const bool has_bp = blueprint_debugger_.has_breakpoint(n.id);

        NodeGraphNodeView nv{};
        nv.id = n.id;
        std::string disp_title = n.title.empty() ? std::string(scripting::blueprint_node_kind_name(n.kind)) : n.title;
        if (has_bp) disp_title = "[BP] " + disp_title;
        nv.title = std::move(disp_title);
        nv.subtitle = std::string(scripting::blueprint_node_kind_name(n.kind));
        nv.pos = n.pos;

        if (is_paused_here) {
            nv.header_color = pack_rgba(225, 145, 28, 255);
            nv.border_color = pack_rgba(255, 200, 55, 255);
            nv.border_width = 3.5f;
        } else if (is_active) {
            nv.header_color = pack_rgba(40, 172, 98, 255);
            nv.border_color = pack_rgba(78, 255, 152, 255);
            nv.border_width = 3.0f;
        } else if (scripting::is_blueprint_event_node(n.kind)) {
            nv.header_color = pack_rgba(166, 52, 64, 255);
        } else if (n.kind == scripting::BlueprintNodeKind::GetVar || n.kind == scripting::BlueprintNodeKind::SetVar) {
            nv.header_color = pack_rgba(122, 74, 164, 255);
        } else if (scripting::is_blueprint_pure_node(n.kind)) {
            nv.header_color = pack_rgba(44, 124, 128, 255);
        } else {
            nv.header_color = pack_rgba(52, 102, 172, 255);
        }

        const auto pins = scripting::describe_blueprint_node_pins(blueprint_graph_, n);
        for (const scripting::BlueprintPinDesc& p : pins) {
            NodeGraphPinView pv{};
            pv.name = p.name;
            pv.label = p.name;
            pv.type_id = static_cast<uint32_t>(p.type);
            pv.color = pin_color(p.type);
            pv.is_output = p.is_output;
            if (p.is_output) nv.outputs.push_back(std::move(pv));
            else nv.inputs.push_back(std::move(pv));
        }
        const size_t max_rows = std::max(nv.inputs.size(), nv.outputs.size());
        nv.size = Float2{184.0f, std::max(68.0f, NodeGraphCanvas::kHeaderHeight + 10.0f + static_cast<float>(max_rows) * NodeGraphCanvas::kPinRowHeight)};
        node_views.push_back(std::move(nv));
    }

    std::vector<NodeGraphLinkView> link_views;
    link_views.reserve(blueprint_graph_.links.size());
    for (size_t i = 0; i < blueprint_graph_.links.size(); ++i) {
        const scripting::BlueprintLink& lk = blueprint_graph_.links[i];
        const bool live_wire = blueprint_debugger_.was_node_executed(lk.from_node) &&
                               blueprint_debugger_.was_node_executed(lk.to_node);
        uint32_t col = pack_rgba(248, 250, 255, 240);
        if (!lk.is_exec) {
            scripting::BlueprintPinDesc fp{};
            if (scripting::find_blueprint_pin(blueprint_graph_, lk.from_node, lk.from_pin, true, fp)) {
                col = pin_color(fp.type);
            }
        } else if (live_wire) {
            col = pack_rgba(95, 255, 175, 255); // Live illuminated Exec wire!
        }
        link_views.push_back(NodeGraphLinkView{
            static_cast<uint32_t>(i + 1u),
            lk.from_node, lk.from_pin,
            lk.to_node, lk.to_pin,
            col
        });
    }

    NodeGraphCallbacks cbs{};
    cbs.can_connect = [this](uint32_t from_n, std::string_view from_p,
                             uint32_t to_n, std::string_view to_p) -> bool {
        scripting::BlueprintPinDesc fp{};
        scripting::BlueprintPinDesc tp{};
        if (!scripting::find_blueprint_pin(blueprint_graph_, from_n, from_p, true, fp) ||
            !scripting::find_blueprint_pin(blueprint_graph_, to_n, to_p, false, tp)) {
            return false;
        }
        if (fp.type != tp.type) {
            return false;
        }
        const bool is_exec = (fp.type == scripting::BlueprintPinType::Exec);
        if (!is_exec && scripting::would_create_blueprint_data_cycle(blueprint_graph_, from_n, to_n)) {
            return false;
        }
        scripting::BlueprintGraph cand = blueprint_graph_;
        if (!is_exec) {
            std::erase_if(cand.links, [&](const scripting::BlueprintLink& l) {
                return !l.is_exec && l.to_node == to_n && l.to_pin == to_p;
            });
        }
        cand.links.push_back(scripting::BlueprintLink{from_n, std::string(from_p), to_n, std::string(to_p), is_exec});
        return static_cast<bool>(scripting::validate_blueprint_graph(cand));
    };

    const UiRect canvas_rect{px + 6.0f, watch_y + watch_h + 2.0f, pw - 12.0f, std::max(90.0f, ph - 58.0f - watch_h)};
    const NodeGraphInteraction inter = blueprint_graph_canvas_.draw_and_update(
        ui_, runtime_.input(), canvas_rect, node_views, link_views, cbs, locked);

    if (!locked) {
        if (inter.nodes_moved && !inter.moved_nodes.empty()) {
            if (blueprint_drag_merge_token_ == 0u) {
                blueprint_drag_merge_token_ = undo_stack_.begin_merge_group();
            }
            scripting::BlueprintGraph next = blueprint_graph_;
            for (const auto& [nid, new_pos] : inter.moved_nodes) {
                if (scripting::BlueprintNode* n = next.find_node(nid)) {
                    n->pos = new_pos;
                }
            }
            (void)apply_blueprint_edit(next, "Move Blueprint Node", blueprint_drag_merge_token_);
        }
        if (inter.drag_finished) {
            blueprint_drag_merge_token_ = 0u;
            undo_stack_.end_merge_group();
        }
        if (inter.link_created) {
            scripting::BlueprintPinDesc fp{};
            const bool found = scripting::find_blueprint_pin(
                blueprint_graph_, inter.new_link_from_node, inter.new_link_from_pin, true, fp);
            const bool is_exec = found && (fp.type == scripting::BlueprintPinType::Exec);
            scripting::BlueprintGraph next = blueprint_graph_;
            if (!is_exec) {
                std::erase_if(next.links, [&](const scripting::BlueprintLink& l) {
                    return !l.is_exec && l.to_node == inter.new_link_to_node && l.to_pin == inter.new_link_to_pin;
                });
            }
            next.links.push_back(scripting::BlueprintLink{
                inter.new_link_from_node, inter.new_link_from_pin,
                inter.new_link_to_node, inter.new_link_to_pin,
                is_exec
            });
            (void)apply_blueprint_edit(next, is_exec ? "Connect Exec Wire" : "Connect Data Wire");
        } else if (inter.link_rejected) {
            status_message_ = "Blueprint wire rejected (type mismatch or data cycle)";
        } else if (inter.link_deleted && inter.deleted_link_id >= 1u &&
                   inter.deleted_link_id <= blueprint_graph_.links.size()) {
            scripting::BlueprintGraph next = blueprint_graph_;
            next.links.erase(next.links.begin() + static_cast<ptrdiff_t>(inter.deleted_link_id - 1u));
            (void)apply_blueprint_edit(next, "Disconnect Blueprint Wire");
        }
    }

    ui_.end_panel();
}

// ============================================================================
// Rank 16 Advanced Editor Debugging & Visualization
// ============================================================================

void EditorApp::set_debug_view_mode(DebugViewMode mode) noexcept {
    debug_view_mode_ = (static_cast<uint32_t>(mode) < rhi::kDebugViewModeCount)
        ? mode
        : DebugViewMode::Lit;
    if (runtime_.renderer().is_initialized()) {
        runtime_.renderer().set_debug_view_mode(debug_view_mode_);
    }
    status_message_ = std::string("Debug View: ") +
                      std::string(rhi::debug_view_mode_display_name(debug_view_mode_));
}

void EditorApp::cycle_debug_view_mode(int32_t delta) noexcept {
    set_debug_view_mode(rhi::cycle_debug_view_mode(debug_view_mode_, delta));
}

void EditorApp::set_upscaler_enabled(bool enabled) noexcept {
    if (!runtime_.renderer().is_initialized()) return;
    render::RendererConfig cfg = runtime_.renderer().config();
    if (enabled && !cfg.enable_bindless_textures) {
        cfg.enable_nextgen_defaults();
    }
    cfg.enable_upscaling = enabled;
    if (auto st = runtime_.renderer().set_config(cfg); !st) {
        status_message_ = "Upscaler update failed: " + st.error().message;
        return;
    }
    status_message_ = enabled
        ? std::format("Upscaler ON ({}/{})",
                      render::upscaler_backend_name(cfg.upscaler_backend),
                      render::upscaler_quality_name(cfg.upscaler_quality))
        : "Upscaler OFF";
}

void EditorApp::set_upscaler_backend(render::UpscalerBackend backend) noexcept {
    if (!runtime_.renderer().is_initialized()) return;
    render::RendererConfig cfg = runtime_.renderer().config();
    cfg.upscaler_backend = backend;
    if (cfg.enable_upscaling) {
        if (auto st = runtime_.renderer().set_config(cfg); !st) {
            status_message_ = "Upscaler backend change failed: " + st.error().message;
            return;
        }
    } else {
        cfg.enable_nextgen_defaults();
        cfg.enable_upscaling = true;
        if (auto st = runtime_.renderer().set_config(cfg); !st) {
            status_message_ = "Upscaler enable failed: " + st.error().message;
            return;
        }
    }
    status_message_ = std::format("Upscaler backend: {}", render::upscaler_backend_name(backend));
}

void EditorApp::set_upscaler_quality(render::UpscalerQuality quality) noexcept {
    if (!runtime_.renderer().is_initialized()) return;
    render::RendererConfig cfg = runtime_.renderer().config();
    cfg.upscaler_quality = quality;
    if (auto st = runtime_.renderer().set_config(cfg); !st) {
        status_message_ = "Upscaler quality change failed: " + st.error().message;
        return;
    }
    status_message_ = std::format("Upscaler quality: {}", render::upscaler_quality_name(quality));
}

void EditorApp::set_upscaler_sharpness(float sharpness) noexcept {
    if (!runtime_.renderer().is_initialized()) return;
    render::RendererConfig cfg = runtime_.renderer().config();
    cfg.upscaler_sharpness = std::clamp(sharpness, 0.0f, 1.0f);
    if (auto st = runtime_.renderer().set_config(cfg); !st) {
        status_message_ = "Upscaler sharpness update failed: " + st.error().message;
        return;
    }
    status_message_ = std::format("Upscaler sharpness: {:.2f}", static_cast<double>(cfg.upscaler_sharpness));
}

void EditorApp::cycle_upscaler_backend() noexcept {
    if (!runtime_.renderer().is_initialized()) return;
    const render::RendererConfig& cfg = runtime_.renderer().config();
    if (!cfg.enable_upscaling) {
        set_upscaler_backend(render::UpscalerBackend::Auto);
        return;
    }
    switch (cfg.upscaler_backend) {
        case render::UpscalerBackend::Auto:      set_upscaler_backend(render::UpscalerBackend::NativeTsr); break;
        case render::UpscalerBackend::NativeTsr: set_upscaler_backend(render::UpscalerBackend::Dlss); break;
        case render::UpscalerBackend::Dlss:      set_upscaler_backend(render::UpscalerBackend::Fsr); break;
        case render::UpscalerBackend::Fsr:       set_upscaler_backend(render::UpscalerBackend::Xess); break;
        case render::UpscalerBackend::Xess:
        case render::UpscalerBackend::Plugin:
        default:                                 set_upscaler_enabled(false); break;
    }
}

void EditorApp::cycle_upscaler_quality() noexcept {
    const uint32_t next = (static_cast<uint32_t>(upscaler_quality()) + 1u) % 6u;
    set_upscaler_quality(static_cast<render::UpscalerQuality>(next));
}

void EditorApp::toggle_reactive_mask_preview() noexcept {
    set_debug_view_mode(debug_view_mode_ == DebugViewMode::ReactiveMask
                            ? DebugViewMode::Lit
                            : DebugViewMode::ReactiveMask);
}

Status EditorApp::reset_upscaler_circuit_breaker() noexcept {
    if (!runtime_.renderer().is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Editor renderer not initialized"));
    }
    Status st = runtime_.renderer().reset_upscaler_circuit_breaker();
    if (!st) {
        status_message_ = "Upscaler breaker reset failed: " + st.error().message;
        return st;
    }
    const render::UpscalerStats ust = runtime_.renderer().upscaler_stats();
    status_message_ = std::format("Upscaler circuit breaker reset ({})", ust.active_backend_name);
    return {};
}

render::UpscalerStats EditorApp::upscaler_stats() const {
    if (!runtime_.renderer().is_initialized()) {
        return render::UpscalerStats{};
    }
    return runtime_.renderer().upscaler_stats();
}

void EditorApp::build_upscaling_panel_ui() {
    if (!upscaling_panel_visible_) {
        return;
    }

    const UiRect vp = viewport_rect();
    const bool strip_vis = debug_toolbar_visible_ ||
                           debug_view_mode_ != DebugViewMode::Lit ||
                           debug_overlay_flags_ != DebugOverlayFlags::None ||
                           scheduler_dag_visible_ ||
                           entity_watch_visible_;
    const float top_off = strip_vis ? ((std::max(220.0f, vp.w - 16.0f) < kDebugStripTwoRowThreshold) ? 66.0f : 40.0f) : 8.0f;
    const float pw = std::clamp(vp.w - 24.0f, 240.0f, 420.0f);
    const float ph = std::clamp(vp.h - top_off - 16.0f, 160.0f, 256.0f);
    const float px = vp.x + 8.0f;
    const float py = vp.y + top_off;

    ui_.begin_panel(fit_overlay_label("Upscaling Telemetry & Recovery", pw - 16.0f),
                    px, py, pw, ph, pack_rgba(16, 20, 30, 244));
    const float ix = px + 8.0f;
    const float iw = pw - 16.0f;
    const float bottom_y = py + ph - 8.0f;
    float y = py + 28.0f;

    const bool up_on = upscaler_enabled();
    const render::UpscalerStats ust = upscaler_stats();

    // Control row
    if (ui_.button("up_pnl_toggle", up_on ? "Enabled" : "Disabled", ix, y, 72.0f, 20.0f, up_on)) {
        set_upscaler_enabled(!up_on);
    }
    if (ui_.button("up_pnl_backend", compact_upscaler_backend_label(upscaler_backend()), ix + 76.0f, y, 68.0f, 20.0f, up_on)) {
        cycle_upscaler_backend();
    }
    if (ui_.button("up_pnl_qual", compact_upscaler_quality_label(upscaler_quality()), ix + 148.0f, y, 68.0f, 20.0f, up_on)) {
        cycle_upscaler_quality();
    }
    if (ix + 220.0f + 86.0f <= px + pw - 32.0f) {
        if (ui_.button("up_pnl_reset_cb", "Reset CB", ix + 220.0f, y, 74.0f, 20.0f, ust.circuit_breaker_tripped)) {
            (void)reset_upscaler_circuit_breaker();
        }
    }
    if (ui_.button("up_pnl_close", "X", px + pw - 28.0f, y, 20.0f, 20.0f, false)) {
        upscaling_panel_visible_ = false;
    }
    y += 26.0f;

    auto draw_row = [&](const std::string& line, uint32_t col) {
        if (y + 13.0f <= bottom_y) {
            ui_.add_text(ix, y, fit_overlay_label(line, iw), col, 1.0f);
            y += 15.0f;
        }
    };

    draw_row(std::format("Backend: {} (req:{}) | {}x{} -> {}x{}",
                         ust.active_backend_name,
                         render::upscaler_backend_name(ust.requested_backend),
                         ust.render_width, ust.render_height,
                         ust.display_width, ust.display_height),
             pack_rgba(185, 225, 255, 255));

    const uint32_t health_col = ust.circuit_breaker_tripped
        ? pack_rgba(245, 95, 90, 255)
        : (ust.fallback_active ? pack_rgba(245, 195, 80, 255) : pack_rgba(125, 235, 155, 255));
    draw_row(std::format("Fallback: {} | CircuitBreaker: {} (thresh:{})",
                         ust.fallback_active ? "ACTIVE" : "none",
                         ust.circuit_breaker_tripped ? "TRIPPED" : "OK",
                         ust.circuit_breaker_threshold),
             health_col);

    draw_row(std::format("DispatchFail: {} (consec:{}) | RecoveryFB: {}",
                         static_cast<unsigned long long>(ust.dispatch_failures),
                         ust.consecutive_failures,
                         static_cast<unsigned long long>(ust.recovery_fallbacks)),
             ust.dispatch_failures > 0ULL ? pack_rgba(245, 195, 95, 255) : pack_rgba(190, 215, 235, 255));

    draw_row(std::format("HistoryResets: {} | CamCuts: {} | LOD:{:.2f}",
                         static_cast<unsigned long long>(ust.history_resets),
                         static_cast<unsigned long long>(ust.camera_cut_reset_count),
                         static_cast<double>(ust.mip_lod_bias)),
             pack_rgba(175, 215, 240, 255));

    draw_row(std::format("LastError: [{}] {}",
                         ust.last_error_code.empty() ? "None" : ust.last_error_code,
                         ust.last_error_message.empty() ? "-" : ust.last_error_message),
             ust.last_error_code.empty() ? pack_rgba(155, 175, 195, 255) : pack_rgba(245, 120, 105, 255));

    draw_row(std::format("Reason: {}",
                         ust.fallback_reason.empty()
                             ? (ust.probe_detail.empty() ? "-" : ust.probe_detail)
                             : ust.fallback_reason),
             ust.fallback_active ? pack_rgba(245, 200, 115, 255) : pack_rgba(155, 175, 195, 255));

    ui_.end_panel();
}

bool EditorApp::upscaler_enabled() const noexcept {
    return runtime_.renderer().is_initialized() && runtime_.renderer().config().enable_upscaling;
}

render::UpscalerBackend EditorApp::upscaler_backend() const noexcept {
    return runtime_.renderer().is_initialized()
        ? runtime_.renderer().config().upscaler_backend
        : render::UpscalerBackend::Auto;
}

render::UpscalerQuality EditorApp::upscaler_quality() const noexcept {
    return runtime_.renderer().is_initialized()
        ? runtime_.renderer().config().upscaler_quality
        : render::UpscalerQuality::Quality;
}

float EditorApp::upscaler_sharpness() const noexcept {
    return runtime_.renderer().is_initialized()
        ? runtime_.renderer().config().upscaler_sharpness
        : 0.35f;
}

void EditorApp::set_debug_overlay_flags(DebugOverlayFlags flags) noexcept {
    debug_overlay_flags_ = flags;
    if (flags == DebugOverlayFlags::None) {
        debug_draw_batch_.clear();
        if (runtime_.renderer().is_initialized()) {
            runtime_.renderer().clear_debug_lines();
        }
        status_message_ = "Debug overlays OFF";
    } else {
        update_debug_draw_overlays();
        status_message_ = std::format("Debug overlays: {} lines",
                                      debug_draw_batch_.total_line_count());
    }
}

void EditorApp::toggle_debug_overlay(DebugOverlayFlags bit) noexcept {
    const DebugOverlayFlags next = has_overlay(debug_overlay_flags_, bit)
        ? (debug_overlay_flags_ & ~bit)
        : (debug_overlay_flags_ | bit);
    set_debug_overlay_flags(next);
}

void EditorApp::add_watched_entity(std::string_view entity_name) {
    if (entity_name.empty()) {
        return;
    }
    for (const std::string& existing : watched_entity_names_) {
        if (existing == entity_name) {
            return;
        }
    }
    watched_entity_names_.emplace_back(entity_name);
}

void EditorApp::remove_watched_entity(std::string_view entity_name) {
    std::erase_if(watched_entity_names_, [&](const std::string& s) { return s == entity_name; });
}

void EditorApp::update_debug_draw_overlays() {
    if (!initialized_) {
        return;
    }
    if (debug_overlay_flags_ == DebugOverlayFlags::None) {
        debug_draw_batch_.clear();
        if (runtime_.renderer().is_initialized()) {
            runtime_.renderer().clear_debug_lines();
        }
        return;
    }
    DebugOverlayContext dctx{};
    dctx.world = &runtime_.world();
    dctx.physics = &runtime_.physics();
    dctx.navmesh = debug_navmesh_;
    dctx.crowd = runtime_.crowd_manager();
    dctx.ai_system = runtime_.ai();
    if (runtime_.renderer().is_initialized()) {
        dctx.ddgi_config = &runtime_.renderer().config().ddgi_config;
        dctx.ddgi_active = runtime_.renderer().ddgi_gpu_stats().active;
    }
    dctx.world_streamer = runtime_.world_streamer();
    debug_draw_batch_.populate(debug_overlay_flags_, dctx);
    if (runtime_.renderer().is_initialized()) {
        runtime_.renderer().set_debug_lines(
            debug_draw_batch_.depth_vertices(),
            debug_draw_batch_.xray_vertices());
    }
}

std::vector<EditorApp::EntityWatchSnapshot> EditorApp::sample_entity_watch() const {
    std::vector<EntityWatchSnapshot> out;
    if (!initialized_) {
        return out;
    }

    auto format_prop_value = [](const ecs::PropertyMeta& pm, const ecs::PropertyValue& pv) -> std::string {
        switch (pv.type) {
            case ecs::PropertyType::Bool:
                return pv.bool_val ? "true" : "false";
            case ecs::PropertyType::Int32:
            case ecs::PropertyType::Int64:
                return std::to_string(pv.int_val);
            case ecs::PropertyType::UInt32:
            case ecs::PropertyType::UInt64:
                return std::to_string(pv.uint_val);
            case ecs::PropertyType::Float:
            case ecs::PropertyType::Double:
                return std::format("{:.3g}", pv.double_val);
            case ecs::PropertyType::Float2:
                return std::format("({:.2f},{:.2f})", pv.vec_val.x, pv.vec_val.y);
            case ecs::PropertyType::Float3:
                return std::format("({:.2f},{:.2f},{:.2f})", pv.vec_val.x, pv.vec_val.y, pv.vec_val.z);
            case ecs::PropertyType::Float4:
            case ecs::PropertyType::Quat:
                return std::format("({:.2f},{:.2f},{:.2f},{:.2f})",
                                   pv.vec_val.x, pv.vec_val.y, pv.vec_val.z, pv.vec_val.w);
            case ecs::PropertyType::String:
            case ecs::PropertyType::AssetUri:
                return pv.string_val;
            case ecs::PropertyType::Enum: {
                if (!pv.string_val.empty()) return pv.string_val;
                const std::string_view nm = pm.enum_name_for(pv.int_val);
                return nm.empty() ? std::to_string(pv.int_val) : std::string(nm);
            }
            case ecs::PropertyType::Flags:
                return std::format("0x{:X}", static_cast<unsigned long long>(pv.uint_val));
        }
        return {};
    };

    std::vector<std::string> targets = watched_entity_names_;
    auto push_unique = [&](const std::string& nm) {
        if (nm.empty()) return;
        if (std::find(targets.begin(), targets.end(), nm) == targets.end()) {
            targets.push_back(nm);
        }
    };
    push_unique(selected_entity_name_);

    const auto& world = runtime_.world();
    const auto& emap = runtime_.entity_map();
    if (targets.empty()) {
        world.each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
            if (targets.size() >= 3u) return;
            if (e == editor_camera_entity_) return;
            push_unique(std::string(nc.view()));
        });
    }

    const auto all_types = ecs::TypeRegistry::instance().all_types();

    for (const std::string& ename : targets) {
        EntityWatchSnapshot snap{};
        snap.entity_name = ename;

        ecs::Entity ent = ecs::Entity::null();
        if (auto it = emap.entities.find(ename); it != emap.entities.end() && world.is_alive(it->second)) {
            ent = it->second;
        } else {
            world.each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
                if (!ent.is_valid() && nc.view() == ename) {
                    ent = e;
                }
            });
        }

        if (!ent.is_valid() || !world.is_alive(ent)) {
            out.push_back(std::move(snap));
            continue;
        }
        snap.alive = true;

        if (const auto* tf = world.get<ecs::TransformComponent>(ent)) {
            snap.world_pos = Float3{
                tf->world_matrix.cols[3].x,
                tf->world_matrix.cols[3].y,
                tf->world_matrix.cols[3].z
            };
        }

        for (const auto& desc : all_types) {
            if (!desc || !desc->has_on_entity || !desc->get_const_on_entity) {
                continue;
            }
            if (!desc->has_on_entity(world, ent)) {
                continue;
            }
            const void* comp_ptr = desc->get_const_on_entity(world, ent);
            if (!comp_ptr) {
                continue;
            }
            const std::string comp_lbl = desc->short_name.empty() ? desc->name : desc->short_name;
            for (const ecs::PropertyMeta& pm : desc->properties) {
                if (!pm.inspectable) {
                    continue;
                }
                auto pv = desc->get_property(comp_ptr, pm.name);
                if (!pv) {
                    continue;
                }
                snap.properties.push_back(EntityWatchProperty{
                    comp_lbl,
                    pm.name,
                    format_prop_value(pm, *pv)
                });
            }
        }

        out.push_back(std::move(snap));
    }

    return out;
}

void EditorApp::build_vfx_inspector_ui() {
    if (!vfx_inspector_visible_) {
        return;
    }
    const UiRect r = vfx_inspector_rect();
    ui_.begin_panel("VFX Inspector", r.x, r.y, r.w, r.h);

    float y = r.y + 28.0f;
    const float pad = 8.0f;
    const float inner_w = std::max(120.0f, r.w - pad * 2.0f);
    const float bx_right = r.x + r.w - pad;

    if (ui_.button("vfx_close", "X", bx_right - 22.0f, r.y + 4.0f, 22.0f, 18.0f, false)) {
        vfx_inspector_visible_ = false;
        return;
    }

    auto& psys = runtime_.particles();
    particles::VfxGraphInstance* active_graph = nullptr;
    if (vfx_preview_entity_.is_valid()) {
        active_graph = psys.find_vfx_graph(vfx_preview_entity_);
    }
    if (!active_graph && !psys.vfx_graphs().empty()) {
        active_graph = psys.vfx_graphs().front().graph.get();
        vfx_preview_entity_ = psys.vfx_graphs().front().entity;
    }

    if (!active_graph || !active_graph->is_initialized()) {
        ui_.add_text(r.x + pad, y, "No active .stvfx graph", pack_rgba(200, 210, 225, 255), 1.0f);
        y += 20.0f;
        if (!vfx_last_error_.empty()) {
            ui_.add_text(r.x + pad, y, vfx_last_error_.substr(0u, 46u), pack_rgba(255, 110, 100, 255), 1.0f);
        }
        return;
    }

    const particles::VfxGraphStats st = active_graph->stats();
    const uint32_t max_chars = static_cast<uint32_t>(std::max(12.0f, inner_w / 7.5f));
    auto clip = [max_chars](const std::string& s) -> std::string {
        return (s.size() > max_chars && max_chars > 2u) ? (s.substr(0u, max_chars - 2u) + "..") : s;
    };

    ui_.add_text(r.x + pad, y,
                 clip(std::format("{}  gen={}  alive={}", active_graph->asset().name, st.reload_generation, st.total_alive)),
                 pack_rgba(140, 220, 255, 255), 1.0f);
    y += 16.0f;
    ui_.add_text(r.x + pad, y,
                 clip(std::format("col={} sub={} rib={} mesh={}",
                                  st.collision_events, st.sub_emitter_events, st.ribbon_verts, st.mesh_alive)),
                 pack_rgba(190, 205, 220, 255), 1.0f);
    y += 18.0f;

    // Hot-reload status banner (safe fallback keeps last-valid running graph alive)
    if (!vfx_last_error_.empty()) {
        ui_.add_rect_filled(r.x + pad, y, inner_w, 18.0f, pack_rgba(95, 28, 28, 235));
        ui_.add_text(r.x + pad + 4.0f, y + 3.0f,
                     clip("ReloadErr: " + vfx_last_error_), pack_rgba(255, 185, 180, 255), 1.0f);
        y += 22.0f;
    }

    // Action row: Reload + Burst
    const float half_btn = std::min(88.0f, (inner_w - 6.0f) * 0.5f);
    if (ui_.button("vfx_reload", "Reload", r.x + pad, y, half_btn, 22.0f, false)) {
        (void)hot_reload_vfx_inspector();
    }
    const auto& stages = active_graph->stages();
    if (vfx_selected_stage_ >= stages.size()) {
        vfx_selected_stage_ = 0u;
    }
    const std::string sel_name = stages.empty() ? std::string{} : stages[vfx_selected_stage_].stage.name;
    if (ui_.button("vfx_burst", "Burst 24", r.x + pad + half_btn + 6.0f, y, half_btn, 22.0f, false) && !sel_name.empty()) {
        (void)trigger_vfx_preview_burst(sel_name, 24u);
    }
    y += 28.0f;

    // Stage selector list (strictly clamped to drawer bounds)
    const float bottom_limit = r.y + r.h - 10.0f;
    const float list_bottom = std::min(y + 104.0f, bottom_limit - 108.0f);
    for (size_t i = 0u; i < stages.size() && (y + 20.0f) <= list_bottom; ++i) {
        const auto& sr = stages[i];
        const bool selected = (static_cast<uint32_t>(i) == vfx_selected_stage_);
        const std::string label = clip(std::format("{} [{}] {}/{}",
                                                   sr.stage.name,
                                                   particles::vfx_render_mode_to_string(sr.stage.render_mode).substr(0, 4),
                                                   sr.alive_count, sr.stage.max_particles));
        const std::string id = std::format("vfx_st_{}", i);
        if (ui_.button(id, label, r.x + pad, y, inner_w, 19.0f, selected)) {
            vfx_selected_stage_ = static_cast<uint32_t>(i);
        }
        y += 21.0f;
    }

    // Selected stage live overrides (spawn rate scale, curl strength, soft fade dist, sub-emitters)
    if (!stages.empty() && (y + 20.0f) < bottom_limit) {
        const auto& sr = stages[vfx_selected_stage_];
        const float cur_rate_scale = sr.live_override.spawn_rate_scale.value_or(1.0f);
        const float cur_curl = sr.live_override.curl_strength.value_or(sr.stage.force_field.curl_strength);
        const float cur_soft = sr.live_override.soft_fade_dist.value_or(sr.stage.soft_fade_dist);
        const bool cur_sub = sr.live_override.sub_emitters_enabled.value_or(true);

        y += 4.0f;
        auto ov_row = [&](const char* id_pfx, const std::string& label, float& val, float step, float lo, float hi) -> bool {
            if (y + 20.0f > bottom_limit) return false;
            ui_.add_text(r.x + pad, y + 3.0f, label, pack_rgba(215, 225, 240, 255), 1.0f);
            const float btn_w = 24.0f;
            bool changed = false;
            if (ui_.button(std::string(id_pfx) + "_m", "-", bx_right - btn_w * 2.0f - 4.0f, y, btn_w, 18.0f, false)) {
                val = std::clamp(val - step, lo, hi);
                changed = true;
            }
            if (ui_.button(std::string(id_pfx) + "_p", "+", bx_right - btn_w, y, btn_w, 18.0f, false)) {
                val = std::clamp(val + step, lo, hi);
                changed = true;
            }
            y += 22.0f;
            return changed;
        };

        float next_rate = cur_rate_scale;
        float next_curl = cur_curl;
        float next_soft = cur_soft;
        bool next_sub = cur_sub;
        bool any_changed = false;
        any_changed |= ov_row("vfx_rate", std::format("Rate x{:.2f}", cur_rate_scale), next_rate, 0.25f, 0.0f, 8.0f);
        any_changed |= ov_row("vfx_curl", std::format("Curl {:.2f}", cur_curl), next_curl, 0.5f, 0.0f, 25.0f);
        any_changed |= ov_row("vfx_soft", std::format("Soft {:.2f}", cur_soft), next_soft, 0.15f, 0.0f, 10.0f);
        if (y + 20.0f <= bottom_limit) {
            if (ui_.button("vfx_sub", cur_sub ? "SubEmit: ON" : "SubEmit: OFF", r.x + pad, y, std::min(126.0f, inner_w), 19.0f, cur_sub)) {
                next_sub = !cur_sub;
                any_changed = true;
            }
        }
        if (any_changed) {
            (void)set_vfx_stage_override(sr.stage.name, next_rate, next_curl, next_soft, next_sub);
        }
    }
}

UiRect EditorApp::vfx_inspector_rect() const noexcept {
    const UiRect vp = viewport_rect();
    const float w = std::clamp(vp.w * 0.44f, 220.0f, 340.0f);
    const float h = std::clamp(vp.h - 20.0f, 180.0f, 320.0f);
    const float x = vp.x + std::max(6.0f, vp.w - w - 8.0f);
    const float y = vp.y + 8.0f;
    return UiRect{x, y, std::min(w, std::max(120.0f, vp.w - 12.0f)), std::min(h, std::max(120.0f, vp.h - 12.0f))};
}

Status EditorApp::load_vfx_asset_for_inspector(const std::filesystem::path& path, std::string* out_error) {
    auto parsed = particles::load_stvfx_file(path);
    if (!parsed) {
        vfx_last_error_ = parsed.error().message;
        vfx_status_ok_ = false;
        if (out_error) *out_error = vfx_last_error_;
        return std::unexpected(parsed.error());
    }
    auto& world = runtime_.world();
    if (!vfx_preview_entity_.is_valid() || !world.is_alive(vfx_preview_entity_)) {
        vfx_preview_entity_ = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("__VfxInspectorPreview");
        world.add_component(vfx_preview_entity_, nc);
        ecs::TransformComponent tf{};
        tf.position = Float3{0.0f, 1.0f, 0.0f};
        world.add_component(vfx_preview_entity_, tf);
    }
    if (auto st = runtime_.particles().attach_vfx_graph(vfx_preview_entity_, std::move(*parsed), path.string()); !st) {
        vfx_last_error_ = st.error().message;
        vfx_status_ok_ = false;
        if (out_error) *out_error = vfx_last_error_;
        return st;
    }
    vfx_path_ = path;
    vfx_selected_stage_ = 0u;
    vfx_last_error_.clear();
    vfx_status_ok_ = true;
    status_message_ = "Loaded VFX: " + path.filename().string();
    return {};
}

Status EditorApp::hot_reload_vfx_inspector(std::string* out_error) {
    if (vfx_path_.empty()) {
        const Status st = std::unexpected(make_error(ErrorCode::InvalidArgument, "No .stvfx file path bound to VFX Inspector"));
        vfx_last_error_ = st.error().message;
        vfx_status_ok_ = false;
        if (out_error) *out_error = vfx_last_error_;
        return st;
    }
    std::string err;
    auto st = runtime_.particles().reload_vfx_graph_from_file(vfx_preview_entity_, vfx_path_, &err);
    if (!st) {
        vfx_last_error_ = err.empty() ? st.error().message : err;
        vfx_status_ok_ = false;
        if (out_error) *out_error = vfx_last_error_;
        status_message_ = "VFX reload failed (kept last valid)";
        return st;
    }
    vfx_last_error_.clear();
    vfx_status_ok_ = true;
    status_message_ = "Reloaded VFX: " + vfx_path_.filename().string();
    return {};
}

bool EditorApp::trigger_vfx_preview_burst(std::string_view stage_name, uint32_t count) {
    if (auto* g = runtime_.particles().find_vfx_graph(vfx_preview_entity_)) {
        return g->trigger_burst(stage_name, count);
    }
    return false;
}

Status EditorApp::set_vfx_stage_override(std::string_view stage_name,
                                         float spawn_rate_scale,
                                         float curl_strength,
                                         float soft_fade_dist,
                                         bool sub_emitters_enabled) {
    auto* g = runtime_.particles().find_vfx_graph(vfx_preview_entity_);
    if (!g) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No active VFX graph in inspector"));
    }
    particles::VfxStageOverride ov{};
    ov.spawn_rate_scale = spawn_rate_scale;
    ov.curl_strength = curl_strength;
    ov.soft_fade_dist = soft_fade_dist;
    ov.sub_emitters_enabled = sub_emitters_enabled;
    return g->set_stage_override(stage_name, ov);
}

void EditorApp::build_debug_toolbar_ui() {
    const bool show_strip = debug_toolbar_visible_ ||
                            debug_view_mode_ != DebugViewMode::Lit ||
                            debug_overlay_flags_ != DebugOverlayFlags::None ||
                            scheduler_dag_visible_ ||
                            entity_watch_visible_;
    if (!show_strip) {
        return;
    }

    const UiRect vp = viewport_rect();
    const float sx = vp.x + 8.0f;
    const float sy = vp.y + 6.0f;
    const float sw = std::max(220.0f, vp.w - 16.0f);
    const bool two_rows = (sw < kDebugStripTwoRowThreshold);
    const float sh = two_rows ? 54.0f : 28.0f;

    ui_.register_blocker_rect(sx, sy, sw, sh);
    ui_.add_rect_filled(sx, sy, sw, sh, pack_rgba(18, 24, 34, 236));
    ui_.add_rect_border(sx, sy, sw, sh, 1.0f, pack_rgba(68, 108, 152, 245));
    ui_.push_clip_rect(sx, sy, sw, sh);

    float bx = sx + 6.0f;
    float by = sy + 3.0f;
    const float bh = 22.0f;

    auto advance_or_wrap = [&](float next_w) {
        if (two_rows && (bx + next_w > sx + sw - 6.0f) && by < sy + 20.0f) {
            bx = sx + 6.0f;
            by = sy + 29.0f;
        }
    };

    const std::string view_lbl = std::string("View:") +
                                 std::string(rhi::debug_view_mode_display_name(debug_view_mode_));
    if (ui_.button("dbg_view", view_lbl, bx, by, 126.0f, bh, debug_view_mode_ != DebugViewMode::Lit)) {
        cycle_debug_view_mode(1);
    }
    bx += 130.0f;

    auto ov_btn = [&](const char* id, const char* lbl, float bw, DebugOverlayFlags bit) {
        advance_or_wrap(bw);
        const bool on = has_overlay(debug_overlay_flags_, bit);
        if (ui_.button(id, lbl, bx, by, bw, bh, on)) {
            toggle_debug_overlay(bit);
        }
        bx += bw + 4.0f;
    };

    ov_btn("dbg_phys", "Colliders", 74.0f, DebugOverlayFlags::PhysicsColliders);
    ov_btn("dbg_nav",  "Nav",       38.0f, DebugOverlayFlags::NavMeshAndCrowd);
    ov_btn("dbg_ai",   "AI",        30.0f, DebugOverlayFlags::AiPerception);
    ov_btn("dbg_lgt",  "Lights",    56.0f, DebugOverlayFlags::LightBounds);
    ov_btn("dbg_ddgi", "DDGI",      44.0f, DebugOverlayFlags::DdgiProbes);
    ov_btn("dbg_cell", "Cells",     48.0f, DebugOverlayFlags::WorldPartitionCells);

    advance_or_wrap(40.0f);
    if (ui_.button("dbg_dag", "DAG", bx, by, 40.0f, bh, scheduler_dag_visible_)) {
        scheduler_dag_visible_ = !scheduler_dag_visible_;
    }
    bx += 44.0f;

    advance_or_wrap(52.0f);
    if (ui_.button("dbg_watch", "Watch", bx, by, 52.0f, bh, entity_watch_visible_)) {
        entity_watch_visible_ = !entity_watch_visible_;
    }
    bx += 56.0f;

    // Rank 14 Upscaler + Reactive Mask preview controls inside Debug Toolbar.
    // Every compact label strictly fits len * 8 + 10 <= bw so glyphs never clip or collide.
    const bool up_on = upscaler_enabled();
    const char* up_lbl = up_on ? compact_upscaler_backend_label(upscaler_backend()) : "Up:Off";
    advance_or_wrap(68.0f);
    if (ui_.button("dbg_upscale", up_lbl, bx, by, 68.0f, bh, up_on)) {
        cycle_upscaler_backend();
    }
    bx += 72.0f;

    if (up_on) {
        const char* q_lbl = compact_upscaler_quality_label(upscaler_quality());
        advance_or_wrap(68.0f);
        if (ui_.button("dbg_up_qual", q_lbl, bx, by, 68.0f, bh, true)) {
            cycle_upscaler_quality();
        }
        bx += 72.0f;
    }

    const bool react_on = (debug_view_mode_ == DebugViewMode::ReactiveMask);
    advance_or_wrap(52.0f);
    if (ui_.button("dbg_reactive", "React", bx, by, 52.0f, bh, react_on)) {
        toggle_reactive_mask_preview();
    }
    bx += 56.0f;

    const float rem = (sx + sw - 6.0f) - bx;
    if (rem >= 88.0f) {
        const std::string line_info = std::format("Lines:{}", debug_draw_batch_.total_line_count());
        ui_.add_text(bx, by + 6.0f, line_info, pack_rgba(145, 220, 245, 255), 1.0f);
    }
    ui_.pop_clip_rect();
}

void EditorApp::build_scheduler_dag_ui() {
    if (!scheduler_dag_visible_) {
        return;
    }

    const UiRect vp = viewport_rect();
    const ViewportOverlayLayout layout = compute_viewport_overlay_layout(
        vp, true, profiler_overlay_visible_, scheduler_dag_visible_, entity_watch_visible_);
    const float px = layout.dag.x;
    const float py = layout.dag.y;
    const float pw = layout.dag.w;
    const float ph = layout.dag.h;

    const ecs::SystemScheduleReport rep = runtime_.schedule_report();
    const std::string title = std::format("Scheduler DAG ({}S / {}W / Par:{})",
                                          rep.total_systems, rep.total_waves, rep.max_parallel_width);
    ui_.begin_panel(fit_overlay_label(title, pw - 16.0f), px, py, pw, ph, pack_rgba(16, 22, 32, 242));

    const float ix = px + 8.0f;
    const float iw = pw - 16.0f;
    float y = py + 28.0f;
    const std::string summary = std::format("Edges: {} conflict, {} explicit",
                                            rep.total_conflict_edges, rep.total_explicit_edges);
    ui_.add_text(ix, y + 5.0f, fit_overlay_label(summary, std::max(24.0f, iw - 28.0f)),
                 pack_rgba(160, 220, 255, 255), 1.0f);
    if (ui_.button("dag_close", "X", px + pw - 30.0f, y, 22.0f, 20.0f)) {
        scheduler_dag_visible_ = false;
        ui_.end_panel();
        return;
    }
    y += 24.0f;

    // Build quick lookup of per-system timing & access summary
    std::unordered_map<std::string_view, const ecs::SystemAccessSummary*> sys_map;
    sys_map.reserve(rep.systems.size());
    for (const ecs::SystemAccessSummary& s : rep.systems) {
        sys_map.emplace(s.name, &s);
    }

    // Estimate scrollable content height
    float content_h = 8.0f;
    for (const ecs::PhaseScheduleReport& ph_rep : rep.phases) {
        if (ph_rep.system_count == 0u) continue;
        content_h += 20.0f;
        for (const ecs::SystemWaveReport& w_rep : ph_rep.waves) {
            content_h += 18.0f + static_cast<float>(w_rep.systems.size()) * 15.0f;
        }
        content_h += 6.0f;
    }
    content_h = std::max(content_h, 48.0f);

    const float list_h = std::max(40.0f, (py + ph) - y - 6.0f);
    ui_.begin_scroll_region("dag_scroll", px + 4.0f, y, pw - 8.0f, list_h,
                            scheduler_dag_scroll_y_, content_h);

    float ry = y - scheduler_dag_scroll_y_;
    bool any_phase = false;
    for (const ecs::PhaseScheduleReport& ph_rep : rep.phases) {
        if (ph_rep.system_count == 0u) {
            continue;
        }
        any_phase = true;
        if (ry + 18.0f >= y && ry <= y + list_h) {
            ui_.add_rect_filled(ix, ry, iw, 17.0f, pack_rgba(34, 48, 70, 235));
            const std::string ph_hdr = std::format("{} ({}W maxPar:{})",
                                                   ecs::system_phase_to_string(ph_rep.phase),
                                                   ph_rep.wave_count,
                                                   ph_rep.max_parallel_width);
            ui_.add_text(ix + 4.0f, ry + 4.0f, fit_overlay_label(ph_hdr, iw - 8.0f),
                         pack_rgba(245, 220, 125, 255), 1.0f);
        }
        ry += 20.0f;

        for (const ecs::SystemWaveReport& w_rep : ph_rep.waves) {
            if (ry + 16.0f >= y && ry <= y + list_h) {
                const uint32_t wcol = (w_rep.parallel_width >= 2u)
                    ? pack_rgba(95, 240, 145, 255)
                    : pack_rgba(170, 200, 235, 255);
                const std::string w_hdr = std::format("  Wave {} ({} sys, par x{})",
                                                      w_rep.wave_index,
                                                      w_rep.systems.size(),
                                                      w_rep.parallel_width);
                ui_.add_text(ix + 2.0f, ry + 2.0f, fit_overlay_label(w_hdr, iw - 4.0f), wcol, 1.0f);
            }
            ry += 18.0f;

            for (const std::string& sname : w_rep.systems) {
                if (ry + 14.0f >= y && ry <= y + list_h) {
                    std::string sline = "    " + sname;
                    if (auto it = sys_map.find(sname); it != sys_map.end() && it->second != nullptr) {
                        const auto& sa = *it->second;
                        sline = std::format("    {} {:.2f}ms R:{} W:{}{}",
                                            sname,
                                            sa.last_execution_ms,
                                            sa.reads_components.size() + sa.reads_resources.size(),
                                            sa.writes_components.size() + sa.writes_resources.size(),
                                            sa.main_thread_only ? " [MT]" : "");
                    }
                    ui_.add_text(ix + 2.0f, ry + 1.0f, fit_overlay_label(sline, iw - 6.0f),
                                 pack_rgba(215, 226, 242, 255), 1.0f);
                }
                ry += 15.0f;
            }
        }
        ry += 6.0f;
    }

    if (!any_phase) {
        ui_.add_text(ix + 4.0f, ry + 4.0f, "(no scheduled systems)", pack_rgba(155, 170, 190, 255), 1.0f);
    }

    ui_.end_scroll_region();
    ui_.end_panel();
}

void EditorApp::build_entity_watch_ui() {
    if (!entity_watch_visible_) {
        return;
    }

    const UiRect vp = viewport_rect();
    const ViewportOverlayLayout layout = compute_viewport_overlay_layout(
        vp, true, profiler_overlay_visible_, scheduler_dag_visible_, entity_watch_visible_);
    const float px = layout.watch.x;
    const float py = layout.watch.y;
    const float pw = layout.watch.w;
    const float ph = layout.watch.h;

    const auto snaps = sample_entity_watch();
    const std::string title = std::format("Entity Watch ({} live)", snaps.size());
    ui_.begin_panel(fit_overlay_label(title, pw - 16.0f), px, py, pw, ph, pack_rgba(16, 22, 32, 242));

    const float ix = px + 8.0f;
    const float iw = pw - 16.0f;
    float y = py + 28.0f;
    if (ui_.button("watch_pin", "+Pin Selected", ix, y, 116.0f, 20.0f, false)) {
        if (!selected_entity_name_.empty()) {
            add_watched_entity(selected_entity_name_);
        }
    }
    if (ui_.button("watch_clr", "Clear", ix + 122.0f, y, 50.0f, 20.0f, false)) {
        clear_watched_entities();
    }
    const float close_x = px + pw - 30.0f;
    const std::string tick_txt = std::format("T:{} {}",
                                             static_cast<unsigned long long>(runtime_.clock().fixed_tick()),
                                             is_in_play_mode() ? "[PLAY]" : "[EDIT]");
    const float tick_x = ix + 176.0f;
    const float tick_w = close_x - tick_x - 4.0f;
    if (tick_w >= 32.0f) {
        ui_.add_text(tick_x, y + 5.0f, fit_overlay_label(tick_txt, tick_w),
                     is_in_play_mode() ? pack_rgba(110, 245, 145, 255) : pack_rgba(175, 210, 245, 255), 1.0f);
    }
    if (ui_.button("watch_close", "X", close_x, y, 22.0f, 20.0f)) {
        entity_watch_visible_ = false;
        ui_.end_panel();
        return;
    }
    y += 24.0f;

    float content_h = 8.0f;
    for (const EntityWatchSnapshot& sn : snaps) {
        content_h += 20.0f + static_cast<float>(std::min<size_t>(sn.properties.size(), 16u)) * 14.0f + 6.0f;
    }
    content_h = std::max(content_h, 48.0f);

    const float list_h = std::max(40.0f, (py + ph) - y - 6.0f);
    ui_.begin_scroll_region("watch_scroll", px + 4.0f, y, pw - 8.0f, list_h,
                            entity_watch_scroll_y_, content_h);

    float ry = y - entity_watch_scroll_y_;
    for (const EntityWatchSnapshot& sn : snaps) {
        if (ry + 18.0f >= y && ry <= y + list_h) {
            ui_.add_rect_filled(ix, ry, iw, 17.0f,
                                sn.alive ? pack_rgba(32, 52, 68, 235) : pack_rgba(68, 32, 36, 235));
            const std::string ehdr = sn.alive
                ? std::format("{} @({:.1f},{:.1f},{:.1f})", sn.entity_name,
                              sn.world_pos.x, sn.world_pos.y, sn.world_pos.z)
                : (sn.entity_name + " [dead]");
            ui_.add_text(ix + 4.0f, ry + 4.0f, fit_overlay_label(ehdr, iw - 8.0f),
                         sn.alive ? pack_rgba(145, 235, 255, 255) : pack_rgba(240, 130, 130, 255), 1.0f);
        }
        ry += 20.0f;

        const size_t max_props = std::min<size_t>(sn.properties.size(), 16u);
        for (size_t pi = 0u; pi < max_props; ++pi) {
            const EntityWatchProperty& wp = sn.properties[pi];
            if (ry + 13.0f >= y && ry <= y + list_h) {
                const std::string pline = "  " + wp.component + "." + wp.property + " = " + wp.value;
                ui_.add_text(ix + 2.0f, ry + 1.0f, fit_overlay_label(pline, iw - 6.0f),
                             pack_rgba(210, 224, 240, 255), 1.0f);
            }
            ry += 14.0f;
        }
        ry += 6.0f;
    }

    if (snaps.empty()) {
        ui_.add_text(ix + 4.0f, ry + 4.0f, "(select or pin an entity)", pack_rgba(155, 170, 190, 255), 1.0f);
    }

    ui_.end_scroll_region();
    ui_.end_panel();
}

} // namespace stratum::editor
