#include "stratum/runtime/engine_runtime.hpp"

#include "stratum/assets/texture.hpp"
#include "stratum/core/profiler.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace stratum::runtime {

EngineRuntime::~EngineRuntime() {
    shutdown();
}

Status EngineRuntime::init(const RuntimeConfig& config, RuntimeHooks hooks) {
    if (initialized_) {
        shutdown();
    }

    if (!config.headless) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Windowed mode requires a GPU/SDL3 build; pass headless=true in CPU-only SDK builds"));
    }
    if (!config.device_selection.is_empty()) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Vulkan GPU selector '" + config.device_selection.describe() +
                "' is unavailable in CPU-only SDK builds"));
    }
    if (config.backend != rhi::RhiBackendKind::Auto &&
        config.backend != rhi::RhiBackendKind::Software) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "CPU-only SDK build only supports software (or auto) backend"));
    }
    if (config.enable_renderer && (config.width == 0u || config.height == 0u)) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "EngineRuntime dimensions must be non-zero"));
    }

    config_ = config;
    hooks_ = std::move(hooks);
    quit_requested_ = false;
    frames_stepped_ = 0ULL;
    rendered_frames_ = 0ULL;
    rendered_draw_calls_ = 0u;
    sw_frame_dirty_ = true;
    last_stats_ = CpuFrameStats{};
    cpu_hitch_tracker_.set_hitch_threshold_ms(config_.hitch_threshold_ms);
    cpu_hitch_tracker_.reset();

    SimulationSessionConfig scfg{};
    scfg.headless_audio = true;
    scfg.enable_audio = config_.enable_audio;
    scfg.enable_animation = config_.enable_animation;
    scfg.enable_ai = config_.enable_ai;
    scfg.enable_scripts = config_.enable_scripts;
    scfg.enable_particles = config_.enable_particles;
    scfg.enable_cloth_hair = true;
    scfg.enable_ui = config_.enable_ui;
    scfg.enable_job_system = config_.enable_job_system;
    scfg.auto_step_character_controllers = config_.auto_step_character_controllers;
    scfg.auto_step_crowd = config_.auto_step_crowd;
    scfg.start_paused = config_.start_paused;
    scfg.clock = config_.clock;
    scfg.input_buffer_window_sec = config_.input_buffer_window_sec;
    scfg.rng_seed = config_.rng_seed;
    scfg.ui_width = config_.width;
    scfg.ui_height = config_.height;
    scfg.plugin_paths = config_.plugin_paths;
    if (auto st = sim_.init(scfg); !st) {
        shutdown();
        return st;
    }

    if (config_.enable_renderer) {
        rhi::RhiDeviceConfig rcfg{};
        rcfg.preferred_backend = rhi::RhiBackendKind::Software;
        rcfg.headless = true;
        rcfg.width = config_.width;
        rcfg.height = config_.height;
        rcfg.shadow_map_size = std::min(config_.shadow_map_size, 512u);
        rcfg.exposure = config_.exposure;
        if (auto st = sw_rhi_.init(rcfg); !st) {
            shutdown();
            return st;
        }
    }

    initialized_ = true;
    if (!config_.scene_path.empty()) {
        if (auto st = load_scene_transactional(config_.scene_path, SceneTransitionMode::ReplaceWorld); !st) {
            shutdown();
            return st;
        }
    }
    return {};
}

void EngineRuntime::shutdown() noexcept {
    if (sim_.has_scene() && hooks_.on_scene_unloading) {
        hooks_.on_scene_unloading(*this);
    }
    sw_rhi_.shutdown();
    sim_.shutdown();
    pending_transition_ = PendingSceneTransition{};
    last_stats_ = CpuFrameStats{};
    hooks_ = RuntimeHooks{};
    frames_stepped_ = 0ULL;
    rendered_frames_ = 0ULL;
    rendered_draw_calls_ = 0u;
    sw_frame_dirty_ = true;
    quit_requested_ = false;
    initialized_ = false;
}

Status EngineRuntime::load_scene_transactional(
    const std::filesystem::path& scene_path,
    SceneTransitionMode mode,
    const scene::ReconcileOptions& reconcile_opts) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    std::function<void()> before_unload;
    if (hooks_.on_scene_unloading) {
        before_unload = [this]() { hooks_.on_scene_unloading(*this); };
    }
    auto st = sim_.load_scene_transactional(
        scene_path, mode, reconcile_opts, true, before_unload);
    if (!st) {
        return st;
    }
    if (sw_rhi_.is_initialized()) {
        sw_rhi_.set_ambient_color(sim_.scene_doc().settings.ambient);
        sw_frame_dirty_ = true;
    }
    if (hooks_.on_scene_loaded) {
        hooks_.on_scene_loaded(*this);
    }
    return {};
}

Status EngineRuntime::load_scene_document_transactional(
    const scene::SceneDocument& doc,
    const std::filesystem::path& base_dir,
    SceneTransitionMode mode,
    const scene::ReconcileOptions& reconcile_opts) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    std::function<void()> before_unload;
    if (hooks_.on_scene_unloading) {
        before_unload = [this]() { hooks_.on_scene_unloading(*this); };
    }
    auto st = sim_.load_scene_document_transactional(
        doc, base_dir, mode, reconcile_opts, true, {}, before_unload);
    if (!st) {
        return st;
    }
    if (sw_rhi_.is_initialized()) {
        sw_rhi_.set_ambient_color(sim_.scene_doc().settings.ambient);
        sw_frame_dirty_ = true;
    }
    if (hooks_.on_scene_loaded) {
        hooks_.on_scene_loaded(*this);
    }
    return {};
}

Status EngineRuntime::reload_scene_transactional(
    SceneTransitionMode mode,
    const scene::ReconcileOptions& reconcile_opts) {
    if (!initialized_ || sim_.scene_path().empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No active scene path to reload"));
    }
    const std::filesystem::path target = sim_.scene_path();
    return load_scene_transactional(target, mode, reconcile_opts);
}

void EngineRuntime::request_scene_transition(std::filesystem::path next_scene_path,
                                             SceneTransitionMode mode,
                                             const scene::ReconcileOptions& reconcile_opts) {
    pending_transition_ = PendingSceneTransition{};
    pending_transition_.active = true;
    pending_transition_.has_doc = false;
    pending_transition_.mode = mode;
    pending_transition_.reconcile_opts = reconcile_opts;
    pending_transition_.scene_path = std::move(next_scene_path);
}

void EngineRuntime::request_scene_transition(scene::SceneDocument next_doc,
                                             std::filesystem::path base_dir,
                                             SceneTransitionMode mode,
                                             const scene::ReconcileOptions& reconcile_opts) {
    pending_transition_ = PendingSceneTransition{};
    pending_transition_.active = true;
    pending_transition_.has_doc = true;
    pending_transition_.mode = mode;
    pending_transition_.reconcile_opts = reconcile_opts;
    pending_transition_.doc = std::move(next_doc);
    pending_transition_.base_dir = std::move(base_dir);
}

Status EngineRuntime::ensure_sw_rendered() {
    if (!sw_rhi_.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Software RHI not initialized"));
    }
    if (sw_frame_dirty_) {
        sw_rhi_.set_cinematic_post_params(sim_.sequence_player().cinematic_post_params());
        std::vector<rhi::RhiUiVertex> ui_verts;
        std::vector<rhi::RhiUiDrawCmd> ui_cmds;
        rhi::RhiUiOverlayData ui_data{};
        auto* ui_ctx = sim_.ui_context();
        if (ui_ctx && !ui_ctx->draw_list().empty()) {
            const auto& dl = ui_ctx->draw_list();
            ui_verts.reserve(dl.vertices().size());
            for (const ui::UiVertex& v : dl.vertices()) {
                ui_verts.push_back(rhi::RhiUiVertex{{v.pos[0], v.pos[1]}, {v.uv[0], v.uv[1]}, v.color, v.flags});
            }
            ui_cmds.reserve(dl.commands().size());
            for (const ui::UiDrawCmd& c : dl.commands()) {
                ui_cmds.push_back(rhi::RhiUiDrawCmd{
                    c.index_offset, c.index_count,
                    c.clip_rect.x, c.clip_rect.y, c.clip_rect.w, c.clip_rect.h,
                    c.texture_id, c.is_sdf
                });
            }
            ui_data.vertices = ui_verts;
            ui_data.indices = dl.indices();
            ui_data.commands = ui_cmds;
            ui_data.sdf_atlas_r8 = ui_ctx->font().sdf_r8();
            ui_data.sdf_width = ui_ctx->font().width();
            ui_data.sdf_height = ui_ctx->font().height();
            sw_rhi_.set_ui_overlay(&ui_data);
        } else {
            sw_rhi_.set_ui_overlay(nullptr);
        }
        auto rres = sw_rhi_.render_world(sim_.world(), sim_.assets());
        sw_rhi_.set_ui_overlay(nullptr);
        if (!rres) {
            return std::unexpected(rres.error());
        }
        last_stats_.draw_calls = rres->visible_draws;
        rendered_draw_calls_ = rres->visible_draws + rres->shadow_draws;
        last_stats_.triangles = rres->triangles_rendered;
        sw_frame_dirty_ = false;
        ++rendered_frames_;
    }
    return {};
}

Result<CpuFrameStats> EngineRuntime::step_frame(float raw_dt) {
    return step_frame_impl(raw_dt, std::nullopt);
}

Result<CpuFrameStats> EngineRuntime::step_frame_with_budget(float raw_dt, uint32_t max_ticks) {
    return step_frame_impl(raw_dt, max_ticks);
}

Result<CpuFrameStats> EngineRuntime::step_frame_impl(float raw_dt, std::optional<uint32_t> max_ticks) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    const auto t0 = std::chrono::steady_clock::now();

    if (pending_transition_.active) {
        PendingSceneTransition tr = std::move(pending_transition_);
        pending_transition_ = PendingSceneTransition{};
        Status tst = tr.has_doc
            ? load_scene_document_transactional(tr.doc, tr.base_dir, tr.mode, tr.reconcile_opts)
            : load_scene_transactional(tr.scene_path, tr.mode, tr.reconcile_opts);
        if (!tst) {
            return std::unexpected(tst.error());
        }
    }

    const bool profiling_frame = core::Profiler::is_enabled();
    if (profiling_frame) {
        core::Profiler::begin_frame();
    }

    if (!config_.defer_input_begin_frame) {
        sim_.input().begin_frame();
    }
    if (hooks_.on_frame_input) {
        hooks_.on_frame_input(*this, raw_dt);
    }
    if (config_.quit_on_escape && sim_.input().is_pressed(platform::ActionId::Quit)) {
        quit_requested_ = true;
    }

    SimulationStepCallbacks cbs{};
    cbs.plugin_host_ptr = this;
    cbs.ui_width = config_.width;
    cbs.ui_height = config_.height;
    cbs.max_fixed_ticks = max_ticks;
    if (hooks_.on_before_fixed_tick) {
        cbs.on_before_fixed_tick = [this](uint64_t tick, float fixed_dt) {
            hooks_.on_before_fixed_tick(*this, tick, fixed_dt);
        };
    }
    if (hooks_.on_fixed_update) {
        cbs.on_fixed_update = [this](float fixed_dt) { hooks_.on_fixed_update(*this, fixed_dt); };
    }
    if (hooks_.on_post_physics) {
        cbs.on_post_physics = [this](float fixed_dt) { hooks_.on_post_physics(*this, fixed_dt); };
    }
    if (hooks_.on_after_fixed_tick) {
        cbs.on_after_fixed_tick = [this](uint64_t tick) -> Status {
            return hooks_.on_after_fixed_tick(*this, tick);
        };
    }
    if (hooks_.on_variable_update) {
        cbs.on_variable_update = [this](float dt, float alpha) {
            hooks_.on_variable_update(*this, dt, alpha);
        };
    }

    auto sim_res = sim_.step_frame_simulation(raw_dt, cbs);
    if (!sim_res) {
        if (config_.defer_input_begin_frame) {
            sim_.input().begin_frame();
        }
        if (profiling_frame) {
            core::Profiler::end_frame();
        }
        return std::unexpected(sim_res.error());
    }

    sw_frame_dirty_ = true;
    if (config_.enable_renderer && sw_rhi_.is_initialized()) {
        const uint32_t interval = std::max(1u, config_.software_render_interval);
        if ((frames_stepped_ % static_cast<uint64_t>(interval)) == 0ULL) {
            if (auto st = ensure_sw_rendered(); !st) {
                if (config_.defer_input_begin_frame) {
                    sim_.input().begin_frame();
                }
                if (profiling_frame) {
                    core::Profiler::end_frame();
                }
                return std::unexpected(st.error());
            }
        }
    }

    if (config_.defer_input_begin_frame) {
        sim_.input().begin_frame();
    }

    ++frames_stepped_;
    last_stats_.frame_index = frames_stepped_;
    const auto t1 = std::chrono::steady_clock::now();
    last_stats_.cpu_frame_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (profiling_frame) {
        core::Profiler::end_frame();
    }
    cpu_hitch_tracker_.record_frame_ms(last_stats_.cpu_frame_ms);
    return last_stats_;
}

Status EngineRuntime::run() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    const bool has_frame_limit = (config_.max_frames > 0u);
    const float fixed_dt = sim_.clock().fixed_dt_f32();
    uint32_t count = 0u;
    while (!quit_requested_) {
        if (has_frame_limit && count >= config_.max_frames) {
            break;
        }
        if (sim_.clock().target_tick_reached()) {
            break;
        }
        auto st = step_frame(fixed_dt);
        if (!st) {
            return std::unexpected(st.error());
        }
        ++count;
        if (sim_.clock().target_tick_reached()) {
            break;
        }
        if (config_.headless && !has_frame_limit) {
            if (!sim_.clock().has_target_tick() || sim_.clock().is_paused() || sim_.clock().time_scale() <= 0.0f) {
                break;
            }
        }
    }
    return {};
}

Status EngineRuntime::readback_rgba8(std::vector<uint8_t>& out_rgba8,
                                     uint32_t& out_width,
                                     uint32_t& out_height) {
    if (auto st = ensure_sw_rendered(); !st) {
        return st;
    }
    return sw_rhi_.readback_rgba8(out_rgba8, out_width, out_height);
}

Status EngineRuntime::dump_ppm(const std::filesystem::path& out_path) {
    if (auto st = ensure_sw_rendered(); !st) {
        return st;
    }
    return sw_rhi_.dump_ppm(out_path);
}

Status EngineRuntime::dump_png(const std::filesystem::path& out_path) {
    if (auto st = ensure_sw_rendered(); !st) {
        return st;
    }
    return sw_rhi_.dump_png(out_path);
}

rhi::HardwareFeatureReport EngineRuntime::hardware_feature_report() const {
    if (!sw_rhi_.is_initialized()) {
        return rhi::make_non_vulkan_feature_report("none", "Renderer is disabled");
    }
    return rhi::make_non_vulkan_feature_report(
        "software", "CPU-only SDK build (STRATUM_NO_VULKAN=1)");
}

void EngineRuntime::request_frame_debug_capture(const core::FrameDebugCaptureOptions& opts) {
    pending_frame_debug_opts_ = opts;
    frame_debug_capture_requested_ = true;
}

core::MemoryDebugSnapshot EngineRuntime::capture_memory_snapshot(std::string_view label) const {
    core::MemoryDebugSnapshot snap = core::capture_cpu_memory_snapshot(label, frames_stepped_);
    snap.gpu_available = false;
    snap.gpu_name = sw_rhi_.is_initialized() ? sw_rhi_.capabilities().device_name : std::string("None");
    snap.residency = sim_.assets().residency_manager().debug_memory_info(32u);
    return snap;
}

Result<core::FrameDebugCapture> EngineRuntime::capture_frame_debug(
    const core::FrameDebugCaptureOptions& opts,
    float raw_dt) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

    const bool prev_prof_enabled = core::Profiler::is_enabled();
    struct ProfRestoreGuard {
        bool was_enabled = false;
        ~ProfRestoreGuard() noexcept {
            if (!was_enabled) {
                core::Profiler::set_enabled(false);
                core::Profiler::clear();
            }
        }
    } prof_guard{prev_prof_enabled};

    if (opts.include_cpu_flame_graph && !prev_prof_enabled) {
        core::Profiler::clear();
        core::Profiler::set_enabled(true);
    }

    auto step_res = step_frame(raw_dt);
    if (!step_res) {
        return std::unexpected(step_res.error());
    }
    if (sw_rhi_.is_initialized()) {
        if (auto st = ensure_sw_rendered(); !st) {
            return std::unexpected(st.error());
        }
    }

    core::FrameDebugCapture cap{};
    cap.frame_index = last_stats_.frame_index;
    cap.fixed_tick = sim_.clock().fixed_tick();
    cap.cpu_frame_ms = last_stats_.cpu_frame_ms;
    cap.gpu_frame_ms = 0.0;
    cap.backend = std::string(active_backend_name());
    cap.gpu_name = sw_rhi_.is_initialized() ? sw_rhi_.capabilities().device_name : std::string("None");
    cap.width = config_.width;
    cap.height = config_.height;
    cap.render_width = config_.width;
    cap.render_height = config_.height;

    if (sw_rhi_.is_initialized()) {
        core::FrameDebugPass p{};
        p.pass_index = 0u;
        p.declaration_index = 0u;
        p.name = "Software_PBR";
        p.stage = "Graphics";
        p.writes = {"LDRColor", "Depth"};
        p.draw_calls = last_stats_.draw_calls;
        p.triangles = last_stats_.triangles;
        p.instances = last_stats_.draw_calls;
        p.pipeline_binds = last_stats_.draw_calls > 0u ? 1u : 0u;
        p.cpu_submit_ms = last_stats_.cpu_frame_ms;

        if (opts.capture_pass_previews && !opts.pass_preview_dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(opts.pass_preview_dir, ec);
            const std::filesystem::path png_path = opts.pass_preview_dir / "pass_00_Software_PBR.png";
            if (auto pst = sw_rhi_.dump_png(png_path); pst) {
                p.preview_png_path = png_path.generic_string();
                p.preview_width = config_.width;
                p.preview_height = config_.height;
            }
        }
        cap.passes.push_back(std::move(p));

        core::FrameDebugResource ldr{};
        ldr.name = "LDRColor";
        ldr.is_image = true;
        ldr.format = "R8G8B8A8_UNORM";
        ldr.width = config_.width;
        ldr.height = config_.height;
        ldr.transient = false;
        ldr.alive = true;
        ldr.is_output = true;
        ldr.first_pass = 0u;
        ldr.last_pass = 0u;
        ldr.size_bytes = static_cast<uint64_t>(config_.width) * config_.height * 4ULL;
        cap.resources.push_back(std::move(ldr));
    }

    if (opts.include_cpu_flame_graph) {
        const core::ProfilerRawFrame raw = core::Profiler::snapshot_raw_frame(0u);
        cap.cpu_flame_roots = core::build_cpu_flame_graph(raw.cpu_events, raw.thread_names, raw.start_ns);
    }
    if (opts.include_memory_snapshot) {
        cap.memory = capture_memory_snapshot("frame_capture");
    }
    cap.pipeline_hitch = pipeline_hitch_stats();
    cap.recompute_totals();
    frame_debug_capture_requested_ = false;
    return cap;
}

Status EngineRuntime::prewarm_scene_pipelines(bool /*wait_for_completion*/, uint32_t /*timeout_ms*/) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    return {};
}

bool EngineRuntime::wait_for_prewarm(uint32_t /*timeout_ms*/) {
    return true;
}

rhi::PipelineHitchStats EngineRuntime::pipeline_hitch_stats() const {
    rhi::PipelineHitchStats stats{};
    cpu_hitch_tracker_.populate_stats(stats);
    return stats;
}

void EngineRuntime::set_hitch_threshold_ms(double threshold_ms) noexcept {
    config_.hitch_threshold_ms = threshold_ms;
    cpu_hitch_tracker_.set_hitch_threshold_ms(threshold_ms);
}

} // namespace stratum::runtime
