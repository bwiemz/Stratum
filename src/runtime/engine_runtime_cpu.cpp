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
    sw_frame_dirty_ = true;
    last_stats_ = CpuFrameStats{};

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
        auto rres = sw_rhi_.render_world(sim_.world(), sim_.assets());
        if (!rres) {
            return std::unexpected(rres.error());
        }
        last_stats_.draw_calls = rres->visible_draws;
        last_stats_.triangles = rres->triangles_rendered;
        sw_frame_dirty_ = false;
    }
    return {};
}

Result<CpuFrameStats> EngineRuntime::step_frame(float raw_dt) {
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

    if (hooks_.on_frame_input) {
        hooks_.on_frame_input(*this, raw_dt);
    }

    SimulationStepCallbacks cbs{};
    cbs.plugin_host_ptr = this;
    cbs.ui_width = config_.width;
    cbs.ui_height = config_.height;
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
            auto rres = sw_rhi_.render_world(sim_.world(), sim_.assets());
            if (!rres) {
                if (config_.defer_input_begin_frame) {
                    sim_.input().begin_frame();
                }
                if (profiling_frame) {
                    core::Profiler::end_frame();
                }
                return std::unexpected(rres.error());
            }
            last_stats_.draw_calls = rres->visible_draws;
            last_stats_.triangles = rres->triangles_rendered;
            sw_frame_dirty_ = false;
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
        auto st = step_frame(fixed_dt);
        if (!st) {
            return std::unexpected(st.error());
        }
        ++count;
        if (config_.headless && !has_frame_limit) {
            break;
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

} // namespace stratum::runtime
