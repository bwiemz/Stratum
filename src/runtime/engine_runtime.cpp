#include "stratum/runtime/engine_runtime.hpp"

#include "stratum/core/log.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace stratum::runtime {

EngineRuntime::~EngineRuntime() {
    shutdown();
}

Status EngineRuntime::init(const RuntimeConfig& config, RuntimeHooks hooks) {
    shutdown();

    if (config.enable_renderer && (config.width == 0 || config.height == 0)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "EngineRuntime dimensions must be non-zero"));
    }

    config_ = config;
    hooks_ = std::move(hooks);
    clock_.configure(config_.clock);
    clock_.reset();
    clock_.set_paused(config_.start_paused);
    input_buffer_.set_buffer_window(config_.input_buffer_window_sec);
    input_buffer_.clear();
    quit_requested_ = false;

    if (config_.enable_job_system) {
        job_system_ = std::make_unique<core::JobSystem>();
    }

    // Pre-load initial scene document (if configured) so window title and renderer ambient
    // color / bindless texture flags are configured accurately on first init.
    bool have_initial_doc = false;
    scene::SceneDocument initial_doc{};
    std::filesystem::path initial_base_dir;
    if (!config_.scene_path.empty()) {
        auto doc_res = scene::load_stscene(config_.scene_path);
        if (!doc_res) {
            shutdown();
            return std::unexpected(doc_res.error());
        }
        if (auto st = scene::validate_scene(*doc_res); !st) {
            shutdown();
            return st;
        }
        initial_doc = std::move(*doc_res);
        initial_base_dir = config_.scene_path.parent_path();
        scene_path_ = config_.scene_path;
        have_initial_doc = true;
    }

    if (config_.enable_renderer) {
        platform::WindowDesc wdesc{};
        if (!config_.title.empty()) {
            wdesc.title = config_.title;
        } else if (have_initial_doc) {
            wdesc.title = "Stratum - " + initial_doc.name;
        } else {
            wdesc.title = "Stratum";
        }
        wdesc.width = config_.width;
        wdesc.height = config_.height;
        wdesc.headless = config_.headless;
        wdesc.resizable = config_.resizable;

        if (auto st = window_.init(wdesc); !st) {
            shutdown();
            return st;
        }
    }

    // Instantiate initial scene before renderer init so AssetRegistry texture count can
    // automatically enable bindless textures even when --nextgen is false.
    if (have_initial_doc) {
        auto map_res = scene::instantiate_scene(initial_doc, world_, assets_, initial_base_dir);
        if (!map_res) {
            shutdown();
            return std::unexpected(map_res.error());
        }
        scene_doc_ = std::move(initial_doc);
        entity_map_ = std::move(*map_res);
        scene_base_dir_ = initial_base_dir;
        has_scene_ = true;
    }

    if (config_.enable_renderer) {
        render::RendererConfig rcfg{};
        rcfg.headless = config_.headless;
        rcfg.width = config_.width;
        rcfg.height = config_.height;
        rcfg.enable_validation = config_.enable_validation;
        rcfg.shadow_map_size = config_.shadow_map_size;
        rcfg.exposure = config_.exposure;
        if (has_scene_) {
            rcfg.ambient_color = scene_doc_.settings.ambient;
        }
        rcfg.window = &window_;
        if (config_.nextgen) {
            rcfg.enable_nextgen_defaults();
        } else if (assets_.texture_count() > 0) {
            rcfg.enable_bindless_textures = true;
        }

        if (auto st = renderer_.init(rcfg); !st) {
            shutdown();
            return st;
        }
    }

    initialized_ = true;

    if (has_scene_) {
        if (auto st = bind_scene_subsystems(scene_base_dir_); !st) {
            shutdown();
            return st;
        }
        if (hooks_.on_scene_loaded) {
            hooks_.on_scene_loaded(*this);
        }
    } else if (config_.enable_audio) {
        audio_ = std::make_unique<audio::AudioSystem>();
        audio::AudioConfig acfg{};
        acfg.headless = config_.headless;
        if (auto st = audio_->init(acfg); !st) {
            shutdown();
            return st;
        }
    }

    return {};
}

void EngineRuntime::unload_active_scene() noexcept {
    if (has_scene_ && hooks_.on_scene_unloading) {
        hooks_.on_scene_unloading(*this);
    }

    if (renderer_.is_initialized() && renderer_.context().is_initialized() &&
        renderer_.context().vk().device_wait_idle) {
        renderer_.context().vk().device_wait_idle(renderer_.context().device());
    }

    if (scripts_) {
        scripts_->clear();
        scripts_.reset();
    }
    if (audio_) {
        audio_->shutdown();
        audio_.reset();
    }
    if (anim_) {
        anim_->detach_renderer();
        anim_->shutdown();
        anim_.reset();
    }

    physics_.clear();
    world_.clear();
    entity_map_ = scene::EntityMap{};
    scene_doc_ = scene::SceneDocument{};
    scene_path_.clear();
    scene_base_dir_.clear();
    clock_.reset_accumulator();
    input_buffer_.clear();
    has_scene_ = false;
}

Status EngineRuntime::bind_scene_subsystems(const std::filesystem::path& base_dir) {
    physics_.set_gravity(Vec3(scene_doc_.settings.gravity));
    physics_.sync_from_ecs(world_);

    if (config_.enable_animation && !entity_map_.skeleton_bindings.empty() && renderer_.is_initialized()) {
        anim_ = std::make_unique<animation::AnimationSystem>();
        if (auto st = anim_->init(renderer_); !st) {
            anim_.reset();
            return st;
        }
        for (const auto& b : entity_map_.skeleton_bindings) {
            auto sk_res = anim_->load_skinned_asset(b.uri, base_dir, &assets_);
            if (!sk_res) {
                anim_->shutdown();
                anim_.reset();
                return std::unexpected(sk_res.error());
            }
            if (auto* mr = world_.get<ecs::MeshRendererComponent>(b.entity)) {
                mr->mesh_asset_id = *sk_res;
                if (const auto* md = assets_.get_mesh(*sk_res)) {
                    mr->bounds_min = md->aabb_min;
                    mr->bounds_max = md->aabb_max;
                }
            }
            (void)anim_->bind_entity(b.entity, *sk_res);
        }
        anim_->register_with_renderer(renderer_, &world_);
    }

    const bool need_audio =
        config_.enable_audio || !entity_map_.audio_bindings.empty() || !entity_map_.script_bindings.empty();
    if (need_audio) {
        audio_ = std::make_unique<audio::AudioSystem>();
        audio::AudioConfig acfg{};
        acfg.headless = config_.headless;
        if (auto st = audio_->init(acfg); !st) {
            audio_.reset();
            return st;
        }
        for (const auto& b : entity_map_.audio_bindings) {
            if (b.extra == "stream") {
                if (auto st = audio_->register_stream_asset(b.uri, base_dir); !st) {
                    audio_->shutdown();
                    audio_.reset();
                    return std::unexpected(st.error());
                }
            } else {
                if (auto st = audio_->load_clip(b.uri, base_dir); !st) {
                    audio_->shutdown();
                    audio_.reset();
                    return std::unexpected(st.error());
                }
            }
        }
    }

    if (config_.enable_scripts && !entity_map_.script_bindings.empty()) {
        scripts_ = std::make_unique<scripting::ScriptSystem>();
        for (const auto& b : entity_map_.script_bindings) {
            std::string_view raw = b.uri;
            if (raw.starts_with("file://")) {
                raw.remove_prefix(7);
            }
            std::filesystem::path p(raw);
            if (p.is_relative() && !base_dir.empty()) {
                p = base_dir / p;
            }
            const bool is_module =
                (b.extra == "module" || b.extra == "native" || p.extension() == ".so");
            auto sres = is_module
                ? scripts_->load_module(b.uri, p)
                : scripts_->load_script_file(b.uri, p);
            if (!sres) {
                scripts_->clear();
                scripts_.reset();
                return std::unexpected(sres.error());
            }
            if (auto st = scripts_->bind_entity(world_, b.entity, *sres); !st) {
                scripts_->clear();
                scripts_.reset();
                return st;
            }
            if (auto* sc = world_.get<ecs::ScriptComponent>(b.entity)) {
                sc->enabled = b.flag;
            }
        }
    }

    if (renderer_.is_initialized()) {
        render::RendererConfig rcfg = renderer_.config();
        bool changed = false;
        if (rcfg.ambient_color != scene_doc_.settings.ambient) {
            rcfg.ambient_color = scene_doc_.settings.ambient;
            changed = true;
        }
        if (assets_.texture_count() > 0 && !rcfg.enable_bindless_textures) {
            rcfg.enable_bindless_textures = true;
            changed = true;
        }
        if (changed) {
            if (auto st = renderer_.set_config(rcfg); !st) {
                return st;
            }
        }
    }

    ecs::propagate_transforms(world_);
    return {};
}

Status EngineRuntime::load_scene(const std::filesystem::path& scene_path) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    return load_scene_document_internal(*doc_res, scene_path.parent_path(), scene_path);
}

Status EngineRuntime::load_scene_document(const scene::SceneDocument& doc,
                                          const std::filesystem::path& base_dir) {
    return load_scene_document_internal(doc, base_dir, {});
}

Status EngineRuntime::load_scene_document_internal(const scene::SceneDocument& doc,
                                                   const std::filesystem::path& base_dir,
                                                   const std::filesystem::path& source_path) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    if (auto st = scene::validate_scene(doc); !st) {
        return st;
    }

    // Stage into a fresh World first (using atomic instantiate_scene) so failed loads
    // never destroy the active world, clobber scene_path_, or leak newly loaded assets.
    ecs::World next_world;
    auto map_res = scene::instantiate_scene(doc, next_world, assets_, base_dir);
    if (!map_res) {
        return std::unexpected(map_res.error());
    }

    unload_active_scene();

    world_ = std::move(next_world);
    entity_map_ = std::move(*map_res);
    scene_doc_ = doc;
    scene_path_ = source_path;
    scene_base_dir_ = base_dir;
    has_scene_ = true;

    if (auto st = bind_scene_subsystems(scene_base_dir_); !st) {
        unload_active_scene();
        return st;
    }

    if (hooks_.on_scene_loaded) {
        hooks_.on_scene_loaded(*this);
    }
    return {};
}

void EngineRuntime::request_scene_transition(std::filesystem::path next_scene_path) {
    pending_transition_.active = true;
    pending_transition_.has_doc = false;
    pending_transition_.scene_path = std::move(next_scene_path);
    pending_transition_.base_dir.clear();
    pending_transition_.doc = scene::SceneDocument{};
}

void EngineRuntime::request_scene_transition(scene::SceneDocument next_doc,
                                             std::filesystem::path base_dir) {
    pending_transition_.active = true;
    pending_transition_.has_doc = true;
    pending_transition_.scene_path.clear();
    pending_transition_.base_dir = std::move(base_dir);
    pending_transition_.doc = std::move(next_doc);
}

Result<render::FrameStats> EngineRuntime::step_frame(float raw_dt) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

    // 1. Deferred scene transition boundary (never mid-substep)
    if (pending_transition_.active) {
        PendingSceneTransition tr = std::move(pending_transition_);
        pending_transition_ = {};
        Status st = tr.has_doc
            ? load_scene_document(tr.doc, tr.base_dir)
            : load_scene(tr.scene_path);
        if (!st) {
            return std::unexpected(st.error());
        }
    }

    // 2. Platform & Input polling + input buffer latching
    if (!config_.defer_input_begin_frame) {
        input_.begin_frame();
    }
    if (config_.enable_renderer && !config_.headless && window_.is_initialized()) {
        window_.poll_events(input_);
    }
    if (hooks_.on_frame_input) {
        hooks_.on_frame_input(*this, raw_dt);
    }
    if (config_.quit_on_escape && input_.is_pressed(platform::ActionId::Quit)) {
        quit_requested_ = true;
    }
    input_buffer_.latch_frame(input_, raw_dt);

    // 3. Deterministic fixed-step simulation substeps
    (void)clock_.step(raw_dt, [&](float fixed_dt) {
        input_buffer_.begin_fixed_step(fixed_dt);

        physics_.step_fixed_with_callback(fixed_dt, [&](float step_dt) {
            if (scripts_) {
                scripts_->update(world_, physics_, input_buffer_.fixed_step_input(), audio_.get(), step_dt);
            }
            if (hooks_.on_fixed_update) {
                hooks_.on_fixed_update(*this, step_dt);
            }
            physics_.sync_from_ecs(world_);
        });

        physics_.sync_to_ecs(world_);

        if (hooks_.on_post_physics) {
            hooks_.on_post_physics(*this, fixed_dt);
        }

        input_buffer_.end_fixed_step();
    });
    physics_.clear_pending_frame_forces();

    // 4. Variable render update (once per rendered frame)
    const float vis_dt = clock_.last_scaled_dt();
    if (hooks_.on_variable_update) {
        hooks_.on_variable_update(*this, raw_dt, clock_.interpolation_alpha());
    }
    if (anim_ && vis_dt > 0.0f) {
        anim_->update(world_, vis_dt);
    }
    ecs::propagate_transforms(world_);
    if (audio_) {
        audio_->update(world_, vis_dt);
        if (config_.headless && vis_dt > 0.0f) {
            float mix_scratch[512 * 2]{};
            audio_->render_frames(mix_scratch, 512);
        }
    }

    // 5. Render
    render::FrameStats stats{};
    if (config_.enable_renderer && renderer_.is_initialized()) {
        auto rres = renderer_.render_world(world_, assets_);
        if (config_.defer_input_begin_frame) {
            input_.begin_frame();
        }
        if (!rres) {
            return std::unexpected(rres.error());
        }
        stats = *rres;
    } else if (config_.defer_input_begin_frame) {
        input_.begin_frame();
    }

    last_stats_ = stats;
    return stats;
}

Status EngineRuntime::run() {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

    const float fixed_dt = clock_.fixed_dt_f32();
    const bool has_frame_limit = config_.max_frames > 0;
    uint32_t executed = 0;
    auto prev_tick = std::chrono::steady_clock::now();

    while (!quit_requested_) {
        if (has_frame_limit && executed >= config_.max_frames) {
            break;
        }
        if (config_.enable_renderer && !config_.headless && window_.should_close()) {
            break;
        }

        float frame_dt = fixed_dt;
        if (!config_.headless) {
            const auto now = std::chrono::steady_clock::now();
            frame_dt = std::clamp(
                std::chrono::duration<float>(now - prev_tick).count(),
                0.0f,
                clock_.max_frame_dt());
            prev_tick = now;
        }

        auto res = step_frame(frame_dt);
        if (!res) {
            return std::unexpected(res.error());
        }
        ++executed;

        if (config_.headless && !has_frame_limit) {
            break;
        }
    }
    return {};
}

Status EngineRuntime::flush_and_readback_stats(render::FrameStats& out_stats) {
    if (!renderer_.is_initialized()) {
        out_stats = last_stats_;
        return {};
    }
    return renderer_.flush_and_readback_stats(out_stats);
}

Status EngineRuntime::dump_ppm(const std::filesystem::path& out_path) {
    if (!renderer_.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Renderer is not initialized for dump_ppm"));
    }
    return renderer_.dump_ppm(out_path);
}

void EngineRuntime::shutdown() noexcept {
    if (has_scene_ && hooks_.on_scene_unloading) {
        hooks_.on_scene_unloading(*this);
    }

    if (renderer_.is_initialized() && renderer_.context().is_initialized() &&
        renderer_.context().vk().device_wait_idle) {
        renderer_.context().vk().device_wait_idle(renderer_.context().device());
    }

    if (scripts_) {
        scripts_->clear();
        scripts_.reset();
    }
    if (audio_) {
        audio_->shutdown();
        audio_.reset();
    }
    if (anim_) {
        anim_->detach_renderer();
        anim_->shutdown();
        anim_.reset();
    }
    if (renderer_.is_initialized()) {
        renderer_.set_overlay_callback(nullptr, nullptr);
        renderer_.shutdown();
    }

    physics_.clear();
    world_.clear();
    assets_.clear();

    if (window_.is_initialized()) {
        window_.shutdown();
    }

    job_system_.reset();

    scene_doc_ = scene::SceneDocument{};
    entity_map_ = scene::EntityMap{};
    scene_path_.clear();
    scene_base_dir_.clear();
    pending_transition_ = PendingSceneTransition{};
    clock_.reset();
    input_buffer_.clear();
    last_stats_ = render::FrameStats{};
    hooks_ = RuntimeHooks{};
    has_scene_ = false;
    quit_requested_ = false;
    initialized_ = false;
}

} // namespace stratum::runtime
