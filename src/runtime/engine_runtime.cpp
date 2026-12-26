#include "stratum/runtime/engine_runtime.hpp"

#include "stratum/animation/gltf_skin.hpp"
#include "stratum/audio/audio_stream.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scripting/script_host.hpp"
#include "stratum/scripting/script_vm.hpp"

#include <algorithm>
#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stratum::runtime {

namespace {

std::filesystem::path resolve_uri_path(std::string_view uri,
                                       const std::filesystem::path& base_dir,
                                       const assets::AssetDatabase* db = nullptr) {
    if (uri.starts_with("asset://") && db) {
        if (auto resolved = db->resolve_uri(uri, base_dir)) {
            return *resolved;
        }
    }
    std::string_view raw = uri;
    if (raw.starts_with("file://")) {
        raw.remove_prefix(7);
    }
    std::filesystem::path p(raw);
    if (p.is_relative() && !base_dir.empty()) {
        p = base_dir / p;
    }
    return p;
}

std::filesystem::path resolve_runtime_asset_root(const std::filesystem::path& dir_or_file) {
    if (dir_or_file.empty()) {
        return {};
    }
    std::error_code ec;
    std::filesystem::path base = std::filesystem::is_directory(dir_or_file, ec)
        ? dir_or_file
        : dir_or_file.parent_path();
    if (base.empty()) {
        base = std::filesystem::current_path(ec);
    }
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

bool is_native_script_module(std::string_view kind, const std::filesystem::path& path) noexcept {
    if (kind == "vm" || kind == "script" || kind == "stscript") {
        return false;
    }
    return kind == "module" || kind == "native" ||
           core::os_is_shared_library_extension(path.extension().string());
}

} // namespace

struct EngineRuntime::StagedSubsystems {
    struct StagedSkeleton {
        std::string uri;
        animation::SkinnedMeshAsset asset;
    };

    struct StagedAudioClip {
        std::string uri;
        audio::AudioClip clip;
    };

    struct StagedAudioStream {
        std::string uri;
        std::filesystem::path resolved_path;
    };

    struct StagedScript {
        std::string uri;
        std::filesystem::path resolved_path;
        bool is_module = false;
        scripting::ScriptProgram program;
    };

    std::vector<StagedSkeleton> skeletons;
    std::vector<StagedAudioClip> audio_clips;
    std::vector<StagedAudioStream> audio_streams;
    std::vector<StagedScript> scripts;
    bool need_audio = false;

    std::unique_ptr<animation::AnimationSystem> pending_anim;
    std::unique_ptr<audio::AudioSystem> pending_audio;
};

EngineRuntime::~EngineRuntime() {
    shutdown();
}

void EngineRuntime::ensure_owned_asset_database(const std::filesystem::path& dir_or_file) {
    if (assets_.asset_database() != nullptr && !using_owned_asset_db_) {
        return; // External AssetDatabase explicitly attached by caller (e.g. EditorApp)
    }
    const std::filesystem::path root = resolve_runtime_asset_root(dir_or_file);
    if (root.empty()) {
        return;
    }
    std::error_code ec;
    if (!std::filesystem::exists(root, ec) || !std::filesystem::is_directory(root, ec)) {
        return;
    }
    owned_asset_db_.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
        return scene::extract_scene_dependencies(sp);
    });
    owned_asset_db_.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
        return scene::extract_prefab_dependencies(pp);
    });
    if (owned_asset_db_.scan(root, false)) {
        assets_.set_asset_database(&owned_asset_db_);
        using_owned_asset_db_ = true;
    }
}

Result<EngineRuntime::StagedSubsystems> EngineRuntime::stage_scene_subsystems(
    const scene::SceneDocument& doc,
    const std::filesystem::path& base_dir,
    bool initialize_missing_systems) {
    StagedSubsystems staged{};

    std::unordered_set<std::string> seen_skeletons;
    std::unordered_set<std::string> seen_audio;
    std::unordered_map<std::string, bool> seen_scripts;

    bool has_audio_binding = false;
    bool has_script_binding = false;

    for (const scene::SceneEntity& se : doc.entities) {
        if (config_.enable_animation && se.skeleton) {
            if (seen_skeletons.insert(se.skeleton->uri).second) {
                const std::filesystem::path p = resolve_uri_path(se.skeleton->uri, base_dir, assets_.asset_database());
                auto sk_res = animation::load_gltf_skinned(p);
                if (!sk_res) {
                    return std::unexpected(sk_res.error());
                }
                staged.skeletons.push_back(StagedSubsystems::StagedSkeleton{
                    se.skeleton->uri,
                    std::move(*sk_res)
                });
            }
        }

        if (se.audio) {
            has_audio_binding = true;
            const std::string key = (se.audio->streamed ? "S:" : "C:") + se.audio->uri;
            if (seen_audio.insert(key).second) {
                if (se.audio->streamed) {
                    const std::filesystem::path p = resolve_uri_path(se.audio->uri, base_dir, assets_.asset_database());
                    audio::StreamingAudioSource probe;
                    if (auto st = probe.open(p); !st) {
                        return std::unexpected(st.error());
                    }
                    probe.close();
                    staged.audio_streams.push_back(StagedSubsystems::StagedAudioStream{
                        se.audio->uri,
                        p
                    });
                } else {
                    const std::string resolved_audio_uri = se.audio->uri.starts_with("asset://")
                        ? resolve_uri_path(se.audio->uri, base_dir, assets_.asset_database()).string()
                        : se.audio->uri;
                    auto clip_res = audio::load_audio_clip(resolved_audio_uri, base_dir);
                    if (!clip_res) {
                        return std::unexpected(clip_res.error());
                    }
                    staged.audio_clips.push_back(StagedSubsystems::StagedAudioClip{
                        se.audio->uri,
                        std::move(*clip_res)
                    });
                }
            }
        }

        if (config_.enable_scripts && se.script) {
            has_script_binding = true;
            const std::filesystem::path p = resolve_uri_path(se.script->uri, base_dir, assets_.asset_database());
            const bool is_mod = is_native_script_module(se.script->kind, p);
            auto [it, inserted] = seen_scripts.emplace(se.script->uri, is_mod);
            if (!inserted) {
                if (it->second != is_mod) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Conflicting script kinds (vm vs module) for URI: " + se.script->uri));
                }
            } else {
                if (is_mod) {
                    StratumScriptHostApi probe_api{};
                    probe_api.abi_version = STRATUM_SCRIPT_ABI_VERSION;
                    scripting::ScriptModuleHost probe;
                    if (auto st = probe.load(p, &probe_api, nullptr); !st) {
                        return std::unexpected(st.error());
                    }
                    probe.unload();
                    staged.scripts.push_back(StagedSubsystems::StagedScript{
                        se.script->uri,
                        p,
                        true,
                        scripting::ScriptProgram{}
                    });
                } else {
                    auto prog_res = scripting::ScriptVm::compile_file(p);
                    if (!prog_res) {
                        return std::unexpected(prog_res.error());
                    }
                    staged.scripts.push_back(StagedSubsystems::StagedScript{
                        se.script->uri,
                        p,
                        false,
                        std::move(*prog_res)
                    });
                }
            }
        }
    }

    staged.need_audio = config_.enable_audio || has_audio_binding || has_script_binding;

    if (initialize_missing_systems) {
        if (!staged.skeletons.empty() && !anim_) {
            auto next_anim = std::make_unique<animation::AnimationSystem>();
            if (renderer_.is_initialized()) {
                if (auto st = next_anim->init(renderer_); !st) {
                    return std::unexpected(st.error());
                }
            }
            staged.pending_anim = std::move(next_anim);
        }

        if (staged.need_audio && !audio_) {
            auto next_audio = std::make_unique<audio::AudioSystem>();
            audio::AudioConfig acfg{};
            acfg.headless = config_.headless;
            if (auto st = next_audio->init(acfg); !st) {
                if (staged.pending_anim) {
                    staged.pending_anim->shutdown();
                    staged.pending_anim.reset();
                }
                return std::unexpected(st.error());
            }
            staged.pending_audio = std::move(next_audio);
        }
    }

    return staged;
}

Status EngineRuntime::commit_staged_subsystems(StagedSubsystems& staged,
                                               SceneTransitionMode mode) {
    physics_.set_gravity(Vec3(scene_doc_.settings.gravity));
    physics_.sync_from_ecs(world_);
    if (mode == SceneTransitionMode::ReplaceWorld) {
        particles_.clear();
        if (renderer_.is_initialized()) {
            renderer_.reset_particles();
            renderer_.reset_terrains();
        }
    }
    if (config_.enable_particles) {
        particles_.sync_from_ecs(world_);
    }

    // 1. Animation subsystem
    if (!staged.skeletons.empty()) {
        if (!anim_) {
            if (staged.pending_anim) {
                anim_ = std::move(staged.pending_anim);
            } else {
                anim_ = std::make_unique<animation::AnimationSystem>();
                if (renderer_.is_initialized()) {
                    if (auto st = anim_->init(renderer_); !st) {
                        anim_.reset();
                        return st;
                    }
                }
            }
        }

        if (mode == SceneTransitionMode::ReconcileInPlace &&
            renderer_.is_initialized() && renderer_.context().is_initialized() &&
            renderer_.context().vk().device_wait_idle) {
            renderer_.context().vk().device_wait_idle(renderer_.context().device());
        }

        std::unordered_map<std::string, uint64_t> uri_to_id;
        uri_to_id.reserve(staged.skeletons.size());
        for (auto& sk : staged.skeletons) {
            const uint64_t id = anim_->register_skinned_asset(sk.uri, std::move(sk.asset), &assets_);
            uri_to_id.emplace(sk.uri, id);
        }

        for (const auto& b : entity_map_.skeleton_bindings) {
            auto it = uri_to_id.find(b.uri);
            if (it == uri_to_id.end()) {
                continue;
            }
            const uint64_t sk_id = it->second;
            if (auto* mr = world_.get<ecs::MeshRendererComponent>(b.entity)) {
                mr->mesh_asset_id = sk_id;
                if (const auto* md = assets_.get_mesh(sk_id)) {
                    mr->bounds_min = md->aabb_min;
                    mr->bounds_max = md->aabb_max;
                }
            }
            (void)anim_->bind_entity(b.entity, sk_id);
        }

        if (mode == SceneTransitionMode::ReconcileInPlace) {
            anim_->reclaim_orphaned_entities(world_);
        }

        if (renderer_.is_initialized()) {
            anim_->register_with_renderer(renderer_, &world_);
        }
    } else if (anim_) {
        if (renderer_.is_initialized() && renderer_.context().is_initialized() &&
            renderer_.context().vk().device_wait_idle) {
            renderer_.context().vk().device_wait_idle(renderer_.context().device());
        }
        anim_->detach_renderer();
        anim_->shutdown();
        anim_.reset();
    }

    // 2. Audio subsystem
    if (staged.need_audio) {
        if (!audio_) {
            if (staged.pending_audio) {
                audio_ = std::move(staged.pending_audio);
            } else {
                audio_ = std::make_unique<audio::AudioSystem>();
                audio::AudioConfig acfg{};
                acfg.headless = config_.headless;
                if (auto st = audio_->init(acfg); !st) {
                    audio_.reset();
                    return st;
                }
            }
        }
        for (auto& clip : staged.audio_clips) {
            (void)audio_->register_clip(clip.uri, std::move(clip.clip));
        }
        for (const auto& stream : staged.audio_streams) {
            if (auto st = audio_->register_stream_path(stream.uri, stream.resolved_path); !st) {
                return std::unexpected(st.error());
            }
        }
    } else if (audio_ && mode == SceneTransitionMode::ReplaceWorld) {
        audio_->shutdown();
        audio_.reset();
    }

    // 3. Scripting subsystem (preserves VM variables via `preserve_from` on ReconcileInPlace)
    if (config_.enable_scripts && !staged.scripts.empty()) {
        if (!scripts_) {
            scripts_ = std::make_unique<scripting::ScriptSystem>();
        }

        if (mode == SceneTransitionMode::ReconcileInPlace) {
            // Unload opposite script kind before load/register when a URI switches vm <-> module
            for (const auto& sc : staged.scripts) {
                const uint64_t sid = scripting::ScriptSystem::compute_script_id(sc.uri);
                const bool was_vm = (scripts_->get_vm_program(sid) != nullptr);
                const bool was_mod = (scripts_->get_module_host(sid) != nullptr);
                if ((sc.is_module && was_vm) || (!sc.is_module && was_mod)) {
                    world_.each<ecs::ScriptComponent>(
                        [&](ecs::Entity, ecs::ScriptComponent& comp) {
                            if (comp.script_id == sid) {
                                comp.instance_handle = UINT32_MAX;
                            }
                        });
                    if (was_vm) {
                        scripts_->unload_script(sid);
                    }
                    if (was_mod) {
                        scripts_->unload_module(sid);
                    }
                }
            }

            // Reclaim orphaned VM & native module instances BEFORE reload_module migrates state
            scripts_->cleanup_orphaned_instances(world_);

            std::vector<uint64_t> keep_ids;
            keep_ids.reserve(staged.scripts.size());
            for (const auto& sc : staged.scripts) {
                keep_ids.push_back(scripting::ScriptSystem::compute_script_id(sc.uri));
            }
            scripts_->prune_unused_scripts(keep_ids);
        }

        std::unordered_map<std::string, uint64_t> uri_to_script_id;
        uri_to_script_id.reserve(staged.scripts.size());

        for (auto& sc : staged.scripts) {
            if (sc.is_module) {
                const uint64_t existing_id = scripting::ScriptSystem::compute_script_id(sc.uri);
                if (mode == SceneTransitionMode::ReconcileInPlace &&
                    scripts_->get_module_host(existing_id) != nullptr) {
                    if (auto st = scripts_->reload_module(existing_id, sc.resolved_path); !st) {
                        return st;
                    }
                    uri_to_script_id.emplace(sc.uri, existing_id);
                } else {
                    auto mres = scripts_->load_module(sc.uri, sc.resolved_path);
                    if (!mres) {
                        return std::unexpected(mres.error());
                    }
                    uri_to_script_id.emplace(sc.uri, *mres);
                }
            } else {
                auto sres = scripts_->register_script(sc.uri, std::move(sc.program), sc.resolved_path);
                if (!sres) {
                    return std::unexpected(sres.error());
                }
                uri_to_script_id.emplace(sc.uri, *sres);
            }
        }

        for (const auto& b : entity_map_.script_bindings) {
            auto it = uri_to_script_id.find(b.uri);
            if (it == uri_to_script_id.end()) {
                continue;
            }
            const uint64_t sid = it->second;
            auto* existing_sc = world_.get<ecs::ScriptComponent>(b.entity);
            const bool already_bound_same_script =
                (mode == SceneTransitionMode::ReconcileInPlace) &&
                existing_sc != nullptr &&
                existing_sc->script_id == sid &&
                existing_sc->instance_handle != UINT32_MAX;

            if (!already_bound_same_script) {
                if (auto st = scripts_->bind_entity(world_, b.entity, sid); !st) {
                    return st;
                }
            }
            if (auto* sc = world_.get<ecs::ScriptComponent>(b.entity)) {
                sc->enabled = b.flag;
            }
        }
    } else if (scripts_) {
        scripts_->clear();
        scripts_.reset();
    }

    // 4. Renderer settings sync (ambient color, bindless textures & Rank 11 advanced lighting auto-enable)
    if (renderer_.is_initialized()) {
        auto needs_advanced_lighting = [&](const scene::SceneDocument& doc, const ecs::World* w) noexcept {
            const auto& s = doc.settings;
            if (!s.sky_hdr.empty() ||
                std::abs(s.ibl_intensity - 1.0f) > 1e-5f ||
                s.fog_density > 0.0f ||
                std::abs(s.fog_height_falloff - 0.15f) > 1e-5f ||
                s.fog_start > 0.0f ||
                s.fog_color != Float3{0.55f, 0.65f, 0.78f}) {
                return true;
            }
            for (const auto& l : doc.lights) {
                if (l.type != "directional") return true;
            }
            for (const auto& e : doc.entities) {
                if (e.material &&
                    (e.material->clearcoat > 0.0f || e.material->sheen > 0.0f ||
                     e.material->subsurface > 0.0f || e.material->alpha_mode != 0u)) {
                    return true;
                }
            }
            if (w) {
                bool found = false;
                w->each<ecs::PointLightComponent>([&](ecs::Entity, const ecs::PointLightComponent&) { found = true; });
                if (found) return true;
                w->each<ecs::SpotLightComponent>([&](ecs::Entity, const ecs::SpotLightComponent&) { found = true; });
                if (found) return true;
                w->each<ecs::AreaLightComponent>([&](ecs::Entity, const ecs::AreaLightComponent&) { found = true; });
                if (found) return true;
                w->each<ecs::EnvironmentComponent>([&](ecs::Entity, const ecs::EnvironmentComponent& env) {
                    if (!env.sky_hdr_uri.empty() ||
                        std::abs(env.ibl_intensity - 1.0f) > 1e-5f ||
                        env.fog_density > 0.0f ||
                        std::abs(env.fog_height_falloff - 0.15f) > 1e-5f ||
                        env.fog_start > 0.0f ||
                        env.fog_color != Float3{0.55f, 0.65f, 0.78f}) {
                        found = true;
                    }
                });
                if (found) return true;
                w->each<ecs::MaterialComponent>([&](ecs::Entity, const ecs::MaterialComponent& mc) {
                    if (mc.clearcoat > 0.0f || mc.sheen > 0.0f || mc.subsurface > 0.0f || mc.alpha_mode != 0u) {
                        found = true;
                    }
                });
                if (found) return true;
            }
            return false;
        };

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
        if (!rcfg.enable_advanced_lighting && needs_advanced_lighting(scene_doc_, &world_)) {
            rcfg.enable_advanced_lighting = true;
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

    // Phase 1: Stage initial scene & all external subsystem payloads before creating
    // window / Vulkan device so broken initial scenes fail fast with zero leaks.
    bool have_initial_scene = false;
    scene::StagedScene initial_staged;
    StagedSubsystems initial_subsystems;
    if (!config_.scene_path.empty()) {
        ensure_owned_asset_database(config_.scene_path);
        auto staged_res = scene::StagedScene::stage_file(config_.scene_path, assets_, true);
        if (!staged_res) {
            shutdown();
            return std::unexpected(staged_res.error());
        }
        auto sub_res = stage_scene_subsystems(
            staged_res->expanded_document(), staged_res->base_dir(), false);
        if (!sub_res) {
            staged_res->rollback();
            shutdown();
            return std::unexpected(sub_res.error());
        }
        initial_staged = std::move(*staged_res);
        initial_subsystems = std::move(*sub_res);
        have_initial_scene = true;
    }

    if (config_.enable_renderer) {
        platform::WindowDesc wdesc{};
        if (!config_.title.empty()) {
            wdesc.title = config_.title;
        } else if (have_initial_scene) {
            wdesc.title = "Stratum - " + initial_staged.document().name;
        } else {
            wdesc.title = "Stratum";
        }
        wdesc.width = config_.width;
        wdesc.height = config_.height;
        wdesc.headless = config_.headless;
        wdesc.resizable = config_.resizable;

        if (auto st = window_.init(wdesc); !st) {
            initial_staged.rollback();
            shutdown();
            return st;
        }

        render::RendererConfig rcfg{};
        rcfg.headless = config_.headless;
        rcfg.width = config_.width;
        rcfg.height = config_.height;
        rcfg.enable_validation = config_.enable_validation;
        rcfg.shadow_map_size = config_.shadow_map_size;
        rcfg.exposure = config_.exposure;
        rcfg.enable_particles = config_.enable_particles;
        if (have_initial_scene) {
            rcfg.ambient_color = initial_staged.document().settings.ambient;
        }
        rcfg.window = &window_;
        if (config_.nextgen) {
            rcfg.enable_nextgen_defaults();
            rcfg.enable_particles = config_.enable_particles;
        } else {
            if (assets_.texture_count() > 0) {
                rcfg.enable_bindless_textures = true;
            }
            if (have_initial_scene) {
                const scene::SceneDocument& exp = initial_staged.expanded_document();
                const auto& s = exp.settings;
                bool adv = !s.sky_hdr.empty() ||
                           std::abs(s.ibl_intensity - 1.0f) > 1e-5f ||
                           s.fog_density > 0.0f ||
                           std::abs(s.fog_height_falloff - 0.15f) > 1e-5f ||
                           s.fog_start > 0.0f ||
                           s.fog_color != Float3{0.55f, 0.65f, 0.78f};
                if (!adv) {
                    for (const auto& l : exp.lights) {
                        if (l.type != "directional") { adv = true; break; }
                    }
                }
                if (!adv) {
                    for (const auto& e : exp.entities) {
                        if (e.material &&
                            (e.material->clearcoat > 0.0f || e.material->sheen > 0.0f ||
                             e.material->subsurface > 0.0f || e.material->alpha_mode != 0u)) {
                            adv = true;
                            break;
                        }
                    }
                }
                if (adv) {
                    rcfg.enable_advanced_lighting = true;
                }
            }
        }

        if (auto st = renderer_.init(rcfg); !st) {
            initial_staged.rollback();
            shutdown();
            return st;
        }
    }

    if (config_.enable_ui) {
        ui_ = std::make_unique<ui::UiContext>();
        if (auto st = ui_->init(); !st) {
            initial_staged.rollback();
            shutdown();
            return st;
        }
        if (config_.enable_renderer && renderer_.is_initialized()) {
            ui_renderer_ = std::make_unique<ui::UiRenderer>();
            auto* vk_ctx = const_cast<rhi::VkContext*>(&renderer_.context());
            if (auto st = ui_renderer_->init(vk_ctx, ui_->font()); !st) {
                initial_staged.rollback();
                shutdown();
                return st;
            }
        }
    }

    initialized_ = true;

    if (have_initial_scene) {
        scene_doc_ = initial_staged.document();
        scene_path_ = initial_staged.source_path();
        scene_base_dir_ = initial_staged.base_dir();

        auto map_res = initial_staged.commit_instantiate(world_);
        if (!map_res) {
            initial_staged.rollback();
            shutdown();
            return std::unexpected(map_res.error());
        }
        entity_map_ = std::move(*map_res);
        has_scene_ = true;

        if (auto st = commit_staged_subsystems(initial_subsystems, SceneTransitionMode::ReplaceWorld); !st) {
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
    detach_world_partition();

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
        renderer_.reset_particles();
        renderer_.reset_terrains();
    }

    particles_.clear();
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

Status EngineRuntime::load_scene_transactional(const std::filesystem::path& scene_path,
                                               SceneTransitionMode mode,
                                               const scene::ReconcileOptions& reconcile_opts) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    return load_scene_document_internal(
        *doc_res, scene_path.parent_path(), scene_path, mode, reconcile_opts);
}

Status EngineRuntime::load_scene_document_transactional(const scene::SceneDocument& doc,
                                                        const std::filesystem::path& base_dir,
                                                        SceneTransitionMode mode,
                                                        const scene::ReconcileOptions& reconcile_opts) {
    return load_scene_document_internal(doc, base_dir, {}, mode, reconcile_opts);
}

Status EngineRuntime::reload_scene_transactional(SceneTransitionMode mode,
                                                 const scene::ReconcileOptions& reconcile_opts) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    if (scene_path_.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "No active scene_path to reload"));
    }
    const std::filesystem::path path_copy = scene_path_;
    return load_scene_transactional(path_copy, mode, reconcile_opts);
}

Status EngineRuntime::load_scene(const std::filesystem::path& scene_path) {
    return load_scene_transactional(scene_path, SceneTransitionMode::ReplaceWorld);
}

Status EngineRuntime::load_scene_document(const scene::SceneDocument& doc,
                                          const std::filesystem::path& base_dir) {
    return load_scene_document_transactional(doc, base_dir, SceneTransitionMode::ReplaceWorld);
}

Status EngineRuntime::load_world_partition(const std::filesystem::path& manifest_path,
                                           const WorldStreamerConfig& config) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    auto mres = scene::load_world_partition(manifest_path);
    if (!mres) {
        return std::unexpected(mres.error());
    }
    const std::filesystem::path base_dir = manifest_path.parent_path();
    if (!mres->base_scene_path.empty()) {
        if (auto st = load_scene_transactional(base_dir / mres->base_scene_path,
                                               SceneTransitionMode::ReplaceWorld); !st) {
            return st;
        }
    } else {
        unload_active_scene();
        const std::unordered_set<uint64_t> empty_ids;
        (void)assets_.evict_unused(empty_ids, empty_ids);
        if (renderer_.is_initialized()) {
            (void)renderer_.evict_unused_textures(assets_);
        }
        ensure_owned_asset_database(base_dir);
        if (config_.enable_audio && !audio_) {
            audio_ = std::make_unique<audio::AudioSystem>();
            audio::AudioConfig acfg{};
            acfg.headless = config_.headless;
            if (auto st = audio_->init(acfg); !st) {
                audio_.reset();
                return st;
            }
        }
    }
    return attach_world_partition(*mres, base_dir, config);
}

Status EngineRuntime::attach_world_partition(const std::filesystem::path& manifest_path,
                                             const WorldStreamerConfig& config) {
    auto mres = scene::load_world_partition(manifest_path);
    if (!mres) {
        return std::unexpected(mres.error());
    }
    return attach_world_partition(*mres, manifest_path.parent_path(), config);
}

Status EngineRuntime::attach_world_partition(const scene::WorldPartitionManifest& manifest,
                                             const std::filesystem::path& base_dir,
                                             const WorldStreamerConfig& config) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    detach_world_partition();
    if (!job_system_) {
        job_system_ = std::make_unique<JobSystem>();
    }

    WorldStreamerCallbacks cbs{};
    cbs.on_cell_loaded = [this](scene::GridCoord,
                                std::span<const ecs::Entity> entities,
                                const scene::SceneDocument&,
                                const std::filesystem::path& cell_base_dir) {
        if (entities.empty()) return;

        std::unordered_set<uint64_t> cell_entities;
        cell_entities.reserve(entities.size());
        for (ecs::Entity e : entities) {
            cell_entities.insert(e.packed());
        }

        if (config_.enable_particles) {
            particles_.sync_from_ecs(world_);
        }

        // 1. Bind streamed Skeleton / SkinnedMesh entities
        if (config_.enable_animation) {
            std::vector<scene::SceneResourceBinding> skel_list;
            for (const auto& b : entity_map_.skeleton_bindings) {
                if (cell_entities.contains(b.entity.packed()) && world_.is_alive(b.entity)) {
                    skel_list.push_back(b);
                }
            }
            if (!skel_list.empty()) {
                if (!anim_) {
                    anim_ = std::make_unique<animation::AnimationSystem>();
                    if (renderer_.is_initialized()) {
                        if (auto st = anim_->init(renderer_); !st) {
                            core::log_warn("WorldStreamer",
                                           "Failed to init AnimationSystem for streamed cell: {}",
                                           st.error().message);
                            anim_.reset();
                        }
                    }
                }
                if (anim_) {
                    bool bound_any = false;
                    for (const auto& b : skel_list) {
                        const uint64_t sk_id = assets::AssetRegistry::compute_asset_id(b.uri);
                        if (const auto* existing = anim_->get_skinned_asset(sk_id)) {
                            if (!assets_.find_id(b.uri)) {
                                (void)assets_.register_mesh(b.uri, existing->rest_mesh);
                            }
                        } else {
                            const std::filesystem::path p = resolve_uri_path(
                                b.uri, cell_base_dir, assets_.asset_database());
                            auto sk_res = animation::load_gltf_skinned(p);
                            if (!sk_res) {
                                core::log_warn("WorldStreamer",
                                               "Failed to load streamed skeleton '{}': {}",
                                               b.uri, sk_res.error().message);
                                continue;
                            }
                            (void)anim_->register_skinned_asset(b.uri, std::move(*sk_res), &assets_);
                        }
                        if (auto* mr = world_.get<ecs::MeshRendererComponent>(b.entity)) {
                            mr->mesh_asset_id = sk_id;
                            if (const auto* md = assets_.get_mesh(sk_id)) {
                                mr->bounds_min = md->aabb_min;
                                mr->bounds_max = md->aabb_max;
                            }
                        }
                        (void)anim_->bind_entity(b.entity, sk_id);
                        bound_any = true;
                    }
                    if (bound_any && renderer_.is_initialized()) {
                        anim_->register_with_renderer(renderer_, &world_);
                    }
                }
            }
        }

        // 2. Bind streamed Audio clips & streams (also lazy-init audio if cell scripts need host audio)
        std::vector<scene::SceneResourceBinding> audio_list;
        for (const auto& b : entity_map_.audio_bindings) {
            if (cell_entities.contains(b.entity.packed()) && world_.is_alive(b.entity)) {
                audio_list.push_back(b);
            }
        }
        std::vector<scene::SceneResourceBinding> script_list;
        if (config_.enable_scripts) {
            for (const auto& b : entity_map_.script_bindings) {
                if (cell_entities.contains(b.entity.packed()) && world_.is_alive(b.entity)) {
                    script_list.push_back(b);
                }
            }
        }

        if ((!audio_list.empty() || !script_list.empty()) && !audio_) {
            audio_ = std::make_unique<audio::AudioSystem>();
            audio::AudioConfig acfg{};
            acfg.headless = config_.headless;
            if (auto st = audio_->init(acfg); !st) {
                core::log_warn("WorldStreamer",
                               "Failed to init AudioSystem for streamed cell: {}",
                               st.error().message);
                audio_.reset();
            }
        }
        if (audio_ && !audio_list.empty()) {
            for (const auto& b : audio_list) {
                const bool is_stream = (b.extra == "stream");
                if (is_stream) {
                    if (!audio_->find_clip_id(b.uri)) {
                        const std::filesystem::path p = resolve_uri_path(
                            b.uri, cell_base_dir, assets_.asset_database());
                        if (auto st = audio_->register_stream_path(b.uri, p); !st) {
                            core::log_warn("WorldStreamer",
                                           "Failed to register streamed audio stream '{}': {}",
                                           b.uri, st.error().message);
                        }
                    }
                } else {
                    if (!audio_->find_clip_id(b.uri)) {
                        const std::string resolved_audio_uri = b.uri.starts_with("asset://")
                            ? resolve_uri_path(b.uri, cell_base_dir, assets_.asset_database()).string()
                            : b.uri;
                        auto clip_res = audio::load_audio_clip(resolved_audio_uri, cell_base_dir);
                        if (clip_res) {
                            (void)audio_->register_clip(b.uri, std::move(*clip_res));
                        } else {
                            core::log_warn("WorldStreamer",
                                           "Failed to load streamed audio clip '{}': {}",
                                           b.uri, clip_res.error().message);
                        }
                    }
                }
            }
        }

        // 3. Bind streamed VM & native module scripts
        if (config_.enable_scripts && !script_list.empty()) {
            if (!scripts_) {
                scripts_ = std::make_unique<scripting::ScriptSystem>();
            }
            for (const auto& b : script_list) {
                const uint64_t sid = scripting::ScriptSystem::compute_script_id(b.uri);
                const std::filesystem::path p = resolve_uri_path(
                    b.uri, cell_base_dir, assets_.asset_database());
                const bool is_mod = is_native_script_module(b.extra, p);
                bool ready = false;
                if (is_mod) {
                    if (scripts_->get_module_host(sid) != nullptr) {
                        ready = true;
                    } else if (auto mres = scripts_->load_module(b.uri, p); mres) {
                        ready = true;
                    } else {
                        core::log_warn("WorldStreamer",
                                       "Failed to load streamed script module '{}': {}",
                                       b.uri, mres.error().message);
                    }
                } else {
                    if (scripts_->get_vm_program(sid) != nullptr) {
                        ready = true;
                    } else if (auto prog_res = scripting::ScriptVm::compile_file(p); prog_res) {
                        if (auto sres = scripts_->register_script(b.uri, std::move(*prog_res), p); sres) {
                            ready = true;
                        } else {
                            core::log_warn("WorldStreamer",
                                           "Failed to register streamed VM script '{}': {}",
                                           b.uri, sres.error().message);
                        }
                    } else {
                        core::log_warn("WorldStreamer",
                                       "Failed to compile streamed VM script '{}': {}",
                                       b.uri, prog_res.error().message);
                    }
                }
                if (ready) {
                    if (auto st = scripts_->bind_entity(world_, b.entity, sid); !st) {
                        core::log_warn("WorldStreamer",
                                       "Failed to bind streamed script '{}' to entity: {}",
                                       b.uri, st.error().message);
                    } else if (auto* sc = world_.get<ecs::ScriptComponent>(b.entity)) {
                        sc->enabled = b.flag;
                    }
                }
            }
        }

        // 4. Enable bindless textures on renderer if streamed cell introduced the first texture
        if (renderer_.is_initialized() && assets_.texture_count() > 0 &&
            !renderer_.config().enable_bindless_textures) {
            render::RendererConfig rcfg = renderer_.config();
            rcfg.enable_bindless_textures = true;
            (void)renderer_.set_config(rcfg);
        }
    };
    cbs.on_cell_unloading = [this](scene::GridCoord, std::span<const ecs::Entity> entities) {
        for (ecs::Entity e : entities) {
            if (!world_.is_alive(e)) continue;
            if (audio_) {
                if (auto* au = world_.get<ecs::AudioSourceComponent>(e);
                    au && au->voice_handle != UINT32_MAX) {
                    audio_->stop_voice(au->voice_handle);
                    au->voice_handle = UINT32_MAX;
                    au->playing = false;
                }
            }
            if (anim_) {
                anim_->unbind_entity(e);
            }
            if (scripts_) {
                scripts_->unbind_entity(world_, e);
            }
        }
    };
    cbs.on_post_evict = [this](const assets::AssetRegistry& reg) {
        if (renderer_.is_initialized()) {
            (void)renderer_.evict_unused_textures(reg);
        }
    };

    auto next = std::make_unique<WorldStreamer>();
    if (auto st = next->init(manifest, base_dir, world_, assets_, &physics_,
                             &entity_map_, job_system_.get(), std::move(cbs), config); !st) {
        return st;
    }
    streamer_ = std::move(next);
    return {};
}

void EngineRuntime::detach_world_partition() noexcept {
    if (streamer_) {
        streamer_->shutdown();
        streamer_.reset();
    }
}

Status EngineRuntime::load_scene_document_internal(const scene::SceneDocument& doc,
                                                   const std::filesystem::path& base_dir,
                                                   const std::filesystem::path& source_path,
                                                   SceneTransitionMode mode,
                                                   const scene::ReconcileOptions& reconcile_opts) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

    // If no external AssetDatabase is bound, dry-scan the incoming scene's project root into
    // a candidate AssetDatabase so `asset://<uuid>` URIs resolve without mutating the active
    // scene's database if Phase 1 staging fails.
    const bool manage_owned_db = (assets_.asset_database() == nullptr || using_owned_asset_db_);
    std::unique_ptr<assets::AssetDatabase> candidate_db;
    const assets::AssetDatabase* prev_db = assets_.asset_database();
    struct DbRestoreGuard {
        assets::AssetRegistry* reg = nullptr;
        const assets::AssetDatabase* prev = nullptr;
        bool armed = false;
        ~DbRestoreGuard() noexcept {
            if (armed && reg) {
                reg->set_asset_database(prev);
            }
        }
    } db_restore{&assets_, prev_db, false};

    if (manage_owned_db) {
        const std::filesystem::path hint = !source_path.empty() ? source_path : base_dir;
        const std::filesystem::path next_root = resolve_runtime_asset_root(hint);
        std::error_code ec;
        if (!next_root.empty() && std::filesystem::exists(next_root, ec) &&
            std::filesystem::is_directory(next_root, ec)) {
            candidate_db = std::make_unique<assets::AssetDatabase>();
            candidate_db->set_scene_dependency_extractor([](const std::filesystem::path& sp) {
                return scene::extract_scene_dependencies(sp);
            });
            candidate_db->set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
                return scene::extract_prefab_dependencies(pp);
            });
            if (candidate_db->scan(next_root, false)) {
                assets_.set_asset_database(candidate_db.get());
                db_restore.armed = true;
            } else {
                candidate_db.reset();
            }
        }
    }

    // Phase 1 (Stage): Validate document, resolve all meshes & 4 PBR textures under RAII
    // asset rollback, and dry-stage ALL subsystem payloads (skeletons, audio clips/streams,
    // compiled VM scripts / native modules, and subsystem initialization) BEFORE touching
    // the active world, clock, entity handles, or active subsystems.
    auto staged_scene_res = scene::StagedScene::stage_document(doc, assets_, base_dir, true);
    if (!staged_scene_res) {
        return std::unexpected(staged_scene_res.error());
    }

    auto staged_subs_res = stage_scene_subsystems(
        staged_scene_res->expanded_document(), base_dir, true);
    if (!staged_subs_res) {
        staged_scene_res->rollback();
        return std::unexpected(staged_subs_res.error());
    }

    const bool do_reconcile = (mode == SceneTransitionMode::ReconcileInPlace) && has_scene_;

    // Phase 2 (Commit): Swap or reconcile active world + commit pre-staged subsystems.
    if (do_reconcile) {
        struct ActiveAudioSnapshot {
            ecs::Entity entity = ecs::Entity::null();
            uint64_t clip_id = 0;
            bool streamed = false;
            audio::VoiceHandle voice_handle = audio::kInvalidVoice;
        };
        std::vector<ActiveAudioSnapshot> prev_audio_voices;
        if (audio_) {
            world_.each<ecs::AudioSourceComponent>(
                [&](ecs::Entity e, const ecs::AudioSourceComponent& ac) {
                    if (ac.voice_handle != audio::kInvalidVoice) {
                        prev_audio_voices.push_back(ActiveAudioSnapshot{
                            e, ac.clip_id, ac.streamed, ac.voice_handle
                        });
                    }
                });
        }

        if (auto st = staged_scene_res->commit_reconcile(
                scene_doc_, world_, entity_map_, reconcile_opts); !st) {
            return st;
        }

        // Stop any previously active voices whose entity died, lost AudioSourceComponent,
        // changed clip_id/streamed, or stopped playing.
        if (audio_) {
            for (const ActiveAudioSnapshot& snap : prev_audio_voices) {
                bool still_using_voice = false;
                if (world_.is_alive(snap.entity)) {
                    if (const auto* cur = world_.get<ecs::AudioSourceComponent>(snap.entity)) {
                        still_using_voice =
                            cur->playing &&
                            cur->clip_id == snap.clip_id &&
                            cur->streamed == snap.streamed &&
                            cur->voice_handle == snap.voice_handle;
                    }
                }
                if (!still_using_voice) {
                    audio_->stop_voice(snap.voice_handle);
                    if (world_.is_alive(snap.entity)) {
                        if (auto* cur = world_.get<ecs::AudioSourceComponent>(snap.entity)) {
                            if (cur->voice_handle == snap.voice_handle) {
                                cur->voice_handle = audio::kInvalidVoice;
                            }
                        }
                    }
                }
            }
        }

        if (!source_path.empty()) {
            scene_path_ = source_path;
        }
        scene_base_dir_ = base_dir;
        has_scene_ = true;

        if (auto st = commit_staged_subsystems(*staged_subs_res, SceneTransitionMode::ReconcileInPlace); !st) {
            return st;
        }
    } else {
        // Instantiate into a fresh World before tearing down the old world so even any
        // unexpected failure before swap never leaves a destroyed active world.
        ecs::World next_world;
        auto map_res = staged_scene_res->commit_instantiate(next_world);
        if (!map_res) {
            return std::unexpected(map_res.error());
        }

        unload_active_scene();

        world_ = std::move(next_world);
        entity_map_ = std::move(*map_res);
        scene_doc_ = staged_scene_res->document();
        scene_path_ = source_path;
        scene_base_dir_ = base_dir;
        has_scene_ = true;

        if (auto st = commit_staged_subsystems(*staged_subs_res, SceneTransitionMode::ReplaceWorld); !st) {
            unload_active_scene();
            return st;
        }
    }

    if (candidate_db) {
        owned_asset_db_ = std::move(*candidate_db);
        assets_.set_asset_database(&owned_asset_db_);
        using_owned_asset_db_ = true;
        db_restore.armed = false;
    }

    if (hooks_.on_scene_loaded) {
        hooks_.on_scene_loaded(*this);
    }
    return {};
}

void EngineRuntime::request_scene_transition(std::filesystem::path next_scene_path,
                                             SceneTransitionMode mode,
                                             const scene::ReconcileOptions& reconcile_opts) {
    pending_transition_.active = true;
    pending_transition_.has_doc = false;
    pending_transition_.mode = mode;
    pending_transition_.reconcile_opts = reconcile_opts;
    pending_transition_.scene_path = std::move(next_scene_path);
    pending_transition_.base_dir.clear();
    pending_transition_.doc = scene::SceneDocument{};
}

void EngineRuntime::request_scene_transition(scene::SceneDocument next_doc,
                                             std::filesystem::path base_dir,
                                             SceneTransitionMode mode,
                                             const scene::ReconcileOptions& reconcile_opts) {
    pending_transition_.active = true;
    pending_transition_.has_doc = true;
    pending_transition_.mode = mode;
    pending_transition_.reconcile_opts = reconcile_opts;
    pending_transition_.scene_path.clear();
    pending_transition_.base_dir = std::move(base_dir);
    pending_transition_.doc = std::move(next_doc);
}

Result<render::FrameStats> EngineRuntime::step_frame(float raw_dt) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

    const bool profiling_frame = core::Profiler::is_enabled();
    if (profiling_frame) {
        core::Profiler::begin_frame();
    }

    render::FrameStats stats{};
    {
        STRATUM_PROFILE_CAT("EngineRuntime::step_frame", "runtime");

    // 1. Deferred transactional scene transition boundary (never mid-substep)
    if (pending_transition_.active) {
        PendingSceneTransition tr = std::move(pending_transition_);
        pending_transition_ = {};
        Status st = tr.has_doc
            ? load_scene_document_transactional(tr.doc, tr.base_dir, tr.mode, tr.reconcile_opts)
            : load_scene_transactional(tr.scene_path, tr.mode, tr.reconcile_opts);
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

    const bool replaying = (replay_player_ != nullptr && replay_player_->is_loaded());
    if (replaying) {
        if (!replay_playback_active_) {
            input_buffer_.clear();
            replay_playback_active_ = true;
        }
    } else {
        replay_playback_active_ = false;
        input_buffer_.latch_frame(input_, raw_dt);
    }

    // 3. Deterministic fixed-step simulation substeps
    bool anim_stepped_in_fixed = false;
    uint32_t particle_ticks_this_frame = 0u;
    (void)clock_.step(raw_dt, [&](float fixed_dt) {
        STRATUM_PROFILE_CAT("EngineRuntime::FixedStep", "runtime");
        input_buffer_.begin_fixed_step(fixed_dt);
        const uint64_t tick = clock_.fixed_tick();

        if (replay_player_ && replay_player_->is_loaded()) {
            (void)replay_player_->apply_tick_input(tick, input_buffer_);
        } else if (replay_recorder_ && replay_recorder_->is_recording()) {
            replay_recorder_->record_tick_input(tick, input_buffer_);
        }

        physics_.step_fixed_with_callback(fixed_dt, [&](float step_dt) {
            if (anim_ && anim_->has_root_motion_entities()) {
                anim_->update(world_, step_dt);
                anim_stepped_in_fixed = true;
            }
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

        if (config_.enable_particles) {
            ecs::propagate_transforms(world_);
            particles_.step(world_, fixed_dt, Vec3(scene_doc_.settings.gravity));
            ++particle_ticks_this_frame;
        }

        if (replay_recorder_ && replay_recorder_->is_recording()) {
            replay_recorder_->record_checkpoint_if_due(tick, world_, physics_);
        }
        if (replay_player_ && replay_player_->is_loaded()) {
            (void)replay_player_->verify_checkpoint_if_present(tick, world_, physics_);
        }

        input_buffer_.end_fixed_step();
    });
    physics_.clear_pending_frame_forces();

    // 4. Variable render update (once per rendered frame)
    const float vis_dt = clock_.last_scaled_dt();
    if (hooks_.on_variable_update) {
        hooks_.on_variable_update(*this, raw_dt, clock_.interpolation_alpha());
    }
    if (streamer_ && streamer_->is_initialized()) {
        if (streamer_->sources().empty()) {
            // Default to primary camera world position if caller hasn't supplied explicit StreamingSources
            Vec3 cam_pos = Vec3::zero();
            bool found_cam = false;
            world_.each<ecs::TransformComponent, ecs::CameraComponent>(
                [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::CameraComponent& cam) {
                    if (!found_cam || cam.primary) {
                        cam_pos = Vec3(tf.position);
                        found_cam = true;
                    }
                });
            if (found_cam) {
                streamer_->set_primary_source(cam_pos);
            }
        }
        if (auto sst = streamer_->update(); !sst) {
            if (profiling_frame) core::Profiler::end_frame();
            return std::unexpected(sst.error());
        }
    }
    if (ui_ && ui_->is_initialized()) {
        uint32_t ui_w = std::max(1u, config_.width);
        uint32_t ui_h = std::max(1u, config_.height);
        if (config_.enable_renderer && renderer_.is_initialized()) {
            if (!config_.headless && window_.is_initialized() && window_.width() > 0u && window_.height() > 0u) {
                ui_w = window_.width();
                ui_h = window_.height();
            } else {
                ui_w = renderer_.config().width;
                ui_h = renderer_.config().height;
            }
        }
        ui_->update(input_, ui_w, ui_h, vis_dt, raw_dt);
    }
    if (anim_) {
        if (anim_stepped_in_fixed || anim_->has_root_motion_entities()) {
            anim_->refresh_ik_and_skin_matrices(world_);
        } else if (vis_dt > 0.0f) {
            anim_->update(world_, vis_dt);
        }
    }
    ecs::propagate_transforms(world_);
    if (audio_ && vis_dt > 0.0f) {
        audio_->update(world_, vis_dt);
        if (config_.headless) {
            float mix_scratch[512 * 2]{};
            audio_->render_frames(mix_scratch, 512);
        }
    }

    // 5. Render
    if (config_.enable_renderer && renderer_.is_initialized()) {
        const bool has_ui_draws = (ui_ && ui_renderer_ && ui_renderer_->is_initialized() && !ui_->draw_list().empty());
        if (has_ui_draws) {
            if (auto st = ui_renderer_->prepare_textures(ui_->draw_list(), &assets_); !st) {
                if (profiling_frame) core::Profiler::end_frame();
                return std::unexpected(st.error());
            }
            if (ui_overlay_handle_ == 0u) {
                ui_overlay_handle_ = renderer_.add_overlay_callback(&EngineRuntime::ui_overlay_callback, this, 0);
            }
        } else if (ui_overlay_handle_ != 0u) {
            renderer_.remove_overlay_callback(ui_overlay_handle_);
            ui_overlay_handle_ = 0u;
        }

        if (config_.enable_particles) {
            renderer_.set_particle_step_params(
                particle_ticks_this_frame,
                clock_.fixed_dt_f32(),
                Vec3(scene_doc_.settings.gravity),
                &particles_);
        } else {
            renderer_.set_particle_step_params(0u, clock_.fixed_dt_f32(), Vec3(scene_doc_.settings.gravity), nullptr);
        }

        auto rres = renderer_.render_world(world_, assets_);
        if (config_.defer_input_begin_frame) {
            input_.begin_frame();
        }
        if (!rres) {
            if (profiling_frame) core::Profiler::end_frame();
            return std::unexpected(rres.error());
        }
        stats = *rres;
    } else if (config_.defer_input_begin_frame) {
        input_.begin_frame();
    }

    if (profiling_frame) {
        core::Profiler::record_counter("fixed_ticks", static_cast<double>(particle_ticks_this_frame));
        if (config_.enable_particles) {
            core::Profiler::record_counter("particles_alive", static_cast<double>(particles_.stats().particles_alive));
        }
    }

    last_stats_ = stats;
    }

    if (profiling_frame) {
        core::Profiler::end_frame();
    }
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

void EngineRuntime::trigger_particle_burst(ecs::Entity entity, uint32_t count) {
    if (!config_.enable_particles || count == 0u || !entity.is_valid()) {
        return;
    }
    (void)particles_.trigger_burst(entity, count);
    if (renderer_.is_initialized()) {
        renderer_.trigger_particle_burst(entity, count);
    }
}

void EngineRuntime::ui_overlay_callback(const render::OverlayRenderContext& ctx, void* user_data) {
    auto* self = static_cast<EngineRuntime*>(user_data);
    if (!self || !self->ui_ || !self->ui_renderer_ || !self->ui_renderer_->is_initialized()) {
        return;
    }
    if (self->ui_->draw_list().empty()) {
        return;
    }
    const uint32_t slot = static_cast<uint32_t>(self->renderer_.frame_index() % ui::UiRenderer::kMaxFramesInFlight);
    (void)self->ui_renderer_->render(ctx, self->ui_->draw_list(), slot);
}

void EngineRuntime::shutdown() noexcept {
    detach_world_partition();

    if (has_scene_ && hooks_.on_scene_unloading) {
        hooks_.on_scene_unloading(*this);
    }

    if (renderer_.is_initialized() && renderer_.context().is_initialized() &&
        renderer_.context().vk().device_wait_idle) {
        renderer_.context().vk().device_wait_idle(renderer_.context().device());
    }

    if (ui_overlay_handle_ != 0u && renderer_.is_initialized()) {
        renderer_.remove_overlay_callback(ui_overlay_handle_);
        ui_overlay_handle_ = 0u;
    }
    if (ui_renderer_) {
        ui_renderer_->shutdown();
        ui_renderer_.reset();
    }
    if (ui_) {
        ui_->shutdown();
        ui_.reset();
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
        renderer_.clear_overlay_callbacks();
        renderer_.shutdown();
    }

    particles_.clear();
    physics_.clear();
    world_.clear();
    assets_.clear();
    if (using_owned_asset_db_) {
        assets_.set_asset_database(nullptr);
        owned_asset_db_.clear();
        using_owned_asset_db_ = false;
    }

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
    replay_recorder_ = nullptr;
    replay_player_ = nullptr;
    replay_playback_active_ = false;
    last_stats_ = render::FrameStats{};
    hooks_ = RuntimeHooks{};
    has_scene_ = false;
    quit_requested_ = false;
    initialized_ = false;
}

} // namespace stratum::runtime
