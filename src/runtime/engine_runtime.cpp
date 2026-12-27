#include "stratum/runtime/engine_runtime.hpp"

#include "stratum/animation/gltf_skin.hpp"
#include "stratum/audio/audio_stream.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/scene/material_graph.hpp"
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

} // namespace

struct EngineRuntime::StagedSubsystems {
    struct StagedMaterialGraph {
        uint64_t material_id = 0;
        std::string uri;
        std::filesystem::path resolved_path;
        scene::CompiledMaterialGraph compiled{};
        std::vector<uint32_t> spv_words;
    };

    StagedCpuSubsystems cpu{};
    std::vector<StagedMaterialGraph> custom_materials;
};

EngineRuntime::EngineRuntime() {
    sim_.set_animation_factory([]() {
        return std::make_unique<animation::AnimationSystem>();
    });
    sim_.set_particle_burst_observer([this](ecs::Entity e, uint32_t count, uint32_t substep_idx) {
        if (renderer_.is_initialized()) {
            renderer_.trigger_particle_burst(e, count, substep_idx);
        }
    });
}

EngineRuntime::~EngineRuntime() {
    shutdown();
}

Result<EngineRuntime::StagedSubsystems> EngineRuntime::stage_scene_subsystems(
    const scene::SceneDocument& doc,
    const std::filesystem::path& base_dir,
    bool initialize_missing_systems) {
    StagedSubsystems staged{};

    // 1. Stage GPU custom MaterialGraphs (.stmat -> SPIR-V)
    std::unordered_set<std::string> seen_materials;
    for (const scene::SceneEntity& se : doc.entities) {
        if (!se.material_graph_uri.empty() && seen_materials.insert(se.material_graph_uri).second) {
            const std::filesystem::path mp = resolve_uri_path(
                se.material_graph_uri, base_dir, sim_.assets().asset_database());
            auto graph_res = scene::load_stmat(mp);
            if (!graph_res) {
                return std::unexpected(graph_res.error());
            }
            const bool want_bindless = !renderer_.is_initialized() || renderer_.bindless_textures_active();
            scene::MaterialCompileOptions copts{};
            copts.bindless_textures = want_bindless;
            copts.nextgen_outputs = true;
            auto comp_res = scene::compile_material_graph(*graph_res, copts);
            if (!comp_res) {
                return std::unexpected(comp_res.error());
            }

            std::vector<uint32_t> spv_words;
            if (config_.enable_renderer) {
                std::filesystem::path spv_sidecar = mp;
                spv_sidecar += ".spv";
                std::error_code ec;
                const bool has_glslc = !scene::find_glslc_executable().empty();
                bool use_sidecar = false;
                if (want_bindless && std::filesystem::is_regular_file(spv_sidecar, ec) && !ec) {
                    if (!has_glslc) {
                        use_sidecar = true;
                    } else {
                        const auto t_spv = std::filesystem::last_write_time(spv_sidecar, ec);
                        const auto t_mat = std::filesystem::last_write_time(mp, ec);
                        if (!ec && t_spv >= t_mat) {
                            use_sidecar = true;
                        }
                    }
                }
                if (use_sidecar) {
                    if (auto sres = scene::load_spirv_words(spv_sidecar)) {
                        spv_words = std::move(*sres);
                    }
                }
                if (spv_words.empty() && has_glslc) {
                    auto cres = scene::compile_material_glsl_to_spv(
                        comp_res->glsl_fragment_source, mp.filename().string());
                    if (!cres) {
                        return std::unexpected(cres.error());
                    }
                    spv_words = std::move(*cres);
                }
            }

            staged.custom_materials.push_back(StagedSubsystems::StagedMaterialGraph{
                comp_res->graph_hash,
                se.material_graph_uri,
                mp,
                std::move(*comp_res),
                std::move(spv_words)
            });
        }
    }

    // 2. Delegate ALL pure-CPU subsystem staging (skeletons, AnimGraphs, audio, scripts, AI) to SimulationSession
    auto cpu_res = sim_.stage_cpu_subsystems(doc, base_dir, initialize_missing_systems, true);
    if (!cpu_res) {
        return std::unexpected(cpu_res.error());
    }
    staged.cpu = std::move(*cpu_res);

    if (initialize_missing_systems && staged.cpu.pending_anim && renderer_.is_initialized()) {
        auto* gpu_anim = static_cast<animation::AnimationSystem*>(staged.cpu.pending_anim.get());
        if (auto st = gpu_anim->init(renderer_); !st) {
            staged.cpu.pending_anim->shutdown();
            staged.cpu.pending_anim.reset();
            if (staged.cpu.pending_audio) {
                staged.cpu.pending_audio->shutdown();
                staged.cpu.pending_audio.reset();
            }
            return std::unexpected(st.error());
        }
    }

    return staged;
}

Status EngineRuntime::commit_staged_subsystems(StagedSubsystems& staged,
                                               SceneTransitionMode mode) {
    if (mode == SceneTransitionMode::ReplaceWorld && renderer_.is_initialized()) {
        renderer_.reset_particles();
        renderer_.reset_terrains();
        renderer_.reset_foliage();
        renderer_.reset_ddgi();
        renderer_.reset_virtual_geometry();
        renderer_.reset_virtual_texturing();
        renderer_.reset_upscaler_history();
        renderer_.reset_cloth_hair();
        renderer_.reset_atmosphere_history();
        renderer_.clear_custom_materials();
    } else if (renderer_.is_initialized()) {
        renderer_.reset_cloth_hair();
    }

    // Prepare GPU AnimationSystem before SimulationSession commits/registers skinned assets
    if (!staged.cpu.skeletons.empty()) {
        if (mode == SceneTransitionMode::ReconcileInPlace &&
            renderer_.is_initialized() && renderer_.context().is_initialized() &&
            renderer_.context().vk().device_wait_idle) {
            renderer_.context().vk().device_wait_idle(renderer_.context().device());
        }
        if (!sim_.animation()) {
            if (staged.cpu.pending_anim) {
                sim_.anim_storage() = std::move(staged.cpu.pending_anim);
            } else {
                sim_.anim_storage() = std::make_unique<animation::AnimationSystem>();
            }
        }
        if (auto* gpu_anim = animation();
            gpu_anim && renderer_.is_initialized() && !gpu_anim->gpu_skinning().is_initialized()) {
            if (auto st = gpu_anim->init(renderer_); !st) {
                sim_.anim_storage().reset();
                return st;
            }
        }
    } else if (auto* gpu_anim = animation()) {
        if (renderer_.is_initialized() && renderer_.context().is_initialized() &&
            renderer_.context().vk().device_wait_idle) {
            renderer_.context().vk().device_wait_idle(renderer_.context().device());
        }
        gpu_anim->detach_renderer();
    }

    // Commit canonical pure-CPU subsystems (physics, particles, cloth meshes, animation, audio, scripts, AI, CCs)
    if (auto st = sim_.commit_cpu_subsystems(staged.cpu, mode); !st) {
        return st;
    }

    if (auto* gpu_anim = animation(); gpu_anim && renderer_.is_initialized()) {
        gpu_anim->register_with_renderer(renderer_, &sim_.world());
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
        if (rcfg.ambient_color != sim_.scene_doc().settings.ambient) {
            rcfg.ambient_color = sim_.scene_doc().settings.ambient;
            changed = true;
        }
        if (sim_.assets().texture_count() > 0 && !rcfg.enable_bindless_textures) {
            rcfg.enable_bindless_textures = true;
            changed = true;
        }
        if (!rcfg.enable_advanced_lighting && needs_advanced_lighting(sim_.scene_doc(), &sim_.world())) {
            rcfg.enable_advanced_lighting = true;
            changed = true;
        }
        if (changed) {
            if (auto st = renderer_.set_config(rcfg); !st) {
                return st;
            }
        }

        // 5. Register Rank 20 custom MaterialGraph Vulkan pipelines
        for (StagedSubsystems::StagedMaterialGraph& sm : staged.custom_materials) {
            if (sm.spv_words.empty()) {
                continue;
            }
            if (!renderer_.bindless_textures_active() && !scene::find_glslc_executable().empty()) {
                const std::string fb_glsl = scene::make_non_bindless_material_glsl(
                    sm.compiled.glsl_fragment_source);
                if (auto fb_spv = scene::compile_material_glsl_to_spv(fb_glsl, sm.uri)) {
                    sm.spv_words = std::move(*fb_spv);
                }
            }
            if (auto st = renderer_.register_custom_material_spv(
                    sm.material_id, sm.spv_words, sm.compiled.alpha_blend); !st) {
                return st;
            }
        }
    }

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
    quit_requested_ = false;

    SimulationSessionConfig scfg{};
    scfg.headless_audio = config_.headless || config_.headless_audio;
    scfg.enable_audio = config_.enable_audio;
    scfg.enable_animation = config_.enable_animation;
    scfg.enable_ai = config_.enable_ai;
    scfg.enable_scripts = config_.enable_scripts;
    scfg.enable_particles = config_.enable_particles;
    // Canonical pure-CPU cloth/hair stepping always active for 3-way MCP/Editor/Runtime parity
    scfg.enable_cloth_hair = true;
    scfg.enable_ui = config_.enable_ui;
    scfg.enable_job_system = config_.enable_job_system;
    scfg.auto_step_character_controllers = config_.auto_step_character_controllers;
    scfg.auto_step_crowd = config_.auto_step_crowd;
    scfg.start_paused = config_.start_paused;
    scfg.clock = config_.clock;
    scfg.input_buffer_window_sec = config_.input_buffer_window_sec;
    scfg.ui_width = config_.width;
    scfg.ui_height = config_.height;
    scfg.plugin_paths = config_.plugin_paths;
    // Note: keep scfg.scene_path empty during sim_.init() so EngineRuntime stages the initial
    // scene (including GPU .stmat validation) BEFORE creating window / Vulkan device.
    if (auto st = sim_.init(scfg); !st) {
        shutdown();
        return st;
    }

    // Phase 1: Stage initial scene & all external subsystem payloads before creating
    // window / Vulkan device so broken initial scenes fail fast with zero leaks.
    bool have_initial_scene = false;
    scene::StagedScene initial_staged;
    StagedSubsystems initial_subsystems;
    if (!config_.scene_path.empty()) {
        sim_.ensure_owned_asset_database(config_.scene_path);
        auto staged_res = scene::StagedScene::stage_file(config_.scene_path, sim_.assets(), true);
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
        wdesc.opengl = (config_.backend == rhi::RhiBackendKind::OpenGL);

        if (auto st = window_.init(wdesc); !st) {
            initial_staged.rollback();
            shutdown();
            return st;
        }

        render::RendererConfig rcfg{};
        rcfg.backend = config_.backend;
        rcfg.headless = config_.headless;
        rcfg.width = config_.width;
        rcfg.height = config_.height;
        rcfg.enable_validation = config_.enable_validation;
        rcfg.shadow_map_size = config_.shadow_map_size;
        rcfg.exposure = config_.exposure;
        rcfg.enable_particles = config_.enable_particles;
        rcfg.enable_ddgi = config_.enable_ddgi;
        rcfg.enable_virtual_geometry = config_.enable_virtual_geometry;
        rcfg.prefer_mesh_shaders = config_.prefer_mesh_shaders;
        rcfg.enable_virtual_texturing = config_.enable_virtual_texturing;
        rcfg.enable_ray_tracing = config_.enable_ray_tracing;
        rcfg.rt_shadows = config_.rt_shadows;
        rcfg.rt_reflections = config_.rt_reflections;
        rcfg.rt_gi = config_.rt_gi;
        rcfg.enable_upscaling = config_.enable_upscaling;
        rcfg.upscaler_backend = config_.upscaler_backend;
        rcfg.upscaler_quality = config_.upscaler_quality;
        rcfg.upscaler_sharpness = config_.upscaler_sharpness;
        rcfg.upscaler_bilinear_only = config_.upscaler_bilinear_only;
        rcfg.enable_cloth_hair = config_.enable_cloth_hair;
        rcfg.enable_atmosphere = config_.enable_atmosphere;
        rcfg.enable_volumetric_clouds = config_.enable_volumetric_clouds;
        if (have_initial_scene) {
            rcfg.ambient_color = initial_staged.document().settings.ambient;
        }
        rcfg.window = &window_;
        if (config_.nextgen) {
            rcfg.enable_nextgen_defaults();
            rcfg.enable_particles = config_.enable_particles;
        } else {
            if (sim_.assets().texture_count() > 0) {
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

        renderer_.set_plugin_manager(&sim_.plugin_manager());
        if (auto st = renderer_.init(rcfg); !st) {
            initial_staged.rollback();
            shutdown();
            return st;
        }
    }

    if (config_.enable_ui && sim_.ui_context() != nullptr) {
        if (config_.enable_renderer && renderer_.is_initialized() && renderer_.context().is_initialized()) {
            ui_renderer_ = std::make_unique<ui::UiRenderer>();
            auto* vk_ctx = const_cast<rhi::VkContext*>(&renderer_.context());
            if (auto st = ui_renderer_->init(vk_ctx, sim_.ui().font()); !st) {
                initial_staged.rollback();
                shutdown();
                return st;
            }
        }
    }

    initialized_ = true;

    if (have_initial_scene) {
        sim_.scene_doc() = initial_staged.document();
        sim_.scene_path_mut() = initial_staged.source_path();
        sim_.scene_base_dir_mut() = initial_staged.base_dir();
        sim_.base_scene_entity_ids().clear();
        sim_.base_scene_entity_ids().reserve(initial_staged.expanded_document().entities.size());
        for (const scene::SceneEntity& se : initial_staged.expanded_document().entities) {
            if (se.id.is_valid()) {
                sim_.base_scene_entity_ids().push_back(se.id);
            }
        }

        auto map_res = initial_staged.commit_instantiate(sim_.world());
        if (!map_res) {
            initial_staged.rollback();
            shutdown();
            return std::unexpected(map_res.error());
        }
        sim_.entity_map() = std::move(*map_res);
        sim_.set_has_scene(true);
        sim_.set_active_scene_hash(compute_text_hash(scene::format_stscene(sim_.scene_doc())));

        if (auto st = commit_staged_subsystems(initial_subsystems, SceneTransitionMode::ReplaceWorld); !st) {
            shutdown();
            return st;
        }
        if (hooks_.on_scene_loaded) {
            hooks_.on_scene_loaded(*this);
        }
    }

    return {};
}

void EngineRuntime::unload_active_scene() noexcept {
    sim_.sequence_player().unload(&sim_.world());
    sim_.sequence_base_dir_mut().clear();
    detach_world_partition();

    if (sim_.has_scene() && hooks_.on_scene_unloading) {
        hooks_.on_scene_unloading(*this);
    }

    if (renderer_.is_initialized() && renderer_.context().is_initialized() &&
        renderer_.context().vk().device_wait_idle) {
        renderer_.context().vk().device_wait_idle(renderer_.context().device());
    }

    if (auto* gpu_anim = animation()) {
        gpu_anim->detach_renderer();
    }
    if (renderer_.is_initialized()) {
        renderer_.reset_particles();
        renderer_.reset_terrains();
        renderer_.reset_foliage();
        renderer_.reset_ddgi();
        renderer_.reset_virtual_geometry();
        renderer_.reset_virtual_texturing();
        renderer_.reset_upscaler_history();
        renderer_.reset_cloth_hair();
        renderer_.reset_atmosphere_history();
        renderer_.clear_custom_materials();
    }

    sim_.unload_active_scene();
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
    if (sim_.scene_path().empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "No active scene_path to reload"));
    }
    const std::filesystem::path path_copy = sim_.scene_path();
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
        (void)sim_.assets().evict_unused(empty_ids, empty_ids);
        if (renderer_.is_initialized()) {
            (void)renderer_.evict_unused_textures(sim_.assets());
        }
        sim_.ensure_owned_asset_database(base_dir);
        if (config_.enable_audio && !sim_.audio()) {
            sim_.audio_storage() = std::make_unique<audio::AudioSystem>();
            audio::AudioConfig acfg{};
            acfg.headless = config_.headless || config_.headless_audio;
            if (auto st = sim_.audio()->init(acfg); !st) {
                sim_.audio_storage().reset();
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
    auto on_post_evict = [this](const assets::AssetRegistry& reg) {
        if (renderer_.is_initialized()) {
            (void)renderer_.evict_unused_textures(reg);
        }
    };
    auto on_cell_loaded_post = [this](bool bound_any_skeleton) {
        if (bound_any_skeleton && renderer_.is_initialized()) {
            if (auto* gpu_anim = animation()) {
                if (!gpu_anim->gpu_skinning().is_initialized()) {
                    if (auto st = gpu_anim->init(renderer_); !st) {
                        core::log_warn("WorldStreamer",
                                       "Failed to init GPU skinning for streamed cell: {}",
                                       st.error().message);
                    }
                }
                gpu_anim->register_with_renderer(renderer_, &sim_.world());
            }
        }
        if (renderer_.is_initialized() && sim_.assets().texture_count() > 0 &&
            !renderer_.config().enable_bindless_textures) {
            render::RendererConfig rcfg = renderer_.config();
            rcfg.enable_bindless_textures = true;
            (void)renderer_.set_config(rcfg);
        }
    };
    return sim_.attach_world_partition(
        manifest, base_dir, config, std::move(on_post_evict), std::move(on_cell_loaded_post));
}

void EngineRuntime::detach_world_partition() noexcept {
    sim_.detach_world_partition();
}

Result<scene::SaveGameData> EngineRuntime::capture_save_data(
    const scene::SaveCustomBag& custom_bag) const {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

    const auto& world_ = sim_.world();
    const auto& physics_ = sim_.physics();
    const auto& scene_doc_ = sim_.scene_doc();
    const auto& scene_path_ = sim_.scene_path();
    const auto& base_scene_entity_ids_ = sim_.base_scene_entity_ids();
    const auto& clock_ = sim_.clock();
    const auto& sequence_player_ = sim_.sequence_player();
    const auto* streamer_ = sim_.world_streamer();
    const auto* scripts_ = sim_.scripts();
    const auto* anim_ = animation();
    const auto* ai_ = sim_.ai();
    const bool has_scene_ = sim_.has_scene();
    const uint64_t rng_seed_ = sim_.rng_seed();

    scene::SaveCaptureContext ctx{};
    ctx.scene_uri = !scene_path_.empty() ? scene_path_.generic_string() : scene_doc_.name;
    ctx.scene_schema_version = scene_doc_.schema_version;
    ctx.scene_hash = has_scene_ ? fnv1a_64(scene::format_stscene(scene_doc_)) : 0ULL;
    ctx.sim_time = clock_.sim_time();
    ctx.fixed_tick = clock_.fixed_tick();
    ctx.fixed_dt = clock_.fixed_dt();
    ctx.time_scale = clock_.time_scale();
    ctx.clock_accumulator = clock_.accumulator();
    ctx.render_frame = clock_.render_frame();
    ctx.paused = clock_.is_paused();
    ctx.rng_seed = rng_seed_;
    ctx.gravity = physics_.gravity().to_float3();
    if (streamer_ && streamer_->is_initialized()) {
        ctx.loaded_stream_cells = streamer_->loaded_cell_coords();
        if (!streamer_->sources().empty()) {
            ctx.has_streaming_source = true;
            ctx.streaming_source_pos = streamer_->sources().front().position.to_float3();
        }
    }
    ctx.active_sequence = sequence_player_.capture_save_state();
    ctx.base_scene_entity_ids = base_scene_entity_ids_.empty() ? nullptr : &base_scene_entity_ids_;
    ctx.custom_bag = custom_bag;

    scene::SaveCaptureHooks hooks{};
    hooks.query_physics_body = [&](ecs::Entity e,
                                      Float3& out_pos,
                                      Quat& out_rot,
                                      Float3& out_lin_vel,
                                      Float3& out_ang_vel,
                                      bool& out_sleeping,
                                      float& out_sleep_timer) -> bool {
        const auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
        if (!rb || !physics_.is_valid_body(rb->body_handle)) {
            return false;
        }
        out_pos = physics_.body_position(rb->body_handle).to_float3();
        out_rot = physics_.body_rotation(rb->body_handle);
        out_lin_vel = physics_.body_linear_velocity(rb->body_handle).to_float3();
        out_ang_vel = physics_.body_angular_velocity(rb->body_handle).to_float3();
        out_sleeping = physics_.is_sleeping(rb->body_handle);
        out_sleep_timer = physics_.body_sleep_timer(rb->body_handle);
        return true;
    };

    hooks.capture_script_state = [&](ecs::Entity e,
                                        const ecs::ScriptComponent& sc,
                                        scene::SaveScriptState& out_state) -> Status {
        out_state.script_id = sc.script_id;
        out_state.enabled = sc.enabled;
        if (!scripts_) {
            return {};
        }
        scripting::ScriptSystem::ScriptInstanceSnapshot snap{};
        auto res = scripts_->capture_entity_script_state(world_, e, snap);
        if (!res) {
            return std::unexpected(res.error());
        }
        if (*res) {
            out_state.script_id = snap.script_id;
            out_state.script_uri = std::move(snap.script_uri);
            out_state.is_native_module = snap.is_native_module;
            out_state.enabled = snap.enabled;
            out_state.vm_initialized = snap.vm_initialized;
            out_state.vm_vars.clear();
            out_state.vm_vars.reserve(snap.vm_vars.size());
            for (const auto& sv : snap.vm_vars) {
                out_state.vm_vars.push_back(scene::SaveScriptVmVar{
                    sv.name_hash, sv.reg_idx, sv.value
                });
            }
            out_state.vm_registers = std::move(snap.vm_registers);
            out_state.native_state = std::move(snap.native_state);
        }
        return {};
    };

    hooks.capture_animation_state = [&](ecs::Entity e, scene::SaveSkinnedState& io_state) {
        if (!anim_) {
            return;
        }
        io_state.layers.clear();
        if (const animation::AnimGraphInstance* ag = anim_->get_anim_graph(e)) {
            const animation::AnimGraphRuntimeSnapshot snap = ag->capture_snapshot();
            scene::SaveAnimLayerState hdr{};
            hdr.layer_index = 0x41470000u;
            hdr.clip_index = (snap.current_state & 0xFFFFu) | ((snap.next_state & 0xFFFFu) << 16u);
            hdr.time_sec = snap.current_time_sec;
            hdr.blend_phase = snap.current_phase;
            hdr.param_1d = snap.next_time_sec;
            hdr.speed = snap.next_phase;
            hdr.param_2d = Float2{snap.transition_elapsed, snap.transition_duration};
            hdr.playing = snap.in_transition;
            hdr.looping = true;
            hdr.weight = 1.0f;
            io_state.layers.push_back(hdr);

            for (size_t li = 0; li < snap.layers.size() && io_state.layers.size() < scene::kMaxSaveAnimLayers; ++li) {
                scene::SaveAnimLayerState ls{};
                ls.layer_index = 0x41471000u + static_cast<uint32_t>(li);
                ls.clip_index = static_cast<uint32_t>(li);
                ls.time_sec = snap.layers[li].time_sec;
                ls.blend_phase = snap.layers[li].phase;
                ls.weight = std::clamp(snap.layers[li].weight, 0.0f, 1.0f);
                io_state.layers.push_back(ls);
            }
            for (size_t pi = 0; pi < snap.params.size() && io_state.layers.size() < scene::kMaxSaveAnimLayers; ++pi) {
                scene::SaveAnimLayerState ps{};
                ps.layer_index = 0x41472000u + static_cast<uint32_t>(pi);
                ps.clip_index = static_cast<uint32_t>(snap.params[pi].int_val);
                ps.param_1d = snap.params[pi].float_val;
                ps.playing = snap.params[pi].bool_val;
                ps.looping = snap.params[pi].trigger_pending;
                ps.weight = 1.0f;
                io_state.layers.push_back(ps);
            }
            return;
        }
        const size_t n_layers = anim_->layer_count(e);
        io_state.layers.reserve(n_layers);
        for (size_t li = 0; li < n_layers; ++li) {
            const animation::AnimLayer* lyr = anim_->get_layer(e, li);
            if (!lyr) continue;
            scene::SaveAnimLayerState ls{};
            ls.layer_index = static_cast<uint32_t>(li);
            ls.clip_index = lyr->clip_index;
            ls.time_sec = lyr->time_sec;
            ls.speed = lyr->speed;
            ls.weight = std::clamp(lyr->weight, 0.0f, 1.0f);
            ls.playing = lyr->playing;
            ls.looping = lyr->looping;
            ls.param_1d = lyr->param_1d;
            ls.param_2d = lyr->param_2d;
            if (lyr->source == animation::AnimLayerSource::BlendSpace1D) {
                ls.blend_phase = lyr->blend_space_1d.normalized_phase();
            } else if (lyr->source == animation::AnimLayerSource::BlendSpace2D) {
                ls.blend_phase = lyr->blend_space_2d.normalized_phase();
            } else {
                ls.blend_phase = 0.0f;
            }
            io_state.layers.push_back(ls);
        }
    };

    hooks.capture_physics_manifolds = [&](std::vector<scene::SavePhysicsManifold>& out_manifolds) {
        out_manifolds.clear();
        std::vector<physics::PhysicsWorld::WarmStartManifoldSnapshot> raw;
        physics_.export_warm_start_cache(raw);
        if (raw.empty()) {
            return;
        }
        out_manifolds.reserve(raw.size());
        for (const auto& rm : raw) {
            const ecs::Entity ea = physics_.body_entity(rm.body_a);
            const ecs::Entity eb = physics_.body_entity(rm.body_b);
            if (!world_.is_alive(ea) || !world_.is_alive(eb)) continue;
            const auto* pid_a = world_.get<ecs::PersistentIdComponent>(ea);
            const auto* pid_b = world_.get<ecs::PersistentIdComponent>(eb);
            if (!pid_a || !pid_a->is_valid() || !pid_b || !pid_b->is_valid()) continue;

            scene::SavePhysicsManifold sm{};
            sm.entity_a = scene::EntityId{pid_a->hi, pid_a->lo};
            sm.entity_b = scene::EntityId{pid_b->hi, pid_b->lo};
            sm.normal = rm.normal.to_float3();
            sm.t1 = rm.t1.to_float3();
            sm.t2 = rm.t2.to_float3();
            sm.point_count = std::min<uint32_t>(rm.point_count, 4u);
            for (uint32_t pi = 0; pi < sm.point_count; ++pi) {
                sm.points[pi].position = rm.points[pi].position.to_float3();
                sm.points[pi].feature_id = rm.points[pi].feature_id;
                sm.points[pi].normal_impulse = rm.points[pi].normal_impulse;
                sm.points[pi].tangent_impulse_0 = rm.points[pi].tangent_impulse[0];
                sm.points[pi].tangent_impulse_1 = rm.points[pi].tangent_impulse[1];
            }
            out_manifolds.push_back(sm);
        }
    };

    hooks.capture_ai_state = [&](ecs::Entity e, scene::SaveAiAgentState& io_state) {
        if (!ai_) return;
        auto to_pid = [&](ecs::Entity ent) -> scene::EntityId {
            if (!ent.is_valid() || !world_.is_alive(ent)) return scene::EntityId{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(ent)) {
                return scene::EntityId{pid->hi, pid->lo};
            }
            return scene::EntityId{};
        };
        ai_->capture_agent_save_state(e, io_state, to_pid);
    };

    hooks.capture_cloth_state = [&](ecs::Entity e, scene::SaveClothState& io_state) {
        if (const auto* cl = world_.get<ecs::ClothComponent>(e)) {
            if (const physics::ClothSim* sim = physics::get_cloth_sim(*cl); sim && sim->is_initialized()) {
                const physics::ClothSimSnapshot snap = sim->capture_snapshot();
                io_state.sim_time = snap.sim_time;
                io_state.step_count = snap.step_count;
                io_state.torn_edge_count = snap.torn_edge_count;
                io_state.torn_triangle_count = snap.torn_triangle_count;
                io_state.positions = snap.positions;
                io_state.prev_positions = snap.prev_positions;
                io_state.velocities = snap.velocities;
                io_state.inv_masses = snap.inv_masses;
                io_state.stretch_active = snap.stretch_active;
                io_state.bend_active = snap.bend_active;
                io_state.tri_torn = snap.tri_torn;
                io_state.bone_pins.clear();
                io_state.bone_pins.reserve(snap.bone_pins.size());
                for (const physics::ClothBonePin& bp : snap.bone_pins) {
                    io_state.bone_pins.push_back(scene::SaveClothBonePin{
                        bp.vertex_index, bp.bone_index, bp.local_offset
                    });
                }
            }
        }
    };

    hooks.capture_hair_state = [&](ecs::Entity e, scene::SaveHairState& io_state) {
        if (const auto* hr = world_.get<ecs::HairComponent>(e)) {
            if (const physics::HairSim* sim = physics::get_hair_sim(*hr); sim && sim->is_initialized()) {
                const physics::HairSimSnapshot snap = sim->capture_snapshot();
                io_state.sim_time = snap.sim_time;
                io_state.step_count = snap.step_count;
                io_state.positions = snap.positions;
                io_state.prev_positions = snap.prev_positions;
                io_state.prev_frame_positions = snap.prev_frame_positions;
                io_state.velocities = snap.velocities;
            }
        }
    };

    return scene::capture_save_state(world_, ctx, hooks);
}

Result<scene::SaveWriteResult> EngineRuntime::save_to_slot(
    const std::filesystem::path& path,
    const scene::SaveCustomBag& custom_bag,
    scene::SaveFormat format,
    bool rotate_backup) const {
    auto save_res = capture_save_data(custom_bag);
    if (!save_res) {
        return std::unexpected(save_res.error());
    }
    return scene::write_save_file(path, *save_res, format, rotate_backup);
}

Result<scene::SaveRestoreResult> EngineRuntime::apply_save_data(
    const scene::SaveGameData& save,
    scene::SaveCustomBag* out_custom_bag) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

    auto& world_ = sim_.world();
    auto& physics_ = sim_.physics();
    auto& particles_ = sim_.particles();
    auto& assets_ = sim_.assets();
    auto& entity_map_ = sim_.entity_map();
    auto& scene_doc_ = sim_.scene_doc();
    auto& scene_path_ = sim_.scene_path_mut();
    auto& scene_base_dir_ = sim_.scene_base_dir_mut();
    auto& sequence_base_dir_ = sim_.sequence_base_dir_mut();
    auto& base_scene_entity_ids_ = sim_.base_scene_entity_ids();
    auto& clock_ = sim_.clock();
    auto& input_buffer_ = sim_.input_buffer();
    auto& sequence_player_ = sim_.sequence_player();
    auto& plugin_manager_ = sim_.plugin_manager();
    auto& anim_ = sim_.anim_storage();
    auto& ai_ = sim_.ai_storage();
    auto& scripts_ = sim_.scripts_storage();
    auto& audio_ = sim_.audio_storage();

    // =========================================================================
    // STAGE 1: Pre-Restore Validation & Staging Pass (ZERO Live Mutation!)
    // =========================================================================
    if (auto vst = scene::validate_save_data(save); !vst) {
        return std::unexpected(vst.error());
    }

    auto is_same_scene = [&]() -> bool {
        if (!sim_.has_scene()) {
            return save.meta.scene_uri.empty();
        }
        if (save.meta.scene_uri.empty() || save.meta.scene_uri == scene_doc_.name) {
            return true;
        }
        if (!scene_path_.empty()) {
            if (save.meta.scene_uri == scene_path_.generic_string() ||
                save.meta.scene_uri == scene_path_.string()) {
                return true;
            }
            std::error_code ec1;
            std::error_code ec2;
            const auto p1 = std::filesystem::weakly_canonical(std::filesystem::path(save.meta.scene_uri), ec1);
            const auto p2 = std::filesystem::weakly_canonical(scene_path_, ec2);
            if (!ec1 && !ec2 && p1 == p2) {
                return true;
            }
        }
        return false;
    };

    const bool same_scene = is_same_scene();
    bool missing_base_entity = false;
    if (same_scene && !base_scene_entity_ids_.empty()) {
        std::unordered_set<scene::EntityId> base_set(
            base_scene_entity_ids_.begin(), base_scene_entity_ids_.end());
        for (const scene::SaveEntitySnapshot& se : save.entities) {
            if (!se.spawned_dynamically && base_set.contains(se.id)) {
                auto it = entity_map_.by_id.find(se.id);
                if (it == entity_map_.by_id.end() || !world_.is_alive(it->second)) {
                    missing_base_entity = true;
                    break;
                }
            }
        }
    }

    // 1a. Pre-stage target .stscene (if scene_path differs) OR missing base-scene entities
    //     using RAII rollback so AssetRegistry and AssetDatabase remain untouched on any error.
    std::filesystem::path target_scene;
    std::filesystem::path effective_base_dir = scene_base_dir_;
    std::optional<scene::SceneDocument> target_scene_doc;
    std::unordered_map<uint64_t, bool> target_script_kinds; // sid -> is_module
    struct TargetAnimGraphBounds {
        size_t layer_count = 0u;
        size_t param_count = 0u;
    };
    std::unordered_map<scene::EntityId, TargetAnimGraphBounds> target_anim_graph_by_id;
    std::unordered_map<std::string, TargetAnimGraphBounds> target_anim_graph_by_name;
    std::optional<scene::StagedScene> staged_base_scene;

    struct PreValidateDbGuard {
        assets::AssetRegistry* reg = nullptr;
        const assets::AssetDatabase* prev = nullptr;
        bool armed = false;
        ~PreValidateDbGuard() noexcept {
            if (armed && reg) {
                reg->set_asset_database(prev);
            }
        }
    } pre_db_guard{&assets_, assets_.asset_database(), false};
    std::unique_ptr<assets::AssetDatabase> pre_candidate_db;

    if (!same_scene) {
        std::error_code ec;
        if (!save.meta.scene_uri.empty()) {
            const std::filesystem::path direct(save.meta.scene_uri);
            if (std::filesystem::exists(direct, ec) && std::filesystem::is_regular_file(direct, ec)) {
                target_scene = direct;
            } else if (!scene_base_dir_.empty()) {
                const std::filesystem::path rel = scene_base_dir_ / direct;
                if (std::filesystem::exists(rel, ec) && std::filesystem::is_regular_file(rel, ec)) {
                    target_scene = rel;
                }
            }
        }
        if (target_scene.empty()) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                "Save target scene not found on disk: " + save.meta.scene_uri));
        }
        effective_base_dir = target_scene.parent_path();

        auto doc_res = scene::load_stscene(target_scene);
        if (!doc_res) {
            return std::unexpected(doc_res.error());
        }
        target_scene_doc = std::move(*doc_res);

        const bool manage_owned_db = (assets_.asset_database() == nullptr || sim_.using_owned_asset_db());
        if (manage_owned_db) {
            const std::filesystem::path next_root = resolve_runtime_asset_root(target_scene);
            std::error_code root_ec;
            if (!next_root.empty() && std::filesystem::exists(next_root, root_ec) &&
                std::filesystem::is_directory(next_root, root_ec)) {
                pre_candidate_db = std::make_unique<assets::AssetDatabase>();
                pre_candidate_db->set_scene_dependency_extractor([](const std::filesystem::path& sp) {
                    return scene::extract_scene_dependencies(sp);
                });
                pre_candidate_db->set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
                    return scene::extract_prefab_dependencies(pp);
                });
                pre_candidate_db->set_material_dependency_extractor([](const std::filesystem::path& mp) {
                    return scene::extract_material_dependencies(mp);
                });
                if (pre_candidate_db->scan(next_root, false)) {
                    assets_.set_asset_database(pre_candidate_db.get());
                    pre_db_guard.armed = true;
                } else {
                    pre_candidate_db.reset();
                }
            }
        }

        // Dry-stage scene assets and external subsystem payloads; RAII automatically rolls back
        // newly loaded assets so zero state leaks if any subsequent pre-validation step fails!
        auto dry_scene = scene::StagedScene::stage_document(
            *target_scene_doc, assets_, effective_base_dir, true);
        if (!dry_scene) {
            return std::unexpected(dry_scene.error());
        }
        auto dry_subs = stage_scene_subsystems(
            dry_scene->expanded_document(), effective_base_dir, false);
        if (!dry_subs) {
            dry_scene->rollback();
            return std::unexpected(dry_subs.error());
        }
        for (const auto& sc : dry_subs->cpu.scripts) {
            target_script_kinds.emplace(
                scripting::ScriptSystem::compute_script_id(sc.uri), sc.is_module);
        }
        for (const scene::SceneEntity& dse : dry_scene->expanded_document().entities) {
            if (dse.skeleton && !dse.skeleton->anim_graph_uri.empty()) {
                for (const auto& sag : dry_subs->cpu.anim_graphs) {
                    if (sag.skeleton_uri == dse.skeleton->uri &&
                        sag.anim_graph_uri == dse.skeleton->anim_graph_uri) {
                        const TargetAnimGraphBounds agb{
                            sag.compiled.overlay_layers.size(),
                            sag.compiled.param_defs.size()
                        };
                        if (dse.id.is_valid()) {
                            target_anim_graph_by_id.emplace(dse.id, agb);
                        }
                        if (!dse.name.empty()) {
                            target_anim_graph_by_name.emplace(dse.name, agb);
                        }
                        break;
                    }
                }
            }
        }
        dry_scene->rollback();
    } else if (missing_base_entity) {
        auto base_res = scene::StagedScene::stage_document(
            scene_doc_, assets_, scene_base_dir_, true);
        if (!base_res) {
            return std::unexpected(base_res.error());
        }
        staged_base_scene = std::move(*base_res);
    }

    // 1b. Pre-stage and validate ALL streamed partition cells referenced in `save.meta.loaded_stream_cells`.
    WorldStreamer::StagedCellRestore staged_cells{};
    if (same_scene && sim_.world_streamer() && sim_.world_streamer()->is_initialized() &&
        (save.meta.has_streaming_source || !save.meta.loaded_stream_cells.empty())) {
        std::vector<scene::EntityId> missing_saved_ids;
        for (const scene::SaveEntitySnapshot& se : save.entities) {
            auto it = entity_map_.by_id.find(se.id);
            if (it == entity_map_.by_id.end() || !world_.is_alive(it->second)) {
                missing_saved_ids.push_back(se.id);
            }
        }
        const Vec3 src_pos = save.meta.has_streaming_source
            ? Vec3(save.meta.streaming_source_pos)
            : (!sim_.world_streamer()->sources().empty() ? sim_.world_streamer()->sources().front().position : Vec3::zero());
        auto cells_res = sim_.world_streamer()->stage_restore_cell_states(
            src_pos, save.meta.loaded_stream_cells, missing_saved_ids);
        if (!cells_res) {
            return std::unexpected(cells_res.error());
        }
        staged_cells = std::move(*cells_res);
    }

    // 1c. Pre-validate script URIs, kinds, VM register bounds, and native modules.
    for (const scene::SaveEntitySnapshot& se : save.entities) {
        if (!se.script) continue;
        const scene::SaveScriptState& sc = *se.script;
        uint64_t sid = sc.script_id;
        if (sid == 0u && !sc.script_uri.empty()) {
            sid = scripting::ScriptSystem::compute_script_id(sc.script_uri);
        }
        if (!sc.is_native_module) {
            if (sc.vm_registers.size() > scripting::ScriptVmInstance::kMaxRegisters) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Saved script VM register count exceeds kMaxRegisters"));
            }
            for (const auto& sv : sc.vm_vars) {
                if (sv.reg_idx >= scripting::ScriptVmInstance::kMaxRegisters) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Saved script VM variable register index out of bounds"));
                }
            }
        }

        bool known_registered = false;
        bool known_is_module = false;
        if (!same_scene) {
            if (auto it = target_script_kinds.find(sid); it != target_script_kinds.end()) {
                known_registered = true;
                known_is_module = it->second;
            }
        } else if (scripts_) {
            if (scripts_->get_module_host(sid) != nullptr) {
                known_registered = true;
                known_is_module = true;
            } else if (scripts_->get_vm_program(sid) != nullptr) {
                known_registered = true;
                known_is_module = false;
            }
        }

        if (known_registered && known_is_module != sc.is_native_module) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Saved script kind (VM vs native module) conflicts with loaded script: " + sc.script_uri));
        }

        if (!known_registered && config_.enable_scripts && !sc.script_uri.empty()) {
            const std::filesystem::path sp = resolve_uri_path(
                sc.script_uri, effective_base_dir, assets_.asset_database());
            const std::string ext = sp.extension().string();
            if (!sc.is_native_module && (ext == ".stscript" || ext == ".stbp")) {
                auto prog_res = scripting::ScriptVm::compile_file(sp);
                if (!prog_res) {
                    return std::unexpected(prog_res.error());
                }
            } else if (sc.is_native_module && core::os_is_shared_library_extension(ext)) {
                StratumScriptHostApi probe_api{};
                probe_api.abi_version = STRATUM_SCRIPT_ABI_VERSION;
                scripting::ScriptModuleHost probe;
                if (auto st = probe.load(sp, &probe_api, nullptr); !st) {
                    return std::unexpected(st.error());
                }
                probe.unload();
            }
        }
    }

    // 1c-anim. Pre-validate AnimGraph layer/parameter indices & standard animation layer indices
    //          against the live or dry-staged target AnimGraph BEFORE any live mutation!
    for (const scene::SaveEntitySnapshot& se : save.entities) {
        if (!se.skinned_mesh) continue;
        const scene::SaveSkinnedState& sk = *se.skinned_mesh;
        bool has_target_ag = false;
        TargetAnimGraphBounds ag_bounds{};
        size_t live_layer_count = 0u;

        if (!same_scene) {
            if (auto ag_it = target_anim_graph_by_id.find(se.id); ag_it != target_anim_graph_by_id.end()) {
                has_target_ag = true;
                ag_bounds = ag_it->second;
            } else if (!se.name.empty()) {
                if (auto ag_nit = target_anim_graph_by_name.find(se.name); ag_nit != target_anim_graph_by_name.end()) {
                    has_target_ag = true;
                    ag_bounds = ag_nit->second;
                }
            }
        } else if (anim_) {
            if (auto ent_it = entity_map_.by_id.find(se.id);
                ent_it != entity_map_.by_id.end() && world_.is_alive(ent_it->second)) {
                if (const animation::AnimGraphInstance* ag = anim_->get_anim_graph(ent_it->second)) {
                    has_target_ag = true;
                    ag_bounds.layer_count = ag->compiled().overlay_layers.size();
                    ag_bounds.param_count = ag->compiled().param_defs.size();
                } else {
                    live_layer_count = anim_->layer_count(ent_it->second);
                }
            }
        }

        if (has_target_ag) {
            for (const scene::SaveAnimLayerState& ls : sk.layers) {
                if (ls.layer_index >= 0x41471000u && ls.layer_index < 0x41472000u) {
                    const size_t li = static_cast<size_t>(ls.layer_index - 0x41471000u);
                    if (li >= ag_bounds.layer_count) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            "Saved AnimGraph layer index out of range on entity '" + se.name + "'"));
                    }
                } else if (ls.layer_index >= 0x41472000u && ls.layer_index < 0x41473000u) {
                    const size_t pi = static_cast<size_t>(ls.layer_index - 0x41472000u);
                    if (pi >= ag_bounds.param_count) {
                        return std::unexpected(make_error(
                            ErrorCode::ValidationError,
                            "Saved AnimGraph parameter index out of range on entity '" + se.name + "'"));
                    }
                }
            }
        } else if (live_layer_count > 0u) {
            for (const scene::SaveAnimLayerState& ls : sk.layers) {
                if (ls.layer_index >= 0x41470000u) {
                    continue;
                }
                if (ls.layer_index >= live_layer_count) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Saved animation layer index out of range on entity '" + se.name + "'"));
                }
            }
        }
    }

    // 1d. Pre-validate Cloth & Hair snapshot particle/constraint counts match component dimensions.
    for (const scene::SaveEntitySnapshot& se : save.entities) {
        if (se.cloth && !se.cloth->positions.empty()) {
            const scene::SaveClothState& cls = *se.cloth;
            size_t exp_verts = 0u;
            size_t exp_stretch = 0u;
            size_t exp_bend = 0u;
            size_t exp_tris = 0u;
            bool matched_live_sim = false;

            if (same_scene) {
                if (auto it = entity_map_.by_id.find(se.id);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    if (const auto* cl = world_.get<ecs::ClothComponent>(it->second)) {
                        if (const physics::ClothSim* sim = physics::get_cloth_sim(*cl);
                            sim && sim->is_initialized() &&
                            cl->cols == cls.cols && cl->rows == cls.rows && cl->pin_mode == cls.pin_mode) {
                            exp_verts = sim->vertex_count();
                            exp_stretch = sim->stretch_constraints().size();
                            exp_bend = sim->bend_constraints().size();
                            exp_tris = sim->triangle_count();
                            matched_live_sim = true;
                        }
                    }
                }
            }
            if (!matched_live_sim) {
                ecs::ClothComponent tmp_cc{};
                tmp_cc.cols = cls.cols;
                tmp_cc.rows = cls.rows;
                tmp_cc.width = cls.width;
                tmp_cc.height = cls.height;
                tmp_cc.bottom_width = cls.bottom_width;
                tmp_cc.pin_mode = cls.pin_mode;
                physics::ClothSim tmp_sim;
                tmp_sim.init_grid(
                    physics::cloth_desc_from_component(tmp_cc, Vec3(save.meta.gravity)),
                    Mat4::identity());
                exp_verts = tmp_sim.vertex_count();
                exp_stretch = tmp_sim.stretch_constraints().size();
                exp_bend = tmp_sim.bend_constraints().size();
                exp_tris = tmp_sim.triangle_count();
            }

            if (cls.positions.size() != exp_verts ||
                cls.prev_positions.size() != exp_verts ||
                cls.velocities.size() != exp_verts ||
                cls.inv_masses.size() != exp_verts ||
                (!cls.stretch_active.empty() && cls.stretch_active.size() != exp_stretch) ||
                (!cls.bend_active.empty() && cls.bend_active.size() != exp_bend) ||
                (!cls.tri_torn.empty() && cls.tri_torn.size() != exp_tris)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Cloth snapshot particle/constraint counts mismatch component dimensions on entity '" +
                        se.name + "'"));
            }
            for (const scene::SaveClothBonePin& bp : cls.bone_pins) {
                if (bp.vertex_index >= exp_verts) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Cloth snapshot bone_pin vertex_index out of range on entity '" + se.name + "'"));
                }
            }
        }

        if (se.hair && !se.hair->positions.empty()) {
            const scene::SaveHairState& hrs = *se.hair;
            size_t exp_pts = 0u;
            bool matched_live_sim = false;

            if (same_scene) {
                if (auto it = entity_map_.by_id.find(se.id);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    if (const auto* hr = world_.get<ecs::HairComponent>(it->second)) {
                        if (const physics::HairSim* sim = physics::get_hair_sim(*hr);
                            sim && sim->is_initialized() &&
                            hr->guide_strand_count == hrs.guide_strand_count &&
                            hr->points_per_strand == hrs.points_per_strand) {
                            exp_pts = sim->total_guide_points();
                            matched_live_sim = true;
                        }
                    }
                }
            }
            if (!matched_live_sim) {
                const uint32_t guides = std::clamp(hrs.guide_strand_count, 1u, 1024u);
                const uint32_t pps = std::clamp(hrs.points_per_strand, 3u, physics::HairSim::kMaxPointsPerStrand);
                exp_pts = static_cast<size_t>(guides) * static_cast<size_t>(pps);
            }

            if (hrs.positions.size() != exp_pts ||
                hrs.prev_positions.size() != exp_pts ||
                hrs.velocities.size() != exp_pts ||
                (!hrs.prev_frame_positions.empty() && hrs.prev_frame_positions.size() != exp_pts)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Hair snapshot point counts mismatch component dimensions on entity '" + se.name + "'"));
            }
        }
    }

    // 1e. Pre-load & pre-validate active cinematic sequence (.stseq) into a temporary SequenceDocument
    //     BEFORE any live world/physics/clock/sequence mutation!
    std::optional<scene::SequenceDocument> staged_seq_doc;
    std::filesystem::path next_seq_base_dir = sequence_base_dir_;
    if (save.meta.active_sequence) {
        const scene::SaveSequenceState& sq = *save.meta.active_sequence;
        if (!sq.sequence_uri.empty()) {
            const std::filesystem::path sp = resolve_uri_path(
                sq.sequence_uri, effective_base_dir, assets_.asset_database());
            auto loaded_seq = scene::load_stseq(sp);
            if (!loaded_seq) {
                return std::unexpected(loaded_seq.error());
            }
            staged_seq_doc = std::move(*loaded_seq);
            next_seq_base_dir = sp.has_parent_path() ? sp.parent_path() : effective_base_dir;
        } else {
            if (!sequence_player_.is_loaded() ||
                (!sq.sequence_name.empty() && sequence_player_.document().name != sq.sequence_name)) {
                return std::unexpected(make_error(
                    ErrorCode::NotFound,
                    "Saved active_sequence has empty sequence_uri and no matching loaded sequence"));
            }
            staged_seq_doc = sequence_player_.document();
        }
        if (auto vst = scene::validate_sequence(*staged_seq_doc); !vst) {
            return std::unexpected(vst.error());
        }
        if (!std::isfinite(sq.time_sec) || sq.time_sec < 0.0f ||
            sq.time_sec > staged_seq_doc->duration_sec + 1e-3f) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Saved sequence time_sec is out of range for sequence duration"));
        }
        if (!std::isfinite(sq.playback_rate) || sq.playback_rate < 0.0f || sq.playback_rate > 16.0f) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Saved sequence playback_rate is invalid"));
        }
        if (!sq.sequence_name.empty() && !staged_seq_doc->name.empty() &&
            sq.sequence_name != staged_seq_doc->name) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Saved sequence_name '" + sq.sequence_name +
                    "' does not match sequence document '" + staged_seq_doc->name + "'"));
        }
        for (const scene::SaveSequenceCameraBackup& cb : sq.camera_backups) {
            const float qlen2 = cb.rotation.x * cb.rotation.x + cb.rotation.y * cb.rotation.y +
                                cb.rotation.z * cb.rotation.z + cb.rotation.w * cb.rotation.w;
            if (!std::isfinite(cb.position.x) || !std::isfinite(cb.position.y) || !std::isfinite(cb.position.z) ||
                !std::isfinite(qlen2) || qlen2 <= 1e-12f ||
                !std::isfinite(cb.scale.x) || !std::isfinite(cb.scale.y) || !std::isfinite(cb.scale.z) ||
                !std::isfinite(cb.fov_y_deg) || cb.fov_y_deg < 1.0f || cb.fov_y_deg > 179.0f ||
                !std::isfinite(cb.near_z) || cb.near_z <= 0.0f ||
                !std::isfinite(cb.far_z) || cb.far_z <= cb.near_z) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Saved sequence camera backup contains invalid values"));
            }
        }
    }

    // Release temporary pre-validation DB guard before capturing checkpoint / running Phase 1.
    if (pre_db_guard.armed) {
        assets_.set_asset_database(pre_db_guard.prev);
        pre_db_guard.armed = false;
    }
    pre_candidate_db.reset();

    // =========================================================================
    // STAGE 2: Capture Complete Pre-Restore Rollback Checkpoint
    // =========================================================================
    struct AuxEntitySnapshot {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId pid{};
        std::string name;
        bool non_saveable_aux = false;
        std::optional<ecs::TransformComponent> transform;
        std::optional<ecs::CameraComponent> camera;
        std::optional<ecs::DirectionalLightComponent> dir_light;
        std::optional<ecs::PointLightComponent> point_light;
        std::optional<ecs::SpotLightComponent> spot_light;
        std::optional<ecs::AreaLightComponent> area_light;
        std::optional<ecs::EnvironmentComponent> environment;
        std::optional<ecs::MaterialComponent> material;
        std::optional<ecs::AtmosphereComponent> atmosphere;
        std::optional<ecs::VolumetricCloudComponent> clouds;
    };

    struct ClothSimBackup {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId pid{};
        physics::ClothSim sim{};
        uint64_t gpu_state_revision = 0u;
    };
    struct HairSimBackup {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId pid{};
        physics::HairSim sim{};
        uint64_t gpu_state_revision = 0u;
    };
    struct AnimEntityBackup {
        scene::EntityId pid{};
        std::string name;
        animation::AnimationSystem::EntityAnimSnapshot snap{};
    };
    struct ActiveAudioVoiceBackup {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId pid{};
        audio::VoiceHandle voice_handle = audio::kInvalidVoice;
        bool playing = false;
    };
    struct BodyForceBackup {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId pid{};
        physics::PhysicsWorld::PendingBodyForceSnapshot forces{};
    };

    struct RollbackCheckpoint {
        scene::SaveGameData save_data{};
        particles::ParticleSystemSnapshot particles_snap{};
        std::vector<ClothSimBackup> cloth_sims;
        std::vector<HairSimBackup> hair_sims;
        std::vector<AnimEntityBackup> anim_snapshots;
        std::vector<animation::AnimationSystem::SkinnedAssetSnapshot> anim_assets;
        std::vector<ActiveAudioVoiceBackup> active_audio_voices;
        std::vector<BodyForceBackup> body_forces;
        std::vector<AuxEntitySnapshot> aux_entities;

        bool has_scene = false;
        scene::SceneDocument scene_doc{};
        std::filesystem::path scene_path;
        std::filesystem::path scene_base_dir;
        std::vector<scene::EntityId> base_scene_entity_ids;
        Float3 scene_gravity{0.0f, -9.81f, 0.0f};
        Vec3 physics_gravity{0.0f, -9.81f, 0.0f};

        double sim_time = 0.0;
        uint64_t fixed_tick = 0u;
        double fixed_dt = 1.0 / 60.0;
        float time_scale = 1.0f;
        uint64_t render_frame = 0u;
        double clock_accumulator = 0.0;
        bool paused = false;
        uint64_t rng_seed = 0u;
        FixedStepInputBuffer input_buffer{};

        bool seq_loaded = false;
        scene::SequenceDocument seq_doc{};
        std::optional<scene::SaveSequenceState> seq_state;
        std::filesystem::path sequence_base_dir;

        bool has_streamer = false;
        std::vector<scene::StreamingSource> streamer_sources;
        std::vector<scene::StreamingVolume> streamer_dynamic_volumes;
        std::vector<scene::GridCoord> streamer_loaded_cells;
        scene::WorldPartitionManifest streamer_manifest{};
        std::filesystem::path streamer_base_dir;
        WorldStreamerConfig streamer_config{};
    };

    auto checkpoint_save_res = capture_save_data({});
    if (!checkpoint_save_res) {
        return std::unexpected(checkpoint_save_res.error());
    }

    RollbackCheckpoint ckpt{};
    ckpt.save_data = std::move(*checkpoint_save_res);
    if (config_.enable_particles) {
        ckpt.particles_snap = particles_.capture_snapshot(world_);
    }

    // Capture live AnimationSystem bindings, AnimGraphs, AnimLayers, IK, poses, and morphs.
    if (anim_) {
        auto raw_anim_snaps = anim_->capture_all_entity_snapshots();
        ckpt.anim_snapshots.reserve(raw_anim_snaps.size());
        for (auto& asn : raw_anim_snaps) {
            AnimEntityBackup ab{};
            if (world_.is_alive(asn.entity)) {
                if (const auto* pid = world_.get<ecs::PersistentIdComponent>(asn.entity); pid && pid->is_valid()) {
                    ab.pid = scene::EntityId{pid->hi, pid->lo};
                }
                if (const auto* nc = world_.get<ecs::NameComponent>(asn.entity)) {
                    ab.name = std::string(nc->view());
                }
            }
            ab.snap = std::move(asn);
            ckpt.anim_snapshots.push_back(std::move(ab));
        }
        if (!same_scene) {
            ckpt.anim_assets = anim_->capture_all_skinned_assets();
        }
    }

    // Capture live playing AudioSourceComponent voice handles (stops deferred until Atomic Commit).
    if (audio_) {
        world_.each<ecs::AudioSourceComponent>([&](ecs::Entity e, const ecs::AudioSourceComponent& au) {
            if (au.voice_handle != audio::kInvalidVoice) {
                scene::EntityId eid{};
                if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                    eid = scene::EntityId{pid->hi, pid->lo};
                }
                ckpt.active_audio_voices.push_back(ActiveAudioVoiceBackup{e, eid, au.voice_handle, au.playing});
            }
        });
    }

    // Capture any pending per-frame / per-step physics forces on active bodies.
    world_.each<ecs::RigidBodyDescComponent>([&](ecs::Entity e, const ecs::RigidBodyDescComponent& rb) {
        if (!physics_.is_valid_body(rb.body_handle)) {
            return;
        }
        const auto pf = physics_.capture_body_forces(rb.body_handle);
        if (pf.has_frame_force ||
            pf.step_force != Vec3::zero() || pf.step_torque != Vec3::zero() ||
            pf.frame_force != Vec3::zero() || pf.frame_torque != Vec3::zero()) {
            scene::EntityId eid{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                eid = scene::EntityId{pid->hi, pid->lo};
            }
            ckpt.body_forces.push_back(BodyForceBackup{e, eid, pf});
        }
    });

    // Deep-copy live ClothSim & HairSim instances (preserving custom mesh cloth, rest geometry, bone_pins).
    world_.each<ecs::ClothComponent>([&](ecs::Entity e, const ecs::ClothComponent& cl) {
        if (const physics::ClothSim* sim = physics::get_cloth_sim(cl); sim && sim->is_initialized()) {
            scene::EntityId eid{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                eid = scene::EntityId{pid->hi, pid->lo};
            }
            ckpt.cloth_sims.push_back(ClothSimBackup{e, eid, *sim, cl.gpu_state_revision});
        }
    });
    world_.each<ecs::HairComponent>([&](ecs::Entity e, const ecs::HairComponent& hr) {
        if (const physics::HairSim* sim = physics::get_hair_sim(hr); sim && sim->is_initialized()) {
            scene::EntityId eid{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                eid = scene::EntityId{pid->hi, pid->lo};
            }
            ckpt.hair_sims.push_back(HairSimBackup{e, eid, *sim, hr.gpu_state_revision});
        }
    });

    // Capture auxiliary & material entities keyed by handle + EntityId + NameComponent so
    // cameras, lights, materials, atmosphere, and clouds survive same-scene, streamer-swap,
    // and cross-scene (world_replaced) rollbacks identically.
    {
        std::unordered_set<uint64_t> seen_aux;
        auto capture_aux = [&](ecs::Entity e) {
            if (!world_.is_alive(e) || !seen_aux.insert(e.packed()).second) return;
            AuxEntitySnapshot s{};
            s.entity = e;
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                s.pid = scene::EntityId{pid->hi, pid->lo};
            }
            if (const auto* nc = world_.get<ecs::NameComponent>(e)) {
                s.name = std::string(nc->view());
            }
            if (const auto* c = world_.get<ecs::TransformComponent>(e)) s.transform = *c;
            if (const auto* c = world_.get<ecs::CameraComponent>(e)) s.camera = *c;
            if (const auto* c = world_.get<ecs::DirectionalLightComponent>(e)) s.dir_light = *c;
            if (const auto* c = world_.get<ecs::PointLightComponent>(e)) s.point_light = *c;
            if (const auto* c = world_.get<ecs::SpotLightComponent>(e)) s.spot_light = *c;
            if (const auto* c = world_.get<ecs::AreaLightComponent>(e)) s.area_light = *c;
            if (const auto* c = world_.get<ecs::EnvironmentComponent>(e)) s.environment = *c;
            if (const auto* c = world_.get<ecs::MaterialComponent>(e)) s.material = *c;
            if (const auto* c = world_.get<ecs::AtmosphereComponent>(e)) s.atmosphere = *c;
            if (const auto* c = world_.get<ecs::VolumetricCloudComponent>(e)) s.clouds = *c;
            s.non_saveable_aux = !s.pid.is_valid() &&
                (s.camera || s.dir_light || s.point_light || s.spot_light || s.area_light ||
                 s.environment || s.atmosphere || s.clouds);
            ckpt.aux_entities.push_back(std::move(s));
        };
        world_.each<ecs::CameraComponent>([&](ecs::Entity e, const ecs::CameraComponent&) { capture_aux(e); });
        world_.each<ecs::DirectionalLightComponent>([&](ecs::Entity e, const ecs::DirectionalLightComponent&) { capture_aux(e); });
        world_.each<ecs::PointLightComponent>([&](ecs::Entity e, const ecs::PointLightComponent&) { capture_aux(e); });
        world_.each<ecs::SpotLightComponent>([&](ecs::Entity e, const ecs::SpotLightComponent&) { capture_aux(e); });
        world_.each<ecs::AreaLightComponent>([&](ecs::Entity e, const ecs::AreaLightComponent&) { capture_aux(e); });
        world_.each<ecs::EnvironmentComponent>([&](ecs::Entity e, const ecs::EnvironmentComponent&) { capture_aux(e); });
        world_.each<ecs::AtmosphereComponent>([&](ecs::Entity e, const ecs::AtmosphereComponent&) { capture_aux(e); });
        world_.each<ecs::VolumetricCloudComponent>([&](ecs::Entity e, const ecs::VolumetricCloudComponent&) { capture_aux(e); });
        world_.each<ecs::MaterialComponent>([&](ecs::Entity e, const ecs::MaterialComponent&) { capture_aux(e); });
    }

    ckpt.has_scene = sim_.has_scene();
    ckpt.scene_doc = scene_doc_;
    ckpt.scene_path = scene_path_;
    ckpt.scene_base_dir = scene_base_dir_;
    ckpt.base_scene_entity_ids = base_scene_entity_ids_;
    ckpt.scene_gravity = scene_doc_.settings.gravity;
    ckpt.physics_gravity = physics_.gravity();

    ckpt.sim_time = clock_.sim_time();
    ckpt.fixed_tick = clock_.fixed_tick();
    ckpt.fixed_dt = clock_.fixed_dt();
    ckpt.time_scale = clock_.time_scale();
    ckpt.render_frame = clock_.render_frame();
    ckpt.clock_accumulator = clock_.accumulator();
    ckpt.paused = clock_.is_paused();
    ckpt.rng_seed = sim_.rng_seed();
    ckpt.input_buffer = input_buffer_;

    ckpt.seq_loaded = sequence_player_.is_loaded();
    if (ckpt.seq_loaded) {
        ckpt.seq_doc = sequence_player_.document();
        ckpt.seq_state = sequence_player_.capture_save_state();
    }
    ckpt.sequence_base_dir = sequence_base_dir_;

    if (sim_.world_streamer() && sim_.world_streamer()->is_initialized()) {
        ckpt.has_streamer = true;
        ckpt.streamer_sources = sim_.world_streamer()->sources();
        ckpt.streamer_dynamic_volumes = sim_.world_streamer()->dynamic_volumes();
        ckpt.streamer_loaded_cells = sim_.world_streamer()->loaded_cell_coords();
        ckpt.streamer_manifest = sim_.world_streamer()->manifest();
        ckpt.streamer_base_dir = sim_.world_streamer()->base_dir();
        ckpt.streamer_config = sim_.world_streamer()->config();
    }

    auto make_restore_hooks = [&]() -> scene::SaveRestoreHooks {
        scene::SaveRestoreHooks hooks{};
        hooks.on_entity_despawning = [&](ecs::Entity e) {
            if (anim_) {
                anim_->unbind_entity(e);
            }
            if (ai_) {
                ai_->unbind_agent(e);
            }
            if (scripts_) {
                scripts_->unbind_entity(world_, e);
            }
            if (auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                rb && physics_.is_valid_body(rb->body_handle)) {
                physics_.destroy_body(rb->body_handle);
                rb->body_handle = physics::kInvalidBody;
            }
            if (sim_.world_streamer() && sim_.world_streamer()->is_initialized()) {
                sim_.world_streamer()->notify_entity_destroyed(e);
            }
        };

        // Defer destructive subsystem unbinds (audio voice stops, AnimationSystem/AiSystem/ScriptSystem
        // orphan cleanup) to the infallible Atomic Commit point so any Phase 4/5 failure rolls back
        // with 0% loss of live audio voices, AnimGraphs/AnimLayers, AI bindings, or script instances!
        hooks.on_cleaning_stale_components = [&](ecs::Entity e, const scene::SaveEntitySnapshot& se) {
            if (!se.rigid_body || !se.collider) {
                if (auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                    rb && physics_.is_valid_body(rb->body_handle)) {
                    physics_.destroy_body(rb->body_handle);
                    rb->body_handle = physics::kInvalidBody;
                }
            }
        };

        hooks.apply_physics_body = [&](ecs::Entity e,
                                          const scene::SaveTransformState* tf_snap,
                                          const scene::SaveRigidBodyState& rbs) {
            auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
            if (!rb) return;
            const Vec3 pos = tf_snap
                ? Vec3(tf_snap->position)
                : (world_.get<ecs::TransformComponent>(e)
                       ? Vec3(world_.get<ecs::TransformComponent>(e)->position)
                       : Vec3::zero());
            const Quat rot = tf_snap
                ? tf_snap->rotation.normalized()
                : (world_.get<ecs::TransformComponent>(e)
                       ? world_.get<ecs::TransformComponent>(e)->rotation.normalized()
                       : Quat::identity());

            if (!physics_.is_valid_body(rb->body_handle)) {
                if (const auto* col = world_.get<ecs::ColliderDescComponent>(e)) {
                    physics::BodyDesc desc{};
                    desc.type = rb->type;
                    desc.collider = physics::ColliderShape::from_desc(*col);
                    desc.position = pos;
                    desc.rotation = rot;
                    desc.mass = rb->mass;
                    desc.restitution = rb->restitution;
                    desc.friction = rb->friction;
                    desc.linear_damping = rb->linear_damping;
                    desc.angular_damping = rb->angular_damping;
                    desc.linear_velocity = Vec3(rbs.linear_velocity);
                    desc.angular_velocity = Vec3(rbs.angular_velocity);
                    desc.collision_layer = col->collision_layer;
                    desc.collision_mask = col->collision_mask;
                    desc.is_trigger = col->is_trigger;
                    desc.enable_ccd = col->enable_ccd;
                    desc.entity = e;
                    rb->body_handle = physics_.create_body(desc);
                }
            }

            if (physics_.is_valid_body(rb->body_handle)) {
                physics_.restore_body_state(
                    rb->body_handle,
                    pos,
                    rot,
                    Vec3(rbs.linear_velocity),
                    Vec3(rbs.angular_velocity),
                    rbs.sleeping,
                    rbs.sleep_timer);
                rb->linear_velocity = physics_.body_linear_velocity(rb->body_handle).to_float3();
                rb->angular_velocity = physics_.body_angular_velocity(rb->body_handle).to_float3();
                if (auto* tf = world_.get<ecs::TransformComponent>(e)) {
                    tf->position = physics_.body_position(rb->body_handle).to_float3();
                    tf->rotation = physics_.body_rotation(rb->body_handle);
                    tf->dirty = true;
                }
            }
        };

        hooks.restore_animation_state = [&](ecs::Entity e, const scene::SaveSkinnedState& sk) -> Status {
            if (!anim_) return {};
            if (animation::AnimGraphInstance* ag = anim_->get_anim_graph(e)) {
                bool has_hdr = false;
                animation::AnimGraphRuntimeSnapshot snap = ag->capture_snapshot();
                for (const scene::SaveAnimLayerState& ls : sk.layers) {
                    if (ls.layer_index == 0x41470000u) {
                        has_hdr = true;
                        snap.current_state = ls.clip_index & 0xFFFFu;
                        snap.next_state = (ls.clip_index >> 16u) & 0xFFFFu;
                        snap.current_time_sec = ls.time_sec;
                        snap.current_phase = ls.blend_phase;
                        snap.next_time_sec = ls.param_1d;
                        snap.next_phase = ls.speed;
                        snap.transition_elapsed = ls.param_2d.x;
                        snap.transition_duration = ls.param_2d.y;
                        snap.in_transition = ls.playing;
                    } else if (ls.layer_index >= 0x41471000u && ls.layer_index < 0x41472000u) {
                        const size_t li = static_cast<size_t>(ls.layer_index - 0x41471000u);
                        if (li >= snap.layers.size()) {
                            return std::unexpected(make_error(
                                ErrorCode::ValidationError,
                                "Saved AnimGraph layer index out of range"));
                        }
                        snap.layers[li].time_sec = ls.time_sec;
                        snap.layers[li].phase = ls.blend_phase;
                        snap.layers[li].weight = ls.weight;
                    } else if (ls.layer_index >= 0x41472000u && ls.layer_index < 0x41473000u) {
                        const size_t pi = static_cast<size_t>(ls.layer_index - 0x41472000u);
                        if (pi >= snap.params.size()) {
                            return std::unexpected(make_error(
                                ErrorCode::ValidationError,
                                "Saved AnimGraph parameter index out of range"));
                        }
                        snap.params[pi].int_val = static_cast<int32_t>(ls.clip_index);
                        snap.params[pi].float_val = ls.param_1d;
                        snap.params[pi].bool_val = ls.playing;
                        snap.params[pi].trigger_pending = ls.looping;
                    }
                }
                if (has_hdr) {
                    ag->restore_snapshot(snap);
                }
                anim_->reset_pending_root_motion(e);
                if (!anim_->evaluate_anim_graph_pose(e, world_)) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Failed to evaluate AnimGraph pose during save restore"));
                }
                return {};
            }
            const size_t n_layers = anim_->layer_count(e);
            for (const scene::SaveAnimLayerState& ls : sk.layers) {
                if (ls.layer_index >= 0x41470000u) {
                    continue;
                }
                if (auto* lyr = anim_->get_layer(e, ls.layer_index)) {
                    lyr->clip_index = ls.clip_index;
                    lyr->time_sec = ls.time_sec;
                    lyr->speed = ls.speed;
                    lyr->weight = ls.weight;
                    lyr->playing = ls.playing;
                    lyr->looping = ls.looping;
                    lyr->param_1d = ls.param_1d;
                    lyr->param_2d = ls.param_2d;
                    if (lyr->source == animation::AnimLayerSource::BlendSpace1D) {
                        lyr->blend_space_1d.set_normalized_phase(ls.blend_phase);
                    } else if (lyr->source == animation::AnimLayerSource::BlendSpace2D) {
                        lyr->blend_space_2d.set_normalized_phase(ls.blend_phase);
                    }
                } else if (n_layers > 0u) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Saved animation layer index out of range during save restore"));
                }
            }
            anim_->reset_pending_root_motion(e);
            return {};
        };

        // Stopping pre-restore playing voices is deferred to Atomic Commit so a failed Phase 4/5
        // restore leaves live playing voices 100% intact.
        hooks.restore_audio_state = [](ecs::Entity, const scene::SaveAudioState&) -> Status {
            return {};
        };

        hooks.restore_script_state = [&](ecs::Entity e, const scene::SaveScriptState& sc) -> Status {
            if (!scripts_) {
                ecs::ScriptComponent comp{};
                comp.script_id = sc.script_id;
                comp.instance_handle = UINT32_MAX;
                comp.enabled = sc.enabled;
                world_.add_component(e, comp);
                return {};
            }
            scripting::ScriptSystem::ScriptInstanceSnapshot snap{};
            snap.script_id = sc.script_id;
            snap.script_uri = sc.script_uri;
            snap.is_native_module = sc.is_native_module;
            snap.enabled = sc.enabled;
            snap.vm_initialized = sc.vm_initialized;
            snap.vm_vars.reserve(sc.vm_vars.size());
            for (const auto& sv : sc.vm_vars) {
                snap.vm_vars.push_back(scripting::ScriptSystem::VmVarSnapshot{
                    sv.name_hash, sv.reg_idx, sv.value
                });
            }
            snap.vm_registers = sc.vm_registers;
            snap.native_state = sc.native_state;
            return scripts_->restore_entity_script_state(world_, e, snap);
        };

        hooks.restore_physics_manifolds = [&](std::span<const scene::SavePhysicsManifold> manifolds) -> Status {
            if (manifolds.empty()) {
                return {};
            }
            auto resolve_body_handle = [&](scene::EntityId eid) -> physics::BodyHandle {
                auto it = entity_map_.by_id.find(eid);
                if (it == entity_map_.by_id.end() || !world_.is_alive(it->second)) {
                    return physics::kInvalidBody;
                }
                if (const auto* rb = world_.get<ecs::RigidBodyDescComponent>(it->second);
                    rb && physics_.is_valid_body(rb->body_handle)) {
                    return rb->body_handle;
                }
                if (const auto* tc = world_.get<ecs::TerrainComponent>(it->second);
                    tc && physics_.is_valid_body(tc->physics_body_handle)) {
                    return tc->physics_body_handle;
                }
                return physics::kInvalidBody;
            };

            std::vector<physics::PhysicsWorld::WarmStartManifoldSnapshot> raw;
            raw.reserve(manifolds.size());
            for (const scene::SavePhysicsManifold& sm : manifolds) {
                const physics::BodyHandle ha = resolve_body_handle(sm.entity_a);
                const physics::BodyHandle hb = resolve_body_handle(sm.entity_b);
                if (ha == physics::kInvalidBody || hb == physics::kInvalidBody) {
                    continue;
                }
                physics::PhysicsWorld::WarmStartManifoldSnapshot rm{};
                rm.body_a = ha;
                rm.body_b = hb;
                rm.normal = Vec3(sm.normal);
                rm.t1 = Vec3(sm.t1);
                rm.t2 = Vec3(sm.t2);
                rm.point_count = std::min<uint32_t>(sm.point_count, 4u);
                for (uint32_t pi = 0; pi < rm.point_count; ++pi) {
                    rm.points[pi].position = Vec3(sm.points[pi].position);
                    rm.points[pi].feature_id = sm.points[pi].feature_id;
                    rm.points[pi].normal_impulse = sm.points[pi].normal_impulse;
                    rm.points[pi].tangent_impulse[0] = sm.points[pi].tangent_impulse_0;
                    rm.points[pi].tangent_impulse[1] = sm.points[pi].tangent_impulse_1;
                }
                raw.push_back(rm);
            }
            physics_.import_warm_start_cache(raw);
            return {};
        };

        hooks.restore_ai_state = [&](ecs::Entity e, const scene::SaveAiAgentState& ais) -> Status {
            if (!config_.enable_ai) return {};
            if (!ai_) {
                ai_ = std::make_unique<ai::AiSystem>();
            }
            plugin_manager_.attach_bt_registry(&ai_->leaf_registry());
            auto from_pid = [&](scene::EntityId pid) -> ecs::Entity {
                if (!pid.is_valid()) return ecs::Entity::null();
                auto it = entity_map_.by_id.find(pid);
                return (it != entity_map_.by_id.end() && world_.is_alive(it->second)) ? it->second : ecs::Entity::null();
            };
            return ai_->restore_agent_save_state(e, ais, from_pid);
        };

        hooks.restore_cloth_state = [&](ecs::Entity e, const scene::SaveClothState& cls) -> Status {
            auto* cl = world_.get<ecs::ClothComponent>(e);
            if (!cl || cls.positions.empty()) return {};
            const auto* tf = world_.get<ecs::TransformComponent>(e);
            const Mat4 wm = tf
                ? (tf->dirty ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale)) : tf->world_matrix)
                : Mat4::identity();
            physics::ClothSim& sim = physics::ensure_cloth_sim(*cl, wm);
            physics::ClothSimSnapshot snap{};
            snap.positions = cls.positions;
            snap.prev_positions = cls.prev_positions;
            snap.velocities = cls.velocities;
            snap.inv_masses = cls.inv_masses;
            snap.stretch_active = cls.stretch_active;
            snap.bend_active = cls.bend_active;
            snap.tri_torn = cls.tri_torn;
            snap.bone_pins.clear();
            snap.bone_pins.reserve(cls.bone_pins.size());
            for (const scene::SaveClothBonePin& bp : cls.bone_pins) {
                snap.bone_pins.push_back(physics::ClothBonePin{
                    bp.vertex_index, bp.bone_index, bp.local_offset
                });
            }
            snap.sim_time = cls.sim_time;
            snap.step_count = cls.step_count;
            snap.torn_edge_count = cls.torn_edge_count;
            snap.torn_triangle_count = cls.torn_triangle_count;
            if (!sim.restore_snapshot(snap)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "ClothSim::restore_snapshot failed due to mismatched particle or constraint counts"));
            }
            ++cl->gpu_state_revision;
            return {};
        };

        hooks.restore_hair_state = [&](ecs::Entity e, const scene::SaveHairState& hrs) -> Status {
            auto* hr = world_.get<ecs::HairComponent>(e);
            if (!hr || hrs.positions.empty()) return {};
            physics::BoneMatrixLookupFn bone_lookup;
            physics::BoneIndexLookupFn bone_index_lookup;
            if (anim_) {
                bone_lookup = [&](ecs::Entity sk, std::vector<Mat4>& out_m) {
                    return anim_->compute_entity_joint_world_matrices(sk, world_, out_m);
                };
                bone_index_lookup = [&](ecs::Entity sk, std::string_view jn) {
                    return anim_->find_entity_joint_index(sk, jn);
                };
            }
            const Mat4 scalp_wm = physics::resolve_hair_scalp_matrix(world_, e, *hr, bone_lookup, bone_index_lookup);
            physics::HairSim& sim = physics::ensure_hair_sim(*hr, scalp_wm);
            physics::HairSimSnapshot snap{};
            snap.positions = hrs.positions;
            snap.prev_positions = hrs.prev_positions;
            snap.prev_frame_positions = hrs.prev_frame_positions;
            snap.velocities = hrs.velocities;
            snap.sim_time = hrs.sim_time;
            snap.step_count = hrs.step_count;
            if (!sim.restore_snapshot(snap)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "HairSim::restore_snapshot failed due to mismatched strand point counts"));
            }
            ++hr->gpu_state_revision;
            return {};
        };

        return hooks;
    };

    auto wire_ai_callbacks = [&]() {
        sim_.wire_ai_and_audio_callbacks();
    };

    bool world_replaced = false;
    bool streamer_mutated = false;
    std::vector<ecs::Entity> recreated_base_entities;
    std::unique_ptr<scripting::ScriptSystem> stashed_scripts;

    auto rollback_to_checkpoint = [&]() {
        if (world_replaced) {
            if (ckpt.has_scene) {
                (void)load_scene_document_internal(
                    ckpt.scene_doc, ckpt.scene_base_dir, ckpt.scene_path,
                    SceneTransitionMode::ReplaceWorld, {});
            } else {
                unload_active_scene();
            }
            if (stashed_scripts) {
                if (scripts_) {
                    scripts_->clear();
                    scripts_.reset();
                }
                scripts_ = std::move(stashed_scripts);
                scripts_->destroy_all_instances();
                world_.each<ecs::ScriptComponent>([](ecs::Entity, ecs::ScriptComponent& sc) {
                    sc.instance_handle = UINT32_MAX;
                });
            }
            if (ckpt.has_streamer) {
                if (attach_world_partition(ckpt.streamer_manifest, ckpt.streamer_base_dir, ckpt.streamer_config)) {
                    const Vec3 src_pos = !ckpt.streamer_sources.empty()
                        ? ckpt.streamer_sources.front().position
                        : Vec3::zero();
                    (void)sim_.world_streamer()->restore_cell_states(src_pos, ckpt.streamer_loaded_cells, {});
                    sim_.world_streamer()->set_sources(ckpt.streamer_sources);
                    sim_.world_streamer()->set_dynamic_volumes(ckpt.streamer_dynamic_volumes);
                }
            }
        } else {
            auto erase_entity_bindings = [&](ecs::Entity dead) {
                auto is_dead = [dead](const scene::SceneResourceBinding& b) noexcept {
                    return b.entity == dead;
                };
                std::erase_if(entity_map_.skeleton_bindings, is_dead);
                std::erase_if(entity_map_.anim_graph_bindings, is_dead);
                std::erase_if(entity_map_.audio_bindings, is_dead);
                std::erase_if(entity_map_.script_bindings, is_dead);
                std::erase_if(entity_map_.material_graph_bindings, is_dead);
                std::erase_if(entity_map_.ai_agent_bindings, is_dead);
            };

            for (ecs::Entity e : recreated_base_entities) {
                if (!world_.is_alive(e)) continue;
                if (anim_) anim_->unbind_entity(e);
                if (ai_) ai_->unbind_agent(e);
                if (scripts_) scripts_->unbind_entity(world_, e);
                if (auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                    rb && physics_.is_valid_body(rb->body_handle)) {
                    physics_.destroy_body(rb->body_handle);
                    rb->body_handle = physics::kInvalidBody;
                }
                if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                    const scene::EntityId eid{pid->hi, pid->lo};
                    auto it = entity_map_.by_id.find(eid);
                    if (it != entity_map_.by_id.end() && it->second == e) {
                        entity_map_.by_id.erase(it);
                    }
                }
                if (const auto* nc = world_.get<ecs::NameComponent>(e)) {
                    auto nit = entity_map_.entities.find(std::string(nc->view()));
                    if (nit != entity_map_.entities.end() && nit->second == e) {
                        entity_map_.entities.erase(nit);
                    }
                }
                erase_entity_bindings(e);
                ecs::unlink_hierarchy(world_, e);
                world_.destroy_entity(e);
            }
            recreated_base_entities.clear();

            if (streamer_mutated && sim_.world_streamer() && sim_.world_streamer()->is_initialized()) {
                const Vec3 src_pos = !ckpt.streamer_sources.empty()
                    ? ckpt.streamer_sources.front().position
                    : Vec3::zero();
                (void)sim_.world_streamer()->restore_cell_states(src_pos, ckpt.streamer_loaded_cells, {});
                sim_.world_streamer()->set_sources(ckpt.streamer_sources);
                sim_.world_streamer()->set_dynamic_volumes(ckpt.streamer_dynamic_volumes);
            }
        }

        scene_doc_.settings.gravity = ckpt.scene_gravity;
        physics_.set_gravity(ckpt.physics_gravity);
        physics_.clear_contact_cache();
        (void)scene::restore_save_state(ckpt.save_data, world_, &entity_map_, make_restore_hooks());

        // Restore any pending per-frame / per-step physics forces on restored bodies.
        for (const BodyForceBackup& bf : ckpt.body_forces) {
            ecs::Entity target = ecs::Entity::null();
            if (!world_replaced && !streamer_mutated && bf.entity.is_valid() && world_.is_alive(bf.entity)) {
                target = bf.entity;
            } else if (bf.pid.is_valid()) {
                if (auto it = entity_map_.by_id.find(bf.pid);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    target = it->second;
                }
            }
            if (target.is_valid()) {
                if (const auto* rb = world_.get<ecs::RigidBodyDescComponent>(target);
                    rb && physics_.is_valid_body(rb->body_handle)) {
                    physics_.restore_body_forces(rb->body_handle, bf.forces);
                }
            }
        }

        // Restore exact pre-call ClothSim & HairSim deep copies and gpu_state_revision.
        for (const ClothSimBackup& cb : ckpt.cloth_sims) {
            ecs::Entity target = ecs::Entity::null();
            if (!world_replaced && !streamer_mutated && cb.entity.is_valid() && world_.is_alive(cb.entity)) {
                target = cb.entity;
            } else if (cb.pid.is_valid()) {
                if (auto it = entity_map_.by_id.find(cb.pid);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    target = it->second;
                }
            }
            if (target.is_valid()) {
                if (auto* cl = world_.get<ecs::ClothComponent>(target)) {
                    cl->cloth_sim = std::make_shared<physics::ClothSim>(cb.sim);
                    cl->gpu_state_revision = cb.gpu_state_revision;
                }
            }
        }
        for (const HairSimBackup& hb : ckpt.hair_sims) {
            ecs::Entity target = ecs::Entity::null();
            if (!world_replaced && !streamer_mutated && hb.entity.is_valid() && world_.is_alive(hb.entity)) {
                target = hb.entity;
            } else if (hb.pid.is_valid()) {
                if (auto it = entity_map_.by_id.find(hb.pid);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    target = it->second;
                }
            }
            if (target.is_valid()) {
                if (auto* hr = world_.get<ecs::HairComponent>(target)) {
                    hr->hair_sim = std::make_shared<physics::HairSim>(hb.sim);
                    hr->gpu_state_revision = hb.gpu_state_revision;
                }
            }
        }

        // Restore complete AnimationSystem bindings (AnimGraphs, AnimLayers, StateMachines, IK,
        // morph weights/overrides, and poses) for all animated entities.
        if (!ckpt.anim_snapshots.empty()) {
            if (!anim_) {
                anim_ = std::make_unique<animation::AnimationSystem>();
                if (renderer_.is_initialized()) {
                    (void)animation()->init(renderer_);
                }
            }
            for (const auto& aa : ckpt.anim_assets) {
                if (!anim_->get_skinned_asset(aa.asset_id)) {
                    (void)anim_->register_skinned_asset(aa.uri, aa.asset, &assets_);
                }
            }
            for (const AnimEntityBackup& ab : ckpt.anim_snapshots) {
                ecs::Entity target = ecs::Entity::null();
                if (!world_replaced && !streamer_mutated && ab.snap.entity.is_valid() &&
                    world_.is_alive(ab.snap.entity)) {
                    target = ab.snap.entity;
                } else if (ab.pid.is_valid()) {
                    if (auto it = entity_map_.by_id.find(ab.pid);
                        it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                        target = it->second;
                    }
                } else if (!ab.name.empty()) {
                    if (auto nit = entity_map_.entities.find(ab.name);
                        nit != entity_map_.entities.end() && world_.is_alive(nit->second)) {
                        target = nit->second;
                    }
                }
                if (target.is_valid() && world_.is_alive(target)) {
                    anim_->restore_entity_snapshot(target, ab.snap);
                }
            }
            if (world_replaced && renderer_.is_initialized()) {
                animation()->register_with_renderer(renderer_, &world_);
            }
        }

        // Preserve live playing AudioSourceComponent voice handles on same-scene rollback.
        if (!world_replaced && audio_) {
            for (const ActiveAudioVoiceBackup& av : ckpt.active_audio_voices) {
                if (!audio_->is_voice_active(av.voice_handle)) {
                    continue;
                }
                ecs::Entity target = ecs::Entity::null();
                if (!streamer_mutated && av.entity.is_valid() && world_.is_alive(av.entity)) {
                    target = av.entity;
                } else if (av.pid.is_valid()) {
                    if (auto it = entity_map_.by_id.find(av.pid);
                        it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                        target = it->second;
                    }
                }
                if (target.is_valid()) {
                    if (auto* au = world_.get<ecs::AudioSourceComponent>(target)) {
                        au->voice_handle = av.voice_handle;
                        au->playing = av.playing;
                    }
                }
            }
        }

        if (config_.enable_particles) {
            particles_.restore_snapshot(ckpt.particles_snap, world_);
        }

        // Resolve (and recreate if needed for !ckpt.has_scene / programmatic aux) auxiliary &
        // material entities by handle + EntityId + NameComponent.
        auto resolve_or_create_aux = [&](const AuxEntitySnapshot& s) -> ecs::Entity {
            if (!world_replaced && !streamer_mutated && s.entity.is_valid() && world_.is_alive(s.entity)) {
                return s.entity;
            }
            if (!world_replaced && s.entity.is_valid() && world_.is_alive(s.entity)) {
                bool same_identity = true;
                if (s.pid.is_valid()) {
                    const auto* pid = world_.get<ecs::PersistentIdComponent>(s.entity);
                    same_identity = (pid && pid->hi == s.pid.hi && pid->lo == s.pid.lo);
                } else if (!s.name.empty()) {
                    const auto* nc = world_.get<ecs::NameComponent>(s.entity);
                    same_identity = (nc && nc->view() == s.name);
                }
                if (same_identity) {
                    return s.entity;
                }
            }
            if (s.pid.is_valid()) {
                if (auto it = entity_map_.by_id.find(s.pid);
                    it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                    return it->second;
                }
            }
            if (!s.name.empty()) {
                if (s.camera) {
                    if (auto it = entity_map_.cameras.find(s.name);
                        it != entity_map_.cameras.end() && world_.is_alive(it->second)) {
                        return it->second;
                    }
                }
                if (s.dir_light || s.point_light || s.spot_light || s.area_light) {
                    if (auto it = entity_map_.lights.find(s.name);
                        it != entity_map_.lights.end() && world_.is_alive(it->second)) {
                        return it->second;
                    }
                }
                if (auto it = entity_map_.entities.find(s.name);
                    it != entity_map_.entities.end() && world_.is_alive(it->second)) {
                    return it->second;
                }
                ecs::Entity found = ecs::Entity::null();
                world_.each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
                    if (!found.is_valid() && nc.view() == s.name) {
                        found = e;
                    }
                });
                if (found.is_valid()) {
                    return found;
                }
            }
            if (s.environment && entity_map_.environment.is_valid() && world_.is_alive(entity_map_.environment)) {
                return entity_map_.environment;
            }
            if (s.non_saveable_aux) {
                const ecs::Entity created = world_.create_entity();
                if (!s.name.empty()) {
                    ecs::NameComponent nc{};
                    nc.set_name(s.name);
                    world_.add_component(created, nc);
                    if (s.camera) {
                        entity_map_.cameras[s.name] = created;
                    }
                    if (s.dir_light || s.point_light || s.spot_light || s.area_light) {
                        entity_map_.lights[s.name] = created;
                    }
                }
                if (s.environment) {
                    entity_map_.environment = created;
                }
                return created;
            }
            return ecs::Entity::null();
        };

        std::vector<ecs::Entity> resolved_aux_targets;
        resolved_aux_targets.reserve(ckpt.aux_entities.size());
        for (const AuxEntitySnapshot& s : ckpt.aux_entities) {
            resolved_aux_targets.push_back(resolve_or_create_aux(s));
        }

        // Restore/unload SequencePlayer BEFORE re-applying aux_entities component values so
        // camera-rail/camera-cut overrides and MainCam transforms are never clobbered!
        if (ckpt.seq_loaded && ckpt.seq_state) {
            sim_.wire_sequence_callbacks();
            (void)sequence_player_.restore_save_state(
                *ckpt.seq_state, ckpt.seq_doc, world_, entity_map_, false);
        } else if (sequence_player_.is_loaded()) {
            sequence_player_.unload(&world_);
        }
        sequence_base_dir_ = ckpt.sequence_base_dir;

        for (size_t ai_idx = 0u; ai_idx < ckpt.aux_entities.size(); ++ai_idx) {
            const ecs::Entity target = resolved_aux_targets[ai_idx];
            if (!target.is_valid() || !world_.is_alive(target)) continue;
            const AuxEntitySnapshot& s = ckpt.aux_entities[ai_idx];
            if (s.transform && (s.non_saveable_aux || !world_.has<ecs::RigidBodyDescComponent>(target))) {
                world_.add_component(target, *s.transform);
            }
            if (s.camera) world_.add_component(target, *s.camera);
            if (s.dir_light) world_.add_component(target, *s.dir_light);
            if (s.point_light) world_.add_component(target, *s.point_light);
            if (s.spot_light) world_.add_component(target, *s.spot_light);
            if (s.area_light) world_.add_component(target, *s.area_light);
            if (s.environment) world_.add_component(target, *s.environment);
            if (s.material) world_.add_component(target, *s.material);
            if (s.atmosphere) world_.add_component(target, *s.atmosphere);
            if (s.clouds) world_.add_component(target, *s.clouds);
        }

        clock_.restore_state(
            ckpt.sim_time,
            ckpt.fixed_tick,
            ckpt.fixed_dt,
            ckpt.time_scale,
            ckpt.render_frame,
            ckpt.clock_accumulator,
            ckpt.paused);
        sim_.set_rng_seed(ckpt.rng_seed);
        input_buffer_ = ckpt.input_buffer;

        ecs::propagate_transforms(world_);
        if (scripts_) {
            scripts_->cleanup_orphaned_instances(world_);
        }
        if (anim_) {
            anim_->reclaim_orphaned_entities(world_);
            if (ckpt.anim_snapshots.empty()) {
                anim_->refresh_ik_and_skin_matrices(world_);
            }
        }
        if (ai_) {
            ai_->reclaim_orphaned_entities(world_);
        }
        if (sim_.world_streamer() && sim_.world_streamer()->is_initialized()) {
            sim_.world_streamer()->prune_dead_entities();
        }
        sim_.reset_character_controllers_state();
        wire_ai_callbacks();
    };

    // =========================================================================
    // STAGE 3: Transactional Execution (Phases 1–5) + Atomic Commit / Rollback
    // =========================================================================

    // Phase 1: Scene transition or missing base-scene entity recreation.
    if (!same_scene) {
        if (scripts_) {
            stashed_scripts = std::move(scripts_);
        }
        world_replaced = true;
        if (auto lst = load_scene_document_internal(
                *target_scene_doc, target_scene.parent_path(), target_scene,
                SceneTransitionMode::ReplaceWorld, {}); !lst) {
            rollback_to_checkpoint();
            return std::unexpected(lst.error());
        }
    } else if (missing_base_entity && staged_base_scene) {
        std::unordered_set<scene::EntityId> want_saved_ids;
        want_saved_ids.reserve(save.entities.size());
        for (const scene::SaveEntitySnapshot& se : save.entities) {
            want_saved_ids.insert(se.id);
        }

        const auto& edoc = staged_base_scene->expanded_document();
        const auto& resolved = staged_base_scene->resolved_entities();
        bool rebound_any_skeleton = false;

        for (size_t i = 0; i < edoc.entities.size(); ++i) {
            const scene::SceneEntity& se = edoc.entities[i];
            if (!se.id.is_valid() || !want_saved_ids.contains(se.id)) {
                continue;
            }
            auto it = entity_map_.by_id.find(se.id);
            if (it != entity_map_.by_id.end() && world_.is_alive(it->second)) {
                continue;
            }
            const ecs::Entity recreated = world_.create_entity();
            recreated_base_entities.push_back(recreated);
            scene::StagedScene::apply_entity_components(se, resolved[i], world_, recreated, &entity_map_);
            entity_map_.by_id[se.id] = recreated;
            if (!se.name.empty()) {
                entity_map_.entities[se.name] = recreated;
            }
            if (config_.enable_animation && se.skeleton) {
                if (!anim_) {
                    anim_ = std::make_unique<animation::AnimationSystem>();
                    if (renderer_.is_initialized()) {
                        if (auto ast = animation()->init(renderer_); !ast) {
                            rollback_to_checkpoint();
                            return std::unexpected(ast.error());
                        }
                    }
                }
                const uint64_t sk_id = assets::AssetRegistry::compute_asset_id(se.skeleton->uri);
                if (!anim_->get_skinned_asset(sk_id)) {
                    const std::filesystem::path sk_path = resolve_uri_path(
                        se.skeleton->uri, scene_base_dir_, assets_.asset_database());
                    auto sk_res = animation::load_gltf_skinned(sk_path);
                    if (!sk_res) {
                        rollback_to_checkpoint();
                        return std::unexpected(sk_res.error());
                    }
                    const uint64_t reg_id = anim_->register_skinned_asset(
                        se.skeleton->uri, std::move(*sk_res), &assets_);
                    if (reg_id == 0u || !anim_->get_skinned_asset(sk_id)) {
                        rollback_to_checkpoint();
                        return std::unexpected(make_error(
                            ErrorCode::Internal,
                            "Failed to register skinned asset for recreated entity: " + se.skeleton->uri));
                    }
                }
                if (auto* mr = world_.get<ecs::MeshRendererComponent>(recreated)) {
                    mr->mesh_asset_id = sk_id;
                    if (const auto* md = assets_.get_mesh(sk_id)) {
                        mr->bounds_min = md->aabb_min;
                        mr->bounds_max = md->aabb_max;
                    }
                }
                anim_->bind_entity(recreated, sk_id);
                if (!anim_->get_state_machine(recreated)) {
                    rollback_to_checkpoint();
                    return std::unexpected(make_error(
                        ErrorCode::Internal,
                        "Failed to bind recreated entity to AnimationSystem: " + se.name));
                }
                if (!se.skeleton->anim_graph_uri.empty()) {
                    const std::filesystem::path ag_path = resolve_uri_path(
                        se.skeleton->anim_graph_uri, scene_base_dir_, assets_.asset_database());
                    auto ag_res = animation::load_stanim(ag_path);
                    if (!ag_res) {
                        rollback_to_checkpoint();
                        return std::unexpected(ag_res.error());
                    }
                    if (auto bgst = anim_->bind_anim_graph(recreated, *ag_res); !bgst) {
                        rollback_to_checkpoint();
                        return std::unexpected(bgst.error());
                    }
                }
                rebound_any_skeleton = true;
            }
            if (config_.enable_ai && se.ai_agent) {
                if (!ai_) {
                    ai_ = std::make_unique<ai::AiSystem>();
                }
                plugin_manager_.attach_bt_registry(&ai_->leaf_registry());
                if (!se.ai_agent->behavior_tree_uri.empty()) {
                    const uint64_t btid = assets::AssetRegistry::compute_asset_id(se.ai_agent->behavior_tree_uri);
                    if (!ai_->has_behavior_tree(btid)) {
                        const std::filesystem::path btp = resolve_uri_path(
                            se.ai_agent->behavior_tree_uri, scene_base_dir_, assets_.asset_database());
                        auto bt_res = ai_->load_behavior_tree(se.ai_agent->behavior_tree_uri, btp);
                        if (!bt_res) {
                            rollback_to_checkpoint();
                            return std::unexpected(bt_res.error());
                        }
                    }
                    if (auto bst = ai_->bind_agent(recreated, btid); !bst) {
                        rollback_to_checkpoint();
                        return std::unexpected(bst.error());
                    }
                }
            }
        }
        staged_base_scene->mark_committed();
        if (rebound_any_skeleton && anim_ && renderer_.is_initialized()) {
            animation()->register_with_renderer(renderer_, &world_);
        }
        physics_.sync_from_ecs(world_);
    }

    // Phase 2: Commit pre-staged WorldStreamer cell states.
    if (staged_cells.valid() && sim_.world_streamer() && sim_.world_streamer()->is_initialized()) {
        streamer_mutated = true;
        if (auto sst = sim_.world_streamer()->commit_staged_cell_states(std::move(staged_cells)); !sst) {
            rollback_to_checkpoint();
            return std::unexpected(sst.error());
        }
    }

    // Phase 3: Prepare physics gravity & clear warm-start cache before applying entity snapshots.
    //          (Pending frame forces, live audio voices, particle pools, and GPU renderer buffers
    //           are NOT cleared until Atomic Commit!)
    scene_doc_.settings.gravity = save.meta.gravity;
    physics_.set_gravity(Vec3(save.meta.gravity));
    physics_.clear_contact_cache();

    // Phase 4: Restore ECS entities & subsystem states keyed by persistent EntityId.
    auto restore_res = scene::restore_save_state(save, world_, &entity_map_, make_restore_hooks());
    if (!restore_res) {
        rollback_to_checkpoint();
        return std::unexpected(restore_res.error());
    }

    // Phase 5: Restore pre-validated Rank 24 cinematic sequence state (or clear active override).
    if (save.meta.active_sequence && staged_seq_doc) {
        sim_.wire_sequence_callbacks();
        if (auto rst = sequence_player_.restore_save_state(
                *save.meta.active_sequence, std::move(*staged_seq_doc), world_, entity_map_); !rst) {
            rollback_to_checkpoint();
            return std::unexpected(rst.error());
        }
        // Keep dynamic physics-driven entities aligned with their exact restored physics body poses
        // (matching step_frame order where sequence_player_.step runs before physics_.sync_to_ecs).
        world_.each<ecs::RigidBodyDescComponent>(
            [&](ecs::Entity e, const ecs::RigidBodyDescComponent& rb) {
                if (rb.type == ecs::BodyType::Dynamic && physics_.is_valid_body(rb.body_handle)) {
                    if (auto* tf = world_.get<ecs::TransformComponent>(e)) {
                        tf->position = physics_.body_position(rb.body_handle).to_float3();
                        tf->rotation = physics_.body_rotation(rb.body_handle);
                        tf->dirty = true;
                    }
                }
            });
        sequence_base_dir_ = std::move(next_seq_base_dir);
        ecs::propagate_transforms(world_);
    } else if (sequence_player_.is_loaded()) {
        sequence_player_.stop(world_);
        ecs::propagate_transforms(world_);
    }

    // =========================================================================
    // ATOMIC COMMIT (Infallible post-restore finalization — Phases 1–5 ALL OK!)
    // =========================================================================
    if (stashed_scripts) {
        stashed_scripts->clear();
        stashed_scripts.reset();
    }
    physics_.clear_pending_frame_forces();
    if (audio_) {
        if (!world_replaced) {
            for (const ActiveAudioVoiceBackup& av : ckpt.active_audio_voices) {
                if (av.voice_handle != audio::kInvalidVoice) {
                    audio_->stop_voice(av.voice_handle);
                }
            }
        }
        world_.each<ecs::AudioSourceComponent>(
            [](ecs::Entity, ecs::AudioSourceComponent& au) {
                au.voice_handle = audio::kInvalidVoice;
            });
    }
    if (scripts_) {
        scripts_->cleanup_orphaned_instances(world_);
    }
    if (sim_.world_streamer() && sim_.world_streamer()->is_initialized()) {
        sim_.world_streamer()->prune_dead_entities();
    }
    if (config_.enable_particles) {
        particles_.clear();
        if (renderer_.is_initialized()) {
            renderer_.reset_particles();
        }
        particles_.sync_from_ecs(world_);
    }
    if (renderer_.is_initialized()) {
        renderer_.reset_cloth_hair();
        renderer_.reset_atmosphere_history();
    }
    sim_.sync_world_cloth_meshes();
    if (anim_) {
        anim_->reclaim_orphaned_entities(world_);
        anim_->refresh_ik_and_skin_matrices(world_);
    }
    if (ai_) {
        ai_->perception().clear_pending_sounds();
        ai_->reclaim_orphaned_entities(world_);
        wire_ai_callbacks();
    }
    sim_.reset_character_controllers_state();

    clock_.restore_state(
        save.meta.sim_time,
        save.meta.fixed_tick,
        save.meta.fixed_dt,
        save.meta.time_scale,
        save.meta.render_frame,
        save.meta.clock_accumulator,
        save.meta.paused);
    sim_.set_rng_seed(save.meta.rng_seed);

    if (out_custom_bag) {
        *out_custom_bag = save.custom_bag;
    }
    return restore_res;
}

Result<scene::SaveRestoreResult> EngineRuntime::load_from_slot(
    const std::filesystem::path& path,
    scene::SaveCustomBag* out_custom_bag,
    const scene::SaveMigrationRegistry* migrators,
    std::optional<scene::SaveFormat> format_hint) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    auto loaded = scene::load_save_file(path, migrators, format_hint);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    return apply_save_data(*loaded, out_custom_bag);
}

Result<scene::SaveFallbackLoadResult> EngineRuntime::load_from_slot_with_fallback(
    const std::filesystem::path& path,
    scene::SaveCustomBag* out_custom_bag,
    const scene::SaveMigrationRegistry* migrators,
    std::optional<scene::SaveFormat> format_hint) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

    Error primary_err{};
    auto primary = scene::load_save_file(path, migrators, format_hint);
    if (primary) {
        auto applied = apply_save_data(*primary, out_custom_bag);
        if (applied) {
            return scene::SaveFallbackLoadResult{
                .data = std::move(*primary),
                .used_backup = false,
                .primary_error = {}
            };
        }
        primary_err = applied.error();
    } else {
        primary_err = primary.error();
        if (primary_err.code == ErrorCode::Unsupported) {
            return std::unexpected(primary_err);
        }
    }

    const std::filesystem::path bak_path = scene::save_backup_path(path);
    std::error_code ec;
    if (!std::filesystem::exists(bak_path, ec) || !std::filesystem::is_regular_file(bak_path, ec)) {
        return std::unexpected(primary_err);
    }

    auto backup = scene::load_save_file(bak_path, migrators, format_hint);
    if (!backup) {
        return std::unexpected(make_error(
            primary_err.code,
            "Primary save failed (" + primary_err.message +
                ") and backup '" + bak_path.string() + "' failed (" + backup.error().message + ")"));
    }

    auto applied_bak = apply_save_data(*backup, out_custom_bag);
    if (!applied_bak) {
        return std::unexpected(make_error(
            primary_err.code,
            "Primary save failed (" + primary_err.message +
                ") and backup '" + bak_path.string() + "' failed (" + applied_bak.error().message + ")"));
    }

    return scene::SaveFallbackLoadResult{
        .data = std::move(*backup),
        .used_backup = true,
        .primary_error = primary_err.message
    };
}

Status EngineRuntime::load_scene_document_internal(const scene::SceneDocument& doc,
                                                   const std::filesystem::path& base_dir,
                                                   const std::filesystem::path& source_path,
                                                   SceneTransitionMode mode,
                                                   const scene::ReconcileOptions& reconcile_opts) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

    auto& assets_ = sim_.assets();
    auto& world_ = sim_.world();
    auto& entity_map_ = sim_.entity_map();
    auto& scene_doc_ = sim_.scene_doc();

    // If no external AssetDatabase is bound, dry-scan the incoming scene's project root into
    // a candidate AssetDatabase so `asset://<uuid>` URIs resolve without mutating the active
    // scene's database if Phase 1 staging fails.
    const bool manage_owned_db = (assets_.asset_database() == nullptr || sim_.using_owned_asset_db());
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
            candidate_db->set_material_dependency_extractor([](const std::filesystem::path& mp) {
                return scene::extract_material_dependencies(mp);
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
    // asset rollback, and dry-stage ALL subsystem payloads (GPU materials + pure-CPU
    // skeletons, audio clips/streams, scripts/Blueprints, AI BTs) BEFORE touching active state.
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

    const bool do_reconcile = (mode == SceneTransitionMode::ReconcileInPlace) && sim_.has_scene();

    // Phase 2 (Commit): Swap or reconcile active world + commit pre-staged subsystems.
    if (do_reconcile) {
        struct ActiveAudioSnapshot {
            ecs::Entity entity = ecs::Entity::null();
            uint64_t clip_id = 0;
            bool streamed = false;
            audio::VoiceHandle voice_handle = audio::kInvalidVoice;
        };
        std::vector<ActiveAudioSnapshot> prev_audio_voices;
        if (auto* au = sim_.audio()) {
            (void)au;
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

        if (auto* au = sim_.audio()) {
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
                    au->stop_voice(snap.voice_handle);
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
            sim_.scene_path_mut() = source_path;
        }
        sim_.scene_base_dir_mut() = base_dir;
        sim_.base_scene_entity_ids().clear();
        sim_.base_scene_entity_ids().reserve(staged_scene_res->expanded_document().entities.size());
        for (const scene::SceneEntity& se : staged_scene_res->expanded_document().entities) {
            if (se.id.is_valid()) {
                sim_.base_scene_entity_ids().push_back(se.id);
            }
        }
        sim_.set_has_scene(true);
        sim_.set_active_scene_hash(compute_text_hash(scene::format_stscene(scene_doc_)));

        if (auto st = commit_staged_subsystems(*staged_subs_res, SceneTransitionMode::ReconcileInPlace); !st) {
            return st;
        }
    } else {
        ecs::World next_world;
        auto map_res = staged_scene_res->commit_instantiate(next_world);
        if (!map_res) {
            return std::unexpected(map_res.error());
        }

        unload_active_scene();

        world_ = std::move(next_world);
        entity_map_ = std::move(*map_res);
        scene_doc_ = staged_scene_res->document();
        sim_.scene_path_mut() = source_path;
        sim_.scene_base_dir_mut() = base_dir;
        sim_.base_scene_entity_ids().clear();
        sim_.base_scene_entity_ids().reserve(staged_scene_res->expanded_document().entities.size());
        for (const scene::SceneEntity& se : staged_scene_res->expanded_document().entities) {
            if (se.id.is_valid()) {
                sim_.base_scene_entity_ids().push_back(se.id);
            }
        }
        sim_.set_has_scene(true);
        sim_.set_active_scene_hash(compute_text_hash(scene::format_stscene(scene_doc_)));

        if (auto st = commit_staged_subsystems(*staged_subs_res, SceneTransitionMode::ReplaceWorld); !st) {
            unload_active_scene();
            return st;
        }
    }

    if (candidate_db) {
        sim_.owned_asset_db() = std::move(*candidate_db);
        assets_.set_asset_database(&sim_.owned_asset_db());
        sim_.set_using_owned_asset_db(true);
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

Status EngineRuntime::start_replay_recording(ReplayRecorder* recorder,
                                             uint32_t checkpoint_interval) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    return sim_.start_replay_recording(recorder, checkpoint_interval);
}

Status EngineRuntime::start_replay_playback(ReplayPlayer* player,
                                            std::optional<uint64_t> expected_scene_hash,
                                            std::optional<uint64_t> expected_seed) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    return sim_.start_replay_playback(player, expected_scene_hash, expected_seed);
}

Status EngineRuntime::verify_active_replay_complete(bool allow_empty_checkpoints) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    return sim_.verify_active_replay_complete(allow_empty_checkpoints);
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
                if (profiling_frame) core::Profiler::end_frame();
                return std::unexpected(st.error());
            }
        }

        // 2. Platform & Input polling
        if (!config_.defer_input_begin_frame) {
            sim_.input().begin_frame();
        }
        if (config_.enable_renderer && !config_.headless && window_.is_initialized()) {
            window_.poll_events(sim_.input());
        }
        if (hooks_.on_frame_input) {
            hooks_.on_frame_input(*this, raw_dt);
        }
        if (config_.quit_on_escape && sim_.input().is_pressed(platform::ActionId::Quit)) {
            quit_requested_ = true;
        }

        // 3. Delegate ALL fixed-step & variable simulation directly to canonical SimulationSession
        SimulationStepCallbacks scbs{};
        scbs.plugin_host_ptr = this;
        if (hooks_.on_fixed_update) {
            scbs.on_fixed_update = [this](float step_dt) {
                hooks_.on_fixed_update(*this, step_dt);
            };
        }
        if (hooks_.on_post_physics) {
            scbs.on_post_physics = [this](float fixed_dt) {
                hooks_.on_post_physics(*this, fixed_dt);
            };
        }
        if (hooks_.on_variable_update) {
            scbs.on_variable_update = [this](float rdt, float alpha) {
                hooks_.on_variable_update(*this, rdt, alpha);
            };
        }
        scbs.ui_width = std::max(1u, config_.width);
        scbs.ui_height = std::max(1u, config_.height);
        if (config_.enable_renderer && renderer_.is_initialized()) {
            if (!config_.headless && window_.is_initialized() && window_.width() > 0u && window_.height() > 0u) {
                scbs.ui_width = window_.width();
                scbs.ui_height = window_.height();
            } else {
                scbs.ui_width = renderer_.config().width;
                scbs.ui_height = renderer_.config().height;
            }
        }

        auto sim_res = sim_.step_frame_simulation(raw_dt, scbs);
        if (!sim_res) {
            if (profiling_frame) core::Profiler::end_frame();
            return std::unexpected(sim_res.error());
        }
        const SimulationStepStats sim_stats = *sim_res;

        // 4. GPU Render & UI overlay presentation
        if (config_.enable_renderer && renderer_.is_initialized()) {
            auto* ui_ctx = sim_.ui_context();
            const bool has_ui_draws = (ui_ctx && ui_renderer_ && ui_renderer_->is_initialized() &&
                                       !ui_ctx->draw_list().empty());
            if (has_ui_draws) {
                if (auto st = ui_renderer_->prepare_textures(ui_ctx->draw_list(), &sim_.assets()); !st) {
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
                    sim_stats.particle_ticks,
                    sim_.clock().fixed_dt_f32(),
                    Vec3(sim_.scene_doc().settings.gravity),
                    &sim_.particles());
            } else {
                renderer_.set_particle_step_params(
                    0u, sim_.clock().fixed_dt_f32(), Vec3(sim_.scene_doc().settings.gravity), nullptr);
            }

            if (config_.enable_cloth_hair) {
                sim_.sync_world_cloth_meshes();
                render::ClothHairStepParams ch_params{};
                ch_params.fixed_steps = sim_stats.cloth_hair_ticks;
                ch_params.fixed_dt = sim_.clock().fixed_dt_f32();
                ch_params.world_gravity = Vec3(sim_.scene_doc().settings.gravity);
                ch_params.physics_world = &sim_.physics();
                if (auto* anim = sim_.animation()) {
                    ch_params.bone_lookup = [this, anim](ecs::Entity sk, std::vector<Mat4>& out_m) {
                        return anim->compute_entity_joint_world_matrices(sk, sim_.world(), out_m);
                    };
                    ch_params.bone_index_lookup = [anim](ecs::Entity sk, std::string_view jn) {
                        return anim->find_entity_joint_index(sk, jn);
                    };
                }
                renderer_.set_cloth_hair_step_params(std::move(ch_params));
            }

            renderer_.set_shader_time(static_cast<float>(sim_.clock().sim_time()));
            auto rres = renderer_.render_world(sim_.world(), sim_.assets());
            if (config_.defer_input_begin_frame) {
                sim_.input().begin_frame();
            }
            if (!rres) {
                if (profiling_frame) core::Profiler::end_frame();
                return std::unexpected(rres.error());
            }
            stats = *rres;
        } else if (config_.defer_input_begin_frame) {
            sim_.input().begin_frame();
        }

        if (profiling_frame) {
            core::Profiler::record_counter("fixed_ticks", static_cast<double>(sim_stats.fixed_ticks_executed));
            if (config_.enable_particles) {
                core::Profiler::record_counter("particles_alive",
                                               static_cast<double>(sim_.particles().stats().particles_alive));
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

    const float fixed_dt = sim_.clock().fixed_dt_f32();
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
                sim_.clock().max_frame_dt());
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

Result<scene::CompiledMaterialGraph> EngineRuntime::compile_and_register_material_graph(
    const scene::MaterialGraph& graph,
    std::string_view debug_name) {
    scene::MaterialCompileOptions opts{};
    opts.bindless_textures = !renderer_.is_initialized() || renderer_.bindless_textures_active();
    opts.nextgen_outputs = true;

    auto compiled = scene::compile_material_graph(graph, opts);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }

    if (renderer_.is_initialized() && !renderer_.has_custom_material(compiled->graph_hash) &&
        !scene::find_glslc_executable().empty()) {
        auto spv = scene::compile_material_glsl_to_spv(compiled->glsl_fragment_source, debug_name);
        if (!spv) {
            return std::unexpected(spv.error());
        }
        if (auto st = renderer_.register_custom_material_spv(
                compiled->graph_hash, *spv, compiled->alpha_blend); !st) {
            return std::unexpected(st.error());
        }
    }
    return compiled;
}

void EngineRuntime::ui_overlay_callback(const render::OverlayRenderContext& ctx, void* user_data) {
    auto* self = static_cast<EngineRuntime*>(user_data);
    if (!self || !self->sim_.ui_context() || !self->ui_renderer_ || !self->ui_renderer_->is_initialized()) {
        return;
    }
    const auto& dl = self->sim_.ui_context()->draw_list();
    if (dl.empty()) {
        return;
    }
    const uint32_t slot = static_cast<uint32_t>(self->renderer_.frame_index() % ui::UiRenderer::kMaxFramesInFlight);
    (void)self->ui_renderer_->render(ctx, dl, slot);
}

void EngineRuntime::shutdown() noexcept {
    detach_world_partition();

    if (sim_.has_scene() && hooks_.on_scene_unloading) {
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

    // Destroy GPU-attached AnimationSystem buffers BEFORE tearing down Renderer / VkDevice!
    if (auto* gpu_anim = animation()) {
        gpu_anim->detach_renderer();
        gpu_anim->shutdown();
        sim_.anim_storage().reset();
    }
    if (renderer_.is_initialized()) {
        renderer_.clear_overlay_callbacks();
        renderer_.shutdown();
    }

    sim_.shutdown();

    if (window_.is_initialized()) {
        window_.shutdown();
    }

    pending_transition_ = PendingSceneTransition{};
    last_stats_ = render::FrameStats{};
    hooks_ = RuntimeHooks{};
    quit_requested_ = false;
    initialized_ = false;
}

Status EngineRuntime::load_sequence(const std::filesystem::path& seq_path,
                                    std::string source_uri) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    return sim_.load_sequence(seq_path, std::move(source_uri));
}

Status EngineRuntime::load_sequence_document(const scene::SequenceDocument& doc,
                                             std::string source_uri) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    return sim_.load_sequence_document(doc, std::move(source_uri));
}

Status EngineRuntime::play_sequence(bool restart_from_zero) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    return sim_.play_sequence(restart_from_zero);
}

Status EngineRuntime::seek_sequence(float time_sec, bool fire_cues) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    return sim_.seek_sequence(time_sec, fire_cues);
}

} // namespace stratum::runtime
