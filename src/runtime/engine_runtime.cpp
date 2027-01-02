#include "stratum/runtime/engine_runtime.hpp"

#include "stratum/animation/gltf_skin.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/audio/audio_stream.hpp"
#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/rhi/shader_cache.hpp"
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
    sim_.set_origin_rebase_observer([this](const WorldOriginRebaseEvent& ev) {
        if (renderer_.is_initialized()) {
            renderer_.notify_world_origin_rebased(ev);
            renderer_.set_world_origin(sim_.world_origin());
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
    std::unique_ptr<rhi::ShaderCache> scoped_shader_cache;
    rhi::ShaderCache* active_shader_cache = nullptr;
    if (config_.enable_pipeline_cache && !config_.pipeline_cache_dir.empty()) {
        rhi::ShaderCacheConfig scfg{};
        scfg.cache_dir = config_.pipeline_cache_dir / "shaders";
        scfg.enable_disk_persistence = true;
        scoped_shader_cache = std::make_unique<rhi::ShaderCache>(std::move(scfg));
        active_shader_cache = scoped_shader_cache.get();
    }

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
                if (spv_words.empty() &&
                    (scene::has_cached_material_spv(comp_res->glsl_fragment_source, active_shader_cache) || has_glslc)) {
                    auto cres = scene::compile_material_glsl_to_spv(
                        comp_res->glsl_fragment_source, mp.filename().string(), active_shader_cache);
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
        std::vector<uint64_t> keep_mat_ids;
        keep_mat_ids.reserve(staged.custom_materials.size());
        for (const auto& sm : staged.custom_materials) {
            if (!sm.spv_words.empty()) {
                keep_mat_ids.push_back(sm.material_id);
            }
        }
        renderer_.prune_custom_materials(keep_mat_ids);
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
                (void)sim_.ensure_animation_system();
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

        // 5. Register Rank 20 / Rank 9 custom MaterialGraph Vulkan pipelines via async prewarm queue
        std::unique_ptr<rhi::ShaderCache> scoped_fb_cache;
        rhi::ShaderCache* active_fb_cache = nullptr;
        if (config_.enable_pipeline_cache && !config_.pipeline_cache_dir.empty()) {
            rhi::ShaderCacheConfig scfg{};
            scfg.cache_dir = config_.pipeline_cache_dir / "shaders";
            scfg.enable_disk_persistence = true;
            scoped_fb_cache = std::make_unique<rhi::ShaderCache>(std::move(scfg));
            active_fb_cache = scoped_fb_cache.get();
        }
        bool submitted_any_async = false;
        for (StagedSubsystems::StagedMaterialGraph& sm : staged.custom_materials) {
            if (sm.spv_words.empty()) {
                continue;
            }
            std::string active_glsl = sm.compiled.glsl_fragment_source;
            if (!renderer_.bindless_textures_active()) {
                const std::string fb_glsl = scene::make_non_bindless_material_glsl(
                    sm.compiled.glsl_fragment_source);
                if (scene::has_cached_material_spv(fb_glsl, active_fb_cache) || !scene::find_glslc_executable().empty()) {
                    if (auto fb_spv = scene::compile_material_glsl_to_spv(fb_glsl, sm.uri, active_fb_cache)) {
                        sm.spv_words = std::move(*fb_spv);
                        active_glsl = fb_glsl;
                    }
                }
            }
            std::vector<render::CustomMaterialParamSlot> rslots;
            rslots.reserve(sm.compiled.parameter_slots.size());
            for (const scene::MaterialParameterSlot& ps : sm.compiled.parameter_slots) {
                rslots.push_back(render::CustomMaterialParamSlot{
                    ps.name, ps.slot_index, static_cast<uint8_t>(ps.type), ps.default_value
                });
            }
            if (config_.enable_async_pipeline_prewarm && renderer_.active_backend() == rhi::RhiBackendKind::Vulkan) {
                render::CustomMaterialSourceDesc src{};
                src.material_id = sm.material_id;
                src.material_graph_hash = sm.compiled.graph_hash;
                src.content_hash = fnv1a_64(active_glsl);
                src.alpha_blend = sm.compiled.alpha_blend;
                src.debug_name = sm.uri;
                src.parameter_slots = std::move(rslots);
                src.spv_words = std::move(sm.spv_words);
                auto sres = renderer_.submit_custom_material_async(std::move(src), rhi::PrewarmPriority::Normal);
                if (!sres) {
                    return std::unexpected(sres.error());
                }
                submitted_any_async = true;
            } else {
                if (auto st = renderer_.register_custom_material_spv(
                        sm.material_id, sm.spv_words, sm.compiled.alpha_blend, rslots); !st) {
                    return st;
                }
            }
        }
        if (submitted_any_async && config_.wait_prewarm_on_scene_load) {
            (void)renderer_.wait_for_prewarm(0u);
        }
    }

    return {};
}

Status EngineRuntime::init(const RuntimeConfig& config, RuntimeHooks hooks) {
    if (initialized_) {
        shutdown();
    }

    if (config.enable_renderer && (config.width == 0 || config.height == 0)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "EngineRuntime dimensions must be non-zero"));
    }

    config_ = config;
    hooks_ = std::move(hooks);
    sw_frames_stepped_ = 0ULL;
    sw_frame_dirty_ = true;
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
    scfg.rng_seed = config_.rng_seed;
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
        rcfg.require_validation = config_.require_validation;
        rcfg.enable_sync_validation = config_.enable_sync_validation;
        rcfg.enable_best_practices = config_.enable_best_practices;
        rcfg.enable_gpu_assisted = config_.enable_gpu_assisted;
        rcfg.allowed_validation_vuids = config_.allowed_validation_vuids;
        rcfg.device_selection = config_.device_selection;
        rcfg.enable_hdr_swapchain = config_.enable_hdr_swapchain;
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
        rcfg.upscaler_circuit_breaker_threshold = std::max(config_.upscaler_circuit_breaker_threshold, 1u);
        rcfg.enable_cloth_hair = config_.enable_cloth_hair;
        rcfg.enable_atmosphere = config_.enable_atmosphere;
        rcfg.enable_volumetric_clouds = config_.enable_volumetric_clouds;
        rcfg.enable_pbr_maps = config_.enable_pbr_maps;
        rcfg.pipeline_cache_dir = config_.pipeline_cache_dir;
        rcfg.enable_pipeline_cache = config_.enable_pipeline_cache;
        rcfg.enable_async_pipeline_prewarm = config_.enable_async_pipeline_prewarm;
        rcfg.hitch_threshold_ms = config_.hitch_threshold_ms;
        rcfg.streaming_upload_budget_bytes_per_frame = config_.streaming_upload_budget_bytes_per_frame;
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
    core::set_crash_breadcrumb(
        core::CrashBreadcrumbField::Backend,
        (config_.enable_renderer && renderer_.is_initialized())
            ? renderer_.active_backend_name()
            : std::string_view("none"));
    core::set_crash_breadcrumb(core::CrashBreadcrumbField::LastAction, "engine.init");

    if (have_initial_scene) {
        sim_.scene_doc() = initial_staged.document();
        sim_.scene_path_mut() = initial_staged.source_path();
        sim_.scene_base_dir_mut() = initial_staged.base_dir();
        core::set_crash_breadcrumb(
            core::CrashBreadcrumbField::ScenePath,
            !initial_staged.source_path().empty()
                ? initial_staged.source_path().string()
                : initial_staged.document().name);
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
    if (renderer_.is_initialized()) {
        renderer_.set_world_origin(sim_.world_origin());
    }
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
            (void)renderer_.evict_unused_meshes(sim_.assets());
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
            (void)renderer_.defer_evict_unused_textures(reg);
            (void)renderer_.defer_evict_unused_meshes(reg);
        }
    };
    auto on_residency_evict = [this](uint64_t asset_id, assets::AssetKind kind) {
        if (renderer_.is_initialized()) {
            renderer_.defer_evict_asset(asset_id, kind);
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
        manifest, base_dir, config, std::move(on_post_evict),
        std::move(on_cell_loaded_post), std::move(on_residency_evict));
}

void EngineRuntime::detach_world_partition() noexcept {
    sim_.detach_world_partition();
}

Result<scene::SaveGameData> EngineRuntime::capture_save_data(
    const scene::SaveCustomBag& custom_bag) const {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    return sim_.capture_save_data(custom_bag);
}

Result<scene::SaveWriteResult> EngineRuntime::save_to_slot(
    const std::filesystem::path& path,
    const scene::SaveCustomBag& custom_bag,
    scene::SaveFormat format,
    bool rotate_backup) const {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    return sim_.save_to_slot(path, custom_bag, format, rotate_backup);
}

Result<scene::SaveRestoreResult> EngineRuntime::apply_save_data(
    const scene::SaveGameData& save,
    scene::SaveCustomBag* out_custom_bag) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

    SaveRestoreHostHooks gpu_hooks{};
    gpu_hooks.stage_target_scene_subsystems =
        [this](const scene::SceneDocument& doc, const std::filesystem::path& base_dir)
            -> Result<StagedCpuSubsystems> {
            auto sub_res = stage_scene_subsystems(doc, base_dir, false);
            if (!sub_res) {
                return std::unexpected(sub_res.error());
            }
            return std::move(sub_res->cpu);
        };
    gpu_hooks.load_target_scene =
        [this](const scene::SceneDocument& doc,
               const std::filesystem::path& base_dir,
               const std::filesystem::path& source_path) -> Status {
            return load_scene_document_internal(
                doc, base_dir, source_path, SceneTransitionMode::ReplaceWorld, {});
        };
    gpu_hooks.unload_scene = [this]() {
        unload_active_scene();
    };
    gpu_hooks.attach_partition =
        [this](const scene::WorldPartitionManifest& manifest,
               const std::filesystem::path& base_dir,
               const WorldStreamerConfig& config) -> Status {
            return attach_world_partition(manifest, base_dir, config);
        };
    gpu_hooks.init_gpu_animation = [this]() -> Status {
        if (auto* gpu_anim = animation(); gpu_anim && renderer_.is_initialized()) {
            return gpu_anim->init(renderer_);
        }
        return {};
    };
    gpu_hooks.register_gpu_animation = [this]() {
        if (auto* gpu_anim = animation(); gpu_anim && renderer_.is_initialized()) {
            gpu_anim->register_with_renderer(renderer_, &sim_.world());
        }
    };
    gpu_hooks.reset_gpu_particles = [this]() {
        if (renderer_.is_initialized()) {
            renderer_.reset_particles();
        }
    };
    gpu_hooks.reset_gpu_cloth_and_atmosphere = [this]() {
        if (renderer_.is_initialized()) {
            renderer_.reset_cloth_hair();
            renderer_.reset_atmosphere_history();
        }
    };

    auto res = sim_.apply_save_data(save, out_custom_bag, &gpu_hooks);
    if (res && renderer_.is_initialized()) {
        renderer_.set_world_origin(sim_.world_origin());
        renderer_.set_cinematic_post_params(sim_.sequence_player().cinematic_post_params());
    }
    return res;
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

        std::unordered_set<uint64_t> merged_protected_ids;
        scene::ReconcileOptions effective_reconcile_opts = reconcile_opts;
        if (reconcile_opts.protected_entities) {
            merged_protected_ids.insert(
                reconcile_opts.protected_entities->begin(),
                reconcile_opts.protected_entities->end());
        }
        if (sim_.world_streamer() && sim_.world_streamer()->is_initialized()) {
            sim_.world_streamer()->collect_owned_entity_packed_ids(merged_protected_ids);
        }
        if (!merged_protected_ids.empty()) {
            effective_reconcile_opts.protected_entities = &merged_protected_ids;
        }

        if (auto st = staged_scene_res->commit_reconcile(
                scene_doc_, world_, entity_map_, effective_reconcile_opts); !st) {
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

    core::set_crash_breadcrumb(
        core::CrashBreadcrumbField::ScenePath,
        !sim_.scene_path().empty() ? sim_.scene_path().string() : sim_.scene_doc().name);
    core::set_crash_breadcrumb(core::CrashBreadcrumbField::LastAction, "scene.load");
    sw_frame_dirty_ = true;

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
    return step_frame_impl(raw_dt, std::nullopt);
}

Result<render::FrameStats> EngineRuntime::step_frame_with_budget(float raw_dt, uint32_t max_ticks) {
    return step_frame_impl(raw_dt, max_ticks);
}

Result<render::FrameStats> EngineRuntime::step_frame_impl(float raw_dt, std::optional<uint32_t> max_ticks) {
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
        scbs.max_fixed_ticks = max_ticks;
        if (hooks_.on_before_fixed_tick) {
            scbs.on_before_fixed_tick = [this](uint64_t tick, float fixed_dt) {
                hooks_.on_before_fixed_tick(*this, tick, fixed_dt);
            };
        }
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
        if (hooks_.on_after_fixed_tick) {
            scbs.on_after_fixed_tick = [this](uint64_t tick) -> Status {
                return hooks_.on_after_fixed_tick(*this, tick);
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
            if (config_.defer_input_begin_frame) {
                sim_.input().begin_frame();
            }
            if (profiling_frame) core::Profiler::end_frame();
            return std::unexpected(sim_res.error());
        }
        const SimulationStepStats sim_stats = *sim_res;
        core::set_crash_breadcrumb_tick(sim_.clock().fixed_tick());
        core::set_crash_breadcrumb_frame(
            renderer_.is_initialized() ? renderer_.frame_index() : sim_.clock().render_frame());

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
            renderer_.set_cinematic_post_params(sim_.sequence_player().cinematic_post_params());

            const bool sw_backend = (renderer_.active_backend() == rhi::RhiBackendKind::Software);
            const uint32_t sw_interval = std::max(1u, config_.software_render_interval);
            const bool should_render_now =
                !sw_backend || (sw_interval <= 1u) ||
                ((sw_frames_stepped_ % static_cast<uint64_t>(sw_interval)) == 0ULL);
            if (sw_backend) {
                sw_frame_dirty_ = true;
            }

            if (should_render_now) {
                std::vector<rhi::RhiUiVertex> alt_ui_verts;
                std::vector<rhi::RhiUiDrawCmd> alt_ui_cmds;
                rhi::RhiUiOverlayData alt_ui_data{};
                const bool use_alt_gpu_ui =
                    (renderer_.active_backend() == rhi::RhiBackendKind::OpenGL ||
                     renderer_.active_backend() == rhi::RhiBackendKind::Software) &&
                    ui_ctx && !ui_ctx->draw_list().empty();
                if (use_alt_gpu_ui) {
                    const auto& dl = ui_ctx->draw_list();
                    alt_ui_verts.reserve(dl.vertices().size());
                    for (const ui::UiVertex& v : dl.vertices()) {
                        alt_ui_verts.push_back(rhi::RhiUiVertex{
                            {v.pos[0], v.pos[1]}, {v.uv[0], v.uv[1]}, v.color, v.flags
                        });
                    }
                    alt_ui_cmds.reserve(dl.commands().size());
                    for (const ui::UiDrawCmd& c : dl.commands()) {
                        alt_ui_cmds.push_back(rhi::RhiUiDrawCmd{
                            c.index_offset, c.index_count,
                            c.clip_rect.x, c.clip_rect.y, c.clip_rect.w, c.clip_rect.h,
                            c.texture_id, c.is_sdf
                        });
                    }
                    alt_ui_data.vertices = alt_ui_verts;
                    alt_ui_data.indices = dl.indices();
                    alt_ui_data.commands = alt_ui_cmds;
                    alt_ui_data.sdf_atlas_r8 = ui_ctx->font().sdf_r8();
                    alt_ui_data.sdf_width = ui_ctx->font().width();
                    alt_ui_data.sdf_height = ui_ctx->font().height();
                    renderer_.set_alt_ui_overlay(&alt_ui_data);
                } else {
                    renderer_.set_alt_ui_overlay(nullptr);
                }

                renderer_.set_job_system(sim_.job_system());
                renderer_.set_foliage_bend_stamps(sim_.environment_interaction().foliage_bends());
                auto rres = renderer_.render_world(sim_.world(), sim_.assets());
                renderer_.set_alt_ui_overlay(nullptr);
                if (config_.defer_input_begin_frame) {
                    sim_.input().begin_frame();
                }
                if (!rres) {
                    if (profiling_frame) core::Profiler::end_frame();
                    return std::unexpected(rres.error());
                }
                stats = *rres;
                if (sw_backend) {
                    sw_frame_dirty_ = false;
                }
                core::set_crash_breadcrumb_frame(renderer_.frame_index());
                renderer_.sync_residency_gpu_usage(sim_.assets());
                if (sim_.assets().residency_budget().has_any_budget()) {
                    std::unordered_set<uint64_t> keep_meshes;
                    std::unordered_set<uint64_t> keep_textures;
                    scene::collect_world_asset_refs(sim_.world(), keep_meshes, keep_textures);
                    const uint64_t res_frame = std::max(
                        renderer_.frame_index(), sim_.assets().residency_manager().current_frame());
                    (void)sim_.assets().enforce_residency_budget(
                        res_frame,
                        keep_meshes,
                        keep_textures,
                        [this](uint64_t asset_id, assets::AssetKind kind) {
                            if (renderer_.is_initialized()) {
                                renderer_.defer_evict_asset(asset_id, kind);
                            }
                        });
                }
            } else {
                if (config_.defer_input_begin_frame) {
                    sim_.input().begin_frame();
                }
                stats = last_stats_;
            }
            if (sw_backend) {
                ++sw_frames_stepped_;
            }
        } else {
            if (config_.defer_input_begin_frame) {
                sim_.input().begin_frame();
            }
            if (sim_.assets().residency_budget().has_any_budget()) {
                std::unordered_set<uint64_t> keep_meshes;
                std::unordered_set<uint64_t> keep_textures;
                scene::collect_world_asset_refs(sim_.world(), keep_meshes, keep_textures);
                const uint64_t res_frame = std::max(
                    sim_.clock().render_frame(), sim_.assets().residency_manager().current_frame());
                (void)sim_.assets().enforce_residency_budget(res_frame, keep_meshes, keep_textures);
            }
        }

        if (profiling_frame) {
            core::Profiler::record_counter("fixed_ticks", static_cast<double>(sim_stats.fixed_ticks_executed));
            if (config_.enable_particles) {
                core::Profiler::record_counter("particles_alive",
                                               static_cast<double>(sim_.particles().stats().particles_alive));
            }
            const assets::ResidencyStats rstats = sim_.assets().residency_stats();
            core::Profiler::record_counter("residency_cpu_mb",
                                           static_cast<double>(rstats.cpu_used_bytes) / (1024.0 * 1024.0));
            core::Profiler::record_counter("residency_gpu_mb",
                                           static_cast<double>(rstats.gpu_used_bytes) / (1024.0 * 1024.0));
            core::Profiler::record_counter("residency_evictions",
                                           static_cast<double>(rstats.evictions_total));
            core::Profiler::record_counter("residency_thrash_warnings",
                                           static_cast<double>(rstats.thrash_warnings));
            if (const WorldStreamer* ws = sim_.world_streamer(); ws && ws->is_initialized()) {
                const WorldStreamerStats wss = ws->stats();
                core::Profiler::record_counter("streaming_loaded_cells", static_cast<double>(wss.loaded_cells));
                core::Profiler::record_counter("streaming_loading_cells", static_cast<double>(wss.loading_cells));
                core::Profiler::record_counter("streaming_hlod_cells", static_cast<double>(wss.hlod_cells));
                core::Profiler::record_counter("streaming_in_flight_jobs", static_cast<double>(ws->pending_job_count()));
                core::Profiler::record_counter("streaming_cancellations", static_cast<double>(wss.total_loads_cancelled));
                core::Profiler::record_counter("streaming_corrupt_recoveries", static_cast<double>(wss.total_corrupt_recoveries));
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
        if (sim_.clock().target_tick_reached()) {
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

Status EngineRuntime::ensure_sw_rendered() {
    if (renderer_.is_initialized() &&
        renderer_.active_backend() == rhi::RhiBackendKind::Software &&
        sw_frame_dirty_) {
        renderer_.set_shader_time(static_cast<float>(sim_.clock().sim_time()));
        renderer_.set_cinematic_post_params(sim_.sequence_player().cinematic_post_params());
        std::vector<rhi::RhiUiVertex> alt_ui_verts;
        std::vector<rhi::RhiUiDrawCmd> alt_ui_cmds;
        rhi::RhiUiOverlayData alt_ui_data{};
        auto* ui_ctx = sim_.ui_context();
        if (ui_ctx && !ui_ctx->draw_list().empty()) {
            const auto& dl = ui_ctx->draw_list();
            alt_ui_verts.reserve(dl.vertices().size());
            for (const ui::UiVertex& v : dl.vertices()) {
                alt_ui_verts.push_back(rhi::RhiUiVertex{{v.pos[0], v.pos[1]}, {v.uv[0], v.uv[1]}, v.color, v.flags});
            }
            alt_ui_cmds.reserve(dl.commands().size());
            for (const ui::UiDrawCmd& c : dl.commands()) {
                alt_ui_cmds.push_back(rhi::RhiUiDrawCmd{
                    c.index_offset, c.index_count,
                    c.clip_rect.x, c.clip_rect.y, c.clip_rect.w, c.clip_rect.h,
                    c.texture_id, c.is_sdf
                });
            }
            alt_ui_data.vertices = alt_ui_verts;
            alt_ui_data.indices = dl.indices();
            alt_ui_data.commands = alt_ui_cmds;
            alt_ui_data.sdf_atlas_r8 = ui_ctx->font().sdf_r8();
            alt_ui_data.sdf_width = ui_ctx->font().width();
            alt_ui_data.sdf_height = ui_ctx->font().height();
            renderer_.set_alt_ui_overlay(&alt_ui_data);
        } else {
            renderer_.set_alt_ui_overlay(nullptr);
        }
        renderer_.set_job_system(sim_.job_system());
        renderer_.set_foliage_bend_stamps(sim_.environment_interaction().foliage_bends());
        auto rres = renderer_.render_world(sim_.world(), sim_.assets());
        renderer_.set_alt_ui_overlay(nullptr);
        if (!rres) {
            return std::unexpected(rres.error());
        }
        last_stats_ = *rres;
        sw_frame_dirty_ = false;
    }
    return {};
}

Status EngineRuntime::flush_and_readback_stats(render::FrameStats& out_stats) {
    if (!renderer_.is_initialized()) {
        out_stats = last_stats_;
        return {};
    }
    if (auto st = ensure_sw_rendered(); !st) {
        return st;
    }
    return renderer_.flush_and_readback_stats(out_stats);
}

Status EngineRuntime::readback_rgba8(std::vector<uint8_t>& out_rgba8,
                                     uint32_t& out_width,
                                     uint32_t& out_height) {
    if (!renderer_.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Renderer is not initialized for readback_rgba8"));
    }
    if (auto st = ensure_sw_rendered(); !st) {
        return st;
    }
    return renderer_.readback_ldr_rgba8(out_rgba8, out_width, out_height);
}

Status EngineRuntime::dump_ppm(const std::filesystem::path& out_path) {
    if (!renderer_.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Renderer is not initialized for dump_ppm"));
    }
    if (auto st = ensure_sw_rendered(); !st) {
        return st;
    }
    return renderer_.dump_ppm(out_path);
}

Status EngineRuntime::dump_png(const std::filesystem::path& out_path) {
    if (!renderer_.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Renderer is not initialized for dump_png"));
    }
    if (auto st = ensure_sw_rendered(); !st) {
        return st;
    }
    std::vector<uint8_t> rgba8;
    uint32_t w = 0u;
    uint32_t h = 0u;
    if (auto st = renderer_.readback_ldr_rgba8(rgba8, w, h); !st) {
        return st;
    }
    assets::TextureData tex{};
    tex.width = w;
    tex.height = h;
    tex.mip_levels = 1u;
    tex.srgb = true;
    tex.format = assets::TextureFormat::RGBA8;
    tex.rgba8 = std::move(rgba8);
    return assets::save_png(out_path, tex);
}

std::string_view EngineRuntime::active_backend_name() const noexcept {
    if (!renderer_.is_initialized()) {
        return "none";
    }
    return renderer_.active_backend_name();
}

rhi::HardwareFeatureReport EngineRuntime::hardware_feature_report() const {
    if (!renderer_.is_initialized()) {
        return rhi::make_non_vulkan_feature_report("none", "Renderer is disabled");
    }
    return renderer_.hardware_feature_report();
}

void EngineRuntime::request_frame_debug_capture(const core::FrameDebugCaptureOptions& opts) {
    if (renderer_.is_initialized()) {
        renderer_.request_frame_debug_capture(opts);
    }
}

core::MemoryDebugSnapshot EngineRuntime::capture_memory_snapshot(std::string_view label) const {
    if (renderer_.is_initialized()) {
        return renderer_.capture_memory_snapshot(&sim_.assets(), label);
    }
    core::MemoryDebugSnapshot snap = core::capture_cpu_memory_snapshot(label, sim_.clock().render_frame());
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

    if (renderer_.is_initialized()) {
        renderer_.request_frame_debug_capture(opts);
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto step_res = step_frame(raw_dt);
    const auto t1 = std::chrono::steady_clock::now();
    if (!step_res) {
        return std::unexpected(step_res.error());
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    core::FrameDebugCapture cap{};
    if (renderer_.is_initialized()) {
        if (renderer_.has_captured_frame_debug()) {
            if (auto fst = renderer_.finalize_frame_debug_capture(cap, &sim_.assets()); !fst) {
                return std::unexpected(fst.error());
            }
        } else {
            // Software render interval skipped rendering on this tick -> force render + capture
            renderer_.request_frame_debug_capture(opts);
            auto rres = renderer_.render_world(sim_.world(), sim_.assets());
            if (!rres) {
                return std::unexpected(rres.error());
            }
            if (auto fst = renderer_.finalize_frame_debug_capture(cap, &sim_.assets()); !fst) {
                return std::unexpected(fst.error());
            }
        }
    } else {
        cap.frame_index = sim_.clock().render_frame();
        cap.backend = "none";
        cap.width = config_.width;
        cap.height = config_.height;
        cap.render_width = config_.width;
        cap.render_height = config_.height;
        if (opts.include_memory_snapshot) {
            cap.memory = capture_memory_snapshot("frame_capture");
        }
    }

    cap.fixed_tick = sim_.clock().fixed_tick();
    if (wall_ms > cap.cpu_frame_ms) {
        cap.cpu_frame_ms = wall_ms;
    }

    if (opts.include_cpu_flame_graph) {
        const core::ProfilerRawFrame raw = core::Profiler::snapshot_raw_frame(0u);
        cap.cpu_flame_roots = core::build_cpu_flame_graph(raw.cpu_events, raw.thread_names, raw.start_ns);
    }

    return cap;
}

EngineRuntime::MaterialLiveCompileResult EngineRuntime::compile_and_register_material_graph_detailed(
    const scene::MaterialGraph& graph,
    const scene::MaterialCompileOptions& in_opts,
    std::string_view debug_name,
    bool fallback_on_error,
    uint64_t fallback_material_id) {
    MaterialLiveCompileResult out{};
    scene::MaterialCompileOptions opts = in_opts;
    opts.bindless_textures = !renderer_.is_initialized() || renderer_.bindless_textures_active();

    auto compiled = scene::compile_material_graph(graph, opts);
    if (!compiled) {
        out.ok = false;
        out.error = compiled.error();
        out.diagnostics.push_back(scene::MaterialCompileDiagnostic{
            0u, "", 0u, scene::MaterialDiagnosticSeverity::Error, compiled.error().message
        });
        if (fallback_on_error && renderer_.is_initialized()) {
            const uint64_t fb_id = (fallback_material_id != 0u)
                ? fallback_material_id
                : (scene::compute_material_graph_hash(graph) | 1ULL);
            if (auto fb_st = renderer_.register_custom_material_fallback(fb_id, graph.alpha_mode == 2u); fb_st) {
                out.used_fallback = true;
                out.material_id = fb_id;
                if (auto cpx = renderer_.custom_material_complexity(fb_id)) {
                    out.complexity = *cpx;
                }
            }
        }
        return out;
    }

    out.compiled = std::move(*compiled);
    out.material_id = out.compiled.graph_hash;

    const bool can_compile_spv =
        scene::has_cached_material_spv(out.compiled.glsl_fragment_source) ||
        !scene::find_glslc_executable().empty();

    if (can_compile_spv) {
        bool cache_hit = false;
        auto spv = scene::compile_material_glsl_to_spv_with_diagnostics(
            out.compiled.glsl_fragment_source,
            out.compiled.line_map,
            out.diagnostics,
            &out.raw_compiler_output,
            debug_name,
            nullptr,
            &cache_hit);
        out.cache_hit = cache_hit;
        if (!spv) {
            out.ok = false;
            out.error = spv.error();
            if (fallback_on_error && renderer_.is_initialized()) {
                const uint64_t fb_id = (fallback_material_id != 0u) ? fallback_material_id : out.material_id;
                if (auto fb_st = renderer_.register_custom_material_fallback(fb_id, out.compiled.alpha_blend); fb_st) {
                    out.used_fallback = true;
                    out.material_id = fb_id;
                    if (auto cpx = renderer_.custom_material_complexity(fb_id)) {
                        out.complexity = *cpx;
                    }
                }
            }
            return out;
        }
        out.spv_words = std::move(*spv);
        if (auto cpx = rhi::analyze_spirv_complexity(out.spv_words); cpx) {
            out.complexity = *cpx;
        }

        if (renderer_.is_initialized()) {
            std::vector<render::CustomMaterialParamSlot> rslots;
            rslots.reserve(out.compiled.parameter_slots.size());
            for (const scene::MaterialParameterSlot& ps : out.compiled.parameter_slots) {
                rslots.push_back(render::CustomMaterialParamSlot{
                    ps.name, ps.slot_index, static_cast<uint8_t>(ps.type), ps.default_value
                });
            }
            if (auto st = renderer_.register_custom_material_spv(
                    out.material_id, out.spv_words, out.compiled.alpha_blend, rslots); !st) {
                out.ok = false;
                out.error = st.error();
                out.diagnostics.push_back(scene::MaterialCompileDiagnostic{
                    0u, "", 0u, scene::MaterialDiagnosticSeverity::Error, st.error().message
                });
                if (fallback_on_error) {
                    const uint64_t fb_id = (fallback_material_id != 0u) ? fallback_material_id : out.material_id;
                    if (auto fb_st = renderer_.register_custom_material_fallback(fb_id, out.compiled.alpha_blend); fb_st) {
                        out.used_fallback = true;
                        out.material_id = fb_id;
                    }
                }
                return out;
            }
        }
    }

    out.ok = true;
    return out;
}

Result<scene::CompiledMaterialGraph> EngineRuntime::compile_and_register_material_graph(
    const scene::MaterialGraph& graph,
    std::string_view debug_name) {
    scene::MaterialCompileOptions opts{};
    opts.bindless_textures = !renderer_.is_initialized() || renderer_.bindless_textures_active();
    opts.nextgen_outputs = true;

    MaterialLiveCompileResult res = compile_and_register_material_graph_detailed(
        graph, opts, debug_name, false, 0u);
    if (!res.ok) {
        return std::unexpected(res.error);
    }
    return std::move(res.compiled);
}

Result<uint64_t> EngineRuntime::compile_and_register_material_graph_async(
    const scene::MaterialGraph& graph,
    const scene::MaterialCompileOptions& in_opts,
    std::string_view debug_name,
    uint64_t override_material_id,
    rhi::PrewarmPriority priority) {
    scene::MaterialCompileOptions opts = in_opts;
    opts.bindless_textures = !renderer_.is_initialized() || renderer_.bindless_textures_active();

    auto compiled = scene::compile_material_graph(graph, opts);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }

    const uint64_t mat_id = (override_material_id != 0ULL) ? override_material_id : compiled->graph_hash;
    if (!renderer_.is_initialized() || renderer_.active_backend() != rhi::RhiBackendKind::Vulkan) {
        return mat_id;
    }

    std::vector<render::CustomMaterialParamSlot> rslots;
    rslots.reserve(compiled->parameter_slots.size());
    for (const scene::MaterialParameterSlot& ps : compiled->parameter_slots) {
        rslots.push_back(render::CustomMaterialParamSlot{
            ps.name, ps.slot_index, static_cast<uint8_t>(ps.type), ps.default_value
        });
    }

    std::string glsl_src = std::move(compiled->glsl_fragment_source);
    const uint64_t content_hash = fnv1a_64(glsl_src);
    const std::filesystem::path cache_dir_copy = config_.pipeline_cache_dir;
    const bool use_disk_cache = config_.enable_pipeline_cache;
    const std::string dbg_name(debug_name);

    render::CustomMaterialSourceDesc src{};
    src.material_id = mat_id;
    src.material_graph_hash = compiled->graph_hash;
    src.content_hash = content_hash;
    src.alpha_blend = compiled->alpha_blend;
    src.debug_name = dbg_name;
    src.parameter_slots = std::move(rslots);
    src.spv_compiler_fn = [glsl_captured = std::move(glsl_src),
                           dbg_name,
                           cache_dir_copy,
                           use_disk_cache](const std::atomic<bool>& cancelled) -> Result<std::vector<uint32_t>> {
        if (cancelled.load(std::memory_order_acquire)) {
            return std::unexpected(make_error(ErrorCode::Internal, "Material SPIR-V compile cancelled"));
        }
        std::unique_ptr<rhi::ShaderCache> local_cache;
        rhi::ShaderCache* cache_ptr = nullptr;
        if (use_disk_cache && !cache_dir_copy.empty()) {
            rhi::ShaderCacheConfig scfg{};
            scfg.cache_dir = cache_dir_copy / "shaders";
            scfg.enable_disk_persistence = true;
            local_cache = std::make_unique<rhi::ShaderCache>(std::move(scfg));
            cache_ptr = local_cache.get();
        }
        return scene::compile_material_glsl_to_spv(glsl_captured, dbg_name, cache_ptr);
    };

    auto sub = renderer_.submit_custom_material_async(std::move(src), priority);
    if (!sub) {
        return std::unexpected(sub.error());
    }
    return mat_id;
}

Result<uint64_t> EngineRuntime::register_lazy_material_graph(
    const scene::MaterialGraph& graph,
    const scene::MaterialCompileOptions& in_opts,
    std::string_view debug_name,
    uint64_t override_material_id) {
    scene::MaterialCompileOptions opts = in_opts;
    opts.bindless_textures = !renderer_.is_initialized() || renderer_.bindless_textures_active();

    auto compiled = scene::compile_material_graph(graph, opts);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }

    const uint64_t mat_id = (override_material_id != 0ULL) ? override_material_id : compiled->graph_hash;
    if (!renderer_.is_initialized() || renderer_.active_backend() != rhi::RhiBackendKind::Vulkan) {
        return mat_id;
    }

    std::vector<render::CustomMaterialParamSlot> rslots;
    rslots.reserve(compiled->parameter_slots.size());
    for (const scene::MaterialParameterSlot& ps : compiled->parameter_slots) {
        rslots.push_back(render::CustomMaterialParamSlot{
            ps.name, ps.slot_index, static_cast<uint8_t>(ps.type), ps.default_value
        });
    }

    std::string glsl_src = std::move(compiled->glsl_fragment_source);
    const uint64_t content_hash = fnv1a_64(glsl_src);
    const std::filesystem::path cache_dir_copy = config_.pipeline_cache_dir;
    const bool use_disk_cache = config_.enable_pipeline_cache;
    const std::string dbg_name(debug_name);

    render::CustomMaterialSourceDesc src{};
    src.material_id = mat_id;
    src.material_graph_hash = compiled->graph_hash;
    src.content_hash = content_hash;
    src.alpha_blend = compiled->alpha_blend;
    src.debug_name = dbg_name;
    src.parameter_slots = std::move(rslots);
    src.spv_compiler_fn = [glsl_captured = std::move(glsl_src),
                           dbg_name,
                           cache_dir_copy,
                           use_disk_cache](const std::atomic<bool>& cancelled) -> Result<std::vector<uint32_t>> {
        if (cancelled.load(std::memory_order_acquire)) {
            return std::unexpected(make_error(ErrorCode::Internal, "Material SPIR-V compile cancelled"));
        }
        std::unique_ptr<rhi::ShaderCache> local_cache;
        rhi::ShaderCache* cache_ptr = nullptr;
        if (use_disk_cache && !cache_dir_copy.empty()) {
            rhi::ShaderCacheConfig scfg{};
            scfg.cache_dir = cache_dir_copy / "shaders";
            scfg.enable_disk_persistence = true;
            local_cache = std::make_unique<rhi::ShaderCache>(std::move(scfg));
            cache_ptr = local_cache.get();
        }
        return scene::compile_material_glsl_to_spv(glsl_captured, dbg_name, cache_ptr);
    };

    if (auto st = renderer_.register_custom_material_source(std::move(src)); !st) {
        return std::unexpected(st.error());
    }
    return mat_id;
}

Status EngineRuntime::prewarm_scene_pipelines(bool wait_for_completion, uint32_t timeout_ms) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    if (!renderer_.is_initialized()) {
        return {};
    }
    if (wait_for_completion) {
        (void)renderer_.wait_for_prewarm(timeout_ms);
    } else {
        (void)renderer_.poll_async_pipeline_promotions();
    }
    return {};
}

bool EngineRuntime::wait_for_prewarm(uint32_t timeout_ms) {
    if (!initialized_ || !renderer_.is_initialized()) {
        return true;
    }
    return renderer_.wait_for_prewarm(timeout_ms);
}

rhi::PipelineHitchStats EngineRuntime::pipeline_hitch_stats() const {
    if (!renderer_.is_initialized()) {
        rhi::PipelineHitchStats empty{};
        empty.hitch_threshold_ms = config_.hitch_threshold_ms;
        return empty;
    }
    return renderer_.pipeline_hitch_stats();
}

void EngineRuntime::set_hitch_threshold_ms(double threshold_ms) noexcept {
    config_.hitch_threshold_ms = threshold_ms;
    if (renderer_.is_initialized()) {
        renderer_.set_hitch_threshold_ms(threshold_ms);
    }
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
    sw_frames_stepped_ = 0ULL;
    sw_frame_dirty_ = true;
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
