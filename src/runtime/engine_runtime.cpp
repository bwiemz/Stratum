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

bool is_native_script_module(std::string_view kind, const std::filesystem::path& path) noexcept {
    if (kind == "vm" || kind == "script" || kind == "stscript" || kind == "blueprint" || kind == "stbp") {
        return false;
    }
    if (path.extension() == ".stbp" || path.extension() == ".stscript") {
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

    struct StagedMaterialGraph {
        uint64_t material_id = 0;
        std::string uri;
        std::filesystem::path resolved_path;
        scene::CompiledMaterialGraph compiled{};
        std::vector<uint32_t> spv_words;
    };

    struct StagedAnimGraph {
        std::string skeleton_uri;
        std::string anim_graph_uri;
        animation::CompiledAnimGraph compiled{};
    };

    struct StagedBehaviorTree {
        std::string uri;
        ai::BehaviorTreeAsset asset{};
    };

    std::vector<StagedSkeleton> skeletons;
    std::vector<StagedAudioClip> audio_clips;
    std::vector<StagedAudioStream> audio_streams;
    std::vector<StagedScript> scripts;
    std::vector<StagedMaterialGraph> custom_materials;
    std::vector<StagedAnimGraph> anim_graphs;
    std::vector<StagedBehaviorTree> behavior_trees;
    bool need_audio = false;
    bool need_ai = false;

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
    owned_asset_db_.set_material_dependency_extractor([](const std::filesystem::path& mp) {
        return scene::extract_material_dependencies(mp);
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
    std::unordered_set<std::string> seen_materials;
    std::unordered_set<std::string> seen_anim_graphs;
    std::unordered_set<std::string> seen_behavior_trees;

    bool has_audio_binding = false;
    bool has_script_binding = false;
    bool has_ai_binding = false;

    for (const scene::SceneEntity& se : doc.entities) {
        if (!se.material_graph_uri.empty() && seen_materials.insert(se.material_graph_uri).second) {
            const std::filesystem::path mp = resolve_uri_path(
                se.material_graph_uri, base_dir, assets_.asset_database());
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
            if (!se.skeleton->anim_graph_uri.empty()) {
                const std::string ag_key = se.skeleton->uri + "|" + se.skeleton->anim_graph_uri;
                if (seen_anim_graphs.insert(ag_key).second) {
                    const std::filesystem::path ag_path = resolve_uri_path(
                        se.skeleton->anim_graph_uri, base_dir, assets_.asset_database());
                    auto ag_res = animation::load_stanim(ag_path);
                    if (!ag_res) {
                        return std::unexpected(ag_res.error());
                    }
                    const animation::SkinnedMeshAsset* sk_asset = nullptr;
                    for (const auto& sk : staged.skeletons) {
                        if (sk.uri == se.skeleton->uri) {
                            sk_asset = &sk.asset;
                            break;
                        }
                    }
                    if (!sk_asset) {
                        return std::unexpected(make_error(
                            ErrorCode::NotFound,
                            "Missing staged skeleton for anim_graph: " + se.skeleton->anim_graph_uri));
                    }
                    auto comp_ag = animation::compile_anim_graph(*ag_res, sk_asset->skeleton, sk_asset->clips);
                    if (!comp_ag) {
                        return std::unexpected(comp_ag.error());
                    }
                    staged.anim_graphs.push_back(StagedSubsystems::StagedAnimGraph{
                        se.skeleton->uri,
                        se.skeleton->anim_graph_uri,
                        std::move(*comp_ag)
                    });
                }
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
        if (config_.enable_ai && se.ai_agent) {
            has_ai_binding = true;
            if (!se.ai_agent->behavior_tree_uri.empty() &&
                seen_behavior_trees.insert(se.ai_agent->behavior_tree_uri).second) {
                const std::filesystem::path btp = resolve_uri_path(
                    se.ai_agent->behavior_tree_uri, base_dir, assets_.asset_database());
                auto bt_res = ai::load_stbt(btp);
                if (!bt_res) {
                    return std::unexpected(bt_res.error());
                }
                staged.behavior_trees.push_back(StagedSubsystems::StagedBehaviorTree{
                    se.ai_agent->behavior_tree_uri,
                    std::move(*bt_res)
                });
            }
        }
    }

    staged.need_audio = config_.enable_audio || has_audio_binding || has_script_binding;
    staged.need_ai = config_.enable_ai && has_ai_binding;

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
            renderer_.reset_foliage();
            renderer_.reset_ddgi();
            renderer_.reset_virtual_geometry();
            renderer_.reset_virtual_texturing();
            renderer_.reset_upscaler_history();
            renderer_.reset_cloth_hair();
            renderer_.reset_atmosphere_history();
            renderer_.clear_custom_materials();
        }
    }
    if (config_.enable_particles) {
        particles_.sync_from_ecs(world_);
    }
    if (renderer_.is_initialized()) {
        renderer_.reset_cloth_hair();
    }
    if (config_.enable_cloth_hair) {
        sync_world_cloth_meshes();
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

        for (const auto& ab : entity_map_.anim_graph_bindings) {
            for (const auto& sag : staged.anim_graphs) {
                if (sag.anim_graph_uri == ab.uri && sag.skeleton_uri == ab.extra) {
                    anim_->bind_compiled_anim_graph(ab.entity, sag.compiled);
                    break;
                }
            }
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
        (void)ensure_scripts();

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

    // 3b. AI subsystem (Rank 22 Behavior Trees & Perception)
    if (staged.need_ai) {
        if (!ai_) {
            ai_ = std::make_unique<ai::AiSystem>();
        }
        plugin_manager_.attach_bt_registry(&ai_->leaf_registry());
        for (auto& sbt : staged.behavior_trees) {
            if (auto r = ai_->register_behavior_tree(sbt.uri, std::move(sbt.asset)); !r) {
                return std::unexpected(r.error());
            }
        }
        std::unordered_set<uint64_t> bound_ai_entities;
        for (const auto& ab : entity_map_.ai_agent_bindings) {
            if (!ab.uri.empty()) {
                bound_ai_entities.insert(ab.entity.packed());
                const uint64_t btid = assets::AssetRegistry::compute_asset_id(ab.uri);
                if (auto st = ai_->bind_agent(ab.entity, btid); !st) {
                    return st;
                }
            } else {
                ai_->unbind_agent(ab.entity);
            }
        }
        if (mode == SceneTransitionMode::ReconcileInPlace) {
            ai_->reclaim_orphaned_entities(world_);
            world_.each<ecs::AiAgentComponent>([&](ecs::Entity e, const ecs::AiAgentComponent&) {
                if (!bound_ai_entities.contains(e.packed())) {
                    ai_->unbind_agent(e);
                }
            });
        }
        ai_->set_anim_param_callback([this](ecs::Entity agent,
                                            std::string_view pname,
                                            animation::AnimGraphParamType ptype,
                                            float fv,
                                            int32_t iv,
                                            bool bv) {
            if (!anim_) return;
            if (auto* ag = anim_->get_anim_graph(agent)) {
                switch (ptype) {
                    case animation::AnimGraphParamType::Float:   (void)ag->set_float(pname, fv); break;
                    case animation::AnimGraphParamType::Int:     (void)ag->set_int(pname, iv); break;
                    case animation::AnimGraphParamType::Bool:    (void)ag->set_bool(pname, bv); break;
                    case animation::AnimGraphParamType::Trigger: (void)ag->set_trigger(pname); break;
                }
            }
        });
        if (audio_) {
            audio_->set_sound_stimulus_callback([this](Vec3 pos, float loudness, std::string_view tag) {
                if (ai_) {
                    (void)ai_->report_sound_stimulus(pos, loudness, ecs::Entity::null(), tag, 0u);
                }
            });
        }
    } else if (ai_) {
        plugin_manager_.detach_bt_registry(&ai_->leaf_registry());
        if (audio_) {
            audio_->set_sound_stimulus_callback(nullptr);
        }
        ai_->shutdown();
        ai_.reset();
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

    ecs::propagate_transforms(world_);
    if (config_.enable_cloth_hair) {
        sync_world_cloth_meshes();
    }
    return {};
}

void EngineRuntime::sync_world_cloth_meshes() {
    struct PendingMeshAdd {
        ecs::Entity entity{};
        ecs::MeshRendererComponent mr{};
    };
    std::vector<PendingMeshAdd> pending_adds;

    world_.each<ecs::ClothComponent>([&](ecs::Entity e, ecs::ClothComponent& cc) {
        if (!cc.enabled) return;
        const auto* tf = world_.get<ecs::TransformComponent>(e);
        const Mat4 wm = tf
            ? (tf->dirty ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale)) : tf->world_matrix)
            : Mat4::identity();
        physics::ClothSim& sim = physics::ensure_cloth_sim(cc, wm);

        auto* mr = world_.get<ecs::MeshRendererComponent>(e);
        const bool needs_mesh = (mr == nullptr) || (mr->mesh_asset_id == 0u) ||
                                (assets_.get_mesh(mr->mesh_asset_id) == nullptr);
        if (needs_mesh && sim.is_initialized()) {
            const std::string uri = "proc://cloth_" + std::to_string(e.packed()) + "_" +
                                    std::to_string(cc.config_revision);
            const assets::MeshData mesh = sim.build_render_mesh_data(wm.inverse());
            const uint64_t mid = assets_.register_mesh(uri, mesh);
            if (mr == nullptr) {
                pending_adds.push_back(PendingMeshAdd{
                    .entity = e,
                    .mr = ecs::MeshRendererComponent{
                        .mesh_asset_id = mid,
                        .bounds_min = mesh.aabb_min,
                        .bounds_max = mesh.aabb_max,
                        .visible = cc.visible,
                        .cast_shadows = cc.cast_shadows
                    }
                });
            } else {
                mr->mesh_asset_id = mid;
                mr->bounds_min = mesh.aabb_min;
                mr->bounds_max = mesh.aabb_max;
                mr->visible = cc.visible;
                mr->cast_shadows = cc.cast_shadows;
            }
        }
    });

    for (const PendingMeshAdd& pm : pending_adds) {
        if (world_.is_alive(pm.entity)) {
            world_.add_component(pm.entity, pm.mr);
        }
    }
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

    // Load configured Rank 25 plugins BEFORE scene staging/subsystems so plugin asset importers,
    // custom material nodes, and BT leaves are immediately available on initial load.
    for (const std::filesystem::path& ppath : config_.plugin_paths) {
        if (auto pres = plugin_manager_.load_plugin(ppath); !pres) {
            shutdown();
            return std::unexpected(pres.error());
        }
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

        renderer_.set_plugin_manager(&plugin_manager_);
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
        if (config_.enable_renderer && renderer_.is_initialized() && renderer_.context().is_initialized()) {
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
        base_scene_entity_ids_.clear();
        base_scene_entity_ids_.reserve(initial_staged.expanded_document().entities.size());
        for (const scene::SceneEntity& se : initial_staged.expanded_document().entities) {
            if (se.id.is_valid()) {
                base_scene_entity_ids_.push_back(se.id);
            }
        }

        auto map_res = initial_staged.commit_instantiate(world_);
        if (!map_res) {
            initial_staged.rollback();
            shutdown();
            return std::unexpected(map_res.error());
        }
        entity_map_ = std::move(*map_res);
        has_scene_ = true;
        active_scene_hash_ = compute_text_hash(scene::format_stscene(scene_doc_));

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
    sequence_player_.unload(&world_);
    sequence_base_dir_.clear();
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
        audio_->set_sound_stimulus_callback(nullptr);
        audio_->shutdown();
        audio_.reset();
    }
    if (ai_) {
        plugin_manager_.detach_bt_registry(&ai_->leaf_registry());
        ai_->shutdown();
        ai_.reset();
    }
    if (anim_) {
        anim_->detach_renderer();
        anim_->shutdown();
        anim_.reset();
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

    particles_.clear();
    physics_.clear();
    world_.clear();
    entity_map_ = scene::EntityMap{};
    base_scene_entity_ids_.clear();
    scene_doc_ = scene::SceneDocument{};
    scene_path_.clear();
    scene_base_dir_.clear();
    active_scene_hash_ = 0ULL;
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
                        for (const auto& ab : entity_map_.anim_graph_bindings) {
                            if (ab.entity == b.entity && !ab.uri.empty()) {
                                const std::filesystem::path agp = resolve_uri_path(
                                    ab.uri, cell_base_dir, assets_.asset_database());
                                if (auto ag = animation::load_stanim(agp)) {
                                    (void)anim_->bind_anim_graph(b.entity, *ag);
                                }
                                break;
                            }
                        }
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
            (void)ensure_scripts();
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

        // 3b. Bind streamed AI Behavior Trees (Rank 22)
        if (config_.enable_ai) {
            std::vector<scene::SceneResourceBinding> ai_list;
            for (const auto& b : entity_map_.ai_agent_bindings) {
                if (cell_entities.contains(b.entity.packed()) && world_.is_alive(b.entity)) {
                    ai_list.push_back(b);
                }
            }
            if (!ai_list.empty()) {
                if (!ai_) {
                    ai_ = std::make_unique<ai::AiSystem>();
                }
                plugin_manager_.attach_bt_registry(&ai_->leaf_registry());
                for (const auto& b : ai_list) {
                    if (b.uri.empty()) continue;
                    const uint64_t btid = assets::AssetRegistry::compute_asset_id(b.uri);
                    if (!ai_->has_behavior_tree(btid)) {
                        const std::filesystem::path p = resolve_uri_path(
                            b.uri, cell_base_dir, assets_.asset_database());
                        if (auto lr = ai_->load_behavior_tree(b.uri, p); !lr) {
                            core::log_warn("WorldStreamer",
                                           "Failed to load streamed behavior tree '{}': {}",
                                           b.uri, lr.error().message);
                            continue;
                        }
                    }
                    if (auto st = ai_->bind_agent(b.entity, btid); !st) {
                        core::log_warn("WorldStreamer",
                                       "Failed to bind streamed AI agent '{}': {}",
                                       b.uri, st.error().message);
                    }
                }
                ai_->set_anim_param_callback([this](ecs::Entity agent,
                                                    std::string_view pname,
                                                    animation::AnimGraphParamType ptype,
                                                    float fv,
                                                    int32_t iv,
                                                    bool bv) {
                    if (!anim_) return;
                    if (auto* ag = anim_->get_anim_graph(agent)) {
                        switch (ptype) {
                            case animation::AnimGraphParamType::Float:   (void)ag->set_float(pname, fv); break;
                            case animation::AnimGraphParamType::Int:     (void)ag->set_int(pname, iv); break;
                            case animation::AnimGraphParamType::Bool:    (void)ag->set_bool(pname, bv); break;
                            case animation::AnimGraphParamType::Trigger: (void)ag->set_trigger(pname); break;
                        }
                    }
                });
                if (audio_) {
                    audio_->set_sound_stimulus_callback([this](Vec3 pos, float loudness, std::string_view tag) {
                        if (ai_) {
                            (void)ai_->report_sound_stimulus(pos, loudness, ecs::Entity::null(), tag, 0u);
                        }
                    });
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
            if (ai_) {
                ai_->unbind_agent(e);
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

Result<scene::SaveGameData> EngineRuntime::capture_save_data(
    const scene::SaveCustomBag& custom_bag) const {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }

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
    hooks.query_physics_body = [this](ecs::Entity e,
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

    hooks.capture_script_state = [this](ecs::Entity e,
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

    hooks.capture_animation_state = [this](ecs::Entity e, scene::SaveSkinnedState& io_state) {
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

    hooks.capture_physics_manifolds = [this](std::vector<scene::SavePhysicsManifold>& out_manifolds) {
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

    hooks.capture_ai_state = [this](ecs::Entity e, scene::SaveAiAgentState& io_state) {
        if (!ai_) return;
        auto to_pid = [this](ecs::Entity ent) -> scene::EntityId {
            if (!ent.is_valid() || !world_.is_alive(ent)) return scene::EntityId{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(ent)) {
                return scene::EntityId{pid->hi, pid->lo};
            }
            return scene::EntityId{};
        };
        ai_->capture_agent_save_state(e, io_state, to_pid);
    };

    hooks.capture_cloth_state = [this](ecs::Entity e, scene::SaveClothState& io_state) {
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

    hooks.capture_hair_state = [this](ecs::Entity e, scene::SaveHairState& io_state) {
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

    // =========================================================================
    // STAGE 1: Pre-Restore Validation & Staging Pass (ZERO Live Mutation!)
    // =========================================================================
    if (auto vst = scene::validate_save_data(save); !vst) {
        return std::unexpected(vst.error());
    }

    auto is_same_scene = [&]() -> bool {
        if (!has_scene_) {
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

        const bool manage_owned_db = (assets_.asset_database() == nullptr || using_owned_asset_db_);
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
        for (const auto& sc : dry_subs->scripts) {
            target_script_kinds.emplace(
                scripting::ScriptSystem::compute_script_id(sc.uri), sc.is_module);
        }
        for (const scene::SceneEntity& dse : dry_scene->expanded_document().entities) {
            if (dse.skeleton && !dse.skeleton->anim_graph_uri.empty()) {
                for (const auto& sag : dry_subs->anim_graphs) {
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
    if (same_scene && streamer_ && streamer_->is_initialized() &&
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
            : (!streamer_->sources().empty() ? streamer_->sources().front().position : Vec3::zero());
        auto cells_res = streamer_->stage_restore_cell_states(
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

    ckpt.has_scene = has_scene_;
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
    ckpt.rng_seed = rng_seed_;
    ckpt.input_buffer = input_buffer_;

    ckpt.seq_loaded = sequence_player_.is_loaded();
    if (ckpt.seq_loaded) {
        ckpt.seq_doc = sequence_player_.document();
        ckpt.seq_state = sequence_player_.capture_save_state();
    }
    ckpt.sequence_base_dir = sequence_base_dir_;

    if (streamer_ && streamer_->is_initialized()) {
        ckpt.has_streamer = true;
        ckpt.streamer_sources = streamer_->sources();
        ckpt.streamer_dynamic_volumes = streamer_->dynamic_volumes();
        ckpt.streamer_loaded_cells = streamer_->loaded_cell_coords();
        ckpt.streamer_manifest = streamer_->manifest();
        ckpt.streamer_base_dir = streamer_->base_dir();
        ckpt.streamer_config = streamer_->config();
    }

    auto make_restore_hooks = [this]() -> scene::SaveRestoreHooks {
        scene::SaveRestoreHooks hooks{};
        hooks.on_entity_despawning = [this](ecs::Entity e) {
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
            if (streamer_ && streamer_->is_initialized()) {
                streamer_->notify_entity_destroyed(e);
            }
        };

        // Defer destructive subsystem unbinds (audio voice stops, AnimationSystem/AiSystem/ScriptSystem
        // orphan cleanup) to the infallible Atomic Commit point so any Phase 4/5 failure rolls back
        // with 0% loss of live audio voices, AnimGraphs/AnimLayers, AI bindings, or script instances!
        hooks.on_cleaning_stale_components = [this](ecs::Entity e, const scene::SaveEntitySnapshot& se) {
            if (!se.rigid_body || !se.collider) {
                if (auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                    rb && physics_.is_valid_body(rb->body_handle)) {
                    physics_.destroy_body(rb->body_handle);
                    rb->body_handle = physics::kInvalidBody;
                }
            }
        };

        hooks.apply_physics_body = [this](ecs::Entity e,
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

        hooks.restore_animation_state = [this](ecs::Entity e, const scene::SaveSkinnedState& sk) -> Status {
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

        hooks.restore_script_state = [this](ecs::Entity e, const scene::SaveScriptState& sc) -> Status {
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

        hooks.restore_physics_manifolds = [this](std::span<const scene::SavePhysicsManifold> manifolds) -> Status {
            if (manifolds.empty()) {
                return {};
            }
            auto resolve_body_handle = [this](scene::EntityId eid) -> physics::BodyHandle {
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

        hooks.restore_ai_state = [this](ecs::Entity e, const scene::SaveAiAgentState& ais) -> Status {
            if (!config_.enable_ai) return {};
            if (!ai_) {
                ai_ = std::make_unique<ai::AiSystem>();
            }
            plugin_manager_.attach_bt_registry(&ai_->leaf_registry());
            auto from_pid = [this](scene::EntityId pid) -> ecs::Entity {
                if (!pid.is_valid()) return ecs::Entity::null();
                auto it = entity_map_.by_id.find(pid);
                return (it != entity_map_.by_id.end() && world_.is_alive(it->second)) ? it->second : ecs::Entity::null();
            };
            return ai_->restore_agent_save_state(e, ais, from_pid);
        };

        hooks.restore_cloth_state = [this](ecs::Entity e, const scene::SaveClothState& cls) -> Status {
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

        hooks.restore_hair_state = [this](ecs::Entity e, const scene::SaveHairState& hrs) -> Status {
            auto* hr = world_.get<ecs::HairComponent>(e);
            if (!hr || hrs.positions.empty()) return {};
            physics::BoneMatrixLookupFn bone_lookup;
            physics::BoneIndexLookupFn bone_index_lookup;
            if (anim_) {
                bone_lookup = [this](ecs::Entity sk, std::vector<Mat4>& out_m) {
                    return anim_->compute_entity_joint_world_matrices(sk, world_, out_m);
                };
                bone_index_lookup = [this](ecs::Entity sk, std::string_view jn) {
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

    auto wire_ai_callbacks = [this]() {
        if (!ai_) return;
        ai_->set_anim_param_callback([this](ecs::Entity agent,
                                            std::string_view pname,
                                            animation::AnimGraphParamType ptype,
                                            float fv,
                                            int32_t iv,
                                            bool bv) {
            if (!anim_) return;
            if (auto* ag = anim_->get_anim_graph(agent)) {
                switch (ptype) {
                    case animation::AnimGraphParamType::Float:   (void)ag->set_float(pname, fv); break;
                    case animation::AnimGraphParamType::Int:     (void)ag->set_int(pname, iv); break;
                    case animation::AnimGraphParamType::Bool:    (void)ag->set_bool(pname, bv); break;
                    case animation::AnimGraphParamType::Trigger: (void)ag->set_trigger(pname); break;
                }
            }
        });
        if (audio_) {
            audio_->set_sound_stimulus_callback([this](Vec3 pos, float loudness, std::string_view tag) {
                if (ai_) {
                    (void)ai_->report_sound_stimulus(pos, loudness, ecs::Entity::null(), tag, 0u);
                }
            });
        }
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
                    (void)streamer_->restore_cell_states(src_pos, ckpt.streamer_loaded_cells, {});
                    streamer_->set_sources(ckpt.streamer_sources);
                    streamer_->set_dynamic_volumes(ckpt.streamer_dynamic_volumes);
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

            if (streamer_mutated && streamer_ && streamer_->is_initialized()) {
                const Vec3 src_pos = !ckpt.streamer_sources.empty()
                    ? ckpt.streamer_sources.front().position
                    : Vec3::zero();
                (void)streamer_->restore_cell_states(src_pos, ckpt.streamer_loaded_cells, {});
                streamer_->set_sources(ckpt.streamer_sources);
                streamer_->set_dynamic_volumes(ckpt.streamer_dynamic_volumes);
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
                    (void)anim_->init(renderer_);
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
                anim_->register_with_renderer(renderer_, &world_);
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
            wire_sequence_callbacks();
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
        rng_seed_ = ckpt.rng_seed;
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
        if (streamer_ && streamer_->is_initialized()) {
            streamer_->prune_dead_entities();
        }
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
                        if (auto ast = anim_->init(renderer_); !ast) {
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
            anim_->register_with_renderer(renderer_, &world_);
        }
        physics_.sync_from_ecs(world_);
    }

    // Phase 2: Commit pre-staged WorldStreamer cell states.
    if (staged_cells.valid() && streamer_ && streamer_->is_initialized()) {
        streamer_mutated = true;
        if (auto sst = streamer_->commit_staged_cell_states(std::move(staged_cells)); !sst) {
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
        wire_sequence_callbacks();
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
    if (streamer_ && streamer_->is_initialized()) {
        streamer_->prune_dead_entities();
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
    if (config_.enable_cloth_hair) {
        sync_world_cloth_meshes();
    }
    if (anim_) {
        anim_->reclaim_orphaned_entities(world_);
        anim_->refresh_ik_and_skin_matrices(world_);
    }
    if (ai_) {
        ai_->perception().clear_pending_sounds();
        ai_->reclaim_orphaned_entities(world_);
        wire_ai_callbacks();
    }

    clock_.restore_state(
        save.meta.sim_time,
        save.meta.fixed_tick,
        save.meta.fixed_dt,
        save.meta.time_scale,
        save.meta.render_frame,
        save.meta.clock_accumulator,
        save.meta.paused);
    rng_seed_ = save.meta.rng_seed;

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
        base_scene_entity_ids_.clear();
        base_scene_entity_ids_.reserve(staged_scene_res->expanded_document().entities.size());
        for (const scene::SceneEntity& se : staged_scene_res->expanded_document().entities) {
            if (se.id.is_valid()) {
                base_scene_entity_ids_.push_back(se.id);
            }
        }
        has_scene_ = true;
        active_scene_hash_ = compute_text_hash(scene::format_stscene(scene_doc_));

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
        base_scene_entity_ids_.clear();
        base_scene_entity_ids_.reserve(staged_scene_res->expanded_document().entities.size());
        for (const scene::SceneEntity& se : staged_scene_res->expanded_document().entities) {
            if (se.id.is_valid()) {
                base_scene_entity_ids_.push_back(se.id);
            }
        }
        has_scene_ = true;
        active_scene_hash_ = compute_text_hash(scene::format_stscene(scene_doc_));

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

SimulationStateHashContext EngineRuntime::simulation_state_hash_context() const noexcept {
    SimulationStateHashContext ctx{};
    ctx.world = &world_;
    ctx.physics = &physics_;
    ctx.particles = config_.enable_particles ? &particles_ : nullptr;
    ctx.ai = ai_.get();
    ctx.scripts = scripts_.get();
    ctx.sequence_player = &sequence_player_;
    ctx.crowd = crowd_;
    ctx.set_anim(anim_.get());
    return ctx;
}

uint64_t EngineRuntime::compute_simulation_state_hash() const noexcept {
    return runtime::compute_simulation_state_hash(simulation_state_hash_context());
}

Status EngineRuntime::start_replay_recording(ReplayRecorder* recorder,
                                             uint32_t checkpoint_interval) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    if (recorder == nullptr) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "ReplayRecorder pointer is null"));
    }
    recorder->begin(rng_seed_, clock_.fixed_dt(), active_scene_hash_, checkpoint_interval);
    replay_recorder_ = recorder;
    return {};
}

Status EngineRuntime::start_replay_playback(ReplayPlayer* player,
                                            std::optional<uint64_t> expected_scene_hash,
                                            std::optional<uint64_t> expected_seed) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    if (player == nullptr || !player->is_loaded()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "ReplayPlayer is null or has no loaded replay"));
    }
    const uint64_t scene_hash = expected_scene_hash.value_or(active_scene_hash_);
    const uint64_t seed = expected_seed.value_or(rng_seed_);
    if (auto st = player->validate_header(scene_hash, clock_.fixed_dt(), seed); !st) {
        replay_player_ = nullptr;
        replay_playback_active_ = false;
        return st;
    }
    replay_player_ = player;
    input_buffer_.clear();
    replay_playback_active_ = true;
    return {};
}

Status EngineRuntime::verify_active_replay_complete(bool allow_empty_checkpoints) {
    if (replay_player_ == nullptr || !replay_player_->is_loaded()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "No active loaded ReplayPlayer attached to EngineRuntime"));
    }
    return replay_player_->finalize_verification(allow_empty_checkpoints);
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
            if (!replay_player_->verify_result().header_validated) {
                if (auto hst = replay_player_->validate_header(
                        active_scene_hash_, clock_.fixed_dt(), rng_seed_); !hst) {
                    if (profiling_frame) core::Profiler::end_frame();
                    return std::unexpected(hst.error());
                }
            } else {
                const auto& vr = replay_player_->verify_result();
                if (!vr.scene_hash_matched || !vr.fixed_dt_matched || !vr.seed_matched) {
                    if (profiling_frame) core::Profiler::end_frame();
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        vr.mismatch_reason.empty() ? "Replay header validation failed" : vr.mismatch_reason));
                }
            }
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
    uint32_t cloth_hair_ticks_this_frame = 0u;
    active_fixed_substep_index_ = 0u;
    std::optional<Error> replay_step_error;
    physics::BoneMatrixLookupFn cloth_bone_lookup;
    physics::BoneIndexLookupFn cloth_bone_index_lookup;
    if (anim_) {
        cloth_bone_lookup = [this](ecs::Entity sk, std::vector<Mat4>& out_m) {
            return anim_->compute_entity_joint_world_matrices(sk, world_, out_m);
        };
        cloth_bone_index_lookup = [this](ecs::Entity sk, std::string_view jn) {
            return anim_->find_entity_joint_index(sk, jn);
        };
    }
    (void)clock_.step(raw_dt, [&](float fixed_dt) {
        if (replay_step_error.has_value()) {
            return;
        }
        STRATUM_PROFILE_CAT("EngineRuntime::FixedStep", "runtime");
        active_fixed_substep_index_ = particle_ticks_this_frame;
        input_buffer_.begin_fixed_step(fixed_dt);
        const uint64_t tick = clock_.fixed_tick();

        if (replay_player_ && replay_player_->is_loaded()) {
            (void)replay_player_->apply_tick_input(tick, input_buffer_);
        } else if (replay_recorder_ && replay_recorder_->is_recording()) {
            replay_recorder_->record_tick_input(tick, input_buffer_);
        }

        physics_.step_fixed_with_callback(fixed_dt, [&](float step_dt) {
            if (sequence_player_.is_active()) {
                sequence_player_.step(step_dt, world_, entity_map_, false, 1.0f);
            }
            if (anim_) {
                anim_->update(world_, step_dt);
                anim_stepped_in_fixed = true;
            }
            if (scripts_) {
                scripts_->update(world_, physics_, input_buffer_.fixed_step_input(), audio_.get(), step_dt);
            }
            if (ai_) {
                ai_->update(world_, &physics_, crowd_, step_dt);
            }
            if (plugin_manager_.plugin_count() > 0u) {
                plugin_manager_.tick_systems(
                    STRATUM_PLUGIN_PHASE_FIXED_UPDATE,
                    step_dt,
                    clock_.sim_time(),
                    tick,
                    static_cast<uint32_t>(world_.alive_count()),
                    this);
            }
            if (hooks_.on_fixed_update) {
                hooks_.on_fixed_update(*this, step_dt);
            }
            physics_.sync_from_ecs(world_);
        });

        physics_.sync_to_ecs(world_);

        if (scripts_) {
            for (const physics::ContactEvent& ev : physics_.last_step_events()) {
                if (ev.type != physics::ContactEventType::Enter) continue;
                if (ev.is_trigger) {
                    if (ev.entity_a.is_valid()) {
                        scripts_->dispatch_trigger_enter(world_, physics_, input_buffer_.fixed_step_input(), audio_.get(), ev.entity_a, ev.entity_b, fixed_dt);
                    }
                    if (ev.entity_b.is_valid()) {
                        scripts_->dispatch_trigger_enter(world_, physics_, input_buffer_.fixed_step_input(), audio_.get(), ev.entity_b, ev.entity_a, fixed_dt);
                    }
                } else {
                    if (ev.entity_a.is_valid()) {
                        scripts_->dispatch_collision(world_, physics_, input_buffer_.fixed_step_input(), audio_.get(), ev.entity_a, ev.entity_b, ev.impulse, fixed_dt);
                    }
                    if (ev.entity_b.is_valid()) {
                        scripts_->dispatch_collision(world_, physics_, input_buffer_.fixed_step_input(), audio_.get(), ev.entity_b, ev.entity_a, ev.impulse, fixed_dt);
                    }
                }
            }
        }

        if (hooks_.on_post_physics) {
            hooks_.on_post_physics(*this, fixed_dt);
        }

        ecs::propagate_transforms(world_);
        if (config_.enable_particles) {
            particles_.step(world_, fixed_dt, Vec3(scene_doc_.settings.gravity));
            ++particle_ticks_this_frame;
        }
        if (config_.enable_cloth_hair) {
            physics::step_world_cloth(world_, &physics_, fixed_dt, Vec3(scene_doc_.settings.gravity),
                                      cloth_bone_lookup, cloth_bone_index_lookup);
            physics::step_world_hair(world_, fixed_dt, Vec3(scene_doc_.settings.gravity),
                                     cloth_bone_lookup, cloth_bone_index_lookup);
            ++cloth_hair_ticks_this_frame;
        }

        if (replay_recorder_ && replay_recorder_->is_recording()) {
            replay_recorder_->record_checkpoint_if_due(tick, simulation_state_hash_context());
        }
        if (replay_player_ && replay_player_->is_loaded()) {
            if (!replay_player_->verify_checkpoint_if_present(tick, simulation_state_hash_context())) {
                const auto& vr = replay_player_->verify_result();
                std::string msg = vr.mismatch_reason.empty()
                    ? ("Replay checkpoint verification failed at tick " + std::to_string(tick))
                    : vr.mismatch_reason;
                replay_step_error = make_error(ErrorCode::ValidationError, std::move(msg));
                input_buffer_.end_fixed_step();
                return;
            }
        }

        input_buffer_.end_fixed_step();
    });
    active_fixed_substep_index_ = 0u;
    physics_.clear_pending_frame_forces();

    if (replay_step_error.has_value()) {
        if (profiling_frame) {
            core::Profiler::end_frame();
        }
        return std::unexpected(std::move(*replay_step_error));
    }

    // 4. Variable render update (once per rendered frame)
    const float vis_dt = clock_.last_scaled_dt();
    if (plugin_manager_.plugin_count() > 0u) {
        plugin_manager_.tick_systems(
            STRATUM_PLUGIN_PHASE_VARIABLE_UPDATE,
            raw_dt,
            clock_.sim_time(),
            clock_.fixed_tick(),
            static_cast<uint32_t>(world_.alive_count()),
            this);
    }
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
        (void)anim_stepped_in_fixed;
        anim_->refresh_ik_and_skin_matrices(world_);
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

        if (config_.enable_cloth_hair) {
            sync_world_cloth_meshes();
            render::ClothHairStepParams ch_params{};
            ch_params.fixed_steps = cloth_hair_ticks_this_frame;
            ch_params.fixed_dt = clock_.fixed_dt_f32();
            ch_params.world_gravity = Vec3(scene_doc_.settings.gravity);
            ch_params.physics_world = &physics_;
            ch_params.bone_lookup = cloth_bone_lookup;
            ch_params.bone_index_lookup = cloth_bone_index_lookup;
            renderer_.set_cloth_hair_step_params(std::move(ch_params));
        }

        renderer_.set_shader_time(static_cast<float>(clock_.sim_time()));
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

scripting::ScriptSystem& EngineRuntime::ensure_scripts() {
    if (!scripts_) {
        scripts_ = std::make_unique<scripting::ScriptSystem>();
        scripting::ScriptSystem::BlueprintRuntimeHooks bph{};
        bph.on_particle_burst = [this](ecs::Entity target, std::string_view target_name, uint32_t count) -> bool {
            ecs::Entity e = target;
            if ((!e.is_valid() || !world_.is_alive(e)) && !target_name.empty()) {
                if (auto it = entity_map_.entities.find(std::string(target_name)); it != entity_map_.entities.end()) {
                    e = it->second;
                }
            }
            if (!e.is_valid() || !world_.is_alive(e)) return false;
            trigger_particle_burst(e, count);
            return true;
        };
        bph.on_set_anim_param = [this](ecs::Entity target, std::string_view param_name, uint8_t param_type, float value) -> bool {
            if (!anim_ || !target.is_valid() || !world_.is_alive(target)) return false;
            auto* ag = anim_->get_anim_graph(target);
            if (!ag) return false;
            if (param_type == 1u) return ag->set_bool(param_name, value != 0.0f);
            if (param_type == 2u) return ag->set_int(param_name, static_cast<int32_t>(std::llround(value)));
            if (param_type == 3u) return ag->set_trigger(param_name);
            return ag->set_float(param_name, value);
        };
        bph.on_spawn_prefab = [this](std::string_view uri, Float3 pos) -> ecs::Entity {
            if (uri.empty()) return ecs::Entity::null();
            const std::filesystem::path resolved_path = resolve_uri_path(
                std::string(uri), scene_base_dir_, assets_.asset_database());
            std::error_code ec;
            if (std::filesystem::exists(resolved_path, ec) &&
                std::filesystem::is_regular_file(resolved_path, ec) &&
                resolved_path.extension() == ".stprefab") {
                scene::SceneDocument tmp_doc{};
                tmp_doc.name = "BlueprintPrefabSpawn";
                scene::ScenePrefabInstance pinst{};
                pinst.name = resolved_path.stem().string() + "_bp" + std::to_string(++prefab_spawn_seq_);
                pinst.prefab_uri = resolved_path.string();
                pinst.pos = pos;
                tmp_doc.prefab_instances.push_back(std::move(pinst));

                if (auto staged = scene::StagedScene::stage_document(
                        tmp_doc, assets_, resolved_path.parent_path(), false); staged) {
                    const auto& edoc = staged->expanded_document();
                    const auto& res = staged->resolved_entities();
                    std::unordered_map<std::string, ecs::Entity> spawned_map;
                    spawned_map.reserve(edoc.entities.size());
                    ecs::Entity root = ecs::Entity::null();

                    for (size_t i = 0; i < edoc.entities.size(); ++i) {
                        const scene::SceneEntity& se = edoc.entities[i];
                        const ecs::Entity e = world_.create_entity();
                        scene::StagedScene::apply_entity_components(se, res[i], world_, e, &entity_map_);
                        spawned_map.emplace(se.name, e);
                        if (!se.name.empty()) {
                            entity_map_.entities[se.name] = e;
                        }
                        if (!root.is_valid() && se.parent.empty()) {
                            root = e;
                        }
                    }
                    if (!root.is_valid() && !edoc.entities.empty()) {
                        root = spawned_map.at(edoc.entities.front().name);
                    }
                    for (const scene::SceneEntity& se : edoc.entities) {
                        if (se.parent.empty()) continue;
                        auto cit = spawned_map.find(se.name);
                        auto pit = spawned_map.find(se.parent);
                        if (cit != spawned_map.end() && pit != spawned_map.end()) {
                            ecs::attach_child(world_, cit->second, pit->second);
                        }
                    }
                    staged->mark_committed();
                    ecs::propagate_transforms(world_);
                    physics_.sync_from_ecs(world_);
                    return root;
                }
            }
            ecs::Entity e = world_.create_entity();
            ecs::TransformComponent tf{};
            tf.position = pos;
            tf.world_matrix = Mat4::trs(Vec3(pos), Quat::identity(), Vec3(1.0f, 1.0f, 1.0f));
            tf.dirty = false;
            world_.add_component<ecs::TransformComponent>(e, tf);
            ecs::NameComponent nc{};
            nc.set_name(uri);
            world_.add_component<ecs::NameComponent>(e, nc);
            return e;
        };
        scripts_->set_blueprint_hooks(std::move(bph));
    }
    return *scripts_;
}

void EngineRuntime::trigger_particle_burst(ecs::Entity entity, uint32_t count) {
    if (!config_.enable_particles || count == 0u || !entity.is_valid()) {
        return;
    }
    (void)particles_.trigger_burst(entity, count);
    if (renderer_.is_initialized()) {
        renderer_.trigger_particle_burst(entity, count, active_fixed_substep_index_);
    }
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

Result<animation::CompiledAnimGraph> EngineRuntime::compile_and_bind_anim_graph(
    ecs::Entity entity,
    const animation::AnimGraph& graph) {
    if (!anim_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "AnimationSystem not active"));
    }
    const auto* sm = world_.get<ecs::SkinnedMeshComponent>(entity);
    if (!sm) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Target entity has no SkinnedMeshComponent"));
    }
    const animation::SkinnedMeshAsset* asset = anim_->get_skinned_asset(sm->skeleton_asset_id);
    if (!asset || asset->skeleton.joints.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Skeleton asset not loaded for entity"));
    }
    auto compiled = animation::compile_anim_graph(graph, asset->skeleton, asset->clips);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }
    anim_->bind_compiled_anim_graph(entity, *compiled);
    return compiled;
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
        audio_->set_sound_stimulus_callback(nullptr);
        audio_->shutdown();
        audio_.reset();
    }
    if (ai_) {
        plugin_manager_.detach_bt_registry(&ai_->leaf_registry());
        ai_->shutdown();
        ai_.reset();
    }
    plugin_manager_.unload_all();
    if (anim_) {
        anim_->detach_renderer();
        anim_->shutdown();
        anim_.reset();
    }
    if (renderer_.is_initialized()) {
        renderer_.clear_overlay_callbacks();
        renderer_.shutdown();
    }

    sequence_player_.unload(&world_);
    sequence_event_callback_ = nullptr;
    sequence_base_dir_.clear();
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
    active_scene_hash_ = 0ULL;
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

void EngineRuntime::wire_sequence_callbacks() {
    SequenceCueCallbacks cbs{};

    cbs.on_anim_cue = [this](const scene::AnimCueKey& cue, ecs::Entity target) {
        if (!anim_ || !target.is_valid() || !world_.is_alive(target)) {
            return;
        }
        if (auto* ag = anim_->get_anim_graph(target)) {
            if (!cue.state_name.empty()) {
                (void)ag->set_active_state(cue.state_name);
            }
            if (cue.trigger_param && !cue.param_name.empty()) {
                (void)ag->set_trigger(cue.param_name);
            } else if (cue.has_param && !cue.param_name.empty()) {
                (void)ag->set_float(cue.param_name, cue.param_value);
            }
        }
        if (cue.has_clip) {
            if (auto* sm = world_.get<ecs::SkinnedMeshComponent>(target)) {
                sm->active_clip_index = cue.clip_index;
                sm->time_sec = 0.0f;
                sm->playing = true;
            }
            if (auto* lyr = anim_->get_layer(target, 0u)) {
                lyr->clip_index = cue.clip_index;
                lyr->time_sec = 0.0f;
                lyr->playing = true;
            }
        }
    };

    cbs.on_audio_cue = [this](const scene::AudioCueKey& cue, ecs::Entity /*target*/, Vec3 resolved_pos) {
        if (!audio_ || !audio_->is_initialized() || cue.clip_uri.empty()) {
            return;
        }
        audio::ClipId cid = 0u;
        if (auto existing = audio_->find_clip_id(cue.clip_uri)) {
            cid = *existing;
        } else if (!cue.clip_uri.starts_with("proc://")) {
            std::filesystem::path p;
            std::error_code ec;
            if (!sequence_base_dir_.empty()) {
                const std::filesystem::path seq_rel = resolve_uri_path(
                    cue.clip_uri, sequence_base_dir_, assets_.asset_database());
                if (std::filesystem::exists(seq_rel, ec) && !ec) {
                    p = seq_rel;
                }
            }
            if (p.empty()) {
                p = resolve_uri_path(cue.clip_uri, scene_base_dir_, assets_.asset_database());
            }
            if (auto clip_res = audio::load_audio_clip(p.string())) {
                cid = audio_->register_clip(cue.clip_uri, std::move(*clip_res));
            }
        }
        if (cid != 0u) {
            (void)audio_->play_clip(
                cid, cue.volume, cue.pitch, false, cue.spatial,
                resolved_pos, Vec3::zero(), cue.min_distance, cue.max_distance);
        }
    };

    cbs.on_particle_cue = [this](const scene::ParticleCueKey& cue, ecs::Entity target) {
        if (!config_.enable_particles || !target.is_valid() || !world_.is_alive(target)) {
            return;
        }
        if (cue.set_enabled) {
            if (auto* pe = world_.get<ecs::ParticleEmitterComponent>(target)) {
                pe->enabled = cue.enabled_value;
            }
        }
        if (cue.burst_count > 0u) {
            trigger_particle_burst(target, cue.burst_count);
        }
    };

    cbs.on_event_cue = [this](const scene::EventCueKey& cue) {
        if (sequence_event_callback_) {
            sequence_event_callback_(cue);
        }
    };

    sequence_player_.set_callbacks(std::move(cbs));
}

Status EngineRuntime::load_sequence(const std::filesystem::path& seq_path,
                                    std::string source_uri) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    auto doc_res = scene::load_stseq(seq_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    if (source_uri.empty()) {
        source_uri = seq_path.generic_string();
    }
    Status st = sequence_player_.load(*doc_res, std::move(source_uri), &world_);
    if (!st) {
        return st;
    }
    sequence_base_dir_ = seq_path.parent_path();
    wire_sequence_callbacks();
    return {};
}

Status EngineRuntime::load_sequence_document(const scene::SequenceDocument& doc,
                                             std::string source_uri) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    std::filesystem::path next_base_dir = scene_base_dir_;
    if (!source_uri.empty()) {
        const std::filesystem::path resolved = resolve_uri_path(
            source_uri, scene_base_dir_, assets_.asset_database());
        next_base_dir = resolved.has_parent_path() ? resolved.parent_path() : scene_base_dir_;
    }
    Status st = sequence_player_.load(doc, std::move(source_uri), &world_);
    if (!st) {
        return st;
    }
    sequence_base_dir_ = std::move(next_base_dir);
    wire_sequence_callbacks();
    return {};
}

Status EngineRuntime::play_sequence(bool restart_from_zero) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    wire_sequence_callbacks();
    Status st = sequence_player_.play(world_, entity_map_, restart_from_zero);
    if (st) {
        ecs::propagate_transforms(world_);
    }
    return st;
}

void EngineRuntime::stop_sequence() noexcept {
    sequence_player_.stop(world_);
    ecs::propagate_transforms(world_);
}

Status EngineRuntime::seek_sequence(float time_sec, bool fire_cues) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EngineRuntime not initialized"));
    }
    wire_sequence_callbacks();
    Status st = sequence_player_.seek(time_sec, world_, entity_map_, fire_cues, true);
    if (st) {
        ecs::propagate_transforms(world_);
    }
    return st;
}

Result<plugin::LoadedPluginInfo> EngineRuntime::load_plugin(const std::filesystem::path& library_path) {
    auto res = plugin_manager_.load_plugin(library_path);
    if (res && ai_) {
        plugin_manager_.attach_bt_registry(&ai_->leaf_registry());
    }
    return res;
}

Status EngineRuntime::unload_plugin(std::string_view plugin_name) {
    return plugin_manager_.unload_plugin(plugin_name);
}

Result<plugin::LoadedPluginInfo> EngineRuntime::reload_plugin(
    std::string_view plugin_name,
    const std::filesystem::path& new_library_path) {
    auto res = plugin_manager_.reload_plugin(plugin_name, new_library_path);
    if (res && ai_) {
        plugin_manager_.attach_bt_registry(&ai_->leaf_registry());
    }
    return res;
}

} // namespace stratum::runtime
