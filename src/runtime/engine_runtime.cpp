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

Result<scene::SaveWriteResult> EngineRuntime::save_to_slot(
    const std::filesystem::path& path,
    const scene::SaveCustomBag& custom_bag,
    scene::SaveFormat format,
    bool rotate_backup) const {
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

    auto save_res = scene::capture_save_state(world_, ctx, hooks);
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
    if (auto vst = scene::validate_save_data(save); !vst) {
        return std::unexpected(vst.error());
    }

    // 1. Determine whether target scene differs from currently loaded scene (or if a base-scene
    //    entity needed by the snapshot was despawned and must be re-staged via Rank 2 StagedScene).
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

    if (!same_scene) {
        std::filesystem::path target_scene;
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
        if (auto lst = load_scene_transactional(target_scene, SceneTransitionMode::ReplaceWorld); !lst) {
            return std::unexpected(lst.error());
        }
    } else if (missing_base_entity) {
        // Recreate ONLY missing base-scene entities in-place via Rank 2 StagedScene so an
        // attached WorldStreamer, surviving streamed cells, AnimationSystem layers/IK, and
        // runtime-registered script modules remain completely intact!
        auto staged_res = scene::StagedScene::stage_document(
            scene_doc_, assets_, scene_base_dir_, true);
        if (!staged_res) {
            return std::unexpected(staged_res.error());
        }
        scene::StagedScene staged = std::move(*staged_res);

        std::unordered_set<scene::EntityId> want_saved_ids;
        want_saved_ids.reserve(save.entities.size());
        for (const scene::SaveEntitySnapshot& se : save.entities) {
            want_saved_ids.insert(se.id);
        }

        const auto& edoc = staged.expanded_document();
        const auto& resolved = staged.resolved_entities();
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
            scene::StagedScene::apply_entity_components(se, resolved[i], world_, recreated, &entity_map_);
            entity_map_.by_id[se.id] = recreated;
            if (!se.name.empty()) {
                entity_map_.entities[se.name] = recreated;
            }
            if (config_.enable_animation && se.skeleton && anim_) {
                const uint64_t sk_id = assets::AssetRegistry::compute_asset_id(se.skeleton->uri);
                if (!anim_->get_skinned_asset(sk_id)) {
                    const std::filesystem::path sk_path = resolve_uri_path(
                        se.skeleton->uri, scene_base_dir_, assets_.asset_database());
                    if (auto sk_res = animation::load_gltf_skinned(sk_path); sk_res) {
                        (void)anim_->register_skinned_asset(se.skeleton->uri, std::move(*sk_res), &assets_);
                    }
                }
                if (anim_->get_skinned_asset(sk_id)) {
                    if (auto* mr = world_.get<ecs::MeshRendererComponent>(recreated)) {
                        mr->mesh_asset_id = sk_id;
                        if (const auto* md = assets_.get_mesh(sk_id)) {
                            mr->bounds_min = md->aabb_min;
                            mr->bounds_max = md->aabb_max;
                        }
                    }
                    (void)anim_->bind_entity(recreated, sk_id);
                    if (!se.skeleton->anim_graph_uri.empty()) {
                        const std::filesystem::path ag_path = resolve_uri_path(
                            se.skeleton->anim_graph_uri, scene_base_dir_, assets_.asset_database());
                        if (auto ag_res = animation::load_stanim(ag_path)) {
                            (void)anim_->bind_anim_graph(recreated, *ag_res);
                        }
                    }
                    rebound_any_skeleton = true;
                }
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
                        (void)ai_->load_behavior_tree(se.ai_agent->behavior_tree_uri, btp);
                    }
                    (void)ai_->bind_agent(recreated, btid);
                }
            }
        }
        staged.mark_committed();
        if (rebound_any_skeleton && anim_ && renderer_.is_initialized()) {
            anim_->register_with_renderer(renderer_, &world_);
        }
        physics_.sync_from_ecs(world_);
    }

    // 2. Restore Rank 18 WorldStreamer cell states (if a partition is attached), replenishing
    //    any streamed entities destroyed post-save with full materials & WorldStreamer ownership.
    if (streamer_ && streamer_->is_initialized() &&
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
        if (auto sst = streamer_->restore_cell_states(
                src_pos,
                save.meta.loaded_stream_cells,
                missing_saved_ids); !sst) {
            return std::unexpected(sst.error());
        }
    }

    // 3. Reset transient physics solver & particle pools and restore world gravity before applying snapshots.
    physics_.clear_pending_frame_forces();
    scene_doc_.settings.gravity = save.meta.gravity;
    physics_.set_gravity(Vec3(save.meta.gravity));
    physics_.clear_contact_cache();
    if (config_.enable_particles) {
        particles_.clear();
        if (renderer_.is_initialized()) {
            renderer_.reset_particles();
        }
    }

    // 4. Restore ECS entities & subsystem states keyed by persistent EntityId.
    scene::SaveRestoreHooks hooks{};
    hooks.on_entity_despawning = [this](ecs::Entity e) {
        if (audio_) {
            if (auto* au = world_.get<ecs::AudioSourceComponent>(e);
                au && au->voice_handle != audio::kInvalidVoice) {
                audio_->stop_voice(au->voice_handle);
                au->voice_handle = audio::kInvalidVoice;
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
        if (auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
            rb && physics_.is_valid_body(rb->body_handle)) {
            physics_.destroy_body(rb->body_handle);
            rb->body_handle = physics::kInvalidBody;
        }
        if (streamer_ && streamer_->is_initialized()) {
            streamer_->notify_entity_destroyed(e);
        }
    };

    hooks.on_cleaning_stale_components = [this](ecs::Entity e, const scene::SaveEntitySnapshot& se) {
        if (!se.rigid_body || !se.collider) {
            if (auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                rb && physics_.is_valid_body(rb->body_handle)) {
                physics_.destroy_body(rb->body_handle);
                rb->body_handle = physics::kInvalidBody;
            }
        }
        if (!se.audio_source && audio_) {
            if (auto* au = world_.get<ecs::AudioSourceComponent>(e);
                au && au->voice_handle != audio::kInvalidVoice) {
                audio_->stop_voice(au->voice_handle);
                au->voice_handle = audio::kInvalidVoice;
                au->playing = false;
            }
        }
        if (!se.skinned_mesh && anim_) {
            anim_->unbind_entity(e);
        }
        if (!se.ai_agent && ai_) {
            ai_->unbind_agent(e);
        }
        if (!se.script && scripts_) {
            scripts_->unbind_entity(world_, e);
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

    hooks.restore_animation_state = [this](ecs::Entity e, const scene::SaveSkinnedState& sk) {
        if (!anim_) return;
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
                    if (li < snap.layers.size()) {
                        snap.layers[li].time_sec = ls.time_sec;
                        snap.layers[li].phase = ls.blend_phase;
                        snap.layers[li].weight = ls.weight;
                    }
                } else if (ls.layer_index >= 0x41472000u && ls.layer_index < 0x41473000u) {
                    const size_t pi = static_cast<size_t>(ls.layer_index - 0x41472000u);
                    if (pi < snap.params.size()) {
                        snap.params[pi].int_val = static_cast<int32_t>(ls.clip_index);
                        snap.params[pi].float_val = ls.param_1d;
                        snap.params[pi].bool_val = ls.playing;
                        snap.params[pi].trigger_pending = ls.looping;
                    }
                }
            }
            if (has_hdr) {
                ag->restore_snapshot(snap);
            }
            anim_->reset_pending_root_motion(e);
            (void)anim_->evaluate_anim_graph_pose(e, world_);
            return;
        }
        for (const scene::SaveAnimLayerState& ls : sk.layers) {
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
            }
        }
        anim_->reset_pending_root_motion(e);
    };

    hooks.restore_audio_state = [this](ecs::Entity e, const scene::SaveAudioState&) {
        if (!audio_) return;
        if (auto* au = world_.get<ecs::AudioSourceComponent>(e)) {
            if (au->voice_handle != audio::kInvalidVoice) {
                audio_->stop_voice(au->voice_handle);
                au->voice_handle = audio::kInvalidVoice;
            }
        }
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

    hooks.restore_physics_manifolds = [this](std::span<const scene::SavePhysicsManifold> manifolds) {
        if (manifolds.empty()) {
            return;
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
    };

    hooks.restore_ai_state = [this](ecs::Entity e, const scene::SaveAiAgentState& ais) {
        if (!config_.enable_ai) return;
        if (!ai_) {
            ai_ = std::make_unique<ai::AiSystem>();
        }
        plugin_manager_.attach_bt_registry(&ai_->leaf_registry());
        auto from_pid = [this](scene::EntityId pid) -> ecs::Entity {
            if (!pid.is_valid()) return ecs::Entity::null();
            auto it = entity_map_.by_id.find(pid);
            return (it != entity_map_.by_id.end() && world_.is_alive(it->second)) ? it->second : ecs::Entity::null();
        };
        ai_->restore_agent_save_state(e, ais, from_pid);
    };

    hooks.restore_cloth_state = [this](ecs::Entity e, const scene::SaveClothState& cls) {
        auto* cl = world_.get<ecs::ClothComponent>(e);
        if (!cl || cls.positions.empty()) return;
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
        (void)sim.restore_snapshot(snap);
        ++cl->gpu_state_revision;
    };

    hooks.restore_hair_state = [this](ecs::Entity e, const scene::SaveHairState& hrs) {
        auto* hr = world_.get<ecs::HairComponent>(e);
        if (!hr || hrs.positions.empty()) return;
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
        (void)sim.restore_snapshot(snap);
        ++hr->gpu_state_revision;
    };

    auto restore_res = scene::restore_save_state(save, world_, &entity_map_, hooks);
    if (!restore_res) {
        return std::unexpected(restore_res.error());
    }

    if (streamer_ && streamer_->is_initialized()) {
        streamer_->prune_dead_entities();
    }
    if (config_.enable_particles) {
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
        anim_->refresh_ik_and_skin_matrices(world_);
    }
    if (ai_) {
        ai_->perception().clear_pending_sounds();
        ai_->reclaim_orphaned_entities(world_);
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

    clock_.restore_state(
        save.meta.sim_time,
        save.meta.fixed_tick,
        save.meta.fixed_dt,
        save.meta.time_scale,
        save.meta.render_frame,
        save.meta.clock_accumulator,
        save.meta.paused);
    rng_seed_ = save.meta.rng_seed;

    // Restore Rank 24 cinematic sequence state (if saved) or cleanly clear active override
    if (save.meta.active_sequence) {
        const scene::SaveSequenceState& sq = *save.meta.active_sequence;
        std::optional<scene::SequenceDocument> doc_to_restore;
        std::filesystem::path next_seq_base_dir = sequence_base_dir_;
        if (sequence_player_.is_loaded() &&
            (sequence_player_.source_uri() == sq.sequence_uri ||
             (sq.sequence_uri.empty() && sequence_player_.document().name == sq.sequence_name))) {
            doc_to_restore = sequence_player_.document();
            if (next_seq_base_dir.empty() && !sq.sequence_uri.empty()) {
                const std::filesystem::path sp = resolve_uri_path(
                    sq.sequence_uri, scene_base_dir_, assets_.asset_database());
                next_seq_base_dir = sp.has_parent_path() ? sp.parent_path() : scene_base_dir_;
            }
        } else if (!sq.sequence_uri.empty()) {
            const std::filesystem::path sp = resolve_uri_path(
                sq.sequence_uri, scene_base_dir_, assets_.asset_database());
            if (auto loaded_seq = scene::load_stseq(sp)) {
                doc_to_restore = std::move(*loaded_seq);
                next_seq_base_dir = sp.parent_path();
            } else {
                return std::unexpected(loaded_seq.error());
            }
        }
        if (doc_to_restore) {
            wire_sequence_callbacks();
            if (auto rst = sequence_player_.restore_save_state(
                    sq, std::move(*doc_to_restore), world_, entity_map_); !rst) {
                return std::unexpected(rst.error());
            }
            sequence_base_dir_ = std::move(next_seq_base_dir);
            ecs::propagate_transforms(world_);
        }
    } else if (sequence_player_.is_loaded()) {
        sequence_player_.stop(world_);
        ecs::propagate_transforms(world_);
    }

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
    auto loaded = scene::load_save_file_with_fallback(path, migrators, format_hint);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    auto applied = apply_save_data(loaded->data, out_custom_bag);
    if (!applied) {
        return std::unexpected(applied.error());
    }
    return loaded;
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
    uint32_t cloth_hair_ticks_this_frame = 0u;
    active_fixed_substep_index_ = 0u;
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
            if (anim_ && anim_->has_root_motion_entities()) {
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
            replay_recorder_->record_checkpoint_if_due(tick, world_, physics_);
        }
        if (replay_player_ && replay_player_->is_loaded()) {
            (void)replay_player_->verify_checkpoint_if_present(tick, world_, physics_);
        }

        input_buffer_.end_fixed_step();
    });
    active_fixed_substep_index_ = 0u;
    physics_.clear_pending_frame_forces();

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
