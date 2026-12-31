#include "stratum/runtime/simulation_session.hpp"

#include "stratum/animation/gltf_skin.hpp"
#include "stratum/audio/audio_stream.hpp"
#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/particles/vfx_physics.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scripting/script_host.hpp"
#include "stratum/scripting/script_vm.hpp"
#include "stratum/terrain/foliage.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <unordered_set>
#include <utility>

namespace stratum::runtime {

namespace {

std::filesystem::path resolve_asset_root(const std::filesystem::path& dir_or_file) {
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

SimulationSession::~SimulationSession() {
    shutdown();
}

std::filesystem::path SimulationSession::resolve_uri_path(
    std::string_view uri,
    const std::filesystem::path& base_dir) const {
    if (uri.starts_with("asset://") && assets_.asset_database() != nullptr) {
        if (auto resolved = assets_.asset_database()->resolve_uri(uri, base_dir)) {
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

std::unique_ptr<animation::AnimationSystemCpu> SimulationSession::create_animation_system() const {
    std::unique_ptr<animation::AnimationSystemCpu> anim =
        anim_factory_ ? anim_factory_() : std::make_unique<animation::AnimationSystemCpu>();
    if (anim) {
        anim->set_defer_procedural_ik_to_post_physics(true);
        anim->set_motion_warp_physics_world(&physics_);
        anim->set_ik_raycast_callback([this](Vec3 origin, Vec3 dir, float max_dist) -> animation::IkRaycastHit {
            physics::QueryFilter filter{};
            filter.include_triggers = false;
            const physics::RaycastHit hit = physics_.raycast(origin, dir, max_dist, filter);
            return animation::IkRaycastHit{hit.hit, hit.point, hit.normal, hit.distance};
        });
    }
    return anim;
}

animation::AnimationSystemCpu* SimulationSession::ensure_animation_system() {
    if (!anim_ && config_.enable_animation) {
        anim_ = create_animation_system();
    }
    return anim_.get();
}

void SimulationSession::set_physics_event_observer(PhysicsEventObserver observer) {
    physics_event_observer_ = std::move(observer);
    if (physics_event_observer_) {
        physics_.set_collision_callback([this](const physics::ContactEvent& ev) {
            if (physics_event_observer_) {
                physics_event_observer_(ev);
            }
        });
        physics_.set_trigger_callback([this](const physics::ContactEvent& ev) {
            if (physics_event_observer_) {
                physics_event_observer_(ev);
            }
        });
    } else {
        physics_.set_collision_callback(nullptr);
        physics_.set_trigger_callback(nullptr);
    }
    // CharacterController::update_triggers() already forwards external trigger events to
    // physics_.trigger_callback_ when proxy_body_ == kInvalidBody, and PhysicsWorld::step_substep
    // emits them via physics_.trigger_callback_ when a proxy body is attached — keep CC callbacks
    // clear so every trigger event is delivered to physics_event_observer_ exactly once.
    for (auto& [name, cc] : controllers_) {
        (void)name;
        cc.set_trigger_callback(nullptr);
    }
}

void SimulationSession::ensure_owned_asset_database(const std::filesystem::path& dir_or_file) {
    if (assets_.asset_database() != nullptr && !using_owned_asset_db_) {
        return; // External AssetDatabase attached by caller (e.g. EditorApp / AuthoringSession)
    }
    const std::filesystem::path root = resolve_asset_root(dir_or_file);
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

Result<StagedCpuSubsystems> SimulationSession::stage_cpu_subsystems(
    const scene::SceneDocument& doc,
    const std::filesystem::path& base_dir,
    bool initialize_missing_systems,
    bool verify_external_deps) {
    StagedCpuSubsystems staged{};

    std::unordered_set<std::string> seen_skeletons;
    std::unordered_set<std::string> seen_audio;
    std::unordered_map<std::string, bool> seen_scripts;
    std::unordered_set<std::string> seen_anim_graphs;
    std::unordered_set<std::string> seen_behavior_trees;

    bool has_audio_binding = false;
    bool has_script_binding = false;
    bool has_ai_binding = false;

    std::error_code fs_ec;

    for (const scene::SceneEntity& se : doc.entities) {
        if (config_.enable_animation && se.skeleton && !se.skeleton->uri.empty()) {
            if (seen_skeletons.insert(se.skeleton->uri).second) {
                const std::filesystem::path p = resolve_uri_path(se.skeleton->uri, base_dir);
                if (!verify_external_deps && !std::filesystem::exists(p, fs_ec)) {
                    // Relaxed placeholder asset allowed when verify_external_deps == false
                } else {
                    auto sk_res = animation::load_gltf_skinned(p);
                    if (!sk_res) {
                        return std::unexpected(sk_res.error());
                    }
                    staged.skeletons.push_back(StagedCpuSubsystems::StagedSkeleton{
                        se.skeleton->uri,
                        std::move(*sk_res)
                    });
                }
            }
            if (!se.skeleton->anim_graph_uri.empty()) {
                const std::string ag_key = se.skeleton->uri + "|" + se.skeleton->anim_graph_uri;
                if (seen_anim_graphs.insert(ag_key).second) {
                    const animation::SkinnedMeshAsset* sk_asset = nullptr;
                    for (const auto& sk : staged.skeletons) {
                        if (sk.uri == se.skeleton->uri) {
                            sk_asset = &sk.asset;
                            break;
                        }
                    }
                    if (!sk_asset) {
                        if (verify_external_deps) {
                            return std::unexpected(make_error(
                                ErrorCode::NotFound,
                                "Missing staged skeleton for anim_graph: " + se.skeleton->anim_graph_uri));
                        }
                    } else {
                        const std::filesystem::path ag_path = resolve_uri_path(
                            se.skeleton->anim_graph_uri, base_dir);
                        if (verify_external_deps || std::filesystem::exists(ag_path, fs_ec)) {
                            auto ag_res = animation::load_stanim(ag_path);
                            if (!ag_res) {
                                return std::unexpected(ag_res.error());
                            }
                            auto comp_ag = animation::compile_anim_graph(
                                *ag_res, sk_asset->skeleton, sk_asset->clips);
                            if (!comp_ag) {
                                return std::unexpected(comp_ag.error());
                            }
                            staged.anim_graphs.push_back(StagedCpuSubsystems::StagedAnimGraph{
                                se.skeleton->uri,
                                se.skeleton->anim_graph_uri,
                                std::move(*comp_ag)
                            });
                        }
                    }
                }
            }
        }

        if (se.audio && !se.audio->uri.empty()) {
            has_audio_binding = true;
            const std::string key = (se.audio->streamed ? "S:" : "C:") + se.audio->uri;
            if (seen_audio.insert(key).second) {
                if (se.audio->streamed) {
                    const std::filesystem::path p = resolve_uri_path(se.audio->uri, base_dir);
                    if (verify_external_deps || std::filesystem::exists(p, fs_ec)) {
                        audio::StreamingAudioSource probe;
                        if (auto st = probe.open(p); !st) {
                            return std::unexpected(st.error());
                        }
                        probe.close();
                        staged.audio_streams.push_back(StagedCpuSubsystems::StagedAudioStream{
                            se.audio->uri,
                            p
                        });
                    }
                } else {
                    const bool is_proc_audio = se.audio->uri.starts_with("audio://") ||
                                               se.audio->uri.starts_with("proc://");
                    const std::filesystem::path resolved_p = resolve_uri_path(se.audio->uri, base_dir);
                    if (!verify_external_deps && !is_proc_audio && !std::filesystem::exists(resolved_p, fs_ec)) {
                        // Relaxed placeholder audio URI skipped
                    } else {
                        const std::string resolved_audio_uri = se.audio->uri.starts_with("asset://")
                            ? resolved_p.string()
                            : se.audio->uri;
                        auto clip_res = audio::load_audio_clip(resolved_audio_uri, base_dir);
                        if (!clip_res) {
                            return std::unexpected(clip_res.error());
                        }
                        staged.audio_clips.push_back(StagedCpuSubsystems::StagedAudioClip{
                            se.audio->uri,
                            std::move(*clip_res)
                        });
                    }
                }
            }
        }

        if (config_.enable_scripts && se.script && !se.script->uri.empty()) {
            has_script_binding = true;
            const std::filesystem::path p = resolve_uri_path(se.script->uri, base_dir);
            if (!verify_external_deps && !std::filesystem::exists(p, fs_ec)) {
                // Relaxed placeholder script skipped
            } else {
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
                        staged.scripts.push_back(StagedCpuSubsystems::StagedScript{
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
                        staged.scripts.push_back(StagedCpuSubsystems::StagedScript{
                            se.script->uri,
                            p,
                            false,
                            std::move(*prog_res)
                        });
                    }
                }
            }
        }

        if (config_.enable_ai && se.ai_agent) {
            has_ai_binding = true;
            if (!se.ai_agent->behavior_tree_uri.empty() &&
                seen_behavior_trees.insert(se.ai_agent->behavior_tree_uri).second) {
                const std::filesystem::path btp = resolve_uri_path(
                    se.ai_agent->behavior_tree_uri, base_dir);
                if (verify_external_deps || std::filesystem::exists(btp, fs_ec)) {
                    auto bt_res = ai::load_stbt(btp);
                    if (!bt_res) {
                        return std::unexpected(bt_res.error());
                    }
                    staged.behavior_trees.push_back(StagedCpuSubsystems::StagedBehaviorTree{
                        se.ai_agent->behavior_tree_uri,
                        std::move(*bt_res)
                    });
                }
            }
        }
    }

    // AudioSystem is needed whenever audio is explicitly enabled OR any audio/script/AI
    // binding exists (so spatial sound stimuli & voices behave identically across all surfaces).
    staged.need_audio = config_.enable_audio || has_audio_binding || has_script_binding || has_ai_binding;
    staged.need_ai = config_.enable_ai && has_ai_binding;

    if (initialize_missing_systems) {
        if (!staged.skeletons.empty() && !anim_) {
            staged.pending_anim = create_animation_system();
        }
        if (staged.need_audio && !audio_) {
            auto next_audio = std::make_unique<audio::AudioSystem>();
            audio::AudioConfig acfg{};
            acfg.headless = config_.headless_audio;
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

Status SimulationSession::commit_cpu_subsystems(StagedCpuSubsystems& staged,
                                                SceneTransitionMode mode) {
    physics_.set_gravity(Vec3(scene_doc_.settings.gravity));
    physics_.sync_from_ecs(world_);

    if (mode == SceneTransitionMode::ReplaceWorld) {
        particles_.clear();
    }
    if (config_.enable_particles) {
        particles_.sync_from_ecs(world_);
    }
    if (config_.enable_cloth_hair) {
        sync_world_cloth_meshes();
    }

    // 1. Animation subsystem (pure-CPU base or GPU-derived via factory)
    if (!staged.skeletons.empty()) {
        if (!anim_) {
            if (staged.pending_anim) {
                anim_ = std::move(staged.pending_anim);
            } else {
                anim_ = create_animation_system();
            }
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
    } else if (anim_) {
        anim_->shutdown();
        anim_.reset();
    }

    // 2. Audio subsystem (headless mixer when headless_audio == true)
    if (staged.need_audio) {
        if (!audio_) {
            if (staged.pending_audio) {
                audio_ = std::move(staged.pending_audio);
            } else {
                audio_ = std::make_unique<audio::AudioSystem>();
                audio::AudioConfig acfg{};
                acfg.headless = config_.headless_audio;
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
        sync_deterministic_audio_mode();
    } else if (audio_ && mode == SceneTransitionMode::ReplaceWorld) {
        audio_->shutdown();
        audio_.reset();
    }

    // 3. Scripting subsystem (VM + Blueprints + native modules)
    if (config_.enable_scripts && !staged.scripts.empty()) {
        (void)ensure_scripts();

        if (mode == SceneTransitionMode::ReconcileInPlace) {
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

    // 4. AI subsystem (Behavior Trees & Sight/Hearing Perception)
    if (staged.need_ai) {
        if (!ai_) {
            ai_ = std::make_unique<ai::AiSystem>();
            ai_->set_rng_seed(rng_seed_);
        }
        plugin_manager().attach_bt_registry(&ai_->leaf_registry());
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
                if (ai_->has_behavior_tree(btid)) {
                    if (auto st = ai_->bind_agent(ab.entity, btid); !st) {
                        return st;
                    }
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
        wire_ai_and_audio_callbacks();
    } else if (ai_) {
        plugin_manager().detach_bt_registry(&ai_->leaf_registry());
        if (audio_) {
            audio_->set_sound_stimulus_callback(nullptr);
        }
        ai_->shutdown();
        ai_.reset();
    }

    ecs::propagate_transforms(world_);
    if (config_.enable_cloth_hair) {
        sync_world_cloth_meshes();
    }
    if (config_.auto_step_character_controllers) {
        sync_character_controllers_from_ecs();
    } else {
        controllers_.clear();
        controller_vy_.clear();
    }
    if (physics_event_observer_) {
        physics_.set_collision_callback([this](const physics::ContactEvent& ev) {
            if (physics_event_observer_) {
                physics_event_observer_(ev);
            }
        });
        physics_.set_trigger_callback([this](const physics::ContactEvent& ev) {
            if (physics_event_observer_) {
                physics_event_observer_(ev);
            }
        });
    }
    if (mode == SceneTransitionMode::ReplaceWorld) {
        propagate_rng_seed_to_subsystems();
    }
    return {};
}

void SimulationSession::wire_ai_and_audio_callbacks() {
    if (!ai_) {
        return;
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

void SimulationSession::sync_world_cloth_meshes() {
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

std::string SimulationSession::entity_name_for(ecs::Entity e) const {
    if (!e.is_valid()) return {};
    if (const auto* nc = world_.get<ecs::NameComponent>(e)) {
        return std::string(nc->view());
    }
    for (const auto& [name, ent] : entity_map_.entities) {
        if (ent == e) {
            return name;
        }
    }
    return "entity_" + std::to_string(e.index);
}

void SimulationSession::sync_character_controllers_from_ecs() {
    std::unordered_set<std::string> alive_names;
    world_.each<ecs::CharacterControllerComponent>(
        [&](ecs::Entity e, ecs::CharacterControllerComponent& ccc) {
            const std::string ename = entity_name_for(e);
            alive_names.insert(ename);
            auto it = controllers_.find(ename);
            if (it == controllers_.end()) {
                physics::CharacterController cc(
                    physics::CharacterControllerDesc::from_component(ccc, e));
                if (const auto* tf = world_.get<ecs::TransformComponent>(e)) {
                    cc.set_position(Vec3(tf->position));
                }
                if (const auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                    rb && rb->body_handle != physics::kInvalidBody) {
                    cc.set_proxy_body(rb->body_handle);
                }
                controllers_.emplace(ename, std::move(cc));
                controller_vy_.emplace(ename, ccc.velocity.y);
            } else {
                if (const auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
                    rb && rb->body_handle != physics::kInvalidBody) {
                    it->second.set_proxy_body(rb->body_handle);
                }
            }
        });

    for (auto it = controllers_.begin(); it != controllers_.end();) {
        if (!alive_names.contains(it->first)) {
            controller_vy_.erase(it->first);
            it = controllers_.erase(it);
        } else {
            ++it;
        }
    }
}

void SimulationSession::reset_character_controllers_state() noexcept {
    controllers_.clear();
    controller_vy_.clear();
    if (config_.auto_step_character_controllers && has_scene_) {
        sync_character_controllers_from_ecs();
    }
}

physics::CharacterController* SimulationSession::find_character_controller(std::string_view name) noexcept {
    auto it = controllers_.find(std::string(name));
    return (it != controllers_.end()) ? &it->second : nullptr;
}

const physics::CharacterController* SimulationSession::find_character_controller(std::string_view name) const noexcept {
    auto it = controllers_.find(std::string(name));
    return (it != controllers_.end()) ? &it->second : nullptr;
}

Status SimulationSession::init(const SimulationSessionConfig& config) {
    // Preserve host custom systems registered before first init() so registration works
    // identically before or after init(); explicit shutdown() or re-init resets them cleanly.
    std::vector<ecs::SystemDesc> pre_init_custom_systems;
    if (!initialized_ && !custom_systems_.empty()) {
        pre_init_custom_systems = std::move(custom_systems_);
        custom_systems_.clear();
    }
    shutdown();
    if (!pre_init_custom_systems.empty()) {
        custom_systems_ = std::move(pre_init_custom_systems);
    }

    config_ = config;
    world_origin_ = make_world_origin_state(world_origin_config_);
    rng_seed_ = config_.rng_seed;
    propagate_rng_seed_to_subsystems();
    clock_.configure(config_.clock);
    clock_.reset();
    clock_.set_paused(config_.start_paused);
    input_buffer_.set_buffer_window(config_.input_buffer_window_sec);
    input_buffer_.clear();

    if (config_.enable_job_system) {
        job_system_ = std::make_unique<core::JobSystem>();
    }

    for (const std::filesystem::path& ppath : config_.plugin_paths) {
        if (auto pres = plugin_manager().load_plugin(ppath); !pres) {
            shutdown();
            return std::unexpected(pres.error());
        }
    }

    if (config_.enable_ui) {
        ui_ = std::make_unique<ui::UiContext>();
        if (auto st = ui_->init(); !st) {
            shutdown();
            return st;
        }
    }

    initialized_ = true;
    if (auto sst = rebuild_scheduler(); !sst) {
        shutdown();
        return sst;
    }

    if (!config_.scene_path.empty()) {
        if (auto st = load_scene_transactional(config_.scene_path, SceneTransitionMode::ReplaceWorld); !st) {
            shutdown();
            return st;
        }
    } else if (config_.enable_audio) {
        audio_ = std::make_unique<audio::AudioSystem>();
        audio::AudioConfig acfg{};
        acfg.headless = config_.headless_audio;
        if (auto st = audio_->init(acfg); !st) {
            shutdown();
            return st;
        }
        sync_deterministic_audio_mode();
    }

    return {};
}

void SimulationSession::set_rng_seed(uint64_t seed) noexcept {
    rng_seed_ = seed;
    propagate_rng_seed_to_subsystems();
}

void SimulationSession::propagate_rng_seed_to_subsystems() noexcept {
    physics_.set_rng_seed(rng_seed_);
    particles_.set_rng_seed(rng_seed_);
    if (ai_) {
        ai_->set_rng_seed(rng_seed_);
    }
    if (scripts_) {
        scripts_->set_rng_seed(rng_seed_);
    }
}

bool SimulationSession::is_replay_deterministic_session() const noexcept {
    return (replay_recorder_ != nullptr && replay_recorder_->is_recording()) ||
           (replay_player_ != nullptr && replay_player_->is_loaded());
}

void SimulationSession::sync_deterministic_audio_mode() noexcept {
    if (audio_ && audio_->is_initialized()) {
        audio_->set_deterministic_mode(is_replay_deterministic_session());
    }
}

void SimulationSession::set_replay_recorder(ReplayRecorder* recorder) noexcept {
    replay_recorder_ = recorder;
    sync_deterministic_audio_mode();
}

void SimulationSession::set_replay_player(ReplayPlayer* player) noexcept {
    replay_player_ = player;
    if (player != nullptr && !player->is_resumed()) {
        input_buffer_.clear();
    }
    replay_playback_active_ = false;
    sync_deterministic_audio_mode();
}

void SimulationSession::reset_simulation_for_play() noexcept {
    input_.clear_all();
    input_buffer_.clear();
    pending_drives_.clear();
    prefab_spawn_seq_ = 0ULL;
    physics_.clear_contact_cache();
    physics_.clear_pending_frame_forces();
    if (config_.enable_particles) {
        particles_.clear();
        particles_.sync_from_ecs(world_);
    }
    destruction_.clear(&world_, &physics_);
    env_interaction_.clear();
    if (ai_) {
        ai_->perception().clear_pending_sounds();
    }
    if (scripts_) {
        scripts_->restore_pending_custom_events({});
    }
    if (audio_ && audio_->is_initialized()) {
        world_.each<ecs::AudioSourceComponent>([&](ecs::Entity, ecs::AudioSourceComponent& au) {
            if (au.voice_handle != audio::kInvalidVoice) {
                audio_->stop_voice(au.voice_handle);
                au.voice_handle = audio::kInvalidVoice;
            }
        });
    }
    reset_character_controllers_state();
    plugin_manager().reset_all_plugin_states();
    propagate_rng_seed_to_subsystems();
    clock_.reset();
    clock_.set_paused(false);
    gameplay_debugger_.reset();
    sync_deterministic_audio_mode();
}

void SimulationSession::unload_active_scene() noexcept {
    sequence_player_.unload(&world_);
    sequence_base_dir_.clear();
    detach_world_partition();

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
        plugin_manager().detach_bt_registry(&ai_->leaf_registry());
        ai_->shutdown();
        ai_.reset();
    }
    if (anim_) {
        anim_->shutdown();
        anim_.reset();
    }

    controllers_.clear();
    controller_vy_.clear();
    pending_drives_.clear();
    particles_.clear();
    physics_.clear();
    world_.clear();
    entity_map_ = scene::EntityMap{};
    base_scene_entity_ids_.clear();
    scene_doc_ = scene::SceneDocument{};
    scene_path_.clear();
    scene_base_dir_.clear();
    active_scene_hash_ = 0ULL;
    prefab_spawn_seq_ = 0ULL;
    plugin_manager().reset_all_plugin_states();
    propagate_rng_seed_to_subsystems();
    clock_.reset_accumulator();
    input_buffer_.clear();
    destruction_.clear(&world_, &physics_);
    env_interaction_.clear();
    reset_world_origin();
    has_scene_ = false;
}

void SimulationSession::shutdown() noexcept {
    detach_world_partition();
    destruction_.clear(&world_, &physics_);
    env_interaction_.clear();
    gameplay_debugger_.clear();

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
        plugin_manager().detach_bt_registry(&ai_->leaf_registry());
        ai_->shutdown();
        ai_.reset();
    }
    if (external_plugin_manager_ == nullptr) {
        plugin_manager_.unload_all();
    }
    if (anim_) {
        anim_->shutdown();
        anim_.reset();
    }

    sequence_player_.unload(&world_);
    sequence_event_callback_ = nullptr;
    sequence_base_dir_.clear();
    controllers_.clear();
    controller_vy_.clear();
    pending_drives_.clear();
    particles_.clear();
    physics_.clear();
    world_.clear();
    assets_.clear();
    if (using_owned_asset_db_) {
        assets_.set_asset_database(nullptr);
        owned_asset_db_.clear();
        using_owned_asset_db_ = false;
    }

    job_system_.reset();
    scheduler_.clear();
    custom_systems_.clear();
    active_step_ = ActiveStepState{};
    synced_plugin_manager_ptr_ = nullptr;
    synced_plugin_systems_rev_ = 0ULL;
    scheduler_built_ = false;

    scene_doc_ = scene::SceneDocument{};
    entity_map_ = scene::EntityMap{};
    base_scene_entity_ids_.clear();
    scene_path_.clear();
    scene_base_dir_.clear();
    active_scene_hash_ = 0ULL;
    prefab_spawn_seq_ = 0ULL;
    clock_.clear_target_tick();
    clock_.reset();
    input_buffer_.clear();
    before_fixed_tick_callback_ = nullptr;
    replay_recorder_ = nullptr;
    replay_player_ = nullptr;
    replay_playback_active_ = false;
    crowd_ = nullptr;
    active_fixed_substep_index_ = 0u;
    has_scene_ = false;
    initialized_ = false;
}

Status SimulationSession::load_scene_transactional(const std::filesystem::path& scene_path,
                                                   SceneTransitionMode mode,
                                                   const scene::ReconcileOptions& reconcile_opts,
                                                   bool verify_external_deps,
                                                   const std::function<void()>& on_before_unload) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }
    auto doc_res = scene::load_stscene(scene_path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    return load_scene_document_transactional(
        *doc_res, scene_path.parent_path(), mode, reconcile_opts, verify_external_deps, scene_path, on_before_unload);
}

Status SimulationSession::load_scene_document_transactional(
    const scene::SceneDocument& doc,
    const std::filesystem::path& base_dir,
    SceneTransitionMode mode,
    const scene::ReconcileOptions& reconcile_opts,
    bool verify_external_deps,
    const std::filesystem::path& source_path,
    const std::function<void()>& on_before_unload) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }

    // Stage candidate AssetDatabase if using owned DB so failed loads leave active DB untouched.
    const assets::AssetDatabase* prev_db = assets_.asset_database();
    std::unique_ptr<assets::AssetDatabase> candidate_db;
    struct DbRestoreGuard {
        assets::AssetRegistry* reg = nullptr;
        const assets::AssetDatabase* prev = nullptr;
        bool armed = false;
        ~DbRestoreGuard() {
            if (armed && reg) {
                reg->set_asset_database(prev);
            }
        }
    } db_restore{&assets_, prev_db, false};

    if (prev_db == nullptr || using_owned_asset_db_) {
        const std::filesystem::path probe_path = !source_path.empty() ? source_path : base_dir;
        const std::filesystem::path root = resolve_asset_root(probe_path);
        std::error_code ec;
        if (!root.empty() && std::filesystem::exists(root, ec) && std::filesystem::is_directory(root, ec)) {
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
            if (candidate_db->scan(root, false)) {
                assets_.set_asset_database(candidate_db.get());
                db_restore.armed = true;
            } else {
                candidate_db.reset();
            }
        }
    }

    auto staged_scene_res = scene::StagedScene::stage_document(doc, assets_, base_dir, verify_external_deps);
    if (!staged_scene_res) {
        return std::unexpected(staged_scene_res.error());
    }

    auto staged_subs_res = stage_cpu_subsystems(
        staged_scene_res->expanded_document(), base_dir, true, verify_external_deps);
    if (!staged_subs_res) {
        staged_scene_res->rollback();
        return std::unexpected(staged_subs_res.error());
    }

    const bool do_reconcile = (mode == SceneTransitionMode::ReconcileInPlace) && has_scene_;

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

        std::unordered_set<uint64_t> merged_protected_ids;
        scene::ReconcileOptions effective_reconcile_opts = reconcile_opts;
        if (reconcile_opts.protected_entities) {
            merged_protected_ids.insert(
                reconcile_opts.protected_entities->begin(),
                reconcile_opts.protected_entities->end());
        }
        if (streamer_ && streamer_->is_initialized()) {
            streamer_->collect_owned_entity_packed_ids(merged_protected_ids);
        }
        if (!merged_protected_ids.empty()) {
            effective_reconcile_opts.protected_entities = &merged_protected_ids;
        }

        if (auto st = staged_scene_res->commit_reconcile(
                scene_doc_, world_, entity_map_, effective_reconcile_opts); !st) {
            return st;
        }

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

        if (auto st = commit_cpu_subsystems(*staged_subs_res, SceneTransitionMode::ReconcileInPlace); !st) {
            return st;
        }
    } else {
        ecs::World next_world;
        auto map_res = staged_scene_res->commit_instantiate(next_world);
        if (!map_res) {
            return std::unexpected(map_res.error());
        }

        if (has_scene_ && on_before_unload) {
            on_before_unload();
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

        if (auto st = commit_cpu_subsystems(*staged_subs_res, SceneTransitionMode::ReplaceWorld); !st) {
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

    return {};
}

Status SimulationSession::load_scene(const std::filesystem::path& scene_path) {
    return load_scene_transactional(scene_path, SceneTransitionMode::ReplaceWorld);
}

Status SimulationSession::load_scene_document(const scene::SceneDocument& doc,
                                              const std::filesystem::path& base_dir,
                                              bool verify_external_deps) {
    return load_scene_document_transactional(
        doc, base_dir, SceneTransitionMode::ReplaceWorld, {}, verify_external_deps);
}

SimulationStateHashContext SimulationSession::simulation_state_hash_context() const noexcept {
    SimulationStateHashContext ctx{};
    ctx.world = &world_;
    ctx.physics = &physics_;
    ctx.particles = config_.enable_particles ? &particles_ : nullptr;
    ctx.ai = ai_.get();
    ctx.scripts = scripts_.get();
    ctx.sequence_player = &sequence_player_;
    ctx.crowd = crowd_;
    ctx.audio = (audio_ && audio_->is_initialized() && audio_->has_active_logical_voices())
        ? audio_.get()
        : nullptr;
    ctx.ui = nullptr; // Opt-in via explicit SimulationStateHashContext::ui (headless replays may omit HUD widgets)
    ctx.world_streamer = (streamer_ && streamer_->is_initialized()) ? streamer_.get() : nullptr;
    ctx.clock = &clock_;
    ctx.input_buffer = &input_buffer_;
    ctx.plugins = plugin_manager().has_state_hash_hooks() ? &plugin_manager() : nullptr;
    ctx.controller_vy = controller_vy_.empty() ? nullptr : &controller_vy_;
    ctx.prefab_spawn_seq = prefab_spawn_seq_;
    ctx.world_origin = world_origin_.is_default_origin() ? nullptr : &world_origin_;
    ctx.destruction = destruction_.empty() ? nullptr : &destruction_;
    ctx.env_interaction = env_interaction_.empty() ? nullptr : &env_interaction_;
    ctx.set_anim(anim_.get());
    return ctx;
}

Result<world::DestructionImpactResult> SimulationSession::apply_destruction_impact(
    ecs::Entity entity,
    Vec3 hit_world_pos,
    float radius_m,
    float damage,
    float blast_impulse) {
    auto res = destruction_.apply_impact_damage(
        entity, hit_world_pos, radius_m, damage, blast_impulse,
        world_, physics_, &assets_, navmesh_, nav_obstacles_,
        &env_interaction_, clock_.fixed_tick());
    if (res.has_value() && gameplay_debugger_.is_enabled() &&
        gameplay_debugger_.config().capture_destruction) [[unlikely]] {
        const std::string tag = res->navmesh_breached_now
            ? "fracture_nav_breach"
            : ((res->chunks_collapsed_unsupported > 0u) ? "fracture_collapse" : "fracture");
        const std::string detail = std::format(
            "direct={} collapsed={} debris={} nav_breach={}",
            res->chunks_fractured_direct,
            res->chunks_collapsed_unsupported,
            res->debris_spawned,
            res->navmesh_breached_now ? "true" : "false");
        (void)record_gameplay_event(
            GameplayEventCategory::Destruction,
            entity,
            tag,
            detail,
            damage,
            ecs::Entity::null(),
            hit_world_pos);
    }
    return res;
}

uint64_t SimulationSession::compute_simulation_state_hash() const noexcept {
    return runtime::compute_simulation_state_hash(simulation_state_hash_context());
}

Status SimulationSession::start_replay_recording(ReplayRecorder* recorder,
                                                 uint32_t checkpoint_interval) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }
    if (recorder == nullptr) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "ReplayRecorder pointer is null"));
    }
    if (clock_.fixed_tick() == 0ULL) {
        propagate_rng_seed_to_subsystems();
    }
    recorder->begin(rng_seed_, clock_.fixed_dt(), active_scene_hash_, checkpoint_interval);
    replay_recorder_ = recorder;
    sync_deterministic_audio_mode();
    return {};
}

Status SimulationSession::start_replay_playback(ReplayPlayer* player,
                                                std::optional<uint64_t> expected_scene_hash,
                                                std::optional<uint64_t> expected_seed) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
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
        sync_deterministic_audio_mode();
        return st;
    }
    replay_player_ = player;
    if (!player->is_resumed()) {
        input_buffer_.clear();
        if (clock_.fixed_tick() == 0ULL) {
            propagate_rng_seed_to_subsystems();
        }
    }
    replay_playback_active_ = true;
    sync_deterministic_audio_mode();
    return {};
}

Status SimulationSession::verify_active_replay_complete(bool allow_empty_checkpoints) {
    if (replay_player_ == nullptr || !replay_player_->is_loaded()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "No active loaded ReplayPlayer attached to SimulationSession"));
    }
    return replay_player_->finalize_verification(allow_empty_checkpoints);
}

Status SimulationSession::ensure_replay_playback_validated() {
    sync_deterministic_audio_mode();
    const bool replaying = (replay_player_ != nullptr && replay_player_->is_loaded());
    if (!replaying) {
        replay_playback_active_ = false;
        return {};
    }
    if (!replay_playback_active_) {
        if (!replay_player_->verify_result().header_validated) {
            if (auto hst = replay_player_->validate_header(
                    active_scene_hash_, clock_.fixed_dt(), rng_seed_); !hst) {
                return hst;
            }
        } else {
            const auto& vr = replay_player_->verify_result();
            if (!vr.scene_hash_matched || !vr.fixed_dt_matched || !vr.seed_matched) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    vr.mismatch_reason.empty() ? "Replay header validation failed" : vr.mismatch_reason));
            }
        }
        if (!replay_player_->is_resumed()) {
            input_buffer_.clear();
        }
        replay_playback_active_ = true;
    }
    return {};
}

void SimulationSession::step_managed_character_controllers(float step_dt) {
    if (controllers_.empty()) {
        return;
    }

    std::vector<std::string> cc_names;
    cc_names.reserve(controllers_.size());
    for (const auto& [name, _] : controllers_) {
        cc_names.push_back(name);
    }
    std::sort(cc_names.begin(), cc_names.end());

    for (const std::string& cname : cc_names) {
        auto& cc = controllers_.at(cname);
        bool has_explicit_vel = false;
        Vec3 desired_vel = Vec3::zero();
        for (const auto& d : pending_drives_) {
            if (d.entity == cname && d.has_move_vel) {
                desired_vel = Vec3(d.move_vel);
                has_explicit_vel = true;
                break;
            }
        }
        if (!has_explicit_vel) {
            float& vy = controller_vy_[cname];
            if (cc.is_grounded() && vy < 0.0f) {
                vy = -0.5f;
            } else {
                vy += physics_.gravity().y * step_dt;
            }
            desired_vel = Vec3(0.0f, vy, 0.0f);
        }

        const auto mres = cc.move(physics_, desired_vel, step_dt);
        if (!has_explicit_vel && mres.grounded) {
            controller_vy_[cname] = 0.0f;
        }
        if (auto eit = entity_map_.entities.find(cname);
            eit != entity_map_.entities.end() && world_.is_alive(eit->second)) {
            auto* tf = world_.get<ecs::TransformComponent>(eit->second);
            auto* ccc = world_.get<ecs::CharacterControllerComponent>(eit->second);
            if (tf && ccc) {
                cc.sync_to_ecs(*tf, *ccc);
            }
        }
    }
}

void SimulationSession::mix_headless_audio(float fixed_dt) noexcept {
    if (!audio_ || !audio_->is_initialized() || !audio_->is_headless()) {
        return;
    }
    const double exact_frames = std::max(1.0, static_cast<double>(fixed_dt) *
                                              static_cast<double>(audio_->sample_rate()));
    uint32_t remaining = static_cast<uint32_t>(
        std::clamp<int64_t>(std::llround(exact_frames), 1, 4096));
    float mix_scratch[512 * 2]{};
    while (remaining > 0u) {
        const uint32_t chunk = std::min(remaining, 512u);
        audio_->render_frames(mix_scratch, chunk);
        remaining -= chunk;
    }
}

Status SimulationSession::add_custom_system(ecs::SystemDesc desc) {
    if (desc.name.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Custom system name must not be empty"));
    }
    if (!desc.execute_fn) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Custom system '" + desc.name + "' requires a valid execute_fn"));
    }
    if (static_cast<size_t>(desc.phase) >= ecs::kSystemPhaseCount) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Custom system '" + desc.name + "' has invalid SystemPhase"));
    }
    for (const ecs::SystemDesc& existing : custom_systems_) {
        if (existing.name == desc.name) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Duplicate custom system name registered: '" + desc.name + "'"));
        }
    }

    custom_systems_.push_back(std::move(desc));
    if (initialized_) {
        if (auto st = rebuild_scheduler(); !st) {
            custom_systems_.pop_back();
            return st;
        }
    } else {
        scheduler_built_ = false;
    }
    return {};
}

bool SimulationSession::remove_custom_system(std::string_view name) {
    for (size_t i = 0u; i < custom_systems_.size(); ++i) {
        if (custom_systems_[i].name == name) {
            custom_systems_.erase(custom_systems_.begin() + static_cast<ptrdiff_t>(i));
            scheduler_built_ = false;
            if (initialized_) {
                if (!rebuild_scheduler()) {
                    scheduler_.clear();
                    scheduler_built_ = false;
                }
            } else {
                scheduler_.clear();
            }
            return true;
        }
    }
    return false;
}

void SimulationSession::clear_custom_systems() {
    if (custom_systems_.empty()) {
        return;
    }
    custom_systems_.clear();
    scheduler_built_ = false;
    if (initialized_) {
        if (!rebuild_scheduler()) {
            scheduler_.clear();
            scheduler_built_ = false;
        }
    } else {
        scheduler_.clear();
    }
}

bool SimulationSession::has_custom_system(std::string_view name) const noexcept {
    for (const ecs::SystemDesc& cs : custom_systems_) {
        if (cs.name == name) {
            return true;
        }
    }
    return false;
}

Status SimulationSession::ensure_scheduler_synced() {
    const plugin::PluginManager* pm = &plugin_manager();
    const uint64_t rev = pm->systems_revision();
    if (!scheduler_built_ || synced_plugin_manager_ptr_ != pm || synced_plugin_systems_rev_ != rev) {
        return rebuild_scheduler();
    }
    return {};
}

Status SimulationSession::rebuild_scheduler() {
    ecs::SystemScheduler next;
    auto reg = [&](ecs::SystemDesc d) -> Status {
        return next.add_system(std::move(d));
    };

    const auto plugin_systems = plugin_manager().registered_systems();
    auto add_custom_systems_for_phase = [&](ecs::SystemPhase phase) -> Status {
        for (const ecs::SystemDesc& cs : custom_systems_) {
            if (cs.phase != phase) continue;
            if (auto st = reg(cs); !st) {
                return st;
            }
        }
        return {};
    };
    auto add_plugin_systems_for_phase = [&](ecs::SystemPhase phase,
                                            bool legacy_only,
                                            bool scheduled_only) -> Status {
        for (const plugin::RegisteredPluginSystemInfo& ps : plugin_systems) {
            if (ps.phase != phase || !ps.fn) continue;
            if (legacy_only && !ps.exclusive) continue;
            if (scheduled_only && ps.exclusive) continue;

            ecs::SystemDesc pd{};
            pd.name = ps.name;
            pd.phase = ps.phase;
            pd.read_components = ps.read_components;
            pd.write_components = ps.write_components;
            pd.read_resources = ps.read_resources;
            pd.write_resources = ps.write_resources;
            pd.component_labels = ps.component_labels;
            pd.resource_labels = ps.resource_labels;
            pd.before = ps.before;
            pd.after = ps.after;
            pd.main_thread_only = ps.main_thread_only;
            pd.exclusive = ps.exclusive;
            StratumPluginSystemFn fn = ps.fn;
            void* ud = ps.user_data;
            pd.execute_fn = [this, fn, ud](ecs::SystemContext& ctx) {
                StratumPluginSystemContext sctx{};
                sctx.dt = ctx.dt;
                sctx.sim_time = ctx.sim_time;
                sctx.fixed_tick = ctx.tick;
                sctx.entity_count = active_step_.step_entity_count;
                sctx.runtime_opaque = active_step_.plugin_host;
                fn(&sctx, ud);
            };
            if (auto st = reg(std::move(pd)); !st) {
                return st;
            }
        }
        return {};
    };

    // ==================== Phase 0: FixedPrePhysics ====================
    if (auto st = reg(ecs::SystemBuilder("SequencePlayer", ecs::SystemPhase::FixedPrePhysics)
            .writes<ecs::TransformComponent>()
            .write_resource("SequencePlayer")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (sequence_player_.is_active()) {
                    sequence_player_.step(ctx.dt, world_, entity_map_, false, 1.0f);
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("AnimationUpdate", ecs::SystemPhase::FixedPrePhysics)
            .writes<ecs::SkinnedMeshComponent, ecs::TransformComponent>()
            .write_resource("AnimationSystem")
            .after("SequencePlayer")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (anim_) {
                    anim_->update(world_, ctx.dt);
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("ScriptUpdate", ecs::SystemPhase::FixedPrePhysics)
            .writes<ecs::TransformComponent, ecs::ScriptComponent>()
            .read_resource("Input")
            .write_resource("ScriptSystem")
            .write_resource("PhysicsWorld")
            .write_resource("AudioSystem")
            .after("AnimationUpdate")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (scripts_) {
                    scripts_->update(world_, physics_, input_buffer_.fixed_step_input(), audio_.get(), ctx.dt);
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("AiUpdate", ecs::SystemPhase::FixedPrePhysics)
            .writes<ecs::AiAgentComponent, ecs::TransformComponent>()
            .write_resource("AiSystem")
            .write_resource("PhysicsWorld")
            .write_resource("CrowdManager")
            .after("ScriptUpdate")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (ai_) {
                    ai_->update(world_, &physics_, crowd_, ctx.dt);
                }
            }).build()); !st) return st;

    // Plugin FixedPrePhysics systems (legacy v1 exclusive systems preserve exact step-2e slot;
    // scheduled plugin systems with disjoint access sets parallelize automatically!)
    if (auto st = add_plugin_systems_for_phase(ecs::SystemPhase::FixedPrePhysics, true, false); !st) return st;
    if (auto st = add_plugin_systems_for_phase(ecs::SystemPhase::FixedPrePhysics, false, true); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("EntityDrives", ecs::SystemPhase::FixedPrePhysics)
            .reads<ecs::RigidBodyDescComponent>()
            .read_resource("Input")
            .write_resource("PhysicsWorld")
            .after("AiUpdate")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext&) {
                if (!pending_drives_.empty()) {
                    for (auto& d : pending_drives_) {
                        if (!d.has_force && !d.has_impulse) continue;
                        const bool fire_impulse = d.has_impulse;
                        d.has_impulse = false;
                        auto eit = entity_map_.entities.find(d.entity);
                        if (eit == entity_map_.entities.end() || !world_.is_alive(eit->second)) continue;
                        const auto* rb = world_.get<ecs::RigidBodyDescComponent>(eit->second);
                        if (!rb || rb->body_handle == physics::kInvalidBody) continue;
                        if (d.has_force) {
                            physics_.apply_force(rb->body_handle, Vec3(d.force));
                        }
                        if (fire_impulse) {
                            physics_.apply_impulse(rb->body_handle, Vec3(d.impulse));
                        }
                    }
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("CharacterControllers", ecs::SystemPhase::FixedPrePhysics)
            .writes<ecs::CharacterControllerComponent, ecs::TransformComponent>()
            .write_resource("PhysicsWorld")
            .after("EntityDrives")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (config_.auto_step_character_controllers) {
                    step_managed_character_controllers(ctx.dt);
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("HostFixedUpdate", ecs::SystemPhase::FixedPrePhysics)
            .write_resource("PhysicsWorld")
            .write_resource("HostCallbacks")
            .after("CharacterControllers")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (active_step_.cbs && active_step_.cbs->on_fixed_update) {
                    active_step_.cbs->on_fixed_update(ctx.dt);
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("PhysicsSyncFromEcs", ecs::SystemPhase::FixedPrePhysics)
            .reads<ecs::TransformComponent, ecs::RigidBodyDescComponent, ecs::ColliderDescComponent>()
            .write_resource("PhysicsWorld")
            .after("HostFixedUpdate")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext&) {
                physics_.sync_from_ecs(world_);
            }).build()); !st) return st;

    if (auto st = add_custom_systems_for_phase(ecs::SystemPhase::FixedPrePhysics); !st) return st;

    // ==================== Phase 1: FixedPhysics ====================
    if (auto st = reg(ecs::SystemBuilder("PhysicsSyncToEcs", ecs::SystemPhase::FixedPhysics)
            .writes<ecs::TransformComponent, ecs::RigidBodyDescComponent>()
            .read_resource("PhysicsWorld")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext&) {
                physics_.sync_to_ecs(world_);
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("ScriptContactEvents", ecs::SystemPhase::FixedPhysics)
            .writes<ecs::TransformComponent, ecs::ScriptComponent>()
            .read_resource("PhysicsWorld")
            .write_resource("ScriptSystem")
            .write_resource("AudioSystem")
            .after("PhysicsSyncToEcs")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (!scripts_) return;
                auto dispatch_ev = [&](const physics::ContactEvent& ev) {
                    if (ev.type != physics::ContactEventType::Enter) return;
                    if (ev.is_trigger) {
                        if (ev.entity_a.is_valid()) {
                            scripts_->dispatch_trigger_enter(
                                world_, physics_, input_buffer_.fixed_step_input(), audio_.get(),
                                ev.entity_a, ev.entity_b, ctx.dt);
                        }
                        if (ev.entity_b.is_valid()) {
                            scripts_->dispatch_trigger_enter(
                                world_, physics_, input_buffer_.fixed_step_input(), audio_.get(),
                                ev.entity_b, ev.entity_a, ctx.dt);
                        }
                    } else {
                        if (ev.entity_a.is_valid()) {
                            scripts_->dispatch_collision(
                                world_, physics_, input_buffer_.fixed_step_input(), audio_.get(),
                                ev.entity_a, ev.entity_b, ev.impulse, ctx.dt);
                        }
                        if (ev.entity_b.is_valid()) {
                            scripts_->dispatch_collision(
                                world_, physics_, input_buffer_.fixed_step_input(), audio_.get(),
                                ev.entity_b, ev.entity_a, ev.impulse, ctx.dt);
                        }
                    }
                };
                for (const physics::ContactEvent& ev : physics_.last_step_events()) {
                    dispatch_ev(ev);
                }
                if (config_.auto_step_character_controllers && !controllers_.empty()) {
                    std::vector<std::string> cc_names;
                    cc_names.reserve(controllers_.size());
                    for (const auto& [name, _] : controllers_) cc_names.push_back(name);
                    std::sort(cc_names.begin(), cc_names.end());
                    for (const std::string& cname : cc_names) {
                        const auto& cc = controllers_.at(cname);
                        if (cc.proxy_body() != physics::kInvalidBody && physics_.is_valid_body(cc.proxy_body())) {
                            continue;
                        }
                        for (const physics::ContactEvent& ev : cc.last_trigger_events()) {
                            dispatch_ev(ev);
                        }
                    }
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("HostPostPhysics", ecs::SystemPhase::FixedPhysics)
            .write_resource("HostCallbacks")
            .write_resource("PhysicsWorld")
            .after("ScriptContactEvents")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (active_step_.cbs && active_step_.cbs->on_post_physics) {
                    active_step_.cbs->on_post_physics(ctx.dt);
                }
            }).build()); !st) return st;

    if (auto st = add_plugin_systems_for_phase(ecs::SystemPhase::FixedPhysics, false, false); !st) return st;
    if (auto st = add_custom_systems_for_phase(ecs::SystemPhase::FixedPhysics); !st) return st;

    // ==================== Phase 2: FixedPostPhysics ====================
    if (auto st = reg(ecs::SystemBuilder("TransformPropagation", ecs::SystemPhase::FixedPostPhysics)
            .reads<ecs::HierarchyComponent>()
            .writes<ecs::TransformComponent>()
            .main_thread_only(true)
            .execute([this](ecs::SystemContext&) {
                ecs::propagate_transforms(world_);
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("AnimationPostPhysicsRefresh", ecs::SystemPhase::FixedPostPhysics)
            .reads<ecs::TransformComponent>()
            .writes<ecs::SkinnedMeshComponent>()
            .write_resource("AnimationSystem")
            .after("TransformPropagation")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (anim_) {
                    anim_->refresh_ik_and_skin_matrices(world_, ctx.dt);
                }
            }).build()); !st) return st;

    // Parallel Wave in FixedPostPhysics: ClothSim || HairSim || ParticleSim
    // All three read immutable post-propagation Transforms/Hierarchy/Skeletons and mutate disjoint targets!
    if (auto st = reg(ecs::SystemBuilder("ClothSim", ecs::SystemPhase::FixedPostPhysics)
            .reads<ecs::TransformComponent, ecs::HierarchyComponent, ecs::NameComponent, ecs::SkinnedMeshComponent>()
            .writes<ecs::ClothComponent>()
            .read_resource("PhysicsWorld")
            .read_resource("AnimationSystem")
            .after("AnimationPostPhysicsRefresh")
            .main_thread_only(false)
            .execute([this](ecs::SystemContext& ctx) {
                if (config_.enable_cloth_hair) {
                    physics::step_world_cloth(world_, &physics_, ctx.dt,
                                              Vec3(scene_doc_.settings.gravity),
                                              active_step_.cloth_bone_lookup,
                                              active_step_.cloth_bone_index_lookup);
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("HairSim", ecs::SystemPhase::FixedPostPhysics)
            .reads<ecs::TransformComponent, ecs::HierarchyComponent, ecs::NameComponent, ecs::SkinnedMeshComponent>()
            .writes<ecs::HairComponent>()
            .read_resource("AnimationSystem")
            .after("AnimationPostPhysicsRefresh")
            .main_thread_only(false)
            .execute([this](ecs::SystemContext& ctx) {
                if (config_.enable_cloth_hair) {
                    physics::step_world_hair(world_, ctx.dt,
                                             Vec3(scene_doc_.settings.gravity),
                                             active_step_.cloth_bone_lookup,
                                             active_step_.cloth_bone_index_lookup,
                                             rng_seed_);
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("ParticleSim", ecs::SystemPhase::FixedPostPhysics)
            .reads<ecs::TransformComponent, ecs::HierarchyComponent, ecs::NameComponent, ecs::ParticleEmitterComponent>()
            .write_resource("ParticleSystem")
            .after("AnimationPostPhysicsRefresh")
            .main_thread_only(false)
            .execute([this](ecs::SystemContext& ctx) {
                if (config_.enable_particles) {
                    particles::VfxPhysicsWorldQueryState qstate{};
                    qstate.world = &physics_;
                    const particles::VfxCollisionQuery phys_q =
                        particles::make_physics_vfx_collision_query(qstate);
                    particles_.step(world_, ctx.dt, Vec3(scene_doc_.settings.gravity), &phys_q);
                }
            }).build()); !st) return st;

    // Deterministic fixed-step cloth mesh/sim sync (runs strictly after parallel Cloth/Hair/Particle wave
    // so MeshRendererComponent attachment is identical across 30/60/120/240 FPS and GPU vs headless).
    if (auto st = reg(ecs::SystemBuilder("ClothMeshSync", ecs::SystemPhase::FixedPostPhysics)
            .reads<ecs::TransformComponent>()
            .writes<ecs::ClothComponent, ecs::MeshRendererComponent>()
            .write_resource("AssetRegistry")
            .after("ClothSim")
            .after("HairSim")
            .after("ParticleSim")
            .before("CrowdUpdate")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext&) {
                if (config_.enable_cloth_hair) {
                    sync_world_cloth_meshes();
                }
            }).build()); !st) return st;

    // CrowdUpdate writes TransformComponent -> scheduler automatically serializes AFTER parallel Cloth/Hair/Particle wave!
    if (auto st = reg(ecs::SystemBuilder("CrowdUpdate", ecs::SystemPhase::FixedPostPhysics)
            .writes<ecs::NavAgentComponent, ecs::TransformComponent>()
            .write_resource("CrowdManager")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (crowd_ && config_.auto_step_crowd) {
                    crowd_->update(ctx.dt);
                    crowd_->sync_to_ecs(world_);
                }
            }).build()); !st) return st;

    // P2 Rank 17: Deterministic fixed-step destruction debris lifetime & environmental interaction
    // spring-back/ripples. Scheduled strictly between CrowdUpdate and AudioUpdate so it never
    // serializes custom host/plugin parallel waves scheduled `.after("AudioUpdate")` that read TransformComponent.
    if (auto st = reg(ecs::SystemBuilder("DestructionEnvUpdate", ecs::SystemPhase::FixedPostPhysics)
            .writes<ecs::TransformComponent, ecs::RigidBodyDescComponent>()
            .write_resource("PhysicsWorld")
            .write_resource("DestructionSystem")
            .after("CrowdUpdate")
            .before("AudioUpdate")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (!destruction_.empty()) {
                    destruction_.step(ctx.dt, world_, physics_, &env_interaction_, ctx.tick);
                }
                if (!env_interaction_.empty()) {
                    env_interaction_.step(ctx.dt);
                }
            }).build()); !st) return st;

    // AudioUpdate reads TransformComponent -> scheduler automatically serializes AFTER DestructionEnvUpdate!
    if (auto st = reg(ecs::SystemBuilder("AudioUpdate", ecs::SystemPhase::FixedPostPhysics)
            .reads<ecs::TransformComponent, ecs::NameComponent>()
            .writes<ecs::AudioSourceComponent>()
            .write_resource("AudioSystem")
            .write_resource("AiSystem")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (audio_ && audio_->is_initialized()) {
                    audio_->update(world_, ctx.dt);
                    if (audio_->is_headless()) {
                        mix_headless_audio(ctx.dt);
                    }
                }
            }).build()); !st) return st;

    // Deterministic fixed-step WorldStreamer & UI stepping during replay or deterministic_sync sessions.
    if (auto st = reg(ecs::SystemBuilder("DeterministicStreamerUpdate", ecs::SystemPhase::FixedPostPhysics)
            .reads<ecs::TransformComponent, ecs::CameraComponent>()
            .write_resource("WorldStreamer")
            .after("AudioUpdate")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (!streamer_ || !streamer_->is_initialized()) {
                    return;
                }
                if (!is_replay_deterministic_session() && !streamer_->config().deterministic_sync) {
                    return;
                }
                if (streamer_->sources().empty()) {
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
                if (auto sst = streamer_->update_deterministic(ctx.tick); !sst) {
                    if (active_step_.out_error && !active_step_.out_error->has_value()) {
                        *active_step_.out_error = sst.error();
                    }
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("DeterministicUiUpdate", ecs::SystemPhase::FixedPostPhysics)
            .read_resource("Input")
            .write_resource("UiContext")
            .after("DeterministicStreamerUpdate")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (!is_replay_deterministic_session() || !ui_ || !ui_->is_initialized()) {
                    return;
                }
                const uint32_t ui_w = (active_step_.cbs && active_step_.cbs->ui_width > 0u)
                    ? active_step_.cbs->ui_width
                    : std::max(1u, config_.ui_width);
                const uint32_t ui_h = (active_step_.cbs && active_step_.cbs->ui_height > 0u)
                    ? active_step_.cbs->ui_height
                    : std::max(1u, config_.ui_height);
                sync_sequence_subtitles_to_ui(ui_w, ui_h);
                ui_->update(input_buffer_.fixed_step_input(), ui_w, ui_h, ctx.dt, ctx.dt);
            }).build()); !st) return st;

    if (auto st = add_plugin_systems_for_phase(ecs::SystemPhase::FixedPostPhysics, false, false); !st) return st;
    if (auto st = add_custom_systems_for_phase(ecs::SystemPhase::FixedPostPhysics); !st) return st;

    // ==================== Phase 3: VariableUpdate ====================
    if (auto st = add_plugin_systems_for_phase(ecs::SystemPhase::VariableUpdate, true, false); !st) return st;
    if (auto st = add_plugin_systems_for_phase(ecs::SystemPhase::VariableUpdate, false, true); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("HostVariableUpdate", ecs::SystemPhase::VariableUpdate)
            .write_resource("HostCallbacks")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (active_step_.cbs && active_step_.cbs->on_variable_update) {
                    active_step_.cbs->on_variable_update(ctx.dt, clock_.interpolation_alpha());
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("WorldStreamerUpdate", ecs::SystemPhase::VariableUpdate)
            .reads<ecs::TransformComponent, ecs::CameraComponent>()
            .write_resource("WorldStreamer")
            .after("HostVariableUpdate")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext&) {
                if (!streamer_ || !streamer_->is_initialized()) {
                    return;
                }
                if (is_replay_deterministic_session() || streamer_->config().deterministic_sync) {
                    return;
                }
                if (streamer_->sources().empty()) {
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
                        if (active_step_.out_error && !active_step_.out_error->has_value()) {
                            *active_step_.out_error = sst.error();
                        }
                    }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("UiUpdate", ecs::SystemPhase::VariableUpdate)
            .read_resource("Input")
            .write_resource("UiContext")
            .after("WorldStreamerUpdate")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext& ctx) {
                if (is_replay_deterministic_session() && !clock_.is_paused()) {
                    return;
                }
                if (ui_ && ui_->is_initialized()) {
                    const uint32_t ui_w = (active_step_.cbs && active_step_.cbs->ui_width > 0u)
                        ? active_step_.cbs->ui_width
                        : std::max(1u, config_.ui_width);
                    const uint32_t ui_h = (active_step_.cbs && active_step_.cbs->ui_height > 0u)
                        ? active_step_.cbs->ui_height
                        : std::max(1u, config_.ui_height);
                    sync_sequence_subtitles_to_ui(ui_w, ui_h);
                    const platform::InputSystem& ui_in =
                        active_step_.ui_input ? *active_step_.ui_input : input_;
                    ui_->update(ui_in, ui_w, ui_h, active_step_.vis_dt, ctx.dt);
                }
            }).build()); !st) return st;

    if (auto st = add_custom_systems_for_phase(ecs::SystemPhase::VariableUpdate); !st) return st;

    // ==================== Phase 4: RenderPrep ====================
    if (auto st = reg(ecs::SystemBuilder("AnimationRenderPrep", ecs::SystemPhase::RenderPrep)
            .reads<ecs::TransformComponent>()
            .writes<ecs::SkinnedMeshComponent>()
            .write_resource("AnimationSystem")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext&) {
                if (anim_ && active_step_.fixed_ticks_executed == 0u) {
                    anim_->refresh_ik_and_skin_matrices(world_);
                }
            }).build()); !st) return st;

    if (auto st = reg(ecs::SystemBuilder("TransformRenderPrep", ecs::SystemPhase::RenderPrep)
            .reads<ecs::HierarchyComponent>()
            .writes<ecs::TransformComponent>()
            .after("AnimationRenderPrep")
            .main_thread_only(true)
            .execute([this](ecs::SystemContext&) {
                ecs::propagate_transforms(world_);
            }).build()); !st) return st;

    if (auto st = add_plugin_systems_for_phase(ecs::SystemPhase::RenderPrep, false, false); !st) return st;
    if (auto st = add_custom_systems_for_phase(ecs::SystemPhase::RenderPrep); !st) return st;

    auto compiled = next.build_schedule();
    if (!compiled) {
        return std::unexpected(compiled.error());
    }

    scheduler_ = std::move(next);
    synced_plugin_manager_ptr_ = &plugin_manager();
    synced_plugin_systems_rev_ = synced_plugin_manager_ptr_->systems_revision();
    scheduler_built_ = true;
    return {};
}

ecs::SystemScheduleReport SimulationSession::schedule_report() const {
    return scheduler_.schedule_report();
}

ecs::SystemScheduleReport SimulationSession::build_canonical_schedule_report(
    const plugin::PluginManager* plugins) {
    SimulationSession temp;
    temp.set_external_plugin_manager(const_cast<plugin::PluginManager*>(plugins));
    if (auto st = temp.rebuild_scheduler(); st) {
        return temp.schedule_report();
    }
    return ecs::SystemScheduleReport{};
}

void SimulationSession::execute_fixed_substep(float fixed_dt,
                                              uint32_t substep_index,
                                              const SimulationStepCallbacks& cbs,
                                              std::optional<Error>& out_error,
                                              SimulationStepStats& out_stats,
                                              const platform::InputSystem* pre_substep_input) {
    if (out_error.has_value()) {
        return;
    }
    STRATUM_PROFILE_CAT("SimulationSession::FixedStep", "runtime");
    if (auto sync_st = ensure_scheduler_synced(); !sync_st) {
        out_error = sync_st.error();
        return;
    }

    active_fixed_substep_index_ = substep_index;
    const uint64_t tick = clock_.fixed_tick();
    const double sim_time = clock_.sim_time();

    // 1. ReplayInput / Per-Fixed-Tick Pre-Step Input Hook
    //    (fail fast on missing replay tick; only invoke per-tick hook and begin_fixed_step in
    //     non-replay mode so live inputs never contaminate recorded replay playback)
    if (replay_player_ && replay_player_->is_loaded()) {
        if (!replay_player_->apply_tick_input(tick, input_buffer_, &pending_drives_)) {
            const auto& vr = replay_player_->verify_result();
            std::string msg = vr.mismatch_reason.empty()
                ? ("Replay input missing for tick " + std::to_string(tick))
                : vr.mismatch_reason;
            out_error = make_error(ErrorCode::ValidationError, std::move(msg));
            input_buffer_.end_fixed_step();
            // Roll back the unexecuted tick from SimulationClock so fixed_tick() reflects only simulated ticks.
            clock_.restore_state(std::max(0.0, sim_time - clock_.fixed_dt()),
                                 tick > 0ULL ? (tick - 1ULL) : 0ULL,
                                 clock_.fixed_dt(),
                                 clock_.time_scale(),
                                 clock_.render_frame(),
                                 clock_.exact_accumulator(),
                                 clock_.is_paused());
            return;
        }
    } else {
        const bool has_before_tick_hook =
            static_cast<bool>(before_fixed_tick_callback_) ||
            static_cast<bool>(cbs.on_before_fixed_tick);
        if (has_before_tick_hook) {
            // Pre-substep frame input has already been latched into `input_buffer_`.
            // Advance `input_.begin_frame()` so previously latched discrete edges, relative axes,
            // and text input are not double-counted, restore any frame-level MoveX/MoveY axis
            // override so hybrid interactive input is preserved unless overwritten by the hook,
            // invoke the per-tick hook(s), merge into `input_buffer_`, and clear hook edges
            // immediately so direct SimulationSession callers don't re-latch them next frame.
            input_.begin_frame();
            if (pre_substep_input != nullptr) {
                if (pre_substep_input->is_axis_overridden(platform::AxisId::MoveX)) {
                    input_.inject_axis(platform::AxisId::MoveX,
                                       pre_substep_input->axis(platform::AxisId::MoveX));
                }
                if (pre_substep_input->is_axis_overridden(platform::AxisId::MoveY)) {
                    input_.inject_axis(platform::AxisId::MoveY,
                                       pre_substep_input->axis(platform::AxisId::MoveY));
                }
            }
            if (before_fixed_tick_callback_) {
                before_fixed_tick_callback_(tick, fixed_dt);
            }
            if (cbs.on_before_fixed_tick) {
                cbs.on_before_fixed_tick(tick, fixed_dt);
            }
            input_buffer_.latch_frame(input_, fixed_dt);
            input_.begin_frame();
        }
        input_buffer_.begin_fixed_step(fixed_dt);
        if (replay_recorder_ && replay_recorder_->is_recording()) {
            replay_recorder_->record_tick_input(tick, input_buffer_, pending_drives_);
        }
    }

    if (gameplay_debugger_.is_enabled()) [[unlikely]] {
        capture_gameplay_debug_inputs(tick);
    }

    active_step_.cbs = &cbs;
    active_step_.plugin_host = cbs.plugin_host_ptr ? cbs.plugin_host_ptr : static_cast<void*>(this);
    active_step_.out_error = &out_error;
    active_step_.out_stats = &out_stats;
    active_step_.step_entity_count = static_cast<uint32_t>(world_.alive_count());
    if (anim_) {
        active_step_.cloth_bone_lookup = [this](ecs::Entity sk, std::vector<Mat4>& out_m) {
            return anim_->compute_entity_joint_world_matrices(sk, world_, out_m);
        };
        active_step_.cloth_bone_index_lookup = [this](ecs::Entity sk, std::string_view jn) {
            return anim_->find_entity_joint_index(sk, jn);
        };
    } else {
        active_step_.cloth_bone_lookup = nullptr;
        active_step_.cloth_bone_index_lookup = nullptr;
    }

    // 2. FixedPrePhysics (inside PhysicsWorld fixed-step guard) + PhysicsWorld solver integration
    physics_.step_fixed_with_callback(fixed_dt, [&](float step_dt) {
        if (auto st = scheduler_.run_phase(ecs::SystemPhase::FixedPrePhysics,
                                           world_, step_dt, job_system_.get(), sim_time, tick); !st) {
            out_error = st.error();
        }
    });

    // 3. FixedPhysics (PhysicsSyncToEcs -> ScriptContactEvents -> HostPostPhysics)
    if (!out_error.has_value()) {
        active_step_.step_entity_count = static_cast<uint32_t>(world_.alive_count());
        if (auto st = scheduler_.run_phase(ecs::SystemPhase::FixedPhysics,
                                           world_, fixed_dt, job_system_.get(), sim_time, tick); !st) {
            out_error = st.error();
        } else if (gameplay_debugger_.is_enabled()) [[unlikely]] {
            capture_gameplay_debug_physics_events(tick);
        }
    }

    // 4. FixedPostPhysics (TransformPropagation -> AnimationRefresh -> [Cloth || Hair || Particles] -> Crowd -> Audio -> DetStreamer -> DetUi)
    if (!out_error.has_value()) {
        active_step_.step_entity_count = static_cast<uint32_t>(world_.alive_count());
        if (auto st = scheduler_.run_phase(ecs::SystemPhase::FixedPostPhysics,
                                           world_, fixed_dt, job_system_.get(), sim_time, tick); !st) {
            out_error = st.error();
        } else {
            if (config_.enable_cloth_hair) {
                ++out_stats.cloth_hair_ticks;
            }
            if (config_.enable_particles) {
                ++out_stats.particle_ticks;
            }
            if (gameplay_debugger_.is_enabled()) [[unlikely]] {
                capture_gameplay_debug_ai_and_anim_events(tick);
            }
        }
    }

    active_step_.cbs = nullptr;
    active_step_.out_error = nullptr;
    active_step_.out_stats = nullptr;
    active_step_.cloth_bone_lookup = nullptr;
    active_step_.cloth_bone_index_lookup = nullptr;

    // End fixed-step input edge consumption BEFORE hashing checkpoints so post-step / post-load
    // `compute_simulation_state_hash()` matches recorded checkpoint hashes bit-for-bit!
    input_buffer_.end_fixed_step();

    if (out_error.has_value()) {
        return;
    }

    // 5. ReplayCheckpointRecord / ReplayCheckpointVerify / GameplayDebugger Checkpoint
    if (gameplay_debugger_.is_enabled()) [[unlikely]] {
        capture_gameplay_debug_checkpoint(tick, sim_time);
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
            out_error = make_error(ErrorCode::ValidationError, std::move(msg));
            return;
        }
    }

    ++out_stats.fixed_ticks_executed;

    if (cbs.on_after_fixed_tick) {
        if (auto ast = cbs.on_after_fixed_tick(tick); !ast) {
            out_error = ast.error();
            return;
        }
    }
}

Status SimulationSession::run_variable_update(float raw_dt,
                                              float vis_dt,
                                              const SimulationStepCallbacks& cbs,
                                              uint32_t fixed_ticks_executed,
                                              const platform::InputSystem* ui_input_override) {
    if (auto sync_st = ensure_scheduler_synced(); !sync_st) {
        return sync_st;
    }

    std::optional<Error> var_error;
    active_step_.cbs = &cbs;
    active_step_.ui_input = ui_input_override;
    active_step_.plugin_host = cbs.plugin_host_ptr ? cbs.plugin_host_ptr : static_cast<void*>(this);
    active_step_.out_error = &var_error;
    active_step_.vis_dt = vis_dt;
    active_step_.fixed_ticks_executed = fixed_ticks_executed;
    active_step_.step_entity_count = static_cast<uint32_t>(world_.alive_count());

    const double sim_time = clock_.sim_time();
    const uint64_t tick = clock_.fixed_tick();
    assets_.set_residency_frame(std::max(clock_.render_frame(), tick));

    Status st = scheduler_.run_phase(ecs::SystemPhase::VariableUpdate,
                                     world_, raw_dt, job_system_.get(), sim_time, tick);
    if (st && !var_error.has_value()) {
        active_step_.step_entity_count = static_cast<uint32_t>(world_.alive_count());
        st = scheduler_.run_phase(ecs::SystemPhase::RenderPrep,
                                  world_, raw_dt, job_system_.get(), sim_time, tick);
    }

    active_step_.cbs = nullptr;
    active_step_.ui_input = nullptr;
    active_step_.out_error = nullptr;

    if (!st) {
        return st;
    }
    if (var_error.has_value()) {
        return std::unexpected(std::move(*var_error));
    }
    return {};
}

void SimulationSession::sync_raw_input_from_buffer() noexcept {
    // Synchronize live `InputSystem` held state to match the restored `FixedStepInputBuffer`
    // while preserving key bindings, then advance `begin_frame()` so `prev == curr == restored_held`.
    // Prevents spurious `just_pressed`/`just_released` edges on the first tick after save reload.
    input_.clear_all();
    for (size_t sc = 0u; sc < FixedStepInputBuffer::kMaxScancodes; ++sc) {
        if (input_buffer_.is_key_pressed(static_cast<int>(sc))) {
            input_.inject_key(static_cast<int>(sc), true);
        }
    }
    for (uint32_t s = 0u; s < FixedStepInputBuffer::kMaxGamepads; ++s) {
        const platform::GamepadState& gp = input_buffer_.gamepad(s);
        if (!gp.connected) continue;
        input_.inject_gamepad_connected(s, gp.instance_id, true);
        input_.inject_gamepad_deadzone(s, gp.deadzone);
        for (size_t b = 0u; b < platform::GamepadState::kButtonCount; ++b) {
            input_.inject_gamepad_button(s, static_cast<platform::GamepadButton>(b), gp.curr_buttons[b]);
        }
        for (size_t a = 0u; a < platform::GamepadState::kAxisCount; ++a) {
            input_.inject_gamepad_axis(s, static_cast<platform::GamepadAxis>(a), gp.axes[a]);
        }
    }
    // Apply explicit action held states AFTER keys/gamepads so direct ActionId states take precedence.
    for (size_t i = 0u; i < FixedStepInputBuffer::kActionCount; ++i) {
        const auto act = static_cast<platform::ActionId>(i);
        input_.inject_action(act, input_buffer_.is_pressed(act));
    }
    const Float2 mpos = input_buffer_.mouse_position();
    input_.inject_mouse_position(mpos.x, mpos.y);
    for (uint8_t b = 0u; b < FixedStepInputBuffer::kMouseButtonCount; ++b) {
        input_.inject_mouse_button(b, input_buffer_.is_mouse_button_pressed(b));
    }
    input_.inject_key_mods(input_buffer_.key_mods());
    input_.begin_frame();
}

Result<SimulationStepStats> SimulationSession::step_frame_with_budget(
    float raw_dt,
    uint32_t max_ticks,
    const SimulationStepCallbacks& cbs) {
    SimulationStepCallbacks bounded = cbs;
    bounded.max_fixed_ticks = bounded.max_fixed_ticks.has_value()
        ? std::min(*bounded.max_fixed_ticks, max_ticks)
        : max_ticks;
    return step_frame_simulation(raw_dt, bounded);
}

Result<SimulationStepStats> SimulationSession::step_frame_simulation(
    float raw_dt,
    const SimulationStepCallbacks& cbs) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }

    if (auto vst = ensure_replay_playback_validated(); !vst) {
        return std::unexpected(vst.error());
    }

    const bool replaying = (replay_player_ != nullptr && replay_player_->is_loaded());
    const bool has_before_tick_hook =
        static_cast<bool>(before_fixed_tick_callback_) ||
        static_cast<bool>(cbs.on_before_fixed_tick);
    // Preserve pre-substep InputSystem frame state so VariableUpdate's UiUpdate sees un-wiped
    // interactive edges/deltas/text even when `on_before_fixed_tick` mutates `input_`, and always
    // latch interactive frame input into `input_buffer_` before stepping so 0-substep (120/240 FPS)
    // and multi-substep (30 FPS) hybrid sessions never lose discrete edges or relative mouse deltas.
    std::optional<platform::InputSystem> pre_substep_input;
    if (!replaying && has_before_tick_hook) {
        pre_substep_input = input_;
    }
    if (!replaying && !cbs.input_already_latched) {
        input_buffer_.latch_frame(input_, raw_dt);
    }

    uint32_t frame_tick_cap = cbs.max_fixed_ticks.has_value()
        ? std::min(clock_.max_substeps(), *cbs.max_fixed_ticks)
        : clock_.max_substeps();

    if (replaying && !clock_.is_paused() && clock_.time_scale() > 0.0f) {
        const bool ticks_empty = replay_player_->data().ticks.empty();
        const uint64_t final_tick = ticks_empty ? 0ULL : replay_player_->data().ticks.back().tick;
        if (replay_player_->is_finished() || ticks_empty || clock_.fixed_tick() >= final_tick) {
            if (frame_tick_cap > 0u && !clock_.target_tick_reached()) {
                const float safe_raw = (std::isfinite(raw_dt) && raw_dt > 0.0f)
                    ? std::min(raw_dt, clock_.max_frame_dt())
                    : 0.0f;
                const double scaled = static_cast<double>(safe_raw) * static_cast<double>(clock_.time_scale());
                if (clock_.exact_accumulator() + scaled + SimulationClock::kStepEpsilon >= clock_.fixed_dt()) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Replay playback already completed at tick " + std::to_string(clock_.fixed_tick()) +
                        "; cannot step past end of recorded trace"));
                }
            }
            frame_tick_cap = 0u;
        } else {
            const uint64_t rem = final_tick - clock_.fixed_tick();
            frame_tick_cap = static_cast<uint32_t>(std::min<uint64_t>(frame_tick_cap, rem));
        }
    }

    SimulationStepStats stats{};
    active_fixed_substep_index_ = 0u;
    std::optional<Error> step_error;
    const platform::InputSystem* pre_in_ptr = pre_substep_input ? &(*pre_substep_input) : nullptr;

    (void)clock_.step_with_budget(raw_dt, frame_tick_cap, [&](float fixed_dt) -> bool {
        execute_fixed_substep(fixed_dt, stats.fixed_ticks_executed, cbs, step_error, stats, pre_in_ptr);
        return !step_error.has_value();
    });
    core::set_crash_breadcrumb_tick(clock_.fixed_tick());
    active_fixed_substep_index_ = 0u;
    physics_.clear_pending_frame_forces();

    if (step_error.has_value()) {
        return std::unexpected(std::move(*step_error));
    }

    stats.vis_dt = clock_.last_scaled_dt();
    if (cbs.run_variable_update) {
        if (auto st = run_variable_update(raw_dt, stats.vis_dt, cbs, stats.fixed_ticks_executed, pre_in_ptr); !st) {
            return std::unexpected(st.error());
        }
    }
    return stats;
}

Result<SimulationStepStats> SimulationSession::step_exact_ticks(
    uint32_t ticks,
    const SimulationStepCallbacks& cbs) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }

    if (auto vst = ensure_replay_playback_validated(); !vst) {
        return std::unexpected(vst.error());
    }

    if (cbs.max_fixed_ticks.has_value()) {
        ticks = std::min(ticks, *cbs.max_fixed_ticks);
    }

    SimulationStepStats stats{};
    const bool replaying = (replay_player_ != nullptr && replay_player_->is_loaded());
    const bool has_before_tick_hook =
        static_cast<bool>(before_fixed_tick_callback_) ||
        static_cast<bool>(cbs.on_before_fixed_tick);
    const float fdt = clock_.fixed_dt_f32();
    std::optional<Error> step_error;
    std::optional<platform::InputSystem> pre_substep_input;
    if (!replaying && has_before_tick_hook) {
        pre_substep_input = input_;
    }
    const platform::InputSystem* pre_in_ptr = pre_substep_input ? &(*pre_substep_input) : nullptr;

    if (clock_.target_tick_reached()) {
        clock_.reset_accumulator();
    } else if (!clock_.is_paused() && clock_.time_scale() > 0.0f) {
        for (uint32_t i = 0u; i < ticks; ++i) {
            if (clock_.target_tick_reached()) {
                clock_.reset_accumulator();
                break;
            }
            if (replaying) {
                const bool ticks_empty = replay_player_->data().ticks.empty();
                const uint64_t final_tick = ticks_empty ? 0ULL : replay_player_->data().ticks.back().tick;
                if (replay_player_->is_finished() || ticks_empty || clock_.fixed_tick() >= final_tick) {
                    active_fixed_substep_index_ = 0u;
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "Replay playback already completed at tick " + std::to_string(clock_.fixed_tick()) +
                        "; cannot step past end of recorded trace"));
                }
            }
            if (!replaying) {
                if (i == 0u) {
                    if (!cbs.input_already_latched) {
                        input_buffer_.latch_frame(input_, fdt);
                    }
                } else if (!has_before_tick_hook) {
                    // Advance InputSystem frame boundary after tick 0 so held actions stay held
                    // across all ticks while edge-triggered just_pressed/just_released & look/zoom
                    // deltas fire exactly once, matching EngineRuntime and EditorApp Play mode.
                    input_.begin_frame();
                    input_buffer_.latch_frame(input_, fdt);
                }
            }
            (void)clock_.step_exact_ticks(1u, [&](float fixed_dt) {
                execute_fixed_substep(fixed_dt, 0u, cbs, step_error, stats, pre_in_ptr);
            });
            core::set_crash_breadcrumb_tick(clock_.fixed_tick());
            physics_.clear_pending_frame_forces();
            if (step_error.has_value()) {
                active_fixed_substep_index_ = 0u;
                return std::unexpected(std::move(*step_error));
            }
        }
    }
    active_fixed_substep_index_ = 0u;

    const uint32_t dt_ticks = clock_.is_paused() ? ticks : stats.fixed_ticks_executed;
    const float raw_dt_total = static_cast<float>(static_cast<double>(dt_ticks) * clock_.fixed_dt());
    stats.vis_dt = clock_.is_paused()
        ? 0.0f
        : static_cast<float>(static_cast<double>(raw_dt_total) * static_cast<double>(clock_.time_scale()));

    if (cbs.run_variable_update) {
        if (auto st = run_variable_update(raw_dt_total, stats.vis_dt, cbs, stats.fixed_ticks_executed, pre_in_ptr); !st) {
            return std::unexpected(st.error());
        }
    }
    return stats;
}

scripting::ScriptSystem& SimulationSession::ensure_scripts() {
    if (!scripts_) {
        scripts_ = std::make_unique<scripting::ScriptSystem>();
        scripts_->set_rng_seed(rng_seed_);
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
            const std::filesystem::path resolved_path = resolve_uri_path(uri, scene_base_dir_);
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

void SimulationSession::trigger_particle_burst(ecs::Entity entity, uint32_t count) {
    if (!config_.enable_particles || count == 0u || !entity.is_valid()) {
        return;
    }
    (void)particles_.trigger_burst(entity, count);
    if (particle_burst_observer_) {
        particle_burst_observer_(entity, count, active_fixed_substep_index_);
    }
}

Result<animation::CompiledAnimGraph> SimulationSession::compile_and_bind_anim_graph(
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

void SimulationSession::wire_sequence_callbacks() {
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

    cbs.on_anim_blend = [this](const scene::EvaluatedAnimBlend& ev, ecs::Entity target) {
        if (!anim_ || !target.is_valid() || !world_.is_alive(target)) {
            return;
        }
        bool updated_any = false;
        if (auto* sm = world_.get<ecs::SkinnedMeshComponent>(target)) {
            if (ev.has_clip) {
                sm->active_clip_index = ev.clip_index;
                updated_any = true;
            }
            if (ev.clip_time_sec >= 0.0f) {
                sm->time_sec = ev.clip_time_sec;
                updated_any = true;
            }
        }
        if (auto* lyr = anim_->get_layer(target, ev.layer_index)) {
            lyr->weight = std::clamp(ev.layer_weight, 0.0f, 1.0f);
            if (ev.has_clip) {
                lyr->clip_index = ev.clip_index;
            }
            if (ev.clip_time_sec >= 0.0f) {
                lyr->time_sec = ev.clip_time_sec;
            }
            updated_any = true;
        }
        if (auto* ag = anim_->get_anim_graph(target)) {
            if (ev.has_param && !ev.param_name.empty()) {
                (void)ag->set_float(ev.param_name, ev.param_value);
                updated_any = true;
            }
        } else if (auto* asm_ptr = anim_->get_state_machine(target)) {
            if (ev.has_param && !ev.param_name.empty()) {
                asm_ptr->set_float(ev.param_name, ev.param_value);
                updated_any = true;
            }
        }
        if (ev.has_morph) {
            anim_->set_morph_weight_override(target, ev.morph_index, std::clamp(ev.morph_weight, 0.0f, 1.0f));
            updated_any = true;
        }
        if (updated_any) {
            if (anim_->has_anim_graph(target)) {
                (void)anim_->evaluate_anim_graph_pose(target, world_);
            } else {
                (void)anim_->evaluate_entity_pose(target, world_);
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
                const std::filesystem::path seq_rel = resolve_uri_path(cue.clip_uri, sequence_base_dir_);
                if (std::filesystem::exists(seq_rel, ec) && !ec) {
                    p = seq_rel;
                }
            }
            if (p.empty()) {
                p = resolve_uri_path(cue.clip_uri, scene_base_dir_);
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

Status SimulationSession::load_sequence(const std::filesystem::path& seq_path,
                                        std::string source_uri) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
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

Status SimulationSession::load_sequence_document(const scene::SequenceDocument& doc,
                                                 std::string source_uri) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }
    std::filesystem::path next_base_dir = scene_base_dir_;
    if (!source_uri.empty()) {
        const std::filesystem::path resolved = resolve_uri_path(source_uri, scene_base_dir_);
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

Status SimulationSession::play_sequence(bool restart_from_zero) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }
    wire_sequence_callbacks();
    Status st = sequence_player_.play(world_, entity_map_, restart_from_zero);
    if (st) {
        ecs::propagate_transforms(world_);
        sync_sequence_subtitles_to_ui();
    }
    return st;
}

void SimulationSession::stop_sequence() noexcept {
    sequence_player_.stop(world_);
    ecs::propagate_transforms(world_);
    sync_sequence_subtitles_to_ui();
}

Status SimulationSession::seek_sequence(float time_sec, bool fire_cues) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }
    wire_sequence_callbacks();
    Status st = sequence_player_.seek(time_sec, world_, entity_map_, fire_cues, true);
    if (st) {
        ecs::propagate_transforms(world_);
        sync_sequence_subtitles_to_ui();
    }
    return st;
}

void SimulationSession::sync_sequence_subtitles_to_ui(uint32_t screen_w, uint32_t screen_h) {
    if (!ui_ || !ui_->is_initialized()) {
        return;
    }
    constexpr std::string_view kSubPanelName = "__stratum_cine_sub_panel__";
    constexpr std::string_view kSubLabelName = "__stratum_cine_sub_label__";
    ui::UiTree& tree = ui_->tree();
    ui::UiNodeId panel_id = tree.find_by_name(kSubPanelName);

    const auto& subs = sequence_player_.active_subtitles();
    if (suppress_sequence_subtitles_ || subs.empty()) {
        if (panel_id.is_valid()) {
            tree.destroy_node(panel_id);
        }
        return;
    }

    // Build combined subtitle text from active entries
    std::string combined;
    Float4 sub_color{1.0f, 1.0f, 1.0f, 1.0f};
    for (size_t i = 0u; i < subs.size(); ++i) {
        if (i > 0u) combined += "\n";
        if (!subs[i].speaker.empty()) {
            combined += subs[i].speaker;
            combined += ": ";
        }
        combined += subs[i].text;
        if (i == 0u) {
            sub_color = subs[i].color;
        }
    }

    ui::UiNodeId label_id = tree.find_by_name(kSubLabelName);
    if (!panel_id.is_valid()) {
        panel_id = tree.create_panel(kSubPanelName, tree.root());
        label_id = tree.create_label(kSubLabelName, combined, 20.0f, panel_id);
    } else if (!label_id.is_valid()) {
        label_id = tree.create_label(kSubLabelName, combined, 20.0f, panel_id);
    }

    const uint32_t sw = (screen_w > 0u) ? screen_w : std::max(1u, config_.ui_width);
    const uint32_t sh = (screen_h > 0u) ? screen_h : std::max(1u, config_.ui_height);
    const float aspect = static_cast<float>(sw) / static_cast<float>(sh);
    float bottom_margin_frac = 0.055f;
    const auto& pp = sequence_player_.evaluated_post_process();
    if (pp.active && pp.letterbox_aspect > aspect) {
        const float bar_frac = 0.5f * (1.0f - aspect / pp.letterbox_aspect);
        bottom_margin_frac = std::clamp(bar_frac * 0.20f, 0.015f, 0.12f);
    }

    if (auto* pnode = tree.get(panel_id)) {
        pnode->visible = true;
        pnode->enabled = false;
        pnode->focusable = false;
        pnode->layout.z_order = 9000;
        pnode->layout.anchor_min = Float2{0.10f, 1.0f - bottom_margin_frac};
        pnode->layout.anchor_max = Float2{0.90f, 1.0f - bottom_margin_frac};
        pnode->layout.pivot = Float2{0.5f, 1.0f};
        pnode->layout.offset_min = Float2{0.0f, 0.0f};
        pnode->layout.offset_max = Float2{0.0f, 0.0f};
        pnode->layout.size = Float2{0.0f, 44.0f};
        pnode->style.bg_color = ui::UiColor::from_rgba8(10, 12, 18, 218);
        pnode->style.border_color = ui::UiColor::from_rgba8(215, 185, 110, 225);
        pnode->style.border_width = 1.5f;
    }
    if (auto* lnode = tree.get(label_id)) {
        lnode->visible = true;
        lnode->text = std::move(combined);
        lnode->font_size = 20.0f;
        lnode->text_align_h = ui::UiTextAlignH::Center;
        lnode->text_align_v = ui::UiTextAlignV::Center;
        lnode->layout.z_order = 9001;
        lnode->layout.anchor_min = Float2{0.0f, 0.0f};
        lnode->layout.anchor_max = Float2{1.0f, 1.0f};
        lnode->layout.pivot = Float2{0.0f, 0.0f};
        lnode->layout.offset_min = Float2{12.0f, 4.0f};
        lnode->layout.offset_max = Float2{12.0f, 4.0f};
        lnode->layout.size = Float2{0.0f, 0.0f};
        lnode->style.text_color = ui::UiColor{
            std::clamp(sub_color.x, 0.0f, 1.0f),
            std::clamp(sub_color.y, 0.0f, 1.0f),
            std::clamp(sub_color.z, 0.0f, 1.0f),
            std::clamp(sub_color.w, 0.0f, 1.0f)
        };
    }
}

Status SimulationSession::load_world_partition(const std::filesystem::path& manifest_path,
                                               const WorldStreamerConfig& config,
                                               StreamerCellObserver on_post_evict,
                                               std::function<void(bool)> on_cell_loaded_post,
                                               assets::ResidencyEvictCallback on_residency_evict) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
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
        if (on_post_evict) {
            on_post_evict(assets_);
        }
        ensure_owned_asset_database(base_dir);
        if (config_.enable_audio && !audio_) {
            audio_ = std::make_unique<audio::AudioSystem>();
            audio::AudioConfig acfg{};
            acfg.headless = config_.headless_audio;
            if (auto st = audio_->init(acfg); !st) {
                audio_.reset();
                return st;
            }
        }
    }
    return attach_world_partition(*mres, base_dir, config, std::move(on_post_evict),
                                  std::move(on_cell_loaded_post), std::move(on_residency_evict));
}

Status SimulationSession::attach_world_partition(const std::filesystem::path& manifest_path,
                                                 const WorldStreamerConfig& config,
                                                 StreamerCellObserver on_post_evict,
                                                 std::function<void(bool)> on_cell_loaded_post,
                                                 assets::ResidencyEvictCallback on_residency_evict) {
    auto mres = scene::load_world_partition(manifest_path);
    if (!mres) {
        return std::unexpected(mres.error());
    }
    return attach_world_partition(*mres, manifest_path.parent_path(), config,
                                  std::move(on_post_evict), std::move(on_cell_loaded_post),
                                  std::move(on_residency_evict));
}

Status SimulationSession::attach_world_partition(const scene::WorldPartitionManifest& manifest,
                                                 const std::filesystem::path& base_dir,
                                                 const WorldStreamerConfig& config,
                                                 StreamerCellObserver on_post_evict,
                                                 std::function<void(bool)> on_cell_loaded_post,
                                                 assets::ResidencyEvictCallback on_residency_evict) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }
    detach_world_partition();
    if (!job_system_) {
        job_system_ = std::make_unique<core::JobSystem>();
    }
    streamer_post_evict_observer_ = std::move(on_post_evict);
    streamer_residency_evict_observer_ = std::move(on_residency_evict);
    streamer_cell_loaded_observer_ = std::move(on_cell_loaded_post);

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

        bool bound_any_skeleton = false;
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
                    anim_ = create_animation_system();
                }
                if (anim_) {
                    for (const auto& b : skel_list) {
                        const uint64_t sk_id = assets::AssetRegistry::compute_asset_id(b.uri);
                        if (const auto* existing = anim_->get_skinned_asset(sk_id)) {
                            if (!assets_.find_id(b.uri)) {
                                (void)assets_.register_mesh(b.uri, existing->rest_mesh);
                            }
                        } else {
                            const std::filesystem::path p = resolve_uri_path(b.uri, cell_base_dir);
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
                                const std::filesystem::path agp = resolve_uri_path(ab.uri, cell_base_dir);
                                if (auto ag = animation::load_stanim(agp)) {
                                    (void)anim_->bind_anim_graph(b.entity, *ag);
                                }
                                break;
                            }
                        }
                        bound_any_skeleton = true;
                    }
                }
            }
        }

        // 2. Bind streamed Audio clips & streams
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
        std::vector<scene::SceneResourceBinding> ai_list;
        if (config_.enable_ai) {
            for (const auto& b : entity_map_.ai_agent_bindings) {
                if (cell_entities.contains(b.entity.packed()) && world_.is_alive(b.entity)) {
                    ai_list.push_back(b);
                }
            }
        }

        if ((!audio_list.empty() || !script_list.empty() || !ai_list.empty()) && !audio_) {
            audio_ = std::make_unique<audio::AudioSystem>();
            audio::AudioConfig acfg{};
            acfg.headless = config_.headless_audio;
            if (auto st = audio_->init(acfg); !st) {
                core::log_warn("WorldStreamer",
                               "Failed to init AudioSystem for streamed cell: {}",
                               st.error().message);
                audio_.reset();
            } else {
                sync_deterministic_audio_mode();
            }
        }
        if (audio_ && !audio_list.empty()) {
            for (const auto& b : audio_list) {
                const bool is_stream = (b.extra == "stream");
                if (is_stream) {
                    if (!audio_->find_clip_id(b.uri)) {
                        const std::filesystem::path p = resolve_uri_path(b.uri, cell_base_dir);
                        if (auto st = audio_->register_stream_path(b.uri, p); !st) {
                            core::log_warn("WorldStreamer",
                                           "Failed to register streamed audio stream '{}': {}",
                                           b.uri, st.error().message);
                        }
                    }
                } else {
                    if (!audio_->find_clip_id(b.uri)) {
                        const std::string resolved_audio_uri = b.uri.starts_with("asset://")
                            ? resolve_uri_path(b.uri, cell_base_dir).string()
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

        // 3. Bind streamed scripts
        if (config_.enable_scripts && !script_list.empty()) {
            (void)ensure_scripts();
            for (const auto& b : script_list) {
                const uint64_t sid = scripting::ScriptSystem::compute_script_id(b.uri);
                const std::filesystem::path p = resolve_uri_path(b.uri, cell_base_dir);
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

        // 4. Bind streamed AI Behavior Trees
        if (config_.enable_ai && !ai_list.empty()) {
            if (!ai_) {
                ai_ = std::make_unique<ai::AiSystem>();
                ai_->set_rng_seed(rng_seed_);
            }
            plugin_manager().attach_bt_registry(&ai_->leaf_registry());
            for (const auto& b : ai_list) {
                if (b.uri.empty()) continue;
                const uint64_t btid = assets::AssetRegistry::compute_asset_id(b.uri);
                if (!ai_->has_behavior_tree(btid)) {
                    const std::filesystem::path p = resolve_uri_path(b.uri, cell_base_dir);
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
            wire_ai_and_audio_callbacks();
        }

        if (config_.auto_step_character_controllers) {
            sync_character_controllers_from_ecs();
        }
        if (streamer_cell_loaded_observer_) {
            streamer_cell_loaded_observer_(bound_any_skeleton);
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
        if (config_.auto_step_character_controllers) {
            sync_character_controllers_from_ecs();
        }
    };

    cbs.on_post_evict = [this](const assets::AssetRegistry& reg) {
        if (streamer_post_evict_observer_) {
            streamer_post_evict_observer_(reg);
        }
    };
    cbs.on_residency_evict = [this](uint64_t asset_id, assets::AssetKind kind) {
        if (streamer_residency_evict_observer_) {
            streamer_residency_evict_observer_(asset_id, kind);
        }
    };

    auto next = std::make_unique<WorldStreamer>();
    if (auto st = next->init(manifest, base_dir, world_, assets_, &physics_,
                             &entity_map_, job_system_.get(), std::move(cbs), config); !st) {
        return st;
    }
    if (!world_origin_.is_default_origin()) {
        next->set_world_origin(world_origin_.origin_world_m);
    }
    streamer_ = std::move(next);
    return {};
}

void SimulationSession::detach_world_partition() noexcept {
    if (streamer_) {
        streamer_->shutdown();
        streamer_.reset();
    }
    streamer_post_evict_observer_ = nullptr;
    streamer_residency_evict_observer_ = nullptr;
    streamer_cell_loaded_observer_ = nullptr;
}

Result<plugin::LoadedPluginInfo> SimulationSession::load_plugin(const std::filesystem::path& library_path) {
    auto res = plugin_manager().load_plugin(library_path);
    if (res) {
        if (ai_) {
            plugin_manager().attach_bt_registry(&ai_->leaf_registry());
        }
        if (initialized_) {
            if (auto sst = rebuild_scheduler(); !sst) {
                (void)plugin_manager().unload_plugin(res->name);
                (void)rebuild_scheduler();
                return std::unexpected(sst.error());
            }
        }
    }
    return res;
}

Status SimulationSession::unload_plugin(std::string_view plugin_name) {
    auto st = plugin_manager().unload_plugin(plugin_name);
    if (st && initialized_) {
        (void)rebuild_scheduler();
    }
    return st;
}

Result<plugin::LoadedPluginInfo> SimulationSession::reload_plugin(
    std::string_view plugin_name,
    const std::filesystem::path& new_library_path) {
    const auto prev_info = plugin_manager().find_plugin(plugin_name);
    auto res = plugin_manager().reload_plugin(plugin_name, new_library_path);
    if (res) {
        if (ai_) {
            plugin_manager().attach_bt_registry(&ai_->leaf_registry());
        }
        if (initialized_) {
            if (auto sst = rebuild_scheduler(); !sst) {
                bool restored = false;
                if (prev_info && !prev_info->source_path.empty() &&
                    prev_info->source_path != res->source_path) {
                    if (auto restore_res = plugin_manager().reload_plugin(res->name, prev_info->source_path);
                        restore_res) {
                        if (ai_) {
                            plugin_manager().attach_bt_registry(&ai_->leaf_registry());
                        }
                        restored = rebuild_scheduler().has_value();
                    }
                }
                if (!restored) {
                    (void)plugin_manager().unload_plugin(res->name);
                    (void)rebuild_scheduler();
                }
                return std::unexpected(sst.error());
            }
        }
    }
    return res;
}

Status SimulationSession::set_world_origin_config(const WorldOriginConfig& cfg) {
    if (auto vst = validate_world_origin_config(cfg); !vst) {
        return vst;
    }
    world_origin_config_ = cfg;
    world_origin_.sector_size_m = cfg.sector_size_m;
    world_origin_.rebase_threshold_m = cfg.rebase_threshold_m;
    world_origin_.rebase_y = cfg.rebase_y;
    world_origin_.auto_rebase_enabled = cfg.auto_rebase_enabled;
    const SectorCoord3 sec = world_to_sector(world_origin_.origin_world_m, cfg.sector_size_m);
    world_origin_.sector_x = sec.x;
    world_origin_.sector_y = sec.y;
    world_origin_.sector_z = sec.z;
    return {};
}

void SimulationSession::reset_world_origin() noexcept {
    world_origin_ = make_world_origin_state(world_origin_config_);
    if (streamer_ && streamer_->is_initialized()) {
        streamer_->set_world_origin(WorldCoord3::zero());
    }
    if (navmesh_) {
        navmesh_->set_query_origin_world(WorldCoord3::zero());
    }
}

Result<WorldOriginRebaseEvent> SimulationSession::rebase_world_origin(WorldCoord3 new_origin_world_m) {
    if (auto vst = validate_world_coord(new_origin_world_m, world_origin_config_.max_world_coord_m); !vst) {
        return std::unexpected(vst.error());
    }

    const WorldCoord3 old_origin = world_origin_.origin_world_m;
    const SectorCoord3 old_sector = world_origin_.sector();
    const WorldCoord3 delta_world = new_origin_world_m - old_origin;

    WorldOriginRebaseEvent ev{};
    ev.old_origin_world_m = old_origin;
    ev.new_origin_world_m = new_origin_world_m;
    ev.delta_world_m = delta_world;
    ev.local_shift = Vec3(
        -static_cast<float>(delta_world.x),
        -static_cast<float>(delta_world.y),
        -static_cast<float>(delta_world.z));
    ev.old_sector = old_sector;

    if (delta_world == WorldCoord3::zero()) {
        ev.new_sector = old_sector;
        ev.rebase_count = world_origin_.rebase_count;
        return ev;
    }

    // 1. Atomically shift all live ECS root TransformComponents in double precision & recompute world matrices.
    world_.each<ecs::TransformComponent>([&](ecs::Entity e, ecs::TransformComponent& tf) {
        const auto* hc = world_.get<ecs::HierarchyComponent>(e);
        if (hc && hc->parent.is_valid()) {
            return; // Children inherit parent transform
        }
        WorldCoord3 ent_world{};
        if (const auto* wc = world_.get<ecs::WorldCoordComponent>(e)) {
            ent_world = wc->position;
        } else {
            ent_world = local_to_world(Vec3(tf.position), old_origin);
        }
        tf.position = world_to_local(ent_world, new_origin_world_m).to_float3();
        tf.dirty = true;
    });
    ecs::propagate_transforms(world_);

    // 1b. Shift world-space FoliageData instances (deduplicated per shared_ptr target) & bump revision.
    if (world_.has_any<ecs::FoliageComponent>()) {
        std::unordered_set<const terrain::FoliageData*> shifted_foliage;
        world_.each<ecs::FoliageComponent>([&](ecs::Entity, ecs::FoliageComponent& fc) {
            if (auto fd = terrain::foliage_data_from_component(fc)) {
                if (shifted_foliage.insert(fd.get()).second) {
                    for (auto& layer : fd->layers()) {
                        for (auto& inst : layer.instances) {
                            inst.position.x += ev.local_shift.x;
                            inst.position.y += ev.local_shift.y;
                            inst.position.z += ev.local_shift.z;
                        }
                    }
                    fd->bump_revision();
                }
            }
        });
    }

    // 1c. Shift world-space NavAgent targets & AI patrol waypoints.
    if (world_.has_any<ecs::NavAgentComponent>()) {
        world_.each<ecs::NavAgentComponent>([&](ecs::Entity, ecs::NavAgentComponent& na) {
            if (na.has_target) {
                na.target.x += ev.local_shift.x;
                na.target.y += ev.local_shift.y;
                na.target.z += ev.local_shift.z;
            }
        });
    }
    if (world_.has_any<ecs::AiAgentComponent>()) {
        world_.each<ecs::AiAgentComponent>([&](ecs::Entity, ecs::AiAgentComponent& ai_c) {
            if (ai_c.has_patrol) {
                ai_c.patrol_a.x += ev.local_shift.x;
                ai_c.patrol_a.y += ev.local_shift.y;
                ai_c.patrol_a.z += ev.local_shift.z;
                ai_c.patrol_b.x += ev.local_shift.x;
                ai_c.patrol_b.y += ev.local_shift.y;
                ai_c.patrol_b.z += ev.local_shift.z;
            }
        });
    }

    // 2. Shift PhysicsWorld bodies, BVH, world-anchored joints, and warm-start contact cache.
    physics_.rebase_origin(ev.local_shift);

    // 3. Shift managed CharacterControllers (positions, moving-platform ground pose, trigger points).
    for (auto& [_, cc] : controllers_) {
        cc.rebase_origin(ev.local_shift);
    }

    // 4. Shift AudioSystem listener, active 3D emitters, and cached velocity baselines.
    if (audio_ && audio_->is_initialized()) {
        audio_->rebase_origin(ev.local_shift);
    }

    // 5. Shift active ParticleSystemCpu emitters, live world-space particles, ribbons, and pending bursts.
    particles_.rebase_origin(ev.local_shift);

    // 6. Update WorldStreamer origin & streaming sources so cell grid stays anchored in true world space.
    if (streamer_ && streamer_->is_initialized()) {
        streamer_->rebase_origin(new_origin_world_m, ev.local_shift);
    }

    // 7. Update NavMesh query origin offset & CrowdManager active agent paths/targets.
    if (navmesh_) {
        navmesh_->set_query_origin_world(new_origin_world_m);
    }
    if (crowd_) {
        crowd_->rebase_origin(ev.local_shift);
    }

    // 7b. Shift Rank 17 DestructionSystem anchors/bounds/events & EnvironmentInteractionSystem bends/ripples.
    destruction_.rebase_origin(ev.local_shift);
    env_interaction_.rebase_origin(ev.local_shift);

    // 8. Commit canonical WorldOriginState.
    const SectorCoord3 new_sector = world_to_sector(new_origin_world_m, world_origin_.sector_size_m);
    world_origin_.origin_world_m = new_origin_world_m;
    world_origin_.sector_x = new_sector.x;
    world_origin_.sector_y = new_sector.y;
    world_origin_.sector_z = new_sector.z;
    world_origin_.rebase_count += 1ULL;
    world_origin_.rebase_delta_world_m += delta_world;
    world_origin_.last_rebase_delta_world_m = delta_world;

    ev.new_sector = new_sector;
    ev.rebase_count = world_origin_.rebase_count;

    // 9. Notify host Renderer observer so prev-frame entity transforms & prev_view_proj rebase cleanly!
    if (origin_rebase_observer_) {
        origin_rebase_observer_(ev);
    }

    return ev;
}

Result<bool> SimulationSession::maybe_rebase_world_origin(Vec3 focus_local,
                                                          WorldOriginRebaseEvent* out_event) {
    if (!std::isfinite(focus_local.x) || !std::isfinite(focus_local.y) || !std::isfinite(focus_local.z)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Non-finite focus_local in maybe_rebase_world_origin"));
    }
    const WorldCoord3 focus_world = local_to_world(focus_local, world_origin_);
    if (!focus_world.is_within_bounds(world_origin_config_.max_world_coord_m)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "focus_local resolves outside safe +/-10,000 km world coordinate bounds"));
    }

    WorldCoord3 target_origin{};
    if (!should_rebase_world_origin(world_origin_, focus_local, target_origin,
                                    world_origin_config_.max_world_coord_m)) {
        return false;
    }

    auto res = rebase_world_origin(target_origin);
    if (!res) {
        return std::unexpected(res.error());
    }
    if (out_event) {
        *out_event = *res;
    }
    return true;
}

// ============================================================================
// P2 Rank 19: Zero-Overhead Opt-In AI-Assisted Gameplay Debugger Hooks
// ============================================================================

namespace {

[[nodiscard]] std::string_view action_id_name(platform::ActionId aid) noexcept {
    switch (aid) {
        case platform::ActionId::MoveForward:  return "MoveForward";
        case platform::ActionId::MoveBackward: return "MoveBackward";
        case platform::ActionId::MoveLeft:     return "MoveLeft";
        case platform::ActionId::MoveRight:    return "MoveRight";
        case platform::ActionId::Jump:         return "Jump";
        case platform::ActionId::Fire:         return "Fire";
        case platform::ActionId::Boost:        return "Boost";
        case platform::ActionId::Quit:         return "Quit";
        case platform::ActionId::Custom0:      return "Custom0";
        case platform::ActionId::Custom1:      return "Custom1";
        case platform::ActionId::Count:        return "Unknown";
    }
    return "Unknown";
}

[[nodiscard]] std::string_view warp_status_name(animation::WarpEvaluationStatus st) noexcept {
    switch (st) {
        case animation::WarpEvaluationStatus::Inactive:      return "inactive";
        case animation::WarpEvaluationStatus::Active:        return "active";
        case animation::WarpEvaluationStatus::Completed:     return "completed";
        case animation::WarpEvaluationStatus::Obstructed:    return "obstructed";
        case animation::WarpEvaluationStatus::TargetMissing: return "target_missing";
    }
    return "inactive";
}

} // namespace

Status SimulationSession::configure_gameplay_debugger(const GameplayDebuggerConfig& cfg) {
    if (auto st = gameplay_debugger_.configure(cfg); !st) {
        return st;
    }
    gameplay_debugger_.set_session_info(
        scene_doc_.name.empty() ? std::string("SimulationSession") : scene_doc_.name,
        scene_doc_.name,
        active_scene_hash_,
        rng_seed_,
        clock_.fixed_dt());
    return {};
}

void SimulationSession::set_gameplay_debugger_enabled(bool enabled) noexcept {
    gameplay_debugger_.set_enabled(enabled);
    if (enabled) {
        gameplay_debugger_.set_session_info(
            scene_doc_.name.empty() ? std::string("SimulationSession") : scene_doc_.name,
            scene_doc_.name,
            active_scene_hash_,
            rng_seed_,
            clock_.fixed_dt());
    }
}

uint64_t SimulationSession::record_gameplay_event(GameplayEventCategory category,
                                                  ecs::Entity entity,
                                                  std::string_view state_tag,
                                                  std::string_view detail,
                                                  float value_f32,
                                                  ecs::Entity peer,
                                                  std::optional<Vec3> local_pos_override) {
    if (!gameplay_debugger_.is_enabled()) [[likely]] {
        return 0ULL;
    }
    GameplayEvent ev{};
    ev.fixed_tick = clock_.fixed_tick();
    ev.category = category;
    ev.entity_id = entity.is_valid() ? entity.packed() : 0ULL;
    ev.entity_name = entity.is_valid() ? entity_name_for(entity) : std::string{};
    ev.peer_entity_name = peer.is_valid() ? entity_name_for(peer) : std::string{};
    if (local_pos_override.has_value()) {
        ev.world_pos = local_to_world_coord(*local_pos_override);
    } else if (entity.is_valid() && world_.is_alive(entity)) {
        if (const auto* tf = world_.get<ecs::TransformComponent>(entity)) {
            ev.world_pos = local_to_world_coord(Vec3(tf->position));
        }
    }
    ev.value_f32 = value_f32;
    ev.state_tag = std::string(state_tag);
    ev.detail = std::string(detail);
    return gameplay_debugger_.record_event(std::move(ev));
}

uint64_t SimulationSession::record_gameplay_event_named(GameplayEventCategory category,
                                                        std::string_view entity_name,
                                                        std::string_view state_tag,
                                                        std::string_view detail,
                                                        float value_f32,
                                                        std::string_view peer_name,
                                                        WorldCoord3 world_pos) {
    if (!gameplay_debugger_.is_enabled()) [[likely]] {
        return 0ULL;
    }
    GameplayEvent ev{};
    ev.fixed_tick = clock_.fixed_tick();
    ev.category = category;
    if (!entity_name.empty()) {
        if (auto it = entity_map_.entities.find(std::string(entity_name));
            it != entity_map_.entities.end() && world_.is_alive(it->second)) {
            ev.entity_id = it->second.packed();
        }
    }
    ev.entity_name = std::string(entity_name);
    ev.peer_entity_name = std::string(peer_name);
    ev.world_pos = world_pos;
    ev.value_f32 = value_f32;
    ev.state_tag = std::string(state_tag);
    ev.detail = std::string(detail);
    return gameplay_debugger_.record_event(std::move(ev));
}

GameplayTrace SimulationSession::export_gameplay_trace() const {
    GameplayTrace trace = gameplay_debugger_.export_trace(
        clock_.fixed_tick(),
        compute_simulation_state_hash());
    if (trace.meta.scene_name.empty()) {
        trace.meta.scene_name = scene_doc_.name;
    }
    if (trace.meta.session_name.empty()) {
        trace.meta.session_name = scene_doc_.name.empty() ? std::string("SimulationSession") : scene_doc_.name;
    }
    if (trace.meta.scene_hash == 0ULL) {
        trace.meta.scene_hash = active_scene_hash_;
    }
    if (trace.meta.rng_seed == 0ULL) {
        trace.meta.rng_seed = rng_seed_;
    }
    trace.meta.fixed_dt = clock_.fixed_dt();
    return trace;
}

void SimulationSession::capture_gameplay_debug_inputs(uint64_t tick) {
    if (!gameplay_debugger_.config().capture_inputs) {
        return;
    }
    const uint32_t prev_bits = gameplay_debugger_.has_prev_action_bits()
        ? gameplay_debugger_.prev_action_bits()
        : 0u;
    uint32_t cur_bits = 0u;
    constexpr size_t kNumActions = static_cast<size_t>(platform::ActionId::Count);
    for (size_t i = 0u; i < kNumActions; ++i) {
        const auto aid = static_cast<platform::ActionId>(i);
        const bool held = input_buffer_.is_pressed(aid);
        const bool jp = input_buffer_.just_pressed(aid);
        const bool jr = input_buffer_.just_released(aid);
        const uint32_t bit = 1u << static_cast<uint32_t>(i);
        const bool was_held = (prev_bits & bit) != 0u;
        if (held) {
            cur_bits |= bit;
        }
        const std::string_view aname = action_id_name(aid);
        if (jp || (held && !was_held)) {
            GameplayEvent ev{};
            ev.fixed_tick = tick;
            ev.category = GameplayEventCategory::Input;
            ev.entity_name = "Input";
            ev.value_f32 = 1.0f;
            ev.state_tag = std::string("action:") + std::string(aname) + ":pressed";
            ev.detail = std::string("Action ") + std::string(aname) + " pressed";
            (void)gameplay_debugger_.record_event(std::move(ev));
        } else if (jr || (!held && was_held)) {
            GameplayEvent ev{};
            ev.fixed_tick = tick;
            ev.category = GameplayEventCategory::Input;
            ev.entity_name = "Input";
            ev.value_f32 = 0.0f;
            ev.state_tag = std::string("action:") + std::string(aname) + ":released";
            ev.detail = std::string("Action ") + std::string(aname) + " released";
            (void)gameplay_debugger_.record_event(std::move(ev));
        }
    }
    gameplay_debugger_.set_prev_action_bits(cur_bits);
    gameplay_debugger_.set_has_prev_action_bits(true);

    for (const SimulationEntityDrive& drv : pending_drives_) {
        if (!drv.has_move_vel && !drv.has_force && !drv.has_impulse) continue;
        GameplayEvent ev{};
        ev.fixed_tick = tick;
        ev.category = GameplayEventCategory::Input;
        ev.entity_name = drv.entity;
        if (drv.has_impulse) {
            ev.state_tag = "drive:impulse";
            ev.value_f32 = std::sqrt(drv.impulse.x * drv.impulse.x +
                                     drv.impulse.y * drv.impulse.y +
                                     drv.impulse.z * drv.impulse.z);
            ev.detail = std::format("impulse=({:.3f},{:.3f},{:.3f})", drv.impulse.x, drv.impulse.y, drv.impulse.z);
        } else if (drv.has_force) {
            ev.state_tag = "drive:force";
            ev.value_f32 = std::sqrt(drv.force.x * drv.force.x +
                                     drv.force.y * drv.force.y +
                                     drv.force.z * drv.force.z);
            ev.detail = std::format("force=({:.3f},{:.3f},{:.3f})", drv.force.x, drv.force.y, drv.force.z);
        } else {
            ev.state_tag = "drive:move";
            ev.value_f32 = std::sqrt(drv.move_vel.x * drv.move_vel.x +
                                     drv.move_vel.y * drv.move_vel.y +
                                     drv.move_vel.z * drv.move_vel.z);
            ev.detail = std::format("move_vel=({:.3f},{:.3f},{:.3f})", drv.move_vel.x, drv.move_vel.y, drv.move_vel.z);
        }
        (void)gameplay_debugger_.record_event(std::move(ev));
    }
}

void SimulationSession::capture_gameplay_debug_physics_events(uint64_t tick) {
    if (!gameplay_debugger_.config().capture_physics) {
        return;
    }
    auto record_contact = [&](const physics::ContactEvent& ce) {
        if (ce.type != physics::ContactEventType::Enter) {
            return;
        }
        GameplayEvent ev{};
        ev.fixed_tick = tick;
        ev.category = ce.is_trigger ? GameplayEventCategory::Trigger
                                    : GameplayEventCategory::PhysicsContact;
        ev.entity_id = ce.entity_a.is_valid() ? ce.entity_a.packed() : 0ULL;
        ev.entity_name = ce.entity_a.is_valid() ? entity_name_for(ce.entity_a) : std::string{};
        ev.peer_entity_name = ce.entity_b.is_valid() ? entity_name_for(ce.entity_b) : std::string{};
        ev.world_pos = local_to_world_coord(ce.point);
        ev.value_f32 = ce.impulse;
        ev.state_tag = ce.is_trigger ? "trigger_enter" : "contact_enter";
        ev.detail = ce.is_trigger
            ? std::format("trigger {} <-> {}", ev.entity_name, ev.peer_entity_name)
            : std::format("contact {} <-> {} impulse={:.3f}", ev.entity_name, ev.peer_entity_name, ce.impulse);
        (void)gameplay_debugger_.record_event(std::move(ev));
    };

    for (const physics::ContactEvent& ce : physics_.last_step_events()) {
        record_contact(ce);
    }
    if (config_.auto_step_character_controllers && !controllers_.empty()) {
        std::vector<std::string> cc_names;
        cc_names.reserve(controllers_.size());
        for (const auto& [cname, _] : controllers_) cc_names.push_back(cname);
        std::sort(cc_names.begin(), cc_names.end());
        for (const std::string& cname : cc_names) {
            const auto& cc = controllers_.at(cname);
            if (cc.proxy_body() != physics::kInvalidBody && physics_.is_valid_body(cc.proxy_body())) {
                continue;
            }
            for (const physics::ContactEvent& ce : cc.last_trigger_events()) {
                record_contact(ce);
            }
        }
    }
}

void SimulationSession::capture_gameplay_debug_ai_and_anim_events(uint64_t tick) {
    const GameplayDebuggerConfig& cfg = gameplay_debugger_.config();

    if (ai_ && cfg.capture_ai) {
        std::vector<ecs::Entity> ai_ents;
        world_.each<ecs::AiAgentComponent>([&](ecs::Entity e, const ecs::AiAgentComponent&) {
            ai_ents.push_back(e);
        });
        std::sort(ai_ents.begin(), ai_ents.end(),
                  [](ecs::Entity a, ecs::Entity b) { return a.packed() < b.packed(); });
        for (ecs::Entity e : ai_ents) {
            const auto* ag = ai_->get_agent(e);
            if (!ag) continue;
            const bool alerted = ag->blackboard.get_bool("alerted").value_or(false) ||
                                 ag->blackboard.get_bool("has_target").value_or(false);
            const std::string cur_state = std::string(ai::bt_status_name(ag->bt.last_status())) +
                                          (alerted ? ":alert" : ":calm");
            std::string prev_state;
            if (gameplay_debugger_.update_ai_state(e.packed(), cur_state, prev_state)) {
                GameplayEvent ev{};
                ev.fixed_tick = tick;
                ev.category = GameplayEventCategory::AiTransition;
                ev.entity_id = e.packed();
                ev.entity_name = entity_name_for(e);
                if (const auto* tf = world_.get<ecs::TransformComponent>(e)) {
                    ev.world_pos = local_to_world_coord(Vec3(tf->position));
                }
                ev.value_f32 = alerted ? 1.0f : 0.0f;
                ev.state_tag = cur_state;
                ev.detail = prev_state.empty()
                    ? ("ai_init:" + cur_state)
                    : (prev_state + " -> " + cur_state);
                (void)gameplay_debugger_.record_event(std::move(ev));
            }
        }
    }

    if (anim_ && (cfg.capture_anim || cfg.capture_motion_warp)) {
        std::vector<ecs::Entity> sk_ents;
        world_.each<ecs::SkinnedMeshComponent>([&](ecs::Entity e, const ecs::SkinnedMeshComponent&) {
            sk_ents.push_back(e);
        });
        std::sort(sk_ents.begin(), sk_ents.end(),
                  [](ecs::Entity a, ecs::Entity b) { return a.packed() < b.packed(); });
        for (ecs::Entity e : sk_ents) {
            if (cfg.capture_anim) {
                if (const auto* ag = anim_->get_anim_graph(e)) {
                    const std::string_view sname = ag->active_state_name();
                    if (!sname.empty()) {
                        std::string prev_state;
                        if (gameplay_debugger_.update_anim_state(e.packed(), sname, prev_state)) {
                            GameplayEvent ev{};
                            ev.fixed_tick = tick;
                            ev.category = GameplayEventCategory::AnimState;
                            ev.entity_id = e.packed();
                            ev.entity_name = entity_name_for(e);
                            if (const auto* tf = world_.get<ecs::TransformComponent>(e)) {
                                ev.world_pos = local_to_world_coord(Vec3(tf->position));
                            }
                            ev.state_tag = std::string(sname);
                            ev.detail = prev_state.empty()
                                ? ("anim_init:" + std::string(sname))
                                : (prev_state + " -> " + std::string(sname));
                            (void)gameplay_debugger_.record_event(std::move(ev));
                        }
                    }
                }
            }
            if (cfg.capture_motion_warp) {
                if (const auto* mw = anim_->get_motion_warper(e)) {
                    const auto& mst = mw->state();
                    const std::string cur_warp = std::format(
                        "{}:win={}",
                        warp_status_name(mst.last_status),
                        mst.active_window_index == UINT32_MAX ? -1 : static_cast<int32_t>(mst.active_window_index));
                    std::string prev_warp;
                    if (gameplay_debugger_.update_warp_state(e.packed(), cur_warp, prev_warp)) {
                        GameplayEvent ev{};
                        ev.fixed_tick = tick;
                        ev.category = GameplayEventCategory::MotionWarp;
                        ev.entity_id = e.packed();
                        ev.entity_name = entity_name_for(e);
                        if (const auto* tf = world_.get<ecs::TransformComponent>(e)) {
                            ev.world_pos = local_to_world_coord(Vec3(tf->position));
                        }
                        ev.value_f32 = static_cast<float>(mst.completed_warps);
                        ev.state_tag = std::string(warp_status_name(mst.last_status));
                        ev.detail = prev_warp.empty() ? cur_warp : (prev_warp + " -> " + cur_warp);
                        (void)gameplay_debugger_.record_event(std::move(ev));
                    }
                }
            }
        }
    }
}

void SimulationSession::capture_gameplay_debug_checkpoint(uint64_t tick, double sim_time) {
    const GameplayDebuggerConfig& cfg = gameplay_debugger_.config();
    const uint32_t interval = std::max(cfg.checkpoint_interval, 1u);
    if ((tick % static_cast<uint64_t>(interval)) != 0ULL) {
        return;
    }

    TickCheckpoint cp{};
    cp.tick = tick;
    cp.sim_time = sim_time;
    cp.state_hash = compute_simulation_state_hash();

    struct RankedEntity {
        uint8_t priority = 2u;
        std::string name;
        ecs::Entity entity = ecs::Entity::null();
    };
    std::vector<RankedEntity> ranked;
    world_.each<ecs::TransformComponent>([&](ecs::Entity e, const ecs::TransformComponent&) {
        std::string ename = entity_name_for(e);
        if (ename.empty()) return;
        uint8_t prio = 2u;
        if (world_.has<ecs::CharacterControllerComponent>(e) ||
            world_.has<ecs::AiAgentComponent>(e) ||
            world_.has<ecs::SkinnedMeshComponent>(e)) {
            prio = 0u;
        } else if (world_.has<ecs::RigidBodyDescComponent>(e) ||
                   world_.has<ecs::ScriptComponent>(e)) {
            prio = 1u;
        }
        ranked.push_back(RankedEntity{prio, std::move(ename), e});
    });

    std::sort(ranked.begin(), ranked.end(), [](const RankedEntity& a, const RankedEntity& b) {
        if (a.priority != b.priority) return a.priority < b.priority;
        if (a.name != b.name) return a.name < b.name;
        return a.entity.packed() < b.entity.packed();
    });

    const size_t limit = std::min<size_t>(ranked.size(), static_cast<size_t>(cfg.max_entities_per_checkpoint));
    cp.entities.reserve(limit);
    const double inv_dt = 1.0 / std::max(clock_.fixed_dt() * static_cast<double>(interval), 1e-6);

    for (size_t i = 0u; i < limit; ++i) {
        const ecs::Entity e = ranked[i].entity;
        const auto* tf = world_.get<ecs::TransformComponent>(e);
        if (!tf) continue;

        EntityCheckpointSample sample{};
        sample.entity_id = e.packed();
        sample.entity_name = ranked[i].name;
        sample.world_pos = local_to_world_coord(Vec3(tf->position));

        WorldCoord3 prev_pos{};
        const bool had_prev = gameplay_debugger_.lookup_and_update_entity_pos(
            e.packed(), sample.world_pos, prev_pos);

        bool got_vel = false;
        if (const auto* rb = world_.get<ecs::RigidBodyDescComponent>(e);
            rb && physics_.is_valid_body(rb->body_handle)) {
            const Vec3 lv = physics_.body_linear_velocity(rb->body_handle);
            sample.velocity = lv.to_float3();
            got_vel = true;
        }
        if (!got_vel && had_prev) {
            sample.velocity = Float3{
                static_cast<float>((sample.world_pos.x - prev_pos.x) * inv_dt),
                static_cast<float>((sample.world_pos.y - prev_pos.y) * inv_dt),
                static_cast<float>((sample.world_pos.z - prev_pos.z) * inv_dt)
            };
        }

        // Compact entity state tag (anim / ai / cc / mesh visibility)
        if (anim_) {
            if (const auto* ag = anim_->get_anim_graph(e)) {
                const std::string_view an = ag->active_state_name();
                if (!an.empty()) sample.state_tag = std::string("anim:") + std::string(an);
            }
        }
        if (sample.state_tag.empty() && ai_) {
            if (const auto* ag = ai_->get_agent(e)) {
                const bool alerted = ag->blackboard.get_bool("alerted").value_or(false);
                sample.state_tag = std::string("ai:") + std::string(ai::bt_status_name(ag->bt.last_status())) +
                                   (alerted ? ":alert" : ":calm");
            }
        }
        if (sample.state_tag.empty()) {
            if (const auto* mr = world_.get<ecs::MeshRendererComponent>(e); mr && !mr->visible) {
                sample.state_tag = "hidden";
            } else if (world_.has<ecs::CharacterControllerComponent>(e)) {
                sample.state_tag = "character";
            } else {
                sample.state_tag = "active";
            }
        }

        cp.entities.push_back(std::move(sample));
    }

    gameplay_debugger_.record_checkpoint(std::move(cp));
}

} // namespace stratum::runtime
