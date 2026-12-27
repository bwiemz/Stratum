#include "stratum/runtime/simulation_session.hpp"

#include "stratum/animation/gltf_skin.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scripting/script_host.hpp"
#include "stratum/scripting/script_vm.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stratum::runtime {

namespace {

std::filesystem::path resolve_save_asset_root(const std::filesystem::path& dir_or_file) {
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

Result<scene::SaveGameData> SimulationSession::capture_save_data(
    const scene::SaveCustomBag& custom_bag) const {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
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
            if (const physics::ClothSim* csim = physics::get_cloth_sim(*cl); csim && csim->is_initialized()) {
                const physics::ClothSimSnapshot snap = csim->capture_snapshot();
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
            if (const physics::HairSim* hsim = physics::get_hair_sim(*hr); hsim && hsim->is_initialized()) {
                const physics::HairSimSnapshot snap = hsim->capture_snapshot();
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

Result<scene::SaveWriteResult> SimulationSession::save_to_slot(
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

Result<scene::SaveRestoreResult> SimulationSession::apply_save_data(
    const scene::SaveGameData& save,
    scene::SaveCustomBag* out_custom_bag,
    const SaveRestoreHostHooks* host_hooks) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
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
            const std::filesystem::path next_root = resolve_save_asset_root(target_scene);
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
        auto dry_subs = (host_hooks && host_hooks->stage_target_scene_subsystems)
            ? host_hooks->stage_target_scene_subsystems(dry_scene->expanded_document(), effective_base_dir)
            : stage_cpu_subsystems(dry_scene->expanded_document(), effective_base_dir, false, true);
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
            const std::filesystem::path sp = resolve_uri_path(sc.script_uri, effective_base_dir);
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
                        if (const physics::ClothSim* csim = physics::get_cloth_sim(*cl);
                            csim && csim->is_initialized() &&
                            cl->cols == cls.cols && cl->rows == cls.rows && cl->pin_mode == cls.pin_mode) {
                            exp_verts = csim->vertex_count();
                            exp_stretch = csim->stretch_constraints().size();
                            exp_bend = csim->bend_constraints().size();
                            exp_tris = csim->triangle_count();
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
                        if (const physics::HairSim* hsim = physics::get_hair_sim(*hr);
                            hsim && hsim->is_initialized() &&
                            hr->guide_strand_count == hrs.guide_strand_count &&
                            hr->points_per_strand == hrs.points_per_strand) {
                            exp_pts = hsim->total_guide_points();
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
            const std::filesystem::path sp = resolve_uri_path(sq.sequence_uri, effective_base_dir);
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
        animation::AnimationSystemCpu::EntityAnimSnapshot snap{};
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
        std::vector<animation::AnimationSystemCpu::SkinnedAssetSnapshot> anim_assets;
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
        if (const physics::ClothSim* csim = physics::get_cloth_sim(cl); csim && csim->is_initialized()) {
            scene::EntityId eid{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                eid = scene::EntityId{pid->hi, pid->lo};
            }
            ckpt.cloth_sims.push_back(ClothSimBackup{e, eid, *csim, cl.gpu_state_revision});
        }
    });
    world_.each<ecs::HairComponent>([&](ecs::Entity e, const ecs::HairComponent& hr) {
        if (const physics::HairSim* hsim = physics::get_hair_sim(hr); hsim && hsim->is_initialized()) {
            scene::EntityId eid{};
            if (const auto* pid = world_.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                eid = scene::EntityId{pid->hi, pid->lo};
            }
            ckpt.hair_sims.push_back(HairSimBackup{e, eid, *hsim, hr.gpu_state_revision});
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
            if (streamer_ && streamer_->is_initialized()) {
                streamer_->notify_entity_destroyed(e);
            }
        };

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
            plugin_manager().attach_bt_registry(&ai_->leaf_registry());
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
            physics::ClothSim& csim = physics::ensure_cloth_sim(*cl, wm);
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
            if (!csim.restore_snapshot(snap)) {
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
            physics::HairSim& hsim = physics::ensure_hair_sim(*hr, scalp_wm);
            physics::HairSimSnapshot snap{};
            snap.positions = hrs.positions;
            snap.prev_positions = hrs.prev_positions;
            snap.prev_frame_positions = hrs.prev_frame_positions;
            snap.velocities = hrs.velocities;
            snap.sim_time = hrs.sim_time;
            snap.step_count = hrs.step_count;
            if (!hsim.restore_snapshot(snap)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "HairSim::restore_snapshot failed due to mismatched strand point counts"));
            }
            ++hr->gpu_state_revision;
            return {};
        };

        return hooks;
    };

    bool world_replaced = false;
    bool streamer_mutated = false;
    std::vector<ecs::Entity> recreated_base_entities;
    std::unique_ptr<scripting::ScriptSystem> stashed_scripts;

    auto rollback_to_checkpoint = [&]() {
        if (world_replaced) {
            if (ckpt.has_scene) {
                if (host_hooks && host_hooks->load_target_scene) {
                    (void)host_hooks->load_target_scene(ckpt.scene_doc, ckpt.scene_base_dir, ckpt.scene_path);
                } else {
                    (void)load_scene_document_transactional(
                        ckpt.scene_doc, ckpt.scene_base_dir, SceneTransitionMode::ReplaceWorld, {}, true, ckpt.scene_path);
                }
            } else if (host_hooks && host_hooks->unload_scene) {
                host_hooks->unload_scene();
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
                const Status ast = (host_hooks && host_hooks->attach_partition)
                    ? host_hooks->attach_partition(ckpt.streamer_manifest, ckpt.streamer_base_dir, ckpt.streamer_config)
                    : attach_world_partition(ckpt.streamer_manifest, ckpt.streamer_base_dir, ckpt.streamer_config);
                if (ast && streamer_ && streamer_->is_initialized()) {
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

        if (!ckpt.anim_snapshots.empty()) {
            if (!anim_) {
                anim_ = create_animation_system();
                if (host_hooks && host_hooks->init_gpu_animation) {
                    (void)host_hooks->init_gpu_animation();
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
            if (world_replaced && host_hooks && host_hooks->register_gpu_animation) {
                host_hooks->register_gpu_animation();
            }
        }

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
        reset_character_controllers_state();
        wire_ai_and_audio_callbacks();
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
        const Status lst = (host_hooks && host_hooks->load_target_scene)
            ? host_hooks->load_target_scene(*target_scene_doc, target_scene.parent_path(), target_scene)
            : load_scene_document_transactional(
                  *target_scene_doc, target_scene.parent_path(),
                  SceneTransitionMode::ReplaceWorld, {}, true, target_scene);
        if (!lst) {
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
                    anim_ = create_animation_system();
                    if (host_hooks && host_hooks->init_gpu_animation) {
                        if (auto ast = host_hooks->init_gpu_animation(); !ast) {
                            rollback_to_checkpoint();
                            return std::unexpected(ast.error());
                        }
                    }
                }
                const uint64_t sk_id = assets::AssetRegistry::compute_asset_id(se.skeleton->uri);
                if (!anim_->get_skinned_asset(sk_id)) {
                    const std::filesystem::path sk_path = resolve_uri_path(se.skeleton->uri, scene_base_dir_);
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
                        se.skeleton->anim_graph_uri, scene_base_dir_);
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
                plugin_manager().attach_bt_registry(&ai_->leaf_registry());
                if (!se.ai_agent->behavior_tree_uri.empty()) {
                    const uint64_t btid = assets::AssetRegistry::compute_asset_id(se.ai_agent->behavior_tree_uri);
                    if (!ai_->has_behavior_tree(btid)) {
                        const std::filesystem::path btp = resolve_uri_path(
                            se.ai_agent->behavior_tree_uri, scene_base_dir_);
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
        if (rebound_any_skeleton && anim_ && host_hooks && host_hooks->register_gpu_animation) {
            host_hooks->register_gpu_animation();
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
        if (host_hooks && host_hooks->reset_gpu_particles) {
            host_hooks->reset_gpu_particles();
        }
        particles_.sync_from_ecs(world_);
    }
    if (host_hooks && host_hooks->reset_gpu_cloth_and_atmosphere) {
        host_hooks->reset_gpu_cloth_and_atmosphere();
    }
    sync_world_cloth_meshes();
    if (anim_) {
        anim_->reclaim_orphaned_entities(world_);
        anim_->refresh_ik_and_skin_matrices(world_);
    }
    if (ai_) {
        ai_->perception().clear_pending_sounds();
        ai_->reclaim_orphaned_entities(world_);
        wire_ai_and_audio_callbacks();
    }
    reset_character_controllers_state();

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

Result<scene::SaveRestoreResult> SimulationSession::load_from_slot(
    const std::filesystem::path& path,
    scene::SaveCustomBag* out_custom_bag,
    const scene::SaveMigrationRegistry* migrators,
    std::optional<scene::SaveFormat> format_hint,
    const SaveRestoreHostHooks* host_hooks) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }
    auto loaded = scene::load_save_file(path, migrators, format_hint);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    return apply_save_data(*loaded, out_custom_bag, host_hooks);
}

Result<scene::SaveFallbackLoadResult> SimulationSession::load_from_slot_with_fallback(
    const std::filesystem::path& path,
    scene::SaveCustomBag* out_custom_bag,
    const scene::SaveMigrationRegistry* migrators,
    std::optional<scene::SaveFormat> format_hint,
    const SaveRestoreHostHooks* host_hooks) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SimulationSession not initialized"));
    }

    Error primary_err{};
    auto primary = scene::load_save_file(path, migrators, format_hint);
    if (primary) {
        auto applied = apply_save_data(*primary, out_custom_bag, host_hooks);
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

    auto applied_bak = apply_save_data(*backup, out_custom_bag, host_hooks);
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

} // namespace stratum::runtime
