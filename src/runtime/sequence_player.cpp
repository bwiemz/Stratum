#include "stratum/runtime/sequence_player.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace stratum::runtime {

namespace {

constexpr uint32_t kMaxLoopsPerStep = 16u;

[[nodiscard]] float canonical_f32(float v) noexcept {
    return (v == 0.0f) ? 0.0f : v;
}

[[nodiscard]] uint64_t hash_u64(uint64_t h, uint64_t v) noexcept {
    return hash_combine(h, v);
}

[[nodiscard]] uint64_t hash_f32(uint64_t h, float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(canonical_f32(v));
    return hash_u64(h, static_cast<uint64_t>(bits));
}

} // namespace

void SequencePlayer::clear_v2_runtime_outputs() noexcept {
    current_post_process_ = scene::EvaluatedPostProcess{};
    active_subtitles_.clear();
    active_material_params_.clear();
    active_anim_blends_.clear();
    last_evaluated_camera_ = scene::EvaluatedCamera{};
}

rhi::CinematicPostParams SequencePlayer::cinematic_post_params() const noexcept {
    rhi::CinematicPostParams out{};
    if (!loaded_ || !current_post_process_.active) {
        return out;
    }
    out.active = true;
    out.exposure = current_post_process_.exposure;
    out.dof_focus_dist = current_post_process_.dof_focus_dist;
    out.dof_aperture = current_post_process_.dof_aperture;
    out.dof_focal_length = current_post_process_.dof_focal_length;
    out.bloom_intensity = current_post_process_.bloom_intensity;
    out.letterbox_aspect = current_post_process_.letterbox_aspect;
    out.fade_rgba = current_post_process_.fade_rgba;
    return out;
}

Status SequencePlayer::load(scene::SequenceDocument doc,
                            std::string source_uri,
                            ecs::World* world_to_restore) {
    if (auto vst = scene::validate_sequence(doc); !vst) {
        return vst;
    }
    if (world_to_restore != nullptr && camera_backup_captured_) {
        restore_camera_backup(*world_to_restore);
    } else if (camera_backup_captured_) {
        camera_backup_.clear();
        rail_camera_entity_ = ecs::Entity::null();
        owned_rail_camera_ = ecs::Entity::null();
        camera_backup_captured_ = false;
        camera_overridden_ = false;
    }

    doc_ = std::move(doc);
    source_uri_ = std::move(source_uri);
    loaded_ = true;
    playing_ = false;
    paused_ = false;
    loop_ = doc_.loop;
    start_cues_fired_ = false;
    time_sec_ = 0.0f;
    cues_fired_total_ = 0u;
    camera_restored_ = false;
    clear_v2_runtime_outputs();
    return {};
}

void SequencePlayer::unload(ecs::World* world) noexcept {
    if (world != nullptr) {
        restore_camera_backup(*world);
        restore_material_param_backups(*world);
    } else {
        camera_backup_.clear();
        material_param_backups_.clear();
        rail_camera_entity_ = ecs::Entity::null();
        owned_rail_camera_ = ecs::Entity::null();
        camera_backup_captured_ = false;
        camera_overridden_ = false;
    }
    doc_ = scene::SequenceDocument{};
    source_uri_.clear();
    loaded_ = false;
    playing_ = false;
    paused_ = false;
    loop_ = false;
    start_cues_fired_ = false;
    time_sec_ = 0.0f;
    cues_fired_total_ = 0u;
    camera_restored_ = false;
    clear_v2_runtime_outputs();
}

void SequencePlayer::set_playback_rate(float rate) noexcept {
    if (!std::isfinite(rate)) {
        return;
    }
    playback_rate_ = std::clamp(rate, 0.0f, 16.0f);
}

ecs::Entity SequencePlayer::resolve_entity(const ecs::World& world,
                                           const scene::EntityMap& entity_map,
                                           std::string_view name) const noexcept {
    if (name.empty()) {
        return ecs::Entity::null();
    }
    const std::string key(name);
    if (auto it = entity_map.entities.find(key);
        it != entity_map.entities.end() && world.is_alive(it->second)) {
        return it->second;
    }
    if (auto it = entity_map.cameras.find(key);
        it != entity_map.cameras.end() && world.is_alive(it->second)) {
        return it->second;
    }
    if (auto it = entity_map.lights.find(key);
        it != entity_map.lights.end() && world.is_alive(it->second)) {
        return it->second;
    }
    ecs::Entity found = ecs::Entity::null();
    world.each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
        if (!found.is_valid() && nc.view() == name) {
            found = e;
        }
    });
    return found;
}

void SequencePlayer::capture_camera_backup(ecs::World& world) {
    if (camera_backup_captured_) {
        return;
    }
    camera_backup_.clear();
    rail_camera_entity_ = ecs::Entity::null();

    world.each<ecs::CameraComponent, ecs::TransformComponent>(
        [&](ecs::Entity e, const ecs::CameraComponent& cc, const ecs::TransformComponent& tf) {
            SavedCameraState sc{};
            sc.entity = e;
            if (const auto* nc = world.get<ecs::NameComponent>(e)) {
                sc.name = std::string(nc->view());
            }
            sc.position = tf.position;
            sc.rotation = tf.rotation;
            sc.scale = tf.scale;
            sc.fov_y_deg = cc.fov_y_deg;
            sc.near_z = cc.near_z;
            sc.far_z = cc.far_z;
            sc.primary = cc.primary;
            if (cc.primary && !rail_camera_entity_.is_valid()) {
                rail_camera_entity_ = e;
            }
            camera_backup_.push_back(std::move(sc));
        });

    std::sort(camera_backup_.begin(), camera_backup_.end(),
              [](const SavedCameraState& a, const SavedCameraState& b) noexcept {
                  if (a.name != b.name) return a.name < b.name;
                  return a.entity.packed() < b.entity.packed();
              });

    if (!rail_camera_entity_.is_valid()) {
        if (!camera_backup_.empty()) {
            rail_camera_entity_ = camera_backup_.front().entity;
        } else {
            owned_rail_camera_ = world.create_entity();
            ecs::NameComponent nc{};
            nc.set_name("__SequenceRailCamera__");
            world.add_component(owned_rail_camera_, nc);
            world.add_component(owned_rail_camera_, ecs::TransformComponent{});
            ecs::CameraComponent cc{};
            cc.primary = true;
            world.add_component(owned_rail_camera_, cc);
            rail_camera_entity_ = owned_rail_camera_;
        }
    }

    camera_backup_captured_ = true;
    camera_overridden_ = true;
    camera_restored_ = false;
}

void SequencePlayer::restore_camera_backup(ecs::World& world) noexcept {
    if (!camera_backup_captured_) {
        return;
    }

    for (SavedCameraState& sc : camera_backup_) {
        ecs::Entity target = sc.entity;
        if (!target.is_valid() || !world.is_alive(target)) {
            target = ecs::Entity::null();
            if (!sc.name.empty()) {
                world.each<ecs::CameraComponent, ecs::NameComponent>(
                    [&](ecs::Entity e, const ecs::CameraComponent&, const ecs::NameComponent& nc) {
                        if (!target.is_valid() && nc.view() == sc.name) {
                            target = e;
                        }
                    });
            }
        }
        if (target.is_valid() && world.is_alive(target)) {
            if (auto* tf = world.get<ecs::TransformComponent>(target)) {
                tf->position = sc.position;
                tf->rotation = sc.rotation;
                tf->scale = sc.scale;
                tf->dirty = true;
            }
            if (auto* cc = world.get<ecs::CameraComponent>(target)) {
                cc->fov_y_deg = sc.fov_y_deg;
                cc->near_z = sc.near_z;
                cc->far_z = sc.far_z;
                cc->primary = sc.primary;
            }
        }
    }

    if (owned_rail_camera_.is_valid() && world.is_alive(owned_rail_camera_)) {
        world.destroy_entity(owned_rail_camera_);
    }

    camera_backup_.clear();
    rail_camera_entity_ = ecs::Entity::null();
    owned_rail_camera_ = ecs::Entity::null();
    camera_backup_captured_ = false;
    camera_overridden_ = false;
    camera_restored_ = true;
}

void SequencePlayer::backup_material_param_once(ecs::Entity ent,
                                                std::string_view param_name,
                                                const ecs::MaterialComponent& mat) {
    for (const SavedMaterialParamBackup& b : material_param_backups_) {
        if (b.entity == ent && b.param_name == param_name) {
            return;
        }
    }
    SavedMaterialParamBackup rec{};
    rec.entity = ent;
    rec.param_name = std::string(param_name);
    for (const auto& [k, v] : mat.param_overrides) {
        if (k == param_name) {
            rec.had_prior_value = true;
            rec.prior_value = v;
            break;
        }
    }
    material_param_backups_.push_back(std::move(rec));
}

void SequencePlayer::restore_material_param_backups(ecs::World& world) noexcept {
    for (auto it = material_param_backups_.rbegin(); it != material_param_backups_.rend(); ++it) {
        const SavedMaterialParamBackup& b = *it;
        if (!b.entity.is_valid() || !world.is_alive(b.entity)) {
            continue;
        }
        auto* mat = world.get<ecs::MaterialComponent>(b.entity);
        if (!mat) {
            continue;
        }
        if (b.had_prior_value) {
            bool updated = false;
            for (auto& [k, v] : mat->param_overrides) {
                if (k == b.param_name) {
                    v = b.prior_value;
                    updated = true;
                    break;
                }
            }
            if (!updated) {
                mat->param_overrides.emplace_back(b.param_name, b.prior_value);
            }
        } else {
            std::erase_if(mat->param_overrides, [&](const auto& kv) {
                return kv.first == b.param_name;
            });
        }
    }
    material_param_backups_.clear();
}

void SequencePlayer::apply_camera_at(ecs::World& world,
                                     const scene::EntityMap& entity_map,
                                     float time_sec) {
    capture_camera_backup(world);

    auto entity_pos_lookup = [&](std::string_view name) -> std::optional<Float3> {
        const ecs::Entity ent = resolve_entity(world, entity_map, name);
        if (!ent.is_valid() || !world.is_alive(ent)) {
            return std::nullopt;
        }
        if (const auto* tf = world.get<ecs::TransformComponent>(ent)) {
            if (!tf->dirty) {
                return Float3{tf->world_matrix.cols[3].x, tf->world_matrix.cols[3].y, tf->world_matrix.cols[3].z};
            }
            return tf->position;
        }
        return std::nullopt;
    };

    auto camera_pose_lookup = [&](std::string_view name) -> std::optional<scene::CameraPose> {
        const ecs::Entity ent = resolve_entity(world, entity_map, name);
        if (!ent.is_valid() || !world.is_alive(ent)) {
            return std::nullopt;
        }
        // If looking up the rail camera entity itself, use its backed-up pose so cross-blends
        // remain 100% scrub-invariant and never feed back their own blended output.
        if (ent == rail_camera_entity_) {
            for (const SavedCameraState& sc : camera_backup_) {
                if (sc.entity == ent || (!sc.name.empty() && sc.name == name)) {
                    return scene::CameraPose{sc.position, sc.rotation, sc.fov_y_deg};
                }
            }
        }
        const auto* tf = world.get<ecs::TransformComponent>(ent);
        const auto* cc = world.get<ecs::CameraComponent>(ent);
        if (!tf || !cc) {
            return std::nullopt;
        }
        return scene::CameraPose{tf->position, tf->rotation, cc->fov_y_deg};
    };

    const scene::EvaluatedCamera cam = scene::evaluate_sequence_camera_resolved(
        doc_, time_sec, entity_pos_lookup, camera_pose_lookup);
    last_evaluated_camera_ = cam;
    if (cam.mode == scene::EvaluatedCameraMode::None) {
        return;
    }

    camera_overridden_ = true;

    if (cam.mode == scene::EvaluatedCameraMode::Cut) {
        const ecs::Entity target = resolve_entity(world, entity_map, cam.cut_camera_entity);
        if (target.is_valid() && world.is_alive(target) &&
            world.get<ecs::CameraComponent>(target) != nullptr) {
            bool target_driven_by_transform = false;
            for (const scene::TransformTrack& tr : doc_.transform_tracks) {
                if (tr.target_entity == cam.cut_camera_entity && !tr.keys.empty()) {
                    target_driven_by_transform = true;
                    break;
                }
            }
            for (const SavedCameraState& sc : camera_backup_) {
                const bool should_restore = (sc.entity != target) ||
                                            (sc.entity == rail_camera_entity_ && !target_driven_by_transform);
                if (sc.entity.is_valid() && should_restore && world.is_alive(sc.entity)) {
                    if (auto* tf = world.get<ecs::TransformComponent>(sc.entity)) {
                        tf->position = sc.position;
                        tf->rotation = sc.rotation;
                        tf->scale = sc.scale;
                        tf->dirty = true;
                    }
                    if (auto* cc = world.get<ecs::CameraComponent>(sc.entity)) {
                        cc->fov_y_deg = sc.fov_y_deg;
                        cc->near_z = sc.near_z;
                        cc->far_z = sc.far_z;
                    }
                }
            }
            world.each<ecs::CameraComponent>([&](ecs::Entity e, ecs::CameraComponent& cc) {
                cc.primary = (e == target);
            });
        }
        return;
    }

    // Rail, Rig, or BlendedCut mode: drive rail_camera_entity_ smoothly
    if (!rail_camera_entity_.is_valid() || !world.is_alive(rail_camera_entity_)) {
        for (const SavedCameraState& sc : camera_backup_) {
            if (sc.primary && sc.entity.is_valid() && world.is_alive(sc.entity)) {
                rail_camera_entity_ = sc.entity;
                break;
            }
        }
        if ((!rail_camera_entity_.is_valid() || !world.is_alive(rail_camera_entity_)) &&
            !camera_backup_.empty()) {
            const std::string& first_name = camera_backup_.front().name;
            if (!first_name.empty()) {
                rail_camera_entity_ = resolve_entity(world, entity_map, first_name);
            }
        }
    }
    if (!rail_camera_entity_.is_valid() || !world.is_alive(rail_camera_entity_)) {
        return;
    }

    world.each<ecs::CameraComponent>([&](ecs::Entity e, ecs::CameraComponent& cc) {
        cc.primary = (e == rail_camera_entity_);
    });
    if (auto* tf = world.get<ecs::TransformComponent>(rail_camera_entity_)) {
        tf->position = cam.pos;
        tf->rotation = cam.rotation;
        tf->dirty = true;
    }
    if (auto* cc = world.get<ecs::CameraComponent>(rail_camera_entity_)) {
        cc->fov_y_deg = cam.fov_deg;
        cc->primary = true;
    }
}

void SequencePlayer::apply_tracks_at(ecs::World& world,
                                     const scene::EntityMap& entity_map,
                                     float time_sec,
                                     bool apply_camera) {
    // 1. Transform tracks (evaluated BEFORE camera so dynamic look_at_entity tracks live animated targets!)
    for (const scene::TransformTrack& tr : doc_.transform_tracks) {
        auto ev = scene::evaluate_transform_track(tr, time_sec);
        if (!ev) continue;
        const ecs::Entity ent = resolve_entity(world, entity_map, tr.target_entity);
        if (!ent.is_valid() || !world.is_alive(ent)) continue;
        if (auto* tf = world.get<ecs::TransformComponent>(ent)) {
            tf->position = ev->pos;
            tf->rotation = ev->rotation;
            tf->scale = ev->scale;
            tf->dirty = true;
        }
        if (auto* mr = world.get<ecs::MeshRendererComponent>(ent)) {
            mr->visible = ev->visible;
        }
    }

    // 2. Material tracks (legacy PBR fields)
    for (const scene::MaterialTrack& tr : doc_.material_tracks) {
        auto ev = scene::evaluate_material_track(tr, time_sec);
        if (!ev) continue;
        const ecs::Entity ent = resolve_entity(world, entity_map, tr.target_entity);
        if (!ent.is_valid() || !world.is_alive(ent)) continue;
        if (auto* mat = world.get<ecs::MaterialComponent>(ent)) {
            mat->base_color = ev->albedo;
            mat->emissive = ev->emissive;
            mat->roughness = ev->roughness;
            mat->metallic = ev->metallic;
        }
    }

    // 3. v2 Continuous MaterialParamTrack (drives Rank 11 .stmat named param_overrides without shader recompile!)
    active_material_params_.clear();
    for (const scene::MaterialParamTrack& tr : doc_.material_param_tracks) {
        auto ev = scene::evaluate_material_param_track(tr, time_sec);
        if (!ev) continue;
        active_material_params_.push_back(*ev);
        const ecs::Entity ent = resolve_entity(world, entity_map, tr.target_entity);
        if (!ent.is_valid() || !world.is_alive(ent)) continue;
        if (auto* mat = world.get<ecs::MaterialComponent>(ent)) {
            backup_material_param_once(ent, ev->param_name, *mat);
            bool updated = false;
            for (auto& [k, v] : mat->param_overrides) {
                if (k == ev->param_name) {
                    v = ev->value;
                    updated = true;
                    break;
                }
            }
            if (!updated) {
                mat->param_overrides.emplace_back(ev->param_name, ev->value);
            }
        }
    }

    // 4. v2 Continuous AnimBlendTrack (pure eval(doc, t) for 100% scrub invariance)
    active_anim_blends_.clear();
    for (const scene::AnimBlendTrack& tr : doc_.anim_blend_tracks) {
        auto ev = scene::evaluate_anim_blend_track(tr, time_sec);
        if (!ev) continue;
        active_anim_blends_.push_back(*ev);
        const ecs::Entity ent = resolve_entity(world, entity_map, tr.target_entity);
        if (ent.is_valid() && world.is_alive(ent) && callbacks_.on_anim_blend) {
            callbacks_.on_anim_blend(*ev, ent);
        }
    }

    // 5. Atmosphere tracks
    for (const scene::AtmosphereTrack& tr : doc_.atmosphere_tracks) {
        auto ev = scene::evaluate_atmosphere_track(tr, time_sec);
        if (!ev) continue;
        const ecs::Entity ent = resolve_entity(world, entity_map, tr.target_entity);
        if (!ent.is_valid() || !world.is_alive(ent)) continue;
        if (auto* at = world.get<ecs::AtmosphereComponent>(ent)) {
            at->sun_elevation_deg = ev->sun_elevation_deg;
            at->sun_azimuth_deg = ev->sun_azimuth_deg;
            at->aerial_perspective_strength = ev->aerial_perspective_strength;
            at->drive_directional_sun = true;
        }
        if (auto* vc = world.get<ecs::VolumetricCloudComponent>(ent)) {
            vc->coverage = ev->cloud_coverage;
            vc->wind_velocity = ev->cloud_wind;
        }
        constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
        const float el = std::clamp(ev->sun_elevation_deg, -89.9f, 89.9f) * kDegToRad;
        const float az = ev->sun_azimuth_deg * kDegToRad;
        const float cos_el = std::cos(el);
        const Vec3 light_dir = normalize(Vec3(-cos_el * std::sin(az), -std::sin(el), -cos_el * std::cos(az)));
        if (auto* dl = world.get<ecs::DirectionalLightComponent>(ent)) {
            dl->direction = light_dir.to_float3();
        } else {
            bool updated_sun = false;
            world.each<ecs::DirectionalLightComponent>([&](ecs::Entity, ecs::DirectionalLightComponent& sun_dl) {
                if (!updated_sun) {
                    sun_dl.direction = light_dir.to_float3();
                    updated_sun = true;
                }
            });
        }
    }

    // 6. v2 PostProcessTrack & SubtitleTrack (pure eval(doc, t))
    current_post_process_ = scene::evaluate_post_process_track(doc_, time_sec);
    active_subtitles_ = scene::evaluate_sequence_subtitles(doc_, time_sec);

    // 7. Camera cuts (with SE(3) + SLERP cross-blend), CameraRigTrack (Crane/Look-At/Shake), & CameraRail
    if (apply_camera && doc_.has_camera_control()) {
        apply_camera_at(world, entity_map, time_sec);
    }
}

void SequencePlayer::fire_cues(const ecs::World& world,
                               const scene::EntityMap& entity_map,
                               const scene::CollectedCues& cues) {
    for (size_t idx : cues.anim_indices) {
        const scene::AnimCueKey& c = doc_.anim_cues[idx];
        const ecs::Entity target = resolve_entity(world, entity_map, c.target_entity);
        ++cues_fired_total_;
        if (callbacks_.on_anim_cue) {
            callbacks_.on_anim_cue(c, target);
        }
    }
    for (size_t idx : cues.audio_indices) {
        const scene::AudioCueKey& c = doc_.audio_cues[idx];
        const ecs::Entity target = resolve_entity(world, entity_map, c.target_entity);
        Vec3 pos(c.pos);
        if (target.is_valid() && world.is_alive(target)) {
            if (const auto* tf = world.get<ecs::TransformComponent>(target)) {
                pos = Vec3(tf->position);
            }
        }
        ++cues_fired_total_;
        if (callbacks_.on_audio_cue) {
            callbacks_.on_audio_cue(c, target, pos);
        }
    }
    for (size_t idx : cues.particle_indices) {
        const scene::ParticleCueKey& c = doc_.particle_cues[idx];
        const ecs::Entity target = resolve_entity(world, entity_map, c.target_entity);
        ++cues_fired_total_;
        if (callbacks_.on_particle_cue) {
            callbacks_.on_particle_cue(c, target);
        }
    }
    for (size_t idx : cues.event_indices) {
        const scene::EventCueKey& c = doc_.event_cues[idx];
        ++cues_fired_total_;
        if (callbacks_.on_event_cue) {
            callbacks_.on_event_cue(c);
        }
    }
}

Status SequencePlayer::play(ecs::World& world,
                            const scene::EntityMap& entity_map,
                            bool restart_from_zero) {
    if (!loaded_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No sequence loaded in SequencePlayer"));
    }
    if (restart_from_zero) {
        time_sec_ = 0.0f;
        start_cues_fired_ = false;
        cues_fired_total_ = 0u;
    }
    playing_ = true;
    paused_ = false;
    camera_restored_ = false;

    if (doc_.has_camera_control()) {
        capture_camera_backup(world);
    }
    apply_tracks_at(world, entity_map, time_sec_, true);

    if (!start_cues_fired_ && time_sec_ <= 0.0f) {
        const scene::CollectedCues c0 = scene::collect_sequence_cues_in_interval(doc_, 0.0f, 0.0f, true);
        start_cues_fired_ = true;
        fire_cues(world, entity_map, c0);
    }

    if (doc_.duration_sec <= 0.0f && !loop_) {
        playing_ = false;
        paused_ = false;
        restore_camera_backup(world);
        clear_v2_runtime_outputs();
    }
    return {};
}

void SequencePlayer::pause() noexcept {
    if (playing_) {
        paused_ = true;
    }
}

void SequencePlayer::resume() noexcept {
    if (playing_) {
        paused_ = false;
    }
}

void SequencePlayer::stop(ecs::World& world) noexcept {
    playing_ = false;
    paused_ = false;
    time_sec_ = 0.0f;
    start_cues_fired_ = false;
    restore_camera_backup(world);
    restore_material_param_backups(world);
    clear_v2_runtime_outputs();
}

Status SequencePlayer::seek(float time_sec,
                            ecs::World& world,
                            const scene::EntityMap& entity_map,
                            bool fire_cues_flag,
                            bool apply_camera) {
    if (!loaded_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No sequence loaded in SequencePlayer"));
    }
    if (!std::isfinite(time_sec)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Sequence seek time must be finite"));
    }
    const float prev_t = time_sec_;
    const float clamped = std::clamp(time_sec, 0.0f, doc_.duration_sec);
    time_sec_ = clamped;
    if (clamped <= 0.0f) {
        start_cues_fired_ = false;
    } else if (!fire_cues_flag) {
        start_cues_fired_ = true;
    }

    apply_tracks_at(world, entity_map, time_sec_, apply_camera);

    if (fire_cues_flag) {
        if (clamped <= 0.0f) {
            const scene::CollectedCues c0 = scene::collect_sequence_cues_in_interval(doc_, 0.0f, 0.0f, true);
            start_cues_fired_ = true;
            fire_cues(world, entity_map, c0);
        } else if (clamped >= prev_t) {
            const bool inc_zero = (!start_cues_fired_ && prev_t <= 0.0f);
            const scene::CollectedCues cues = scene::collect_sequence_cues_in_interval(doc_, prev_t, clamped, inc_zero);
            if (inc_zero) start_cues_fired_ = true;
            fire_cues(world, entity_map, cues);
        }
    }
    return {};
}

void SequencePlayer::step(float dt,
                          ecs::World& world,
                          const scene::EntityMap& entity_map,
                          bool clock_paused,
                          float clock_time_scale) {
    if (!loaded_ || !playing_ || paused_ || clock_paused) {
        return;
    }
    if (!std::isfinite(dt) || dt <= 0.0f ||
        !std::isfinite(clock_time_scale) || clock_time_scale <= 0.0f ||
        !std::isfinite(playback_rate_) || playback_rate_ <= 0.0f) {
        return;
    }

    if (!start_cues_fired_ && time_sec_ <= 0.0f) {
        const scene::CollectedCues c0 = scene::collect_sequence_cues_in_interval(doc_, 0.0f, 0.0f, true);
        start_cues_fired_ = true;
        fire_cues(world, entity_map, c0);
    }

    if (doc_.duration_sec <= 0.0f) {
        apply_tracks_at(world, entity_map, 0.0f, !(!loop_));
        if (!loop_) {
            playing_ = false;
            paused_ = false;
            restore_camera_backup(world);
            clear_v2_runtime_outputs();
        }
        return;
    }

    const float scaled_dt = dt * playback_rate_ * clock_time_scale;
    if (!std::isfinite(scaled_dt) || scaled_dt <= 0.0f) {
        return;
    }

    float prev_t = time_sec_;
    float next_t = prev_t + scaled_dt;

    if (!loop_) {
        if (next_t >= doc_.duration_sec) {
            const scene::CollectedCues cues = scene::collect_sequence_cues_in_interval(
                doc_, prev_t, doc_.duration_sec, false);
            fire_cues(world, entity_map, cues);
            apply_tracks_at(world, entity_map, doc_.duration_sec, false);
            time_sec_ = doc_.duration_sec;
            playing_ = false;
            paused_ = false;
            restore_camera_backup(world);
            current_post_process_ = scene::EvaluatedPostProcess{};
            active_subtitles_.clear();
            return;
        }
        const scene::CollectedCues cues = scene::collect_sequence_cues_in_interval(
            doc_, prev_t, next_t, false);
        fire_cues(world, entity_map, cues);
        time_sec_ = next_t;
        apply_tracks_at(world, entity_map, time_sec_, true);
        return;
    }

    uint32_t wraps = 0u;
    while (next_t >= doc_.duration_sec && wraps < kMaxLoopsPerStep) {
        const scene::CollectedCues tail_cues = scene::collect_sequence_cues_in_interval(
            doc_, prev_t, doc_.duration_sec, false);
        fire_cues(world, entity_map, tail_cues);

        next_t -= doc_.duration_sec;
        prev_t = 0.0f;
        const scene::CollectedCues zero_cues = scene::collect_sequence_cues_in_interval(
            doc_, 0.0f, 0.0f, true);
        start_cues_fired_ = true;
        fire_cues(world, entity_map, zero_cues);
        ++wraps;
    }
    if (next_t >= doc_.duration_sec) {
        next_t = std::fmod(next_t, doc_.duration_sec);
        if (!std::isfinite(next_t) || next_t < 0.0f) {
            next_t = 0.0f;
        }
    }
    if (next_t > prev_t) {
        const scene::CollectedCues rem_cues = scene::collect_sequence_cues_in_interval(
            doc_, prev_t, next_t, false);
        fire_cues(world, entity_map, rem_cues);
    }
    time_sec_ = next_t;
    apply_tracks_at(world, entity_map, time_sec_, true);
}

std::optional<scene::SaveSequenceState> SequencePlayer::capture_save_state() const {
    if (!loaded_) {
        return std::nullopt;
    }
    scene::SaveSequenceState out{};
    out.sequence_uri = source_uri_;
    out.sequence_name = doc_.name;
    out.time_sec = canonical_f32(time_sec_);
    out.playback_rate = canonical_f32(playback_rate_);
    out.playing = playing_;
    out.paused = paused_;
    out.loop = loop_;
    out.start_cues_fired = start_cues_fired_;
    out.camera_overridden = camera_overridden_;
    out.camera_restored = camera_restored_;
    out.cues_fired_total = cues_fired_total_;
    out.camera_backups.reserve(camera_backup_.size());
    for (const SavedCameraState& sc : camera_backup_) {
        scene::SaveSequenceCameraBackup cb{};
        cb.name = sc.name;
        cb.position = sc.position;
        cb.rotation = sc.rotation;
        cb.scale = sc.scale;
        cb.fov_y_deg = sc.fov_y_deg;
        cb.near_z = sc.near_z;
        cb.far_z = sc.far_z;
        cb.primary = sc.primary;
        out.camera_backups.push_back(std::move(cb));
    }

    const bool has_v2 = doc_.has_v2_tracks() ||
                        current_post_process_.active ||
                        !active_subtitles_.empty() ||
                        !active_material_params_.empty() ||
                        !active_anim_blends_.empty();
    if (has_v2) {
        out.schema_version = 2u;
        out.has_cinematic_post = current_post_process_.active;
        out.post_exposure = canonical_f32(current_post_process_.exposure);
        out.post_dof_focus_dist = canonical_f32(current_post_process_.dof_focus_dist);
        out.post_dof_aperture = canonical_f32(current_post_process_.dof_aperture);
        out.post_dof_focal_length = canonical_f32(current_post_process_.dof_focal_length);
        out.post_bloom_intensity = canonical_f32(current_post_process_.bloom_intensity);
        out.post_letterbox_aspect = canonical_f32(current_post_process_.letterbox_aspect);
        out.post_fade_rgba = current_post_process_.fade_rgba;

        out.active_subtitles.reserve(active_subtitles_.size());
        for (const auto& s : active_subtitles_) {
            out.active_subtitles.push_back(scene::SaveSequenceSubtitle{
                s.start_sec, s.end_sec, s.speaker, s.text, s.color
            });
        }
        out.active_material_params.reserve(active_material_params_.size());
        for (const auto& mp : active_material_params_) {
            out.active_material_params.push_back(scene::SaveSequenceMaterialParam{
                mp.target_entity, mp.param_name, mp.value_kind, mp.value
            });
        }
        out.active_anim_blends.reserve(active_anim_blends_.size());
        for (const auto& ab : active_anim_blends_) {
            out.active_anim_blends.push_back(scene::SaveSequenceAnimBlend{
                ab.target_entity, ab.clip_index, ab.has_clip, ab.clip_time_sec,
                ab.layer_index, ab.layer_weight, ab.param_name, ab.param_value,
                ab.has_param, ab.morph_index, ab.morph_weight, ab.has_morph
            });
        }
    }
    return out;
}

Status SequencePlayer::restore_save_state(const scene::SaveSequenceState& state,
                                          scene::SequenceDocument doc,
                                          ecs::World& world,
                                          const scene::EntityMap& entity_map,
                                          bool re_apply_tracks) {
    if (auto vst = scene::validate_sequence(doc); !vst) {
        return vst;
    }
    if (!std::isfinite(state.time_sec) || state.time_sec < 0.0f ||
        state.time_sec > doc.duration_sec + 1e-3f) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Saved sequence time_sec is out of range for sequence duration"));
    }
    if (!std::isfinite(state.playback_rate) || state.playback_rate < 0.0f || state.playback_rate > 16.0f) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Saved sequence playback_rate is invalid"));
    }
    if (!state.sequence_name.empty() && !doc.name.empty() && state.sequence_name != doc.name) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Saved sequence_name '" + state.sequence_name + "' does not match document '" + doc.name + "'"));
    }
    for (const scene::SaveSequenceCameraBackup& cb : state.camera_backups) {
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

    restore_material_param_backups(world);
    if (re_apply_tracks) {
        if (camera_backup_captured_) {
            restore_camera_backup(world);
        }
    } else {
        const bool keep_owned = state.camera_overridden && state.camera_backups.empty();
        if (!keep_owned && owned_rail_camera_.is_valid() && world.is_alive(owned_rail_camera_)) {
            world.destroy_entity(owned_rail_camera_);
        }
        camera_backup_.clear();
        rail_camera_entity_ = ecs::Entity::null();
        owned_rail_camera_ = ecs::Entity::null();
        camera_backup_captured_ = false;
        camera_overridden_ = false;
    }

    doc_ = std::move(doc);
    source_uri_ = state.sequence_uri;
    loaded_ = true;
    time_sec_ = std::clamp(state.time_sec, 0.0f, doc_.duration_sec);
    playback_rate_ = std::clamp(state.playback_rate, 0.0f, 16.0f);
    playing_ = state.playing;
    paused_ = state.paused;
    loop_ = state.loop;
    start_cues_fired_ = state.start_cues_fired;
    cues_fired_total_ = state.cues_fired_total;
    camera_overridden_ = state.camera_overridden;
    camera_restored_ = state.camera_restored;

    clear_v2_runtime_outputs();
    if (state.has_v2_state()) {
        current_post_process_.active = state.has_cinematic_post;
        current_post_process_.exposure = state.post_exposure;
        current_post_process_.dof_focus_dist = state.post_dof_focus_dist;
        current_post_process_.dof_aperture = state.post_dof_aperture;
        current_post_process_.dof_focal_length = state.post_dof_focal_length;
        current_post_process_.bloom_intensity = state.post_bloom_intensity;
        current_post_process_.letterbox_aspect = state.post_letterbox_aspect;
        current_post_process_.fade_rgba = state.post_fade_rgba;

        active_subtitles_.reserve(state.active_subtitles.size());
        for (const auto& s : state.active_subtitles) {
            active_subtitles_.push_back(scene::EvaluatedSubtitle{
                s.start_sec, s.end_sec, s.speaker, s.text, s.color
            });
        }
        active_material_params_.reserve(state.active_material_params.size());
        for (const auto& mp : state.active_material_params) {
            active_material_params_.push_back(scene::EvaluatedMaterialParam{
                mp.target_entity, mp.param_name, mp.value_kind, mp.value
            });
        }
        active_anim_blends_.reserve(state.active_anim_blends.size());
        for (const auto& ab : state.active_anim_blends) {
            active_anim_blends_.push_back(scene::EvaluatedAnimBlend{
                ab.target_entity, ab.clip_index, ab.has_clip, ab.clip_time_sec,
                ab.layer_index, ab.layer_weight, ab.param_name, ab.param_value,
                ab.has_param, ab.morph_index, ab.morph_weight, ab.has_morph
            });
        }
    }

    camera_backup_.clear();
    rail_camera_entity_ = ecs::Entity::null();
    owned_rail_camera_ = ecs::Entity::null();
    camera_backup_captured_ = false;

    if (!state.camera_backups.empty()) {
        camera_backup_.reserve(state.camera_backups.size());
        for (const scene::SaveSequenceCameraBackup& cb : state.camera_backups) {
            SavedCameraState sc{};
            sc.name = cb.name;
            sc.entity = resolve_entity(world, entity_map, cb.name);
            sc.position = cb.position;
            sc.rotation = cb.rotation;
            sc.scale = cb.scale;
            sc.fov_y_deg = cb.fov_y_deg;
            sc.near_z = cb.near_z;
            sc.far_z = cb.far_z;
            sc.primary = cb.primary;
            if (sc.primary && sc.entity.is_valid() && !rail_camera_entity_.is_valid()) {
                rail_camera_entity_ = sc.entity;
            }
            camera_backup_.push_back(std::move(sc));
        }
        camera_backup_captured_ = camera_overridden_;
    } else if (camera_overridden_) {
        const ecs::Entity synth = resolve_entity(world, entity_map, "__SequenceRailCamera__");
        if (synth.is_valid() && world.is_alive(synth)) {
            rail_camera_entity_ = synth;
            owned_rail_camera_ = synth;
            camera_backup_captured_ = true;
        }
    }

    if (re_apply_tracks) {
        if (camera_overridden_) {
            apply_tracks_at(world, entity_map, time_sec_, true);
        } else if (playing_ || paused_) {
            apply_tracks_at(world, entity_map, time_sec_, false);
        }
    }
    return {};
}

uint64_t SequencePlayer::compute_state_hash() const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_u64(h, loaded_ ? 1ULL : 0ULL);
    h = hash_u64(h, playing_ ? 1ULL : 0ULL);
    h = hash_u64(h, paused_ ? 1ULL : 0ULL);
    h = hash_u64(h, loop_ ? 1ULL : 0ULL);
    h = hash_u64(h, start_cues_fired_ ? 1ULL : 0ULL);
    h = hash_u64(h, camera_overridden_ ? 1ULL : 0ULL);
    h = hash_u64(h, camera_restored_ ? 1ULL : 0ULL);
    h = hash_u64(h, static_cast<uint64_t>(cues_fired_total_));
    h = hash_f32(h, time_sec_);
    h = hash_f32(h, playback_rate_);
    h = hash_f32(h, doc_.duration_sec);
    h = hash_u64(h, fnv1a_64(doc_.name));
    h = hash_u64(h, static_cast<uint64_t>(camera_backup_.size()));
    for (const SavedCameraState& sc : camera_backup_) {
        h = hash_u64(h, fnv1a_64(sc.name));
        h = hash_f32(h, sc.position.x);
        h = hash_f32(h, sc.position.y);
        h = hash_f32(h, sc.position.z);
        h = hash_f32(h, sc.rotation.x);
        h = hash_f32(h, sc.rotation.y);
        h = hash_f32(h, sc.rotation.z);
        h = hash_f32(h, sc.rotation.w);
        h = hash_f32(h, sc.fov_y_deg);
        h = hash_u64(h, sc.primary ? 1ULL : 0ULL);
    }

    // Fold v2 cinematic state only when active so v1 sequence hashes stay 100% unchanged!
    const bool has_v2 = current_post_process_.active ||
                        !active_subtitles_.empty() ||
                        !active_material_params_.empty() ||
                        !active_anim_blends_.empty();
    if (has_v2) {
        h = hash_u64(h, 0x53455132ULL); // "SEQ2" domain separator
        h = hash_u64(h, current_post_process_.active ? 1ULL : 0ULL);
        h = hash_f32(h, current_post_process_.exposure);
        h = hash_f32(h, current_post_process_.dof_focus_dist);
        h = hash_f32(h, current_post_process_.dof_aperture);
        h = hash_f32(h, current_post_process_.dof_focal_length);
        h = hash_f32(h, current_post_process_.bloom_intensity);
        h = hash_f32(h, current_post_process_.letterbox_aspect);
        h = hash_f32(h, current_post_process_.fade_rgba.x);
        h = hash_f32(h, current_post_process_.fade_rgba.y);
        h = hash_f32(h, current_post_process_.fade_rgba.z);
        h = hash_f32(h, current_post_process_.fade_rgba.w);
        h = hash_u64(h, static_cast<uint64_t>(active_subtitles_.size()));
        for (const auto& s : active_subtitles_) {
            h = hash_f32(h, s.start_sec);
            h = hash_f32(h, s.end_sec);
            h = hash_u64(h, fnv1a_64(s.speaker));
            h = hash_u64(h, fnv1a_64(s.text));
            h = hash_f32(h, s.color.x);
            h = hash_f32(h, s.color.y);
            h = hash_f32(h, s.color.z);
            h = hash_f32(h, s.color.w);
        }
        h = hash_u64(h, static_cast<uint64_t>(active_material_params_.size()));
        for (const auto& mp : active_material_params_) {
            h = hash_u64(h, fnv1a_64(mp.target_entity));
            h = hash_u64(h, fnv1a_64(mp.param_name));
            h = hash_u64(h, static_cast<uint64_t>(mp.value_kind));
            h = hash_f32(h, mp.value.x);
            h = hash_f32(h, mp.value.y);
            h = hash_f32(h, mp.value.z);
            h = hash_f32(h, mp.value.w);
        }
        h = hash_u64(h, static_cast<uint64_t>(active_anim_blends_.size()));
        for (const auto& ab : active_anim_blends_) {
            h = hash_u64(h, fnv1a_64(ab.target_entity));
            h = hash_u64(h, static_cast<uint64_t>(ab.clip_index));
            h = hash_u64(h, ab.has_clip ? 1ULL : 0ULL);
            h = hash_f32(h, ab.clip_time_sec);
            h = hash_u64(h, static_cast<uint64_t>(ab.layer_index));
            h = hash_f32(h, ab.layer_weight);
            h = hash_u64(h, fnv1a_64(ab.param_name));
            h = hash_f32(h, ab.param_value);
            h = hash_u64(h, ab.has_param ? 1ULL : 0ULL);
            h = hash_u64(h, static_cast<uint64_t>(ab.morph_index));
            h = hash_f32(h, ab.morph_weight);
            h = hash_u64(h, ab.has_morph ? 1ULL : 0ULL);
        }
    }
    return h;
}

} // namespace stratum::runtime
