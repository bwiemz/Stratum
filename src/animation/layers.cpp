#include "stratum/animation/layers.hpp"

#include <algorithm>
#include <cmath>

namespace stratum::animation {

namespace {

RootMotionDelta extract_blendspace_root_motion(std::span<const BlendWeight> weights,
                                               float prev_phase,
                                               float next_phase_raw,
                                               bool looping,
                                               const Skeleton& skel,
                                               std::span<const AnimationClip> clips,
                                               const RootMotionConfig& cfg) noexcept {
    if (!cfg.enabled || weights.empty() || next_phase_raw <= prev_phase) {
        return RootMotionDelta::identity();
    }

    RootMotionDelta accum = RootMotionDelta::identity();
    float accum_w = 0.0f;
    for (const BlendWeight& bw : weights) {
        if (bw.weight <= 1e-6f || bw.clip_index >= clips.size()) {
            continue;
        }
        const AnimationClip& clip = clips[bw.clip_index];
        const RootMotionDelta rm = extract_clip_root_motion(
            clip, skel,
            prev_phase * clip.duration_sec,
            next_phase_raw * clip.duration_sec,
            looping, cfg);
        if (accum_w <= 1e-6f) {
            accum = rm;
            accum_w = bw.weight;
        } else {
            const float new_w = accum_w + bw.weight;
            accum = blend_root_motion(accum, rm, bw.weight / new_w);
            accum_w = new_w;
        }
    }
    return accum;
}

} // namespace

void evaluate_anim_layers(std::span<AnimLayer> layers,
                          float dt,
                          const Skeleton& skel,
                          std::span<const AnimationClip> clips,
                          const MorphTargetData* morph_targets,
                          std::span<PoseTrs> out_pose,
                          std::vector<float>& out_morph_weights,
                          const RootMotionConfig& root_motion_cfg,
                          RootMotionDelta& out_root_motion,
                          std::vector<FiredAnimEvent>* out_events,
                          ecs::Entity entity) {
    const uint32_t jcount = static_cast<uint32_t>(std::min<size_t>(skel.joint_count(), out_pose.size()));
    skel.fill_rest_pose(out_pose);

    const uint32_t mcount = (morph_targets && !morph_targets->empty()) ? morph_targets->target_count : 0u;
    out_morph_weights.assign(mcount, 0.0f);
    if (mcount > 0u) {
        for (uint32_t i = 0; i < std::min<uint32_t>(mcount, static_cast<uint32_t>(morph_targets->default_weights.size())); ++i) {
            out_morph_weights[i] = morph_targets->default_weights[i];
        }
    }

    out_root_motion = RootMotionDelta::identity();
    if (layers.empty() || jcount == 0u) {
        return;
    }

    const float safe_dt = std::max(dt, 0.0f);
    std::vector<PoseTrs> rest_pose(jcount);
    skel.fill_rest_pose(rest_pose);

    std::vector<PoseTrs> layer_pose(jcount);
    std::vector<PoseTrs> ref_pose(jcount);
    std::vector<float> default_morph = out_morph_weights;
    std::vector<float> layer_morph(mcount, 0.0f);
    std::vector<float> ref_morph(mcount, 0.0f);
    std::vector<BlendWeight> bw_scratch;
    std::vector<const AnimEvent*> ev_scratch;

    for (uint32_t li = 0; li < static_cast<uint32_t>(layers.size()); ++li) {
        AnimLayer& layer = layers[li];
        const float w = std::clamp(layer.weight, 0.0f, 1.0f);
        const float eff_dt = layer.playing ? (safe_dt * layer.speed) : 0.0f;

        // Advance & evaluate layer source even if weight == 0 so phase/time stays synchronized
        layer_pose = rest_pose;
        layer_morph = (li == 0u || layer.additive) ? default_morph : out_morph_weights;
        RootMotionDelta layer_rm = RootMotionDelta::identity();
        const bool collect_ev = (out_events != nullptr && w > 1e-4f);
        const bool extract_rm = (root_motion_cfg.enabled && !layer.additive && w > 1e-4f &&
                                 layer.mask.weight(root_motion_cfg.root_joint_index) > 1e-4f);

        switch (layer.source) {
            case AnimLayerSource::Clip: {
                const float prev_t = layer.time_sec;
                layer.time_sec += eff_dt;
                if (layer.clip_index < clips.size()) {
                    const AnimationClip& clip = clips[layer.clip_index];
                    clip.sample_pose(layer.time_sec, layer.looping, layer_pose);
                    if (mcount > 0u) {
                        clip.sample_morph_weights(layer.time_sec, layer.looping, layer_morph);
                    }
                    if (collect_ev) {
                        ev_scratch.clear();
                        clip.collect_events(prev_t, layer.time_sec, layer.looping, ev_scratch);
                        for (const AnimEvent* ev : ev_scratch) {
                            out_events->push_back(FiredAnimEvent{
                                entity, layer.clip_index, li, ev->time_sec, ev->param, ev->name
                            });
                        }
                    }
                    if (extract_rm) {
                        layer_rm = extract_clip_root_motion(
                            clip, skel, prev_t, layer.time_sec, layer.looping, root_motion_cfg);
                    }
                }
                break;
            }
            case AnimLayerSource::StateMachine: {
                layer.state_machine.bind(&skel, clips);
                layer.state_machine.step_advanced(
                    eff_dt, skel, clips, layer_pose, layer_morph,
                    extract_rm ? &root_motion_cfg : nullptr,
                    extract_rm ? &layer_rm : nullptr,
                    collect_ev ? out_events : nullptr,
                    entity, li);
                layer.time_sec = layer.state_machine.current_state_time();
                break;
            }
            case AnimLayerSource::BlendSpace1D: {
                const float prev_phase = layer.blend_space_1d.normalized_phase();
                layer.blend_space_1d.evaluate_weights(layer.param_1d, bw_scratch);
                const float eff_dur = layer.blend_space_1d.compute_effective_duration(bw_scratch, clips);
                const float next_phase_raw = prev_phase + ((eff_dur > 1e-6f) ? (eff_dt / eff_dur) : 0.0f);
                layer.blend_space_1d.step(
                    eff_dt, layer.param_1d, layer.looping, skel, clips,
                    layer_pose, layer_morph,
                    collect_ev ? out_events : nullptr,
                    entity, li, layer.event_weight_threshold);
                if (extract_rm) {
                    layer_rm = extract_blendspace_root_motion(
                        bw_scratch, prev_phase, next_phase_raw, layer.looping, skel, clips, root_motion_cfg);
                }
                break;
            }
            case AnimLayerSource::BlendSpace2D: {
                const float prev_phase = layer.blend_space_2d.normalized_phase();
                layer.blend_space_2d.evaluate_weights(layer.param_2d, bw_scratch);
                const float eff_dur = layer.blend_space_2d.compute_effective_duration(bw_scratch, clips);
                const float next_phase_raw = prev_phase + ((eff_dur > 1e-6f) ? (eff_dt / eff_dur) : 0.0f);
                layer.blend_space_2d.step(
                    eff_dt, layer.param_2d, layer.looping, skel, clips,
                    layer_pose, layer_morph,
                    collect_ev ? out_events : nullptr,
                    entity, li, layer.event_weight_threshold);
                if (extract_rm) {
                    layer_rm = extract_blendspace_root_motion(
                        bw_scratch, prev_phase, next_phase_raw, layer.looping, skel, clips, root_motion_cfg);
                }
                break;
            }
        }

        if (w <= 1e-6f) {
            continue;
        }

        if (layer.additive) {
            ref_pose = rest_pose;
            ref_morph = default_morph;
            if (layer.additive_ref_clip_index < clips.size()) {
                clips[layer.additive_ref_clip_index].sample_pose(0.0f, false, ref_pose);
                if (mcount > 0u) {
                    clips[layer.additive_ref_clip_index].sample_morph_weights(0.0f, false, ref_morph);
                }
            }
            blend_additive_masked(out_pose, layer_pose, ref_pose, w, layer.mask, out_pose);
            if (mcount > 0u) {
                blend_morph_weights_additive(out_morph_weights, layer_morph, ref_morph, w, out_morph_weights);
            }
        } else {
            blend_poses_masked(out_pose, layer_pose, w, layer.mask, out_pose);
            if (mcount > 0u) {
                blend_morph_weights(out_morph_weights, layer_morph, w, out_morph_weights);
            }
            if (extract_rm) {
                const float rm_alpha = w * layer.mask.weight(root_motion_cfg.root_joint_index);
                out_root_motion = blend_root_motion(out_root_motion, layer_rm, rm_alpha);
            }
        }
    }

    if (root_motion_cfg.enabled && root_motion_cfg.zero_extracted_in_pose) {
        strip_root_motion_from_pose(out_pose, skel, root_motion_cfg);
    }
}

} // namespace stratum::animation
