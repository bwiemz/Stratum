#pragma once

#include "stratum/scene/sequence.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::editor {

enum class TimelineTrackKind : uint8_t {
    CameraCut = 0,
    CameraRig = 1,
    CameraRail = 2,
    PostProcess = 3,
    AnimBlend = 4,
    MaterialParam = 5,
    Transform = 6,
    Material = 7,
    Atmosphere = 8,
    Subtitle = 9,
    Event = 10,
};

struct TimelineKeySelection {
    TimelineTrackKind kind = TimelineTrackKind::CameraRig;
    size_t track_index = 0u;
    size_t key_index = 0u;
    bool valid = false;

    constexpr bool operator==(const TimelineKeySelection&) const = default;
};

struct TimelineCurveSample {
    float time_sec = 0.0f;
    float value = 0.0f;
};

struct TimelineEditorState {
    uint32_t snap_fps = 24u; // 24, 30, or 60
    bool snap_enabled = true;
    bool curve_editor_open = false;
    bool show_guides = true;
    uint32_t expanded_mask = 0x1u; // bit0=CameraRig/Rail expanded by default, bit1=PostFX (toggleable)
    TimelineKeySelection selection{};
    uint32_t curve_channel = 0u; // Active scalar channel within selected/default curve
    bool dragging_key = false;
    uint64_t drag_merge_token = 0u;
    float lanes_scroll_y = 0.0f;
};

[[nodiscard]] inline uint32_t sanitize_timeline_fps(uint32_t fps) noexcept {
    if (fps == 24u || fps == 30u || fps == 60u) {
        return fps;
    }
    return std::clamp(fps, 1u, 240u);
}

[[nodiscard]] inline uint32_t next_timeline_snap_fps(uint32_t fps) noexcept {
    if (fps == 24u) return 30u;
    if (fps == 30u) return 60u;
    return 24u;
}

// Formats seconds into production SMPTE-style MM:SS:FF timecode at 24/30/60fps.
[[nodiscard]] inline std::string format_timeline_timecode(float time_sec, uint32_t fps) {
    const uint32_t safe_fps = sanitize_timeline_fps(fps);
    const double t = (std::isfinite(time_sec) && time_sec > 0.0f) ? static_cast<double>(time_sec) : 0.0;
    const uint64_t total_frames = static_cast<uint64_t>(std::llround(t * static_cast<double>(safe_fps)));
    const uint64_t ff = total_frames % static_cast<uint64_t>(safe_fps);
    const uint64_t total_secs = total_frames / static_cast<uint64_t>(safe_fps);
    const uint64_t ss = total_secs % 60ULL;
    const uint64_t mm = total_secs / 60ULL;
    return std::format("{:02}:{:02}:{:02}", mm, ss, ff);
}

// Quantizes a timestamp to the nearest frame boundary at `fps` when snapping is enabled.
[[nodiscard]] inline float snap_timeline_time(float time_sec,
                                              float duration_sec,
                                              uint32_t fps,
                                              bool snap_enabled) noexcept {
    if (!std::isfinite(time_sec)) return 0.0f;
    const float dur = (std::isfinite(duration_sec) && duration_sec >= 0.0f) ? duration_sec : 0.0f;
    float t = std::clamp(time_sec, 0.0f, dur);
    if (snap_enabled) {
        const double f = static_cast<double>(sanitize_timeline_fps(fps));
        t = static_cast<float>(std::round(static_cast<double>(t) * f) / f);
        t = std::clamp(t, 0.0f, dur);
    }
    return t;
}

[[nodiscard]] inline std::string_view timeline_track_kind_label(TimelineTrackKind kind) noexcept {
    switch (kind) {
        case TimelineTrackKind::CameraCut:     return "CamCut";
        case TimelineTrackKind::CameraRig:     return "CamRig";
        case TimelineTrackKind::CameraRail:    return "CamRail";
        case TimelineTrackKind::PostProcess:   return "PostFX";
        case TimelineTrackKind::AnimBlend:     return "AnimBld";
        case TimelineTrackKind::MaterialParam: return "MatPrm";
        case TimelineTrackKind::Transform:     return "Xform";
        case TimelineTrackKind::Material:      return "Mat";
        case TimelineTrackKind::Atmosphere:    return "Atmo";
        case TimelineTrackKind::Subtitle:      return "Sub";
        case TimelineTrackKind::Event:         return "Event";
    }
    return "Key";
}

[[nodiscard]] inline bool is_timeline_selection_valid(const scene::SequenceDocument& doc,
                                                      const TimelineKeySelection& sel) noexcept {
    if (!sel.valid) return false;
    switch (sel.kind) {
        case TimelineTrackKind::CameraCut:
            return sel.key_index < doc.camera_cuts.size();
        case TimelineTrackKind::CameraRig:
            return sel.key_index < doc.camera_rig.size();
        case TimelineTrackKind::CameraRail:
            return sel.key_index < doc.camera_rail.size();
        case TimelineTrackKind::PostProcess:
            return sel.key_index < doc.post_process_keys.size();
        case TimelineTrackKind::AnimBlend:
            return sel.track_index < doc.anim_blend_tracks.size() &&
                   sel.key_index < doc.anim_blend_tracks[sel.track_index].keys.size();
        case TimelineTrackKind::MaterialParam:
            return sel.track_index < doc.material_param_tracks.size() &&
                   sel.key_index < doc.material_param_tracks[sel.track_index].keys.size();
        case TimelineTrackKind::Transform:
            return sel.track_index < doc.transform_tracks.size() &&
                   sel.key_index < doc.transform_tracks[sel.track_index].keys.size();
        case TimelineTrackKind::Material:
            return sel.track_index < doc.material_tracks.size() &&
                   sel.key_index < doc.material_tracks[sel.track_index].keys.size();
        case TimelineTrackKind::Atmosphere:
            return sel.track_index < doc.atmosphere_tracks.size() &&
                   sel.key_index < doc.atmosphere_tracks[sel.track_index].keys.size();
        case TimelineTrackKind::Subtitle:
            return sel.key_index < doc.subtitles.size();
        case TimelineTrackKind::Event:
            return sel.key_index < doc.event_cues.size();
    }
    return false;
}

[[nodiscard]] inline float get_selected_key_time(const scene::SequenceDocument& doc,
                                                 const TimelineKeySelection& sel) noexcept {
    if (!is_timeline_selection_valid(doc, sel)) return 0.0f;
    switch (sel.kind) {
        case TimelineTrackKind::CameraCut:     return doc.camera_cuts[sel.key_index].time_sec;
        case TimelineTrackKind::CameraRig:     return doc.camera_rig[sel.key_index].time_sec;
        case TimelineTrackKind::CameraRail:    return doc.camera_rail[sel.key_index].time_sec;
        case TimelineTrackKind::PostProcess:   return doc.post_process_keys[sel.key_index].time_sec;
        case TimelineTrackKind::AnimBlend:     return doc.anim_blend_tracks[sel.track_index].keys[sel.key_index].time_sec;
        case TimelineTrackKind::MaterialParam: return doc.material_param_tracks[sel.track_index].keys[sel.key_index].time_sec;
        case TimelineTrackKind::Transform:     return doc.transform_tracks[sel.track_index].keys[sel.key_index].time_sec;
        case TimelineTrackKind::Material:      return doc.material_tracks[sel.track_index].keys[sel.key_index].time_sec;
        case TimelineTrackKind::Atmosphere:    return doc.atmosphere_tracks[sel.track_index].keys[sel.key_index].time_sec;
        case TimelineTrackKind::Subtitle:      return doc.subtitles[sel.key_index].start_sec;
        case TimelineTrackKind::Event:         return doc.event_cues[sel.key_index].time_sec;
    }
    return 0.0f;
}

// Moves a selected keyframe's timestamp with optional FPS snapping while strictly preserving
// monotonic keyframe ordering within its track.
[[nodiscard]] inline bool move_timeline_key_time(scene::SequenceDocument& doc,
                                                 const TimelineKeySelection& sel,
                                                 float target_time_sec,
                                                 uint32_t fps,
                                                 bool snap_enabled) noexcept {
    if (!is_timeline_selection_valid(doc, sel)) return false;
    const float snapped = snap_timeline_time(target_time_sec, doc.duration_sec, fps, snap_enabled);

    auto clamp_mono = [&](auto& keys, size_t idx) noexcept -> bool {
        const float lo = (idx > 0u) ? keys[idx - 1u].time_sec : 0.0f;
        const float hi = (idx + 1u < keys.size()) ? keys[idx + 1u].time_sec : doc.duration_sec;
        const float next_t = std::clamp(snapped, lo, hi);
        if (std::abs(next_t - keys[idx].time_sec) <= 1e-6f) return false;
        keys[idx].time_sec = next_t;
        return true;
    };

    switch (sel.kind) {
        case TimelineTrackKind::CameraCut:     return clamp_mono(doc.camera_cuts, sel.key_index);
        case TimelineTrackKind::CameraRig:     return clamp_mono(doc.camera_rig, sel.key_index);
        case TimelineTrackKind::CameraRail:    return clamp_mono(doc.camera_rail, sel.key_index);
        case TimelineTrackKind::PostProcess:   return clamp_mono(doc.post_process_keys, sel.key_index);
        case TimelineTrackKind::AnimBlend:     return clamp_mono(doc.anim_blend_tracks[sel.track_index].keys, sel.key_index);
        case TimelineTrackKind::MaterialParam: return clamp_mono(doc.material_param_tracks[sel.track_index].keys, sel.key_index);
        case TimelineTrackKind::Transform:     return clamp_mono(doc.transform_tracks[sel.track_index].keys, sel.key_index);
        case TimelineTrackKind::Material:      return clamp_mono(doc.material_tracks[sel.track_index].keys, sel.key_index);
        case TimelineTrackKind::Atmosphere:    return clamp_mono(doc.atmosphere_tracks[sel.track_index].keys, sel.key_index);
        case TimelineTrackKind::Subtitle: {
            auto& subs = doc.subtitles;
            auto& s = subs[sel.key_index];
            const float dur = std::max(0.05f, s.end_sec - s.start_sec);
            const float lo = (sel.key_index > 0u) ? subs[sel.key_index - 1u].start_sec : 0.0f;
            const float hi = (sel.key_index + 1u < subs.size())
                ? std::min(subs[sel.key_index + 1u].start_sec, std::max(0.0f, doc.duration_sec - dur))
                : std::max(0.0f, doc.duration_sec - dur);
            const float next_start = std::clamp(snapped, lo, std::max(lo, hi));
            if (std::abs(next_start - s.start_sec) <= 1e-6f) return false;
            s.start_sec = next_start;
            s.end_sec = std::min(doc.duration_sec, next_start + dur);
            return true;
        }
        case TimelineTrackKind::Event:         return clamp_mono(doc.event_cues, sel.key_index);
    }
    return false;
}

[[nodiscard]] inline bool delete_timeline_key(scene::SequenceDocument& doc,
                                              const TimelineKeySelection& sel) {
    if (!is_timeline_selection_valid(doc, sel)) return false;
    auto erase_at = [](auto& vec, size_t idx) -> bool {
        vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(idx));
        return true;
    };
    switch (sel.kind) {
        case TimelineTrackKind::CameraCut:     return erase_at(doc.camera_cuts, sel.key_index);
        case TimelineTrackKind::CameraRig:     return erase_at(doc.camera_rig, sel.key_index);
        case TimelineTrackKind::CameraRail:    return erase_at(doc.camera_rail, sel.key_index);
        case TimelineTrackKind::PostProcess:   return erase_at(doc.post_process_keys, sel.key_index);
        case TimelineTrackKind::AnimBlend:     return erase_at(doc.anim_blend_tracks[sel.track_index].keys, sel.key_index);
        case TimelineTrackKind::MaterialParam: return erase_at(doc.material_param_tracks[sel.track_index].keys, sel.key_index);
        case TimelineTrackKind::Transform:     return erase_at(doc.transform_tracks[sel.track_index].keys, sel.key_index);
        case TimelineTrackKind::Material:      return erase_at(doc.material_tracks[sel.track_index].keys, sel.key_index);
        case TimelineTrackKind::Atmosphere:    return erase_at(doc.atmosphere_tracks[sel.track_index].keys, sel.key_index);
        case TimelineTrackKind::Subtitle:      return erase_at(doc.subtitles, sel.key_index);
        case TimelineTrackKind::Event:         return erase_at(doc.event_cues, sel.key_index);
    }
    return false;
}

[[nodiscard]] inline scene::KeyTangent* get_selected_key_tangent_mut(
    scene::SequenceDocument& doc,
    const TimelineKeySelection& sel,
    scene::CurveInterpMode** out_curve_mode = nullptr) noexcept {
    if (out_curve_mode) *out_curve_mode = nullptr;
    if (!is_timeline_selection_valid(doc, sel)) return nullptr;
    auto ret = [&](auto& k) noexcept -> scene::KeyTangent* {
        if (out_curve_mode) *out_curve_mode = &k.curve_mode;
        return &k.tangent;
    };
    switch (sel.kind) {
        case TimelineTrackKind::CameraRig:     return ret(doc.camera_rig[sel.key_index]);
        case TimelineTrackKind::PostProcess:   return ret(doc.post_process_keys[sel.key_index]);
        case TimelineTrackKind::AnimBlend:     return ret(doc.anim_blend_tracks[sel.track_index].keys[sel.key_index]);
        case TimelineTrackKind::MaterialParam: return ret(doc.material_param_tracks[sel.track_index].keys[sel.key_index]);
        case TimelineTrackKind::Transform:     return ret(doc.transform_tracks[sel.track_index].keys[sel.key_index]);
        case TimelineTrackKind::Material:      return ret(doc.material_tracks[sel.track_index].keys[sel.key_index]);
        case TimelineTrackKind::Atmosphere:    return ret(doc.atmosphere_tracks[sel.track_index].keys[sel.key_index]);
        default:                               return nullptr;
    }
}

[[nodiscard]] inline bool cycle_timeline_key_tangent_mode(scene::SequenceDocument& doc,
                                                          const TimelineKeySelection& sel) noexcept {
    scene::CurveInterpMode* cm = nullptr;
    scene::KeyTangent* kt = get_selected_key_tangent_mut(doc, sel, &cm);
    if (!kt) return false;
    const uint8_t next_m = static_cast<uint8_t>((static_cast<uint8_t>(kt->mode) + 1u) % 5u);
    kt->mode = static_cast<scene::TangentMode>(next_m);
    if (cm) {
        if (kt->mode == scene::TangentMode::Step) {
            *cm = scene::CurveInterpMode::Step;
        } else if (*cm == scene::CurveInterpMode::Easing || *cm == scene::CurveInterpMode::Step) {
            *cm = scene::CurveInterpMode::Hermite;
        }
    }
    return true;
}

struct CurveChannelDescriptor {
    std::string label;
    TimelineTrackKind kind = TimelineTrackKind::PostProcess;
    size_t track_index = 0u;
    uint32_t sub_channel = 0u;
    float default_min = 0.0f;
    float default_max = 1.0f;
};

[[nodiscard]] inline std::vector<CurveChannelDescriptor> collect_timeline_curve_channels(
    const scene::SequenceDocument& doc) {
    std::vector<CurveChannelDescriptor> out;
    if (!doc.camera_rig.empty()) {
        out.push_back({"Rig.FOV", TimelineTrackKind::CameraRig, 0u, 0u, 20.0f, 90.0f});
        out.push_back({"Rig.Yaw", TimelineTrackKind::CameraRig, 0u, 1u, -180.0f, 180.0f});
        out.push_back({"Rig.Arm", TimelineTrackKind::CameraRig, 0u, 2u, 0.0f, 20.0f});
        out.push_back({"Rig.Roll", TimelineTrackKind::CameraRig, 0u, 3u, -30.0f, 30.0f});
    } else if (!doc.camera_rail.empty()) {
        out.push_back({"Rail.FOV", TimelineTrackKind::CameraRail, 0u, 0u, 20.0f, 90.0f});
        out.push_back({"Rail.PosY", TimelineTrackKind::CameraRail, 0u, 1u, 0.0f, 15.0f});
    }
    if (!doc.post_process_keys.empty()) {
        out.push_back({"Post.Exp", TimelineTrackKind::PostProcess, 0u, 0u, 0.2f, 2.5f});
        out.push_back({"Post.DOF", TimelineTrackKind::PostProcess, 0u, 1u, 0.0f, 25.0f});
        out.push_back({"Post.Fade", TimelineTrackKind::PostProcess, 0u, 2u, 0.0f, 1.0f});
    }
    for (size_t i = 0u; i < doc.material_param_tracks.size(); ++i) {
        out.push_back({"Prm." + doc.material_param_tracks[i].param_name,
                       TimelineTrackKind::MaterialParam, i, 0u, 0.0f, 2.0f});
    }
    for (size_t i = 0u; i < doc.anim_blend_tracks.size(); ++i) {
        out.push_back({"Anim." + doc.anim_blend_tracks[i].target_entity,
                       TimelineTrackKind::AnimBlend, i, 0u, 0.0f, 1.0f});
    }
    for (size_t i = 0u; i < doc.transform_tracks.size(); ++i) {
        out.push_back({"XfY." + doc.transform_tracks[i].target_entity,
                       TimelineTrackKind::Transform, i, 1u, -5.0f, 5.0f});
    }
    for (size_t i = 0u; i < doc.material_tracks.size(); ++i) {
        out.push_back({"MatEm." + doc.material_tracks[i].target_entity,
                       TimelineTrackKind::Material, i, 0u, 0.0f, 5.0f});
    }
    return out;
}

[[nodiscard]] inline std::vector<TimelineCurveSample> sample_timeline_curve_channel(
    const scene::SequenceDocument& doc,
    const CurveChannelDescriptor& ch,
    uint32_t num_samples = 64u) {
    std::vector<TimelineCurveSample> samples;
    const uint32_t count = std::max(2u, num_samples);
    const float dur = std::max(0.05f, doc.duration_sec);
    samples.reserve(count);

    for (uint32_t i = 0u; i < count; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(count - 1u);
        const float t = u * dur;
        float val = 0.0f;
        switch (ch.kind) {
            case TimelineTrackKind::CameraRig: {
                std::vector<float> ts, vs;
                std::vector<scene::SequenceEasing> es;
                std::vector<scene::KeyTangent> kts;
                std::vector<scene::CurveInterpMode> cms;
                ts.reserve(doc.camera_rig.size());
                vs.reserve(doc.camera_rig.size());
                es.reserve(doc.camera_rig.size());
                kts.reserve(doc.camera_rig.size());
                cms.reserve(doc.camera_rig.size());
                for (const auto& k : doc.camera_rig) {
                    ts.push_back(k.time_sec);
                    const float kv = (ch.sub_channel == 0u) ? k.fov_deg :
                                     (ch.sub_channel == 1u) ? k.crane_yaw_deg :
                                     (ch.sub_channel == 2u) ? k.crane_arm_length : k.roll_deg;
                    vs.push_back(kv);
                    es.push_back(k.easing);
                    kts.push_back(k.tangent);
                    cms.push_back(k.curve_mode);
                }
                val = scene::evaluate_scalar_curve(ts, vs, es, kts, cms, t);
                break;
            }
            case TimelineTrackKind::CameraRail: {
                std::vector<float> ts, vs;
                std::vector<scene::SequenceEasing> es;
                std::vector<scene::KeyTangent> kts;
                std::vector<scene::CurveInterpMode> cms;
                for (const auto& k : doc.camera_rail) {
                    ts.push_back(k.time_sec);
                    vs.push_back((ch.sub_channel == 0u) ? k.fov_deg : k.pos.y);
                    es.push_back(scene::SequenceEasing::Linear);
                    kts.push_back({});
                    cms.push_back(scene::CurveInterpMode::CatmullRom);
                }
                val = scene::evaluate_scalar_curve(ts, vs, es, kts, cms, t);
                break;
            }
            case TimelineTrackKind::PostProcess: {
                const auto pp = scene::evaluate_post_process_track(doc, t);
                if (ch.sub_channel == 0u) val = pp.exposure;
                else if (ch.sub_channel == 1u) val = pp.dof_focus_dist;
                else val = pp.fade_rgba.w;
                break;
            }
            case TimelineTrackKind::MaterialParam: {
                if (ch.track_index < doc.material_param_tracks.size()) {
                    if (auto ev = scene::evaluate_material_param_track(doc.material_param_tracks[ch.track_index], t)) {
                        val = ev->value.x;
                    }
                }
                break;
            }
            case TimelineTrackKind::AnimBlend: {
                if (ch.track_index < doc.anim_blend_tracks.size()) {
                    if (auto ev = scene::evaluate_anim_blend_track(doc.anim_blend_tracks[ch.track_index], t)) {
                        val = ev->layer_weight;
                    }
                }
                break;
            }
            case TimelineTrackKind::Transform: {
                if (ch.track_index < doc.transform_tracks.size()) {
                    if (auto ev = scene::evaluate_transform_track(doc.transform_tracks[ch.track_index], t)) {
                        val = (ch.sub_channel == 0u) ? ev->pos.x : ((ch.sub_channel == 1u) ? ev->pos.y : ev->pos.z);
                    }
                }
                break;
            }
            case TimelineTrackKind::Material: {
                if (ch.track_index < doc.material_tracks.size()) {
                    if (auto ev = scene::evaluate_material_track(doc.material_tracks[ch.track_index], t)) {
                        val = ev->emissive;
                    }
                }
                break;
            }
            default:
                break;
        }
        samples.push_back(TimelineCurveSample{t, std::isfinite(val) ? val : 0.0f});
    }
    return samples;
}

} // namespace stratum::editor
