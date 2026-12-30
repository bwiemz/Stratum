#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::scene {

inline constexpr uint32_t kCurrentSequenceSchemaVersion = 2u;
inline constexpr float kMaxSequenceDurationSec = 86400.0f;
inline constexpr uint32_t kMaxSequenceTracks = 1024u;
inline constexpr uint32_t kMaxSequenceKeysPerTrack = 16384u;
inline constexpr uint32_t kMaxSequenceCues = 16384u;

enum class SequenceEasing : uint8_t {
    Step = 0,
    Linear = 1,
    EaseInQuad = 2,
    EaseOutQuad = 3,
    EaseInOutCubic = 4,
    Smoothstep = 5,
    EaseInCubic = 6,
    EaseOutCubic = 7,
    EaseInOutSine = 8,
};

enum class TangentMode : uint8_t {
    Auto = 0,
    ClampedAuto = 1,
    Linear = 2,
    Step = 3,
    Broken = 4,
};

enum class CurveInterpMode : uint8_t {
    Easing = 0,
    Hermite = 1,
    Bezier = 2,
    CatmullRom = 3,
    Step = 4,
};

struct KeyTangent {
    TangentMode mode = TangentMode::Linear;
    float in_tangent = 0.0f;
    float out_tangent = 0.0f;
    float in_weight = 1.0f / 3.0f;
    float out_weight = 1.0f / 3.0f;

    [[nodiscard]] constexpr bool is_default() const noexcept {
        return mode == TangentMode::Linear &&
               in_tangent == 0.0f &&
               out_tangent == 0.0f &&
               in_weight == (1.0f / 3.0f) &&
               out_weight == (1.0f / 3.0f);
    }

    bool operator==(const KeyTangent&) const = default;
};

[[nodiscard]] std::string_view sequence_easing_name(SequenceEasing easing) noexcept;
[[nodiscard]] std::optional<SequenceEasing> parse_sequence_easing(std::string_view name) noexcept;
[[nodiscard]] float evaluate_sequence_easing(SequenceEasing easing, float t) noexcept;

[[nodiscard]] std::string_view tangent_mode_name(TangentMode mode) noexcept;
[[nodiscard]] std::optional<TangentMode> parse_tangent_mode(std::string_view name) noexcept;

[[nodiscard]] std::string_view curve_interp_mode_name(CurveInterpMode mode) noexcept;
[[nodiscard]] std::optional<CurveInterpMode> parse_curve_interp_mode(std::string_view name) noexcept;

struct CameraCutKey {
    float time_sec = 0.0f;
    // Named camera entity in scene (or empty / "rail" / "__rail__" / "rig" to return to camera_rig/camera_rail).
    std::string camera_entity;
    // v2 smooth SE(3) + Quat SLERP + FOV cross-blend duration (0 = instant hard cut).
    float blend_duration_sec = 0.0f;
    SequenceEasing blend_easing = SequenceEasing::EaseInOutCubic;

    bool operator==(const CameraCutKey&) const = default;
};

struct CameraRailKey {
    float time_sec = 0.0f;
    Float3 pos{0.0f, 2.0f, 8.0f};
    Float3 look_at{0.0f, 1.0f, 0.0f};
    float fov_deg = 60.0f;
    float roll_deg = 0.0f;

    bool operator==(const CameraRailKey&) const = default;
};

enum class CameraRigMode : uint8_t {
    Rail = 0,
    Crane = 1,
};

[[nodiscard]] std::string_view camera_rig_mode_name(CameraRigMode mode) noexcept;
[[nodiscard]] std::optional<CameraRigMode> parse_camera_rig_mode(std::string_view name) noexcept;

struct CameraRigKey {
    float time_sec = 0.0f;
    CameraRigMode mode = CameraRigMode::Rail;
    // Rail pose
    Float3 pos{0.0f, 2.0f, 8.0f};
    Float3 look_at{0.0f, 1.0f, 0.0f};
    // Crane rig (pivot + boom arm_length + pitch/yaw/roll in degrees)
    Float3 crane_pivot{0.0f, 1.5f, 0.0f};
    float crane_arm_length = 6.0f;
    float crane_pitch_deg = 20.0f;
    float crane_yaw_deg = 0.0f;
    float crane_roll_deg = 0.0f;
    // Framing & Dutch roll
    float fov_deg = 60.0f;
    float roll_deg = 0.0f;
    // Dynamic Look-At Entity tracking (empty = look_at / crane_pivot)
    std::string look_at_entity;
    Float3 look_at_offset{0.0f, 0.0f, 0.0f};
    // Deterministic seeded handheld shake (pure function of time_sec, seed, amp, freq)
    float shake_amplitude = 0.0f;
    float shake_frequency = 4.5f;
    uint32_t shake_seed = 1337u;
    // Curve interpolation controls
    SequenceEasing easing = SequenceEasing::Linear;
    KeyTangent tangent{};
    CurveInterpMode curve_mode = CurveInterpMode::CatmullRom;

    bool operator==(const CameraRigKey&) const = default;
};

struct PostProcessKey {
    float time_sec = 0.0f;
    float exposure = 1.0f;
    float dof_focus_dist = 10.0f;
    float dof_aperture = 0.0f;     // 0 = DOF disabled
    float dof_focal_length = 50.0f; // mm
    float bloom_intensity = -1.0f; // < 0 = keep renderer default
    float letterbox_aspect = 0.0f; // 0 = disabled; e.g. 2.39 for 2.39:1 bars
    Float4 fade_rgba{0.0f, 0.0f, 0.0f, 0.0f};
    SequenceEasing easing = SequenceEasing::Linear;
    KeyTangent tangent{};
    CurveInterpMode curve_mode = CurveInterpMode::Easing;

    bool operator==(const PostProcessKey&) const = default;
};

struct TransformKey {
    float time_sec = 0.0f;
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 rot_deg{0.0f, 0.0f, 0.0f};
    Float3 scale{1.0f, 1.0f, 1.0f};
    bool visible = true;
    SequenceEasing easing = SequenceEasing::Linear;
    KeyTangent tangent{};
    CurveInterpMode curve_mode = CurveInterpMode::Easing;

    bool operator==(const TransformKey&) const = default;
};

struct TransformTrack {
    std::string target_entity;
    std::vector<TransformKey> keys;

    bool operator==(const TransformTrack&) const = default;
};

struct MaterialKey {
    float time_sec = 0.0f;
    Float4 albedo{1.0f, 1.0f, 1.0f, 1.0f};
    float emissive = 0.0f;
    float roughness = 0.5f;
    float metallic = 0.0f;
    SequenceEasing easing = SequenceEasing::Linear;
    KeyTangent tangent{};
    CurveInterpMode curve_mode = CurveInterpMode::Easing;

    bool operator==(const MaterialKey&) const = default;
};

struct MaterialTrack {
    std::string target_entity;
    std::vector<MaterialKey> keys;

    bool operator==(const MaterialTrack&) const = default;
};

struct MaterialParamKey {
    float time_sec = 0.0f;
    Float4 value{0.0f, 0.0f, 0.0f, 1.0f};
    SequenceEasing easing = SequenceEasing::Linear;
    KeyTangent tangent{};
    CurveInterpMode curve_mode = CurveInterpMode::Easing;

    bool operator==(const MaterialParamKey&) const = default;
};

struct MaterialParamTrack {
    std::string target_entity;
    std::string param_name;
    uint8_t value_kind = 0u; // 0=Float, 2=Vec3, 3=Vec4/Color
    std::vector<MaterialParamKey> keys;

    bool operator==(const MaterialParamTrack&) const = default;
};

struct AnimBlendKey {
    float time_sec = 0.0f;
    uint32_t clip_index = 0u;
    bool has_clip = false;
    float clip_time_sec = -1.0f; // >= 0: scrub clip directly to clip_time_sec
    uint32_t layer_index = 0u;
    float layer_weight = 1.0f;
    std::string param_name;
    float param_value = 0.0f;
    bool has_param = false;
    uint32_t morph_index = 0u;
    float morph_weight = 0.0f;
    bool has_morph = false;
    SequenceEasing easing = SequenceEasing::Linear;
    KeyTangent tangent{};
    CurveInterpMode curve_mode = CurveInterpMode::Easing;

    bool operator==(const AnimBlendKey&) const = default;
};

struct AnimBlendTrack {
    std::string target_entity;
    std::vector<AnimBlendKey> keys;

    bool operator==(const AnimBlendTrack&) const = default;
};

struct SubtitleEntry {
    float start_sec = 0.0f;
    float end_sec = 1.0f;
    std::string speaker;
    std::string text;
    Float4 color{1.0f, 1.0f, 1.0f, 1.0f};

    bool operator==(const SubtitleEntry&) const = default;
};

struct AtmosphereKey {
    float time_sec = 0.0f;
    float sun_elevation_deg = 42.0f;
    float sun_azimuth_deg = 215.0f;
    float cloud_coverage = 0.52f;
    Float3 cloud_wind{18.0f, 0.0f, 9.0f};
    float aerial_perspective_strength = 1.0f;
    SequenceEasing easing = SequenceEasing::Linear;
    KeyTangent tangent{};
    CurveInterpMode curve_mode = CurveInterpMode::Easing;

    bool operator==(const AtmosphereKey&) const = default;
};

struct AtmosphereTrack {
    std::string target_entity;
    std::vector<AtmosphereKey> keys;

    bool operator==(const AtmosphereTrack&) const = default;
};

struct AnimCueKey {
    float time_sec = 0.0f;
    std::string target_entity;
    uint32_t clip_index = 0u;
    bool has_clip = false;
    std::string state_name;
    std::string param_name;
    float param_value = 0.0f;
    bool has_param = false;
    bool trigger_param = false;

    bool operator==(const AnimCueKey&) const = default;
};

struct AudioCueKey {
    float time_sec = 0.0f;
    std::string clip_uri;
    std::string target_entity;
    Float3 pos{0.0f, 0.0f, 0.0f};
    float volume = 1.0f;
    float pitch = 1.0f;
    float min_distance = 1.0f;
    float max_distance = 50.0f;
    bool spatial = true;

    bool operator==(const AudioCueKey&) const = default;
};

struct ParticleCueKey {
    float time_sec = 0.0f;
    std::string target_entity;
    uint32_t burst_count = 0u;
    bool set_enabled = false;
    bool enabled_value = true;

    bool operator==(const ParticleCueKey&) const = default;
};

struct EventCueKey {
    float time_sec = 0.0f;
    std::string event_name;
    std::string payload;

    bool operator==(const EventCueKey&) const = default;
};

struct SequenceDocument {
    std::string name = "UntitledSequence";
    uint32_t version = kCurrentSequenceSchemaVersion;
    float duration_sec = 1.0f;
    bool loop = false;

    std::vector<CameraCutKey> camera_cuts;
    std::vector<CameraRailKey> camera_rail;
    std::vector<CameraRigKey> camera_rig;
    std::vector<PostProcessKey> post_process_keys;
    std::vector<TransformTrack> transform_tracks;
    std::vector<MaterialTrack> material_tracks;
    std::vector<MaterialParamTrack> material_param_tracks;
    std::vector<AnimBlendTrack> anim_blend_tracks;
    std::vector<AtmosphereTrack> atmosphere_tracks;
    std::vector<SubtitleEntry> subtitles;
    std::vector<AnimCueKey> anim_cues;
    std::vector<AudioCueKey> audio_cues;
    std::vector<ParticleCueKey> particle_cues;
    std::vector<EventCueKey> event_cues;

    [[nodiscard]] bool has_camera_control() const noexcept {
        return !camera_cuts.empty() || !camera_rail.empty() || !camera_rig.empty();
    }

    [[nodiscard]] bool has_v2_tracks() const noexcept {
        return !camera_rig.empty() || !post_process_keys.empty() ||
               !material_param_tracks.empty() || !anim_blend_tracks.empty() ||
               !subtitles.empty();
    }

    bool operator==(const SequenceDocument&) const = default;
};

// Pure-CPU evaluation outputs
enum class EvaluatedCameraMode : uint8_t {
    None = 0,
    Cut = 1,
    Rail = 2,
    Rig = 3,
    BlendedCut = 4,
};

struct CameraPose {
    Float3 pos{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    float fov_deg = 60.0f;
};

struct EvaluatedCamera {
    EvaluatedCameraMode mode = EvaluatedCameraMode::None;
    std::string cut_camera_entity;
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 look_at{0.0f, 0.0f, -1.0f};
    Quat rotation{Quat::identity()};
    float fov_deg = 60.0f;
    float roll_deg = 0.0f;
    bool has_blend = false;
    float blend_alpha = 1.0f;
    std::string from_camera_entity;
    std::string look_at_entity;
    Float3 shake_pos_offset{0.0f, 0.0f, 0.0f};
    Float3 shake_rot_deg_offset{0.0f, 0.0f, 0.0f};
};

struct EvaluatedPostProcess {
    bool active = false;
    float exposure = 1.0f;
    float dof_focus_dist = 10.0f;
    float dof_aperture = 0.0f;
    float dof_focal_length = 50.0f;
    float bloom_intensity = -1.0f;
    float letterbox_aspect = 0.0f;
    Float4 fade_rgba{0.0f, 0.0f, 0.0f, 0.0f};

    bool operator==(const EvaluatedPostProcess&) const = default;
};

struct EvaluatedTransform {
    Float3 pos{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 scale{1.0f, 1.0f, 1.0f};
    bool visible = true;
};

struct EvaluatedMaterial {
    Float4 albedo{1.0f, 1.0f, 1.0f, 1.0f};
    float emissive = 0.0f;
    float roughness = 0.5f;
    float metallic = 0.0f;
};

struct EvaluatedMaterialParam {
    std::string target_entity;
    std::string param_name;
    uint8_t value_kind = 0u;
    Float4 value{0.0f, 0.0f, 0.0f, 1.0f};

    bool operator==(const EvaluatedMaterialParam&) const = default;
};

struct EvaluatedAnimBlend {
    std::string target_entity;
    uint32_t clip_index = 0u;
    bool has_clip = false;
    float clip_time_sec = -1.0f;
    uint32_t layer_index = 0u;
    float layer_weight = 1.0f;
    std::string param_name;
    float param_value = 0.0f;
    bool has_param = false;
    uint32_t morph_index = 0u;
    float morph_weight = 0.0f;
    bool has_morph = false;

    bool operator==(const EvaluatedAnimBlend&) const = default;
};

struct EvaluatedSubtitle {
    float start_sec = 0.0f;
    float end_sec = 0.0f;
    std::string speaker;
    std::string text;
    Float4 color{1.0f, 1.0f, 1.0f, 1.0f};

    bool operator==(const EvaluatedSubtitle&) const = default;
};

struct EvaluatedAtmosphere {
    float sun_elevation_deg = 42.0f;
    float sun_azimuth_deg = 215.0f;
    float cloud_coverage = 0.52f;
    Float3 cloud_wind{18.0f, 0.0f, 9.0f};
    float aerial_perspective_strength = 1.0f;
};

struct CollectedCues {
    std::vector<size_t> anim_indices;
    std::vector<size_t> audio_indices;
    std::vector<size_t> particle_indices;
    std::vector<size_t> event_indices;

    [[nodiscard]] size_t total_count() const noexcept {
        return anim_indices.size() + audio_indices.size() +
               particle_indices.size() + event_indices.size();
    }
    [[nodiscard]] bool empty() const noexcept { return total_count() == 0u; }
};

using EntityPositionLookup = std::function<std::optional<Float3>(std::string_view)>;
using CameraPoseLookup = std::function<std::optional<CameraPose>(std::string_view)>;

// Right-handed -Z forward camera look-at quaternion (matching SceneTransaction).
[[nodiscard]] Quat sequence_look_at_rotation(Float3 pos, Float3 look_at) noexcept;
[[nodiscard]] Quat sequence_look_at_rotation_with_roll(Float3 pos, Float3 look_at, float roll_deg) noexcept;

// NaN-safe curve evaluators (Hermite, monotone Cubic Bezier, centripetal Catmull-Rom, Step, Auto/ClampedAuto).
[[nodiscard]] float evaluate_cubic_hermite(
    float p0, float m0, float p1, float m1, float dt, float u) noexcept;

[[nodiscard]] float evaluate_monotone_cubic_bezier(
    float t0, float p0, float t1, float p1,
    const KeyTangent& k0, const KeyTangent& k1, float t) noexcept;

void compute_auto_tangents(std::span<const float> times,
                           std::span<const float> values,
                           std::span<KeyTangent> tangents) noexcept;

[[nodiscard]] float evaluate_scalar_curve(
    std::span<const float> times,
    std::span<const float> values,
    std::span<const SequenceEasing> easings,
    std::span<const KeyTangent> tangents,
    std::span<const CurveInterpMode> curve_modes,
    float time_sec) noexcept;

// Centripetal Catmull-Rom (alpha = 0.5) evaluation, NaN-safe on coincident control points.
[[nodiscard]] Float3 evaluate_centripetal_catmull_rom(
    Float3 p0, Float3 p1, Float3 p2, Float3 p3, float u) noexcept;

// Deterministic seeded handheld camera shake (pure function of time_sec, amplitude, frequency, seed).
void evaluate_handheld_shake(float time_sec,
                             float amplitude,
                             float frequency,
                             uint32_t seed,
                             Float3& out_pos_offset,
                             Float3& out_rot_deg_offset) noexcept;

// Evaluate camera cuts + camera rig (Crane/Rail/Look-At/Dutch roll/shake) + camera rail at time_sec.
[[nodiscard]] EvaluatedCamera evaluate_sequence_camera(
    const SequenceDocument& doc, float time_sec) noexcept;

[[nodiscard]] EvaluatedCamera evaluate_sequence_camera_resolved(
    const SequenceDocument& doc,
    float time_sec,
    const EntityPositionLookup& entity_pos_lookup = {},
    const CameraPoseLookup& camera_pose_lookup = {});

// Evaluate v2 PostProcessTrack (exposure, DOF, bloom, letterbox, screen fade RGBA).
[[nodiscard]] EvaluatedPostProcess evaluate_post_process_track(
    const SequenceDocument& doc, float time_sec) noexcept;

// Evaluate transform track (pos/scale curve/easing, Quat SLERP rotation, step visibility).
[[nodiscard]] std::optional<EvaluatedTransform> evaluate_transform_track(
    const TransformTrack& track, float time_sec) noexcept;

// Evaluate material track (albedo, emissive, roughness, metallic with curve/easing).
[[nodiscard]] std::optional<EvaluatedMaterial> evaluate_material_track(
    const MaterialTrack& track, float time_sec) noexcept;

// Evaluate v2 continuous MaterialParamTrack (.stmat named parameter overrides).
[[nodiscard]] std::optional<EvaluatedMaterialParam> evaluate_material_param_track(
    const MaterialParamTrack& track, float time_sec) noexcept;

// Evaluate v2 continuous AnimBlendTrack (clip/layer/param/morph weights).
[[nodiscard]] std::optional<EvaluatedAnimBlend> evaluate_anim_blend_track(
    const AnimBlendTrack& track, float time_sec) noexcept;

// Evaluate Rank 32 atmosphere/time-of-day & volumetric cloud track with curve/easing.
[[nodiscard]] std::optional<EvaluatedAtmosphere> evaluate_atmosphere_track(
    const AtmosphereTrack& track, float time_sec) noexcept;

// Evaluate active subtitles at time_sec (pure function of time_sec).
[[nodiscard]] std::vector<EvaluatedSubtitle> evaluate_sequence_subtitles(
    const SequenceDocument& doc, float time_sec);

// Deterministic cue collection for interval (prev_t, curr_t] (plus t == 0 when include_start_zero is true).
[[nodiscard]] CollectedCues collect_sequence_cues_in_interval(
    const SequenceDocument& doc,
    float prev_t,
    float curr_t,
    bool include_start_zero = false);

// Strict validation: finite/bounded values, monotonic non-negative times within [0, duration_sec].
[[nodiscard]] Status validate_sequence(const SequenceDocument& doc);

// Human-readable `.stseq` DSL parse & format (100% backward compatible with v1).
[[nodiscard]] Result<SequenceDocument> parse_stseq(std::string_view text);
[[nodiscard]] std::string format_stseq(const SequenceDocument& doc);

// Lossless JSON conversion (100% backward compatible with v1).
[[nodiscard]] JsonValue sequence_to_json(const SequenceDocument& doc);
[[nodiscard]] Result<SequenceDocument> sequence_from_json(const JsonValue& root);

// Atomic file I/O (supports `.stseq` DSL and `.stseq.json`).
[[nodiscard]] Result<SequenceDocument> load_stseq(const std::filesystem::path& path);
[[nodiscard]] Status save_stseq(const std::filesystem::path& path, const SequenceDocument& doc);

// Deterministic FNV-1a content hash & external asset dependency extraction.
[[nodiscard]] uint64_t compute_sequence_hash(const SequenceDocument& doc);
[[nodiscard]] std::vector<std::string> extract_sequence_dependencies(const SequenceDocument& doc);

} // namespace stratum::scene
