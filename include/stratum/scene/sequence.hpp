#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::scene {

inline constexpr uint32_t kCurrentSequenceSchemaVersion = 1u;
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
};

[[nodiscard]] std::string_view sequence_easing_name(SequenceEasing easing) noexcept;
[[nodiscard]] std::optional<SequenceEasing> parse_sequence_easing(std::string_view name) noexcept;
[[nodiscard]] float evaluate_sequence_easing(SequenceEasing easing, float t) noexcept;

struct CameraCutKey {
    float time_sec = 0.0f;
    // Named camera entity in scene (or empty / "rail" / "__rail__" to return to camera_rail).
    std::string camera_entity;

    bool operator==(const CameraCutKey&) const = default;
};

struct CameraRailKey {
    float time_sec = 0.0f;
    Float3 pos{0.0f, 2.0f, 8.0f};
    Float3 look_at{0.0f, 1.0f, 0.0f};
    float fov_deg = 60.0f;

    bool operator==(const CameraRailKey&) const = default;
};

struct TransformKey {
    float time_sec = 0.0f;
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 rot_deg{0.0f, 0.0f, 0.0f};
    Float3 scale{1.0f, 1.0f, 1.0f};
    bool visible = true;
    SequenceEasing easing = SequenceEasing::Linear;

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

    bool operator==(const MaterialKey&) const = default;
};

struct MaterialTrack {
    std::string target_entity;
    std::vector<MaterialKey> keys;

    bool operator==(const MaterialTrack&) const = default;
};

struct AtmosphereKey {
    float time_sec = 0.0f;
    float sun_elevation_deg = 42.0f;
    float sun_azimuth_deg = 215.0f;
    float cloud_coverage = 0.52f;
    Float3 cloud_wind{18.0f, 0.0f, 9.0f};
    float aerial_perspective_strength = 1.0f;
    SequenceEasing easing = SequenceEasing::Linear;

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
    std::vector<TransformTrack> transform_tracks;
    std::vector<MaterialTrack> material_tracks;
    std::vector<AtmosphereTrack> atmosphere_tracks;
    std::vector<AnimCueKey> anim_cues;
    std::vector<AudioCueKey> audio_cues;
    std::vector<ParticleCueKey> particle_cues;
    std::vector<EventCueKey> event_cues;

    [[nodiscard]] bool has_camera_control() const noexcept {
        return !camera_cuts.empty() || !camera_rail.empty();
    }

    bool operator==(const SequenceDocument&) const = default;
};

// Pure-CPU evaluation outputs
enum class EvaluatedCameraMode : uint8_t {
    None = 0,
    Cut = 1,
    Rail = 2,
};

struct EvaluatedCamera {
    EvaluatedCameraMode mode = EvaluatedCameraMode::None;
    std::string cut_camera_entity;
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 look_at{0.0f, 0.0f, -1.0f};
    Quat rotation{Quat::identity()};
    float fov_deg = 60.0f;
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

// Right-handed -Z forward camera look-at quaternion (matching SceneTransaction).
[[nodiscard]] Quat sequence_look_at_rotation(Float3 pos, Float3 look_at) noexcept;

// Centripetal Catmull-Rom (alpha = 0.5) evaluation, NaN-safe on coincident control points.
[[nodiscard]] Float3 evaluate_centripetal_catmull_rom(
    Float3 p0, Float3 p1, Float3 p2, Float3 p3, float u) noexcept;

// Evaluate camera cuts + centripetal Catmull-Rom camera rail at time_sec.
[[nodiscard]] EvaluatedCamera evaluate_sequence_camera(
    const SequenceDocument& doc, float time_sec) noexcept;

// Evaluate transform track (pos/scale easing, Quat SLERP rotation, step visibility).
[[nodiscard]] std::optional<EvaluatedTransform> evaluate_transform_track(
    const TransformTrack& track, float time_sec) noexcept;

// Evaluate material track (albedo, emissive, roughness, metallic with easing).
[[nodiscard]] std::optional<EvaluatedMaterial> evaluate_material_track(
    const MaterialTrack& track, float time_sec) noexcept;

// Evaluate Rank 32 atmosphere/time-of-day & volumetric cloud track with easing.
[[nodiscard]] std::optional<EvaluatedAtmosphere> evaluate_atmosphere_track(
    const AtmosphereTrack& track, float time_sec) noexcept;

// Deterministic cue collection for interval (prev_t, curr_t] (plus t == 0 when include_start_zero is true).
[[nodiscard]] CollectedCues collect_sequence_cues_in_interval(
    const SequenceDocument& doc,
    float prev_t,
    float curr_t,
    bool include_start_zero = false);

// Strict validation: finite/bounded values, monotonic non-negative times within [0, duration_sec].
[[nodiscard]] Status validate_sequence(const SequenceDocument& doc);

// Human-readable `.stseq` DSL parse & format.
[[nodiscard]] Result<SequenceDocument> parse_stseq(std::string_view text);
[[nodiscard]] std::string format_stseq(const SequenceDocument& doc);

// Lossless JSON conversion.
[[nodiscard]] JsonValue sequence_to_json(const SequenceDocument& doc);
[[nodiscard]] Result<SequenceDocument> sequence_from_json(const JsonValue& root);

// Atomic file I/O (supports `.stseq` DSL and `.stseq.json`).
[[nodiscard]] Result<SequenceDocument> load_stseq(const std::filesystem::path& path);
[[nodiscard]] Status save_stseq(const std::filesystem::path& path, const SequenceDocument& doc);

// Deterministic FNV-1a content hash & external asset dependency extraction.
[[nodiscard]] uint64_t compute_sequence_hash(const SequenceDocument& doc);
[[nodiscard]] std::vector<std::string> extract_sequence_dependencies(const SequenceDocument& doc);

} // namespace stratum::scene
