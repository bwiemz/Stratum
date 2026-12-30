#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/sequence.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::runtime {

struct SequenceCueCallbacks {
    std::function<void(const scene::AnimCueKey& cue, ecs::Entity target)> on_anim_cue;
    std::function<void(const scene::EvaluatedAnimBlend& eval, ecs::Entity target)> on_anim_blend;
    std::function<void(const scene::AudioCueKey& cue, ecs::Entity target, Vec3 resolved_pos)> on_audio_cue;
    std::function<void(const scene::ParticleCueKey& cue, ecs::Entity target)> on_particle_cue;
    std::function<void(const scene::EventCueKey& cue)> on_event_cue;
};

struct SavedCameraState {
    ecs::Entity entity = ecs::Entity::null();
    std::string name;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 scale{1.0f, 1.0f, 1.0f};
    float fov_y_deg = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    bool primary = false;
};

// Pure-CPU deterministic cinematic timeline player (ZERO SDL3/Vulkan deps).
// Supports Play/Pause/Stop/Seek/Loop/playback_rate, fixed-step advancement respecting
// SimulationClock paused/time_scale, non-destructive camera override & exact primary camera
// restoration on Stop/completion, v2 continuous tracks evaluated purely as eval(doc, t) for
// 100% forward/backward scrub invariance, cue callbacks, and Rank 19/Rank 12 DET2 SaveSequenceState roundtrip.
class SequencePlayer {
public:
    SequencePlayer() = default;
    ~SequencePlayer() = default;

    void set_callbacks(SequenceCueCallbacks callbacks) noexcept {
        callbacks_ = std::move(callbacks);
    }

    [[nodiscard]] Status load(scene::SequenceDocument doc,
                              std::string source_uri = {},
                              ecs::World* world_to_restore = nullptr);

    void unload(ecs::World* world = nullptr) noexcept;

    [[nodiscard]] Status play(ecs::World& world,
                              const scene::EntityMap& entity_map,
                              bool restart_from_zero = true);

    void pause() noexcept;
    void resume() noexcept;
    void stop(ecs::World& world) noexcept;

    [[nodiscard]] Status seek(float time_sec,
                              ecs::World& world,
                              const scene::EntityMap& entity_map,
                              bool fire_cues = false,
                              bool apply_camera = true);

    void step(float dt,
              ecs::World& world,
              const scene::EntityMap& entity_map,
              bool clock_paused = false,
              float clock_time_scale = 1.0f);

    void set_loop(bool loop) noexcept { loop_ = loop; }
    void set_playback_rate(float rate) noexcept;

    // Rank 19 / Rank 12 Save-Game integration (DET2 v2 + JSON)
    [[nodiscard]] std::optional<scene::SaveSequenceState> capture_save_state() const;
    [[nodiscard]] Status restore_save_state(const scene::SaveSequenceState& state,
                                            scene::SequenceDocument doc,
                                            ecs::World& world,
                                            const scene::EntityMap& entity_map,
                                            bool re_apply_tracks = true);

    // Deterministic FNV-1a state hash for replay & save/reload verification
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

    [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }
    [[nodiscard]] bool is_playing() const noexcept { return playing_; }
    [[nodiscard]] bool is_paused() const noexcept { return paused_; }
    [[nodiscard]] bool is_active() const noexcept { return loaded_ && playing_ && !paused_; }
    [[nodiscard]] bool loop() const noexcept { return loop_; }
    [[nodiscard]] float time_sec() const noexcept { return time_sec_; }
    [[nodiscard]] float duration_sec() const noexcept { return loaded_ ? doc_.duration_sec : 0.0f; }
    [[nodiscard]] float playback_rate() const noexcept { return playback_rate_; }
    [[nodiscard]] bool camera_overridden() const noexcept { return camera_overridden_; }
    [[nodiscard]] bool camera_restored() const noexcept { return camera_restored_; }
    [[nodiscard]] uint32_t cues_fired_total() const noexcept { return cues_fired_total_; }
    [[nodiscard]] const std::string& source_uri() const noexcept { return source_uri_; }
    [[nodiscard]] const scene::SequenceDocument& document() const noexcept { return doc_; }
    [[nodiscard]] const std::vector<SavedCameraState>& camera_backup() const noexcept {
        return camera_backup_;
    }

    // Rank 12 v2 continuous cinematic outputs (pure eval(doc, t) state)
    [[nodiscard]] const scene::EvaluatedPostProcess& evaluated_post_process() const noexcept {
        return current_post_process_;
    }
    [[nodiscard]] rhi::CinematicPostParams cinematic_post_params() const noexcept;
    [[nodiscard]] const std::vector<scene::EvaluatedSubtitle>& active_subtitles() const noexcept {
        return active_subtitles_;
    }
    [[nodiscard]] bool has_active_subtitles() const noexcept { return !active_subtitles_.empty(); }
    [[nodiscard]] const std::vector<scene::EvaluatedMaterialParam>& active_material_params() const noexcept {
        return active_material_params_;
    }
    [[nodiscard]] const std::vector<scene::EvaluatedAnimBlend>& active_anim_blends() const noexcept {
        return active_anim_blends_;
    }
    [[nodiscard]] const scene::EvaluatedCamera& last_evaluated_camera() const noexcept {
        return last_evaluated_camera_;
    }

private:
    [[nodiscard]] ecs::Entity resolve_entity(const ecs::World& world,
                                             const scene::EntityMap& entity_map,
                                             std::string_view name) const noexcept;
    void clear_v2_runtime_outputs() noexcept;
    void backup_material_param_once(ecs::Entity ent,
                                    std::string_view param_name,
                                    const ecs::MaterialComponent& mat);
    void restore_material_param_backups(ecs::World& world) noexcept;
    void capture_camera_backup(ecs::World& world);
    void restore_camera_backup(ecs::World& world) noexcept;
    void apply_camera_at(ecs::World& world,
                         const scene::EntityMap& entity_map,
                         float time_sec);
    void apply_tracks_at(ecs::World& world,
                         const scene::EntityMap& entity_map,
                         float time_sec,
                         bool apply_camera);
    void fire_cues(const ecs::World& world,
                   const scene::EntityMap& entity_map,
                   const scene::CollectedCues& cues);

    scene::SequenceDocument doc_{};
    std::string source_uri_;
    SequenceCueCallbacks callbacks_{};

    bool loaded_ = false;
    bool playing_ = false;
    bool paused_ = false;
    bool loop_ = false;
    bool start_cues_fired_ = false;
    float time_sec_ = 0.0f;
    float playback_rate_ = 1.0f;
    uint32_t cues_fired_total_ = 0u;

    struct SavedMaterialParamBackup {
        ecs::Entity entity = ecs::Entity::null();
        std::string param_name;
        bool had_prior_value = false;
        Float4 prior_value{0.0f, 0.0f, 0.0f, 0.0f};
    };

    std::vector<SavedCameraState> camera_backup_;
    std::vector<SavedMaterialParamBackup> material_param_backups_;
    ecs::Entity rail_camera_entity_ = ecs::Entity::null();
    ecs::Entity owned_rail_camera_ = ecs::Entity::null();
    bool camera_backup_captured_ = false;
    bool camera_overridden_ = false;
    bool camera_restored_ = false;

    // Rank 12 v2 continuous evaluated state
    scene::EvaluatedPostProcess current_post_process_{};
    std::vector<scene::EvaluatedSubtitle> active_subtitles_;
    std::vector<scene::EvaluatedMaterialParam> active_material_params_;
    std::vector<scene::EvaluatedAnimBlend> active_anim_blends_;
    scene::EvaluatedCamera last_evaluated_camera_{};
};

} // namespace stratum::runtime
