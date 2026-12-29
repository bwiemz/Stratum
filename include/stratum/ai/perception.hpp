#pragma once

#include "stratum/ai/blackboard.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/scene/save_game.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::ai {

enum class StimulusKind : uint8_t {
    Sight = 0,
    Hearing = 1,
};

struct PerceptionConfig {
    float sight_range = 16.0f;
    float fov_deg = 110.0f;
    float eye_height = 1.4f;
    float hearing_range = 18.0f;
    float hearing_threshold = 0.2f;
    float memory_duration_sec = 6.0f;
    uint32_t los_collision_mask = 1u;
    uint32_t team_id = 1u;
};

struct SoundStimulus {
    Vec3 position{0.0f, 0.0f, 0.0f};
    float loudness = 1.0f;
    ecs::Entity source = ecs::Entity::null();
    uint32_t team_id = 0u;
    std::string tag;
};

struct PerceivableTarget {
    ecs::Entity entity = ecs::Entity::null();
    Vec3 position{0.0f, 0.0f, 0.0f};
    float target_height_offset = 0.9f;
    uint32_t team_id = 0u;
    float threat_multiplier = 1.0f;
};

struct PerceivedStimulus {
    ecs::Entity target = ecs::Entity::null();
    Vec3 last_known_pos{0.0f, 0.0f, 0.0f};
    StimulusKind kind = StimulusKind::Sight;
    float strength = 0.0f;
    float threat_multiplier = 1.0f;
    float threat_score = 0.0f;
    float age_sec = 0.0f;
    bool currently_sensed = false;
};

struct PerceptionAgentView {
    ecs::Entity entity = ecs::Entity::null();
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 forward{0.0f, 0.0f, 1.0f};
    PerceptionConfig config{};
    physics::BodyHandle ignore_body = physics::kInvalidBody;
    bool enabled = true;
};

// Pure-CPU deterministic AI Perception subsystem:
// - Sight: FOV cone + range + real Rank 7 PhysicsWorld filtered Line-of-Sight raycast
// - Hearing: distance-attenuated sound stimuli from gameplay / AnimEvents / AudioSystem / EmitSound
// - Memory decay & priority threat ranking with automatic Blackboard synchronization.
class PerceptionSystem {
public:
    PerceptionSystem() = default;
    ~PerceptionSystem();

    PerceptionSystem(const PerceptionSystem&) = delete;
    PerceptionSystem& operator=(const PerceptionSystem&) = delete;

    void clear() noexcept;
    void clear_pending_sounds() noexcept;

    // Broadcasts a sound stimulus queued for deterministic evaluation on the next fixed update.
    // Rejects non-finite positions or loudness <= 0 and returns false.
    bool report_sound_stimulus(Vec3 position,
                               float loudness,
                               ecs::Entity source = ecs::Entity::null(),
                               std::string_view tag = {},
                               uint32_t team_id = 0u);

    // Evaluates sight + hearing + memory decay + threat ranking for all agents in deterministic order.
    void update(std::span<const PerceptionAgentView> agents,
                std::span<const PerceivableTarget> targets,
                const physics::PhysicsWorld* physics,
                float fixed_dt);

    // Writes highest-threat perception state into an agent's Blackboard:
    //   "has_target" (Bool), "target_pos" (Vec3), "target_entity" (Entity),
    //   "threat_level" (Float), "last_stimulus_kind" (String: "sight"|"hearing"|"none").
    void write_to_blackboard(ecs::Entity agent, Blackboard& bb) const;

    [[nodiscard]] std::span<const PerceivedStimulus> memories(ecs::Entity agent) const noexcept;
    [[nodiscard]] std::optional<PerceivedStimulus> highest_threat(ecs::Entity agent) const noexcept;
    [[nodiscard]] bool has_active_threat(ecs::Entity agent) const noexcept;
    [[nodiscard]] size_t alerted_agent_count() const noexcept;
    [[nodiscard]] uint64_t total_stimuli_processed() const noexcept { return total_stimuli_processed_; }
    [[nodiscard]] size_t pending_sound_count() const noexcept { return pending_sounds_.size(); }

    void remove_agent(ecs::Entity agent) noexcept;

    // Pure helper testable in isolation: evaluates Sight FOV cone + PhysicsWorld LOS raycast.
    [[nodiscard]] static bool test_sight_los(const PerceptionAgentView& agent,
                                             const PerceivableTarget& target,
                                             const physics::PhysicsWorld* physics,
                                             float* out_strength = nullptr) noexcept;

    // Pure helper: evaluates distance-attenuated hearing reception.
    [[nodiscard]] static bool test_hearing(const PerceptionAgentView& agent,
                                           const SoundStimulus& stim,
                                           float* out_strength = nullptr) noexcept;

    // Rank 19 / Rank 2 .stsave capture & restore (memories + pending sound stimuli)
    struct PendingSoundSnapshot {
        Float3 position{0.0f, 0.0f, 0.0f};
        float loudness = 1.0f;
        scene::EntityId source_id{};
        uint32_t team_id = 0u;
        std::string tag;
    };

    void capture_memories(ecs::Entity agent,
                          std::vector<scene::SavePerceivedStimulus>& out,
                          const Blackboard::EntityToPersistentFn& to_id = {}) const;
    void restore_memories(ecs::Entity agent,
                          const std::vector<scene::SavePerceivedStimulus>& saved,
                          const Blackboard::PersistentToEntityFn& from_id = {});

    void capture_pending_sounds(std::vector<PendingSoundSnapshot>& out,
                                const Blackboard::EntityToPersistentFn& to_id = {}) const;
    void restore_pending_sounds(std::span<const PendingSoundSnapshot> saved,
                                const Blackboard::PersistentToEntityFn& from_id = {});

    [[nodiscard]] uint64_t compute_state_hash(const ecs::World* world = nullptr) const noexcept;

private:
    struct AgentMemoryList {
        std::vector<PerceivedStimulus> items;
    };

    void sync_tracked_bytes() noexcept;
    void release_tracked_bytes() noexcept;

    std::vector<SoundStimulus> pending_sounds_;
    std::map<uint64_t, AgentMemoryList> agent_memories_;
    uint64_t total_stimuli_processed_ = 0u;
    size_t tracked_bytes_ = 0u;
};

[[nodiscard]] std::string_view stimulus_kind_name(StimulusKind kind) noexcept;

} // namespace stratum::ai
