#pragma once

#include "stratum/ai/behavior_tree.hpp"
#include "stratum/ai/blackboard.hpp"
#include "stratum/ai/perception.hpp"
#include "stratum/core/error.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/scene/save_game.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::ai {

struct AiAgentRuntime {
    ecs::Entity entity = ecs::Entity::null();
    uint64_t bt_asset_id = 0u;
    Blackboard blackboard{};
    BtInstance bt{};
    nav::CrowdAgentHandle crowd_handle = nav::kInvalidCrowdAgent;
    physics::CharacterController* controller = nullptr;
    Vec3 facing{0.0f, 0.0f, 1.0f};
    bool patrol_initialized = false;
};

struct AiSystemStats {
    size_t agent_count = 0u;
    size_t alerted_agents = 0u;
    uint64_t stimuli_processed = 0u;
    uint64_t total_ticks = 0u;
};

// Pure-CPU deterministic AI coordinator integrating Blackboard, BehaviorTree, Perception,
// Rank 14 NavMesh/CrowdManager, Rank 7 Physics/CharacterController, and Rank 19 SaveGame.
class AiSystem {
public:
    AiSystem() = default;
    ~AiSystem();

    AiSystem(const AiSystem&) = delete;
    AiSystem& operator=(const AiSystem&) = delete;

    void shutdown() noexcept;
    void clear() noexcept { shutdown(); }

    // Deterministic session RNG seed wiring (resets cleanly on load/replay).
    void set_rng_seed(uint64_t seed) noexcept {
        rng_seed_ = seed;
        rng_state_ = (seed != 0ULL) ? (seed ^ 0x517CC1B727220A95ULL) : 0xD1B54A32D192ED03ULL;
    }
    [[nodiscard]] uint64_t rng_seed() const noexcept { return rng_seed_; }
    [[nodiscard]] uint64_t rng_state() const noexcept { return rng_state_; }
    void restore_rng_state(uint64_t seed, uint64_t state) noexcept {
        rng_seed_ = seed;
        rng_state_ = state;
    }
    [[nodiscard]] uint32_t next_rng_u32() noexcept {
        uint64_t old = rng_state_;
        rng_state_ = old * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t xorshifted = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
        const uint32_t rot = static_cast<uint32_t>(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
    }

    // Behavior Tree asset registry
    [[nodiscard]] Result<uint64_t> register_behavior_tree(std::string_view uri,
                                                          BehaviorTreeAsset asset);
    [[nodiscard]] Result<uint64_t> load_behavior_tree(std::string_view uri,
                                                      const std::filesystem::path& resolved_path);
    [[nodiscard]] const BehaviorTreeAsset* get_behavior_tree(uint64_t asset_id) const noexcept;
    [[nodiscard]] bool has_behavior_tree(uint64_t asset_id) const noexcept;
    [[nodiscard]] size_t behavior_tree_count() const noexcept { return bt_assets_.size(); }

    // Agent lifecycle
    [[nodiscard]] Status bind_agent(ecs::Entity entity, uint64_t bt_asset_id);
    [[nodiscard]] Status bind_agent(ecs::Entity entity, const BehaviorTreeAsset& inline_asset);
    void unbind_agent(ecs::Entity entity) noexcept;
    void reclaim_orphaned_entities(const ecs::World& world) noexcept;

    void set_agent_crowd_handle(ecs::Entity entity, nav::CrowdAgentHandle handle) noexcept;
    void set_agent_controller(ecs::Entity entity, physics::CharacterController* controller) noexcept;
    void set_agent_facing(ecs::Entity entity, Vec3 forward) noexcept;

    [[nodiscard]] AiAgentRuntime* get_agent(ecs::Entity entity) noexcept;
    [[nodiscard]] const AiAgentRuntime* get_agent(ecs::Entity entity) const noexcept;
    [[nodiscard]] Blackboard* get_blackboard(ecs::Entity entity) noexcept;
    [[nodiscard]] const Blackboard* get_blackboard(ecs::Entity entity) const noexcept;
    [[nodiscard]] bool has_agent(ecs::Entity entity) const noexcept;

    // Optional explicit perceivable targets (in addition to auto-detected CharacterController entities)
    void register_target_entity(ecs::Entity entity, uint32_t team_id = 0u, float threat_multiplier = 1.0f);
    void unregister_target_entity(ecs::Entity entity) noexcept;

    // Perception & stimuli
    bool report_sound_stimulus(Vec3 position,
                               float loudness,
                               ecs::Entity source = ecs::Entity::null(),
                               std::string_view tag = {},
                               uint32_t team_id = 0u);

    [[nodiscard]] PerceptionSystem& perception() noexcept { return perception_; }
    [[nodiscard]] const PerceptionSystem& perception() const noexcept { return perception_; }

    // Extensible custom BT leaf registry (ready for Rank 25 Plugin SDK)
    [[nodiscard]] BtLeafRegistry& leaf_registry() noexcept { return leaf_registry_; }
    [[nodiscard]] const BtLeafRegistry& leaf_registry() const noexcept { return leaf_registry_; }
    bool register_leaf_node(std::string_view type_name, CustomLeafFn fn) {
        return leaf_registry_.register_leaf_node(type_name, std::move(fn));
    }

    // Integration callbacks (Audio EmitSound / Animation SetAnimParam)
    void set_emit_sound_callback(
        std::function<void(ecs::Entity, Vec3, float, std::string_view)> cb) noexcept {
        on_emit_sound_ = std::move(cb);
    }
    void set_anim_param_callback(
        std::function<void(ecs::Entity, std::string_view, animation::AnimGraphParamType, float, int32_t, bool)> cb) noexcept {
        on_set_anim_param_ = std::move(cb);
    }

    // Deterministic fixed-step update: perception -> blackboard sync -> behavior tree ticks -> nav/controller steering
    void update(ecs::World& world,
                physics::PhysicsWorld* physics,
                nav::CrowdManager* crowd,
                float fixed_dt);

    // Rank 19 .stsave capture & restore
    void capture_agent_save_state(ecs::Entity entity,
                                  scene::SaveAiAgentState& io_state,
                                  const Blackboard::EntityToPersistentFn& to_id = {}) const;
    [[nodiscard]] Status restore_agent_save_state(ecs::Entity entity,
                                                  const scene::SaveAiAgentState& state,
                                                  const Blackboard::PersistentToEntityFn& from_id = {});

    [[nodiscard]] AiSystemStats stats() const noexcept;
    [[nodiscard]] size_t agent_count() const noexcept { return agents_.size(); }
    [[nodiscard]] size_t alerted_agent_count() const noexcept;
    [[nodiscard]] uint64_t compute_state_hash(const ecs::World* world = nullptr) const noexcept;

private:
    struct RegisteredTarget {
        ecs::Entity entity = ecs::Entity::null();
        uint32_t team_id = 0u;
        float threat_multiplier = 1.0f;
    };

    void sync_tracked_bytes() noexcept;
    void release_tracked_bytes() noexcept;

    std::unordered_map<uint64_t, BehaviorTreeAsset> bt_assets_;
    std::map<uint64_t, AiAgentRuntime> agents_; // Ordered by entity.packed() for strict determinism!
    std::map<uint64_t, RegisteredTarget> extra_targets_;
    PerceptionSystem perception_;
    BtLeafRegistry leaf_registry_;
    std::function<void(ecs::Entity, Vec3, float, std::string_view)> on_emit_sound_;
    std::function<void(ecs::Entity, std::string_view, animation::AnimGraphParamType, float, int32_t, bool)> on_set_anim_param_;
    uint64_t total_ticks_ = 0u;
    uint64_t rng_seed_ = 0ULL;
    uint64_t rng_state_ = 0xD1B54A32D192ED03ULL;
    size_t tracked_bytes_ = 0u;
};

} // namespace stratum::ai
