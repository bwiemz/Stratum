#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/input_buffer.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::particles {
class ParticleSystemCpu;
}
namespace stratum::ai {
class AiSystem;
}
namespace stratum::scripting {
class ScriptSystem;
}
namespace stratum::nav {
class CrowdManager;
}
namespace stratum::audio {
class AudioSystem;
}
namespace stratum::ui {
class UiContext;
}
namespace stratum::plugin {
class PluginManager;
}
namespace stratum::world {
class DestructionSystem;
class EnvironmentInteractionSystem;
}

namespace stratum::runtime {

class SequencePlayer;
class WorldStreamer;

inline constexpr char kReplayMagic[4] = {'S', 'T', 'R', 'P'};
inline constexpr uint32_t kMinReplayFormatVersion = 1u;
inline constexpr uint32_t kReplayFormatVersion = 2u;

// Explicit deterministic per-step drive applied inside the fixed-step simulation loop
// (used identically by MCP runtime.step, Editor Play, Standalone, and replay v2).
struct SimulationEntityDrive {
    std::string entity;
    bool has_move_vel = false;
    Float3 move_vel{0.0f, 0.0f, 0.0f};
    bool has_force = false;
    Float3 force{0.0f, 0.0f, 0.0f};
    bool has_impulse = false;
    Float3 impulse{0.0f, 0.0f, 0.0f};

    bool operator==(const SimulationEntityDrive&) const = default;
};

struct ReplayHeader {
    char magic[4] = {'S', 'T', 'R', 'P'};
    uint32_t version = kReplayFormatVersion;
    uint64_t seed = 0;
    double fixed_dt = SimulationClock::kDefaultFixedDt;
    uint64_t scene_hash = 0;
    uint32_t tick_count = 0;
    uint32_t checkpoint_interval = 1u;
    uint32_t checkpoint_count = 0;
};

struct ReplayTickInput {
    uint64_t tick = 0;
    uint32_t action_bits = 0;
    uint32_t pressed_bits = 0;
    uint32_t released_bits = 0;
    std::array<float, platform::InputSystem::kAxisCount> axes{};
    Float2 mouse_pos{0.0f, 0.0f};
    uint8_t mouse_buttons = 0;
    uint8_t mouse_pressed = 0;
    uint8_t mouse_released = 0;

    // Replay v2 extensions (raw scancodes, modifiers, text input, and explicit entity drives)
    std::vector<uint16_t> keys_held;
    std::vector<uint16_t> keys_pressed;
    std::vector<uint16_t> keys_released;
    uint8_t key_mods = platform::KeyMod_None;
    std::string text_input;
    std::vector<SimulationEntityDrive> entity_drives;
};

struct ReplayCheckpoint {
    uint64_t tick = 0;
    uint64_t state_hash = 0;
};

struct ReplayData {
    ReplayHeader header{};
    std::vector<ReplayTickInput> ticks;
    std::vector<ReplayCheckpoint> checkpoints;
};

// Strict replay verification telemetry.
// `verified` defaults to false and ONLY becomes true when `ReplayPlayer::finalize_verification()`
// confirms header match, 100% checkpoints verified, 0 missing checkpoints, 0 hash mismatches,
// and complete tick playback.
struct ReplayVerifyResult {
    bool verified = false;
    bool matched = true;
    uint32_t expected_checkpoints = 0u;
    uint32_t checkpoints_checked = 0u;
    uint32_t missing_checkpoints = 0u;
    uint64_t first_missing_tick = 0ULL;
    uint64_t ticks_replayed = 0ULL;
    uint64_t expected_total_ticks = 0ULL;
    bool header_validated = false;
    bool scene_hash_matched = false;
    bool fixed_dt_matched = false;
    bool seed_matched = false;
    bool completed_all_ticks = false;
    uint64_t first_diverging_tick = 0ULL;
    uint64_t expected_hash = 0ULL;
    uint64_t actual_hash = 0ULL;
    std::string mismatch_reason;
};

// Comprehensive deterministic simulation state hashing context covering all mutable
// simulation subsystems while preserving pure-CPU compatibility for `stratum_runtime_cpu`.
struct SimulationStateHashContext {
    const ecs::World* world = nullptr;
    const physics::PhysicsWorld* physics = nullptr;
    const particles::ParticleSystemCpu* particles = nullptr;
    const ai::AiSystem* ai = nullptr;
    const scripting::ScriptSystem* scripts = nullptr;
    const SequencePlayer* sequence_player = nullptr;
    const nav::CrowdManager* crowd = nullptr;
    const audio::AudioSystem* audio = nullptr;
    const ui::UiContext* ui = nullptr;
    const WorldStreamer* world_streamer = nullptr;
    const SimulationClock* clock = nullptr;
    const FixedStepInputBuffer* input_buffer = nullptr;
    const plugin::PluginManager* plugins = nullptr;
    const std::unordered_map<std::string, float>* controller_vy = nullptr;
    std::optional<uint64_t> prefab_spawn_seq;
    const WorldOriginState* world_origin = nullptr;
    const world::DestructionSystem* destruction = nullptr;
    const world::EnvironmentInteractionSystem* env_interaction = nullptr;

    // Optional animation state hash provider (accepts AnimationSystem in full runtime builds
    // or AnimGraphInstance / AnimationStateMachine in CPU-only builds without pulling
    // Vulkan/Renderer headers into stratum_runtime_cpu).
    const void* anim = nullptr;
    uint64_t (*anim_hash_fn)(const void*, const ecs::World*) noexcept = nullptr;

    template <typename AnimT>
    void set_anim(const AnimT* anim_sys) noexcept {
        anim = anim_sys;
        if (anim_sys != nullptr) {
            anim_hash_fn = [](const void* ptr, const ecs::World* w) noexcept -> uint64_t {
                if constexpr (requires(const AnimT* p, const ecs::World* w_ptr) { p->compute_state_hash(w_ptr); }) {
                    return static_cast<const AnimT*>(ptr)->compute_state_hash(w);
                } else {
                    (void)w;
                    return static_cast<const AnimT*>(ptr)->compute_state_hash();
                }
            };
        } else {
            anim_hash_fn = nullptr;
        }
    }
};

// Deterministic 64-bit FNV-1a hashes for scenes and simulation states.
[[nodiscard]] uint64_t compute_bytes_hash(std::span<const uint8_t> bytes) noexcept;
[[nodiscard]] uint64_t compute_text_hash(std::string_view text) noexcept;

// Computes a deterministic bit-exact 64-bit hash over ECS transforms/rigid bodies/character
// controllers/cloth/hair combined with PhysicsWorld body poses, velocities, and sleep states.
[[nodiscard]] uint64_t compute_simulation_state_hash(
    const ecs::World& world,
    const physics::PhysicsWorld& physics) noexcept;

// Comprehensive canonical simulation state hash covering ECS, Physics, Cloth/Hair, Particles,
// AI, Scripts (VM + Blueprint variables/timers/DoOnce/Gate + native modules), Animation,
// SequencePlayer, and CrowdManager. Matches the 2-arg overload identically when only `world`
// and `physics` are populated.
[[nodiscard]] uint64_t compute_simulation_state_hash(
    const SimulationStateHashContext& ctx) noexcept;

// Captures the active fixed-step snapshot from `FixedStepInputBuffer` and optional entity drives.
[[nodiscard]] ReplayTickInput capture_tick_input(
    uint64_t tick,
    const FixedStepInputBuffer& input_buffer,
    std::span<const SimulationEntityDrive> entity_drives = {});

// Applies a recorded `ReplayTickInput` onto `FixedStepInputBuffer`, aging any
// buffered coyote-window presses deterministically by `fixed_dt`, and populates `out_drives`.
void apply_tick_input(const ReplayTickInput& input,
                      FixedStepInputBuffer& input_buffer,
                      float fixed_dt = 0.0f,
                      std::vector<SimulationEntityDrive>* out_drives = nullptr);

// Binary `.streplay` serialization (atomic write + strict format validation on load).
[[nodiscard]] Result<std::vector<uint8_t>> serialize_replay_bytes(const ReplayData& data);
[[nodiscard]] Status save_replay(const std::filesystem::path& path, const ReplayData& data);
[[nodiscard]] Result<ReplayData> load_replay(const std::filesystem::path& path);

class ReplayRecorder {
public:
    void begin(uint64_t seed,
               double fixed_dt,
               uint64_t scene_hash,
               uint32_t checkpoint_interval = 1u);

    void record_tick_input(uint64_t tick,
                           const FixedStepInputBuffer& input_buffer,
                           std::span<const SimulationEntityDrive> entity_drives = {});
    void record_tick_input(const ReplayTickInput& input);

    void record_checkpoint_if_due(uint64_t tick,
                                  const ecs::World& world,
                                  const physics::PhysicsWorld& physics);
    void record_checkpoint_if_due(uint64_t tick,
                                  const SimulationStateHashContext& ctx);

    void finish() noexcept;
    void clear() noexcept;

    [[nodiscard]] bool is_recording() const noexcept { return recording_; }
    [[nodiscard]] const ReplayData& data() const noexcept { return data_; }
    [[nodiscard]] Status save(const std::filesystem::path& path) const;

private:
    ReplayData data_{};
    bool recording_ = false;
};

class ReplayPlayer {
public:
    [[nodiscard]] Status load(const std::filesystem::path& path);
    void set_replay(ReplayData data);
    void reset() noexcept;
    void clear() noexcept;

    [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }
    [[nodiscard]] bool is_resumed() const noexcept { return resumed_; }
    [[nodiscard]] bool is_finished() const noexcept {
        return !loaded_ ||
               (tick_cursor_ >= data_.ticks.size() &&
                checkpoint_cursor_ >= data_.checkpoints.size());
    }
    [[nodiscard]] const ReplayData& data() const noexcept { return data_; }

    // Validates that the loaded replay header matches the active runtime session's
    // `scene_hash`, `fixed_dt`, and `seed`. Must succeed before `finalize_verification()` can pass.
    [[nodiscard]] Status validate_header(uint64_t scene_hash,
                                         double fixed_dt,
                                         uint64_t seed,
                                         double fixed_dt_epsilon = 1e-9);

    // Explicit verified seek for resuming playback from a restored mid-session save-game tick.
    // Verifies that the recorded checkpoint at `resumed_tick` matches `current_state_hash`,
    // then configures expected remaining ticks/checkpoints for the resumed suffix.
    [[nodiscard]] Status seek_for_resumed_session(uint64_t resumed_tick,
                                                  uint64_t current_state_hash);

    // Injects the recorded input matching `tick` into `input_buffer` (and optional `out_drives`).
    // Returns true if a recorded input existed for `tick`. On missing tick, clears `input_buffer`
    // and `out_drives` and records a verification mismatch so callers fail fast with no stale input.
    [[nodiscard]] bool apply_tick_input(
        uint64_t tick,
        FixedStepInputBuffer& input_buffer,
        std::vector<SimulationEntityDrive>* out_drives = nullptr) noexcept;

    // Verifies the simulation state hash against the recorded checkpoint for `tick` if one exists.
    // Fails immediately (returns false and records `missing_checkpoints`) if ANY recorded
    // checkpoint with `cp.tick < tick` was skipped (zero silent skip-ahead!) or if the hash diverges.
    [[nodiscard]] bool verify_checkpoint_if_present(uint64_t tick,
                                                    const ecs::World& world,
                                                    const physics::PhysicsWorld& physics) noexcept;
    [[nodiscard]] bool verify_checkpoint_if_present(uint64_t tick,
                                                    const SimulationStateHashContext& ctx) noexcept;

    // Finalizes strict end-to-end replay verification.
    // Returns `ErrorCode::ValidationError` with exact diagnostics if header validation failed or
    // was skipped, checkpoints are empty (unless `allow_empty_checkpoints == true`), any checkpoint
    // was missed or diverged, or playback did not complete all recorded ticks.
    // Sets `verify_result().verified = true` ONLY when every single invariant succeeds.
    [[nodiscard]] Status finalize_verification(bool allow_empty_checkpoints = false);

    [[nodiscard]] const ReplayVerifyResult& verify_result() const noexcept { return verify_; }

private:
    ReplayData data_{};
    size_t tick_cursor_ = 0;
    size_t checkpoint_cursor_ = 0;
    uint32_t skipped_checkpoints_ = 0u;
    ReplayVerifyResult verify_{};
    bool loaded_ = false;
    bool resumed_ = false;
};

} // namespace stratum::runtime
