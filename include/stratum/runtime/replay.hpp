#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/input_buffer.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace stratum::runtime {

inline constexpr char kReplayMagic[4] = {'S', 'T', 'R', 'P'};
inline constexpr uint32_t kReplayFormatVersion = 1u;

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

struct ReplayVerifyResult {
    bool matched = true;
    uint32_t checkpoints_checked = 0;
    uint64_t first_diverging_tick = 0;
    uint64_t expected_hash = 0;
    uint64_t actual_hash = 0;
};

// Deterministic 64-bit FNV-1a hashes for scenes and simulation states.
[[nodiscard]] uint64_t compute_bytes_hash(std::span<const uint8_t> bytes) noexcept;
[[nodiscard]] uint64_t compute_text_hash(std::string_view text) noexcept;

// Computes a deterministic bit-exact 64-bit hash over ECS transforms/rigid bodies
// (canonicalized and sorted by NameComponent / entity order) combined with
// PhysicsWorld body poses, velocities, and sleep states.
[[nodiscard]] uint64_t compute_simulation_state_hash(
    const ecs::World& world,
    const physics::PhysicsWorld& physics) noexcept;

// Captures the active fixed-step snapshot from `FixedStepInputBuffer`.
[[nodiscard]] ReplayTickInput capture_tick_input(
    uint64_t tick,
    const FixedStepInputBuffer& input_buffer) noexcept;

// Applies a recorded `ReplayTickInput` onto `FixedStepInputBuffer`, aging any
// buffered coyote-window presses deterministically by `fixed_dt`.
void apply_tick_input(const ReplayTickInput& input,
                      FixedStepInputBuffer& input_buffer,
                      float fixed_dt = 0.0f) noexcept;

// Binary `.streplay` serialization (atomic write + strict format validation on load).
[[nodiscard]] Status save_replay(const std::filesystem::path& path, const ReplayData& data);
[[nodiscard]] Result<ReplayData> load_replay(const std::filesystem::path& path);

class ReplayRecorder {
public:
    void begin(uint64_t seed,
               double fixed_dt,
               uint64_t scene_hash,
               uint32_t checkpoint_interval = 1u);

    void record_tick_input(uint64_t tick, const FixedStepInputBuffer& input_buffer);
    void record_tick_input(const ReplayTickInput& input);

    void record_checkpoint_if_due(uint64_t tick,
                                  const ecs::World& world,
                                  const physics::PhysicsWorld& physics);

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
    [[nodiscard]] bool is_finished() const noexcept {
        return !loaded_ || tick_cursor_ >= data_.ticks.size();
    }
    [[nodiscard]] const ReplayData& data() const noexcept { return data_; }

    // Injects the recorded input matching `tick` into `input_buffer`.
    // Returns true if a recorded input existed for `tick`.
    [[nodiscard]] bool apply_tick_input(uint64_t tick, FixedStepInputBuffer& input_buffer) noexcept;

    // Verifies the simulation state hash against the recorded checkpoint for `tick` if one exists.
    // Returns false only if a checkpoint existed at `tick` and its hash mismatched.
    [[nodiscard]] bool verify_checkpoint_if_present(uint64_t tick,
                                                    const ecs::World& world,
                                                    const physics::PhysicsWorld& physics) noexcept;

    [[nodiscard]] const ReplayVerifyResult& verify_result() const noexcept { return verify_; }

private:
    ReplayData data_{};
    size_t tick_cursor_ = 0;
    size_t checkpoint_cursor_ = 0;
    ReplayVerifyResult verify_{};
    bool loaded_ = false;
};

} // namespace stratum::runtime
