#pragma once

#include "stratum/core/math.hpp"
#include "stratum/platform/input.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace stratum::runtime {

// Buffers variable-rate rendered-frame input edges for deterministic fixed-step gameplay:
// - Discrete `just_pressed`/`just_released` transitions survive 0-substep frames (e.g. 120/240 FPS)
//   and execute on at most one substep across multi-substep frames (e.g. 30 FPS).
// - Optional `buffer_window_sec > 0` retains unconsumed pressed edges across ticks until
//   consumed via `consume_pressed(action)` or expired.
// - Continuous held states (`is_pressed`, `axis`) remain active across all substeps, while
//   relative axes (`LookX`, `LookY`, `Zoom`) accumulate until consumed by a fixed substep.
class FixedStepInputBuffer {
public:
    static constexpr size_t kActionCount = platform::InputSystem::kActionCount;
    static constexpr size_t kAxisCount = platform::InputSystem::kAxisCount;
    static constexpr size_t kMouseButtonCount = platform::InputSystem::kMouseButtonCount;

    explicit FixedStepInputBuffer(float buffer_window_sec = 0.0f) noexcept;

    void set_buffer_window(float seconds) noexcept;
    [[nodiscard]] float buffer_window() const noexcept { return buffer_window_sec_; }

    void clear() noexcept;

    // Captures raw rendered-frame input state and latches discrete edges.
    void latch_frame(const platform::InputSystem& raw_input, float raw_dt) noexcept;

    // Prepares per-substep edge snapshots (and synthesized InputSystem for ScriptSystem).
    void begin_fixed_step(float fixed_dt) noexcept;

    // Directly replaces the active fixed-step input snapshot (used by deterministic ReplayPlayer),
    // deterministically ages/reloads buffered press TTLs using `fixed_dt`, and refreshes
    // the synthesized `fixed_step_input()` view.
    void override_fixed_step_input(
        const std::array<bool, kActionCount>& held_actions,
        const std::array<bool, kActionCount>& just_pressed,
        const std::array<bool, kActionCount>& just_released,
        const std::array<float, kAxisCount>& axes,
        Float2 mouse_pos,
        const std::array<bool, kMouseButtonCount>& held_mouse,
        const std::array<bool, kMouseButtonCount>& mouse_pressed,
        const std::array<bool, kMouseButtonCount>& mouse_released,
        float fixed_dt = 0.0f) noexcept;

    // Clears per-substep edge flags and consumed relative axes after a fixed substep completes.
    void end_fixed_step() noexcept;

    [[nodiscard]] bool is_pressed(platform::ActionId action) const noexcept;
    [[nodiscard]] bool just_pressed(platform::ActionId action) const noexcept;
    [[nodiscard]] bool just_released(platform::ActionId action) const noexcept;

    // Returns true if `action` has a pending press (either on this tick or within the
    // configured buffer window) and consumes it so subsequent checks return false.
    [[nodiscard]] bool consume_pressed(platform::ActionId action) noexcept;
    [[nodiscard]] bool has_buffered_press(platform::ActionId action) const noexcept;

    [[nodiscard]] float axis(platform::AxisId axis_id) const noexcept;
    [[nodiscard]] Float2 mouse_position() const noexcept { return mouse_pos_; }
    [[nodiscard]] bool is_mouse_button_pressed(uint8_t btn) const noexcept;
    [[nodiscard]] bool just_mouse_button_pressed(uint8_t btn) const noexcept;
    [[nodiscard]] bool just_mouse_button_released(uint8_t btn) const noexcept;

    // Fixed-step-aligned InputSystem view suitable for ScriptSystem::update().
    [[nodiscard]] const platform::InputSystem& fixed_step_input() const noexcept {
        return step_input_;
    }

private:
    void rebuild_step_input_system() noexcept;

    float buffer_window_sec_ = 0.0f;

    std::array<bool, kActionCount> held_actions_{};
    std::array<bool, kActionCount> pending_pressed_{};
    std::array<bool, kActionCount> pending_released_{};
    std::array<bool, kActionCount> step_just_pressed_{};
    std::array<bool, kActionCount> step_just_released_{};
    std::array<bool, kActionCount> buffered_press_active_{};
    std::array<float, kActionCount> buffered_press_ttl_{};

    std::array<float, kAxisCount> axes_{};

    Float2 mouse_pos_{0.0f, 0.0f};
    std::array<bool, kMouseButtonCount> held_mouse_{};
    std::array<bool, kMouseButtonCount> pending_mouse_pressed_{};
    std::array<bool, kMouseButtonCount> pending_mouse_released_{};
    std::array<bool, kMouseButtonCount> step_mouse_pressed_{};
    std::array<bool, kMouseButtonCount> step_mouse_released_{};

    platform::InputSystem step_input_{};
};

} // namespace stratum::runtime
