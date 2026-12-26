#include "stratum/runtime/input_buffer.hpp"

#include <algorithm>
#include <cmath>

namespace stratum::runtime {

FixedStepInputBuffer::FixedStepInputBuffer(float buffer_window_sec) noexcept {
    set_buffer_window(buffer_window_sec);
}

void FixedStepInputBuffer::set_buffer_window(float seconds) noexcept {
    if (!std::isfinite(seconds) || seconds < 0.0f) {
        buffer_window_sec_ = 0.0f;
        return;
    }
    buffer_window_sec_ = seconds;
}

void FixedStepInputBuffer::clear() noexcept {
    held_actions_.fill(false);
    pending_pressed_.fill(false);
    pending_released_.fill(false);
    step_just_pressed_.fill(false);
    step_just_released_.fill(false);
    buffered_press_active_.fill(false);
    buffered_press_ttl_.fill(0.0f);
    axes_.fill(0.0f);
    mouse_pos_ = Float2{0.0f, 0.0f};
    held_mouse_.fill(false);
    pending_mouse_pressed_.fill(false);
    pending_mouse_released_.fill(false);
    step_mouse_pressed_.fill(false);
    step_mouse_released_.fill(false);
    step_input_ = platform::InputSystem{};
}

void FixedStepInputBuffer::latch_frame(const platform::InputSystem& raw_input, float raw_dt) noexcept {
    const float safe_dt = (std::isfinite(raw_dt) && raw_dt > 0.0f) ? raw_dt : 0.0f;

    for (size_t i = 0; i < kActionCount; ++i) {
        const auto act = static_cast<platform::ActionId>(i);
        held_actions_[i] = raw_input.is_pressed(act);
        if (raw_input.just_pressed(act)) {
            pending_pressed_[i] = true;
            if (buffer_window_sec_ > 0.0f) {
                buffered_press_active_[i] = true;
                buffered_press_ttl_[i] = buffer_window_sec_;
            }
        }
        if (raw_input.just_released(act)) {
            pending_released_[i] = true;
        }
        // Only age coyote/input-buffer TTL if the edge was already seen by a fixed step;
        // never expire an edge before at least one fixed substep has had a chance to observe it.
        if (buffered_press_active_[i] && !pending_pressed_[i] && safe_dt > 0.0f) {
            buffered_press_ttl_[i] -= safe_dt;
            if (buffered_press_ttl_[i] <= 0.0f) {
                buffered_press_active_[i] = false;
                buffered_press_ttl_[i] = 0.0f;
            }
        }
    }

    // Absolute movement axes reflect current held state; relative look/zoom accumulate
    // across 0-substep frames until consumed by a fixed substep.
    axes_[static_cast<size_t>(platform::AxisId::MoveX)] = raw_input.axis(platform::AxisId::MoveX);
    axes_[static_cast<size_t>(platform::AxisId::MoveY)] = raw_input.axis(platform::AxisId::MoveY);
    axes_[static_cast<size_t>(platform::AxisId::LookX)] += raw_input.axis(platform::AxisId::LookX);
    axes_[static_cast<size_t>(platform::AxisId::LookY)] += raw_input.axis(platform::AxisId::LookY);
    axes_[static_cast<size_t>(platform::AxisId::Zoom)] += raw_input.axis(platform::AxisId::Zoom);

    mouse_pos_ = raw_input.mouse_position();
    for (uint8_t b = 0; b < kMouseButtonCount; ++b) {
        held_mouse_[b] = raw_input.is_mouse_button_pressed(b);
        if (raw_input.just_mouse_button_pressed(b)) {
            pending_mouse_pressed_[b] = true;
        }
        if (raw_input.just_mouse_button_released(b)) {
            pending_mouse_released_[b] = true;
        }
    }
}

void FixedStepInputBuffer::rebuild_step_input_system() noexcept {
    // Synthesize a fixed-step-aligned InputSystem view for ScriptSystem::update().
    // First populate previous states, call begin_frame() to latch prev_actions_, then
    // write current states so just_pressed()/just_released()/is_pressed() are exact.
    for (size_t i = 0; i < kActionCount; ++i) {
        const auto act = static_cast<platform::ActionId>(i);
        bool prev_state = held_actions_[i];
        if (step_just_pressed_[i]) {
            prev_state = false;
        } else if (step_just_released_[i]) {
            prev_state = true;
        }
        step_input_.inject_action(act, prev_state);
    }
    for (uint8_t b = 0; b < kMouseButtonCount; ++b) {
        bool prev_btn = held_mouse_[b];
        if (step_mouse_pressed_[b]) {
            prev_btn = false;
        } else if (step_mouse_released_[b]) {
            prev_btn = true;
        }
        step_input_.inject_mouse_button(b, prev_btn);
    }
    step_input_.begin_frame();

    for (size_t i = 0; i < kActionCount; ++i) {
        const auto act = static_cast<platform::ActionId>(i);
        bool curr_state = held_actions_[i];
        if (step_just_pressed_[i]) {
            curr_state = true;
        } else if (step_just_released_[i]) {
            curr_state = false;
        }
        step_input_.inject_action(act, curr_state);
    }
    for (size_t i = 0; i < kAxisCount; ++i) {
        step_input_.inject_axis(static_cast<platform::AxisId>(i), axes_[i]);
    }
    step_input_.inject_mouse_position(mouse_pos_.x, mouse_pos_.y);
    for (uint8_t b = 0; b < kMouseButtonCount; ++b) {
        bool curr_btn = held_mouse_[b];
        if (step_mouse_pressed_[b]) {
            curr_btn = true;
        } else if (step_mouse_released_[b]) {
            curr_btn = false;
        }
        step_input_.inject_mouse_button(b, curr_btn);
    }
}

void FixedStepInputBuffer::begin_fixed_step(float /*fixed_dt*/) noexcept {
    // Move pending edges into the current substep snapshot (clearing pending so subsequent
    // substeps in the same rendered frame never double-fire discrete events).
    for (size_t i = 0; i < kActionCount; ++i) {
        step_just_pressed_[i] = pending_pressed_[i];
        step_just_released_[i] = pending_released_[i];
        pending_pressed_[i] = false;
        pending_released_[i] = false;
    }

    for (uint8_t b = 0; b < kMouseButtonCount; ++b) {
        step_mouse_pressed_[b] = pending_mouse_pressed_[b];
        step_mouse_released_[b] = pending_mouse_released_[b];
        pending_mouse_pressed_[b] = false;
        pending_mouse_released_[b] = false;
    }

    rebuild_step_input_system();
}

void FixedStepInputBuffer::override_fixed_step_input(
    const std::array<bool, kActionCount>& held_actions,
    const std::array<bool, kActionCount>& just_pressed,
    const std::array<bool, kActionCount>& just_released,
    const std::array<float, kAxisCount>& axes,
    Float2 mouse_pos,
    const std::array<bool, kMouseButtonCount>& held_mouse,
    const std::array<bool, kMouseButtonCount>& mouse_pressed,
    const std::array<bool, kMouseButtonCount>& mouse_released,
    float fixed_dt) noexcept {
    held_actions_ = held_actions;
    step_just_pressed_ = just_pressed;
    step_just_released_ = just_released;
    pending_pressed_.fill(false);
    pending_released_.fill(false);

    const float safe_dt = (std::isfinite(fixed_dt) && fixed_dt > 0.0f) ? fixed_dt : 0.0f;
    for (size_t i = 0; i < kActionCount; ++i) {
        if (just_pressed[i]) {
            if (buffer_window_sec_ > 0.0f) {
                buffered_press_active_[i] = true;
                buffered_press_ttl_[i] = buffer_window_sec_;
            } else {
                buffered_press_active_[i] = false;
                buffered_press_ttl_[i] = 0.0f;
            }
        } else if (buffered_press_active_[i] && safe_dt > 0.0f) {
            buffered_press_ttl_[i] -= safe_dt;
            if (buffered_press_ttl_[i] <= 0.0f) {
                buffered_press_active_[i] = false;
                buffered_press_ttl_[i] = 0.0f;
            }
        }
    }

    axes_ = axes;
    mouse_pos_ = mouse_pos;
    held_mouse_ = held_mouse;
    step_mouse_pressed_ = mouse_pressed;
    step_mouse_released_ = mouse_released;
    pending_mouse_pressed_.fill(false);
    pending_mouse_released_.fill(false);
    rebuild_step_input_system();
}

void FixedStepInputBuffer::end_fixed_step() noexcept {
    step_just_pressed_.fill(false);
    step_just_released_.fill(false);
    step_mouse_pressed_.fill(false);
    step_mouse_released_.fill(false);
    axes_[static_cast<size_t>(platform::AxisId::LookX)] = 0.0f;
    axes_[static_cast<size_t>(platform::AxisId::LookY)] = 0.0f;
    axes_[static_cast<size_t>(platform::AxisId::Zoom)] = 0.0f;
}

bool FixedStepInputBuffer::is_pressed(platform::ActionId action) const noexcept {
    const size_t idx = static_cast<size_t>(action);
    return idx < kActionCount ? held_actions_[idx] : false;
}

bool FixedStepInputBuffer::just_pressed(platform::ActionId action) const noexcept {
    const size_t idx = static_cast<size_t>(action);
    return idx < kActionCount ? step_just_pressed_[idx] : false;
}

bool FixedStepInputBuffer::just_released(platform::ActionId action) const noexcept {
    const size_t idx = static_cast<size_t>(action);
    return idx < kActionCount ? step_just_released_[idx] : false;
}

bool FixedStepInputBuffer::consume_pressed(platform::ActionId action) noexcept {
    const size_t idx = static_cast<size_t>(action);
    if (idx >= kActionCount) {
        return false;
    }
    const bool hit = step_just_pressed_[idx] || buffered_press_active_[idx];
    step_just_pressed_[idx] = false;
    pending_pressed_[idx] = false;
    buffered_press_active_[idx] = false;
    buffered_press_ttl_[idx] = 0.0f;
    return hit;
}

bool FixedStepInputBuffer::has_buffered_press(platform::ActionId action) const noexcept {
    const size_t idx = static_cast<size_t>(action);
    if (idx >= kActionCount) {
        return false;
    }
    return step_just_pressed_[idx] || pending_pressed_[idx] || buffered_press_active_[idx];
}

float FixedStepInputBuffer::axis(platform::AxisId axis_id) const noexcept {
    const size_t idx = static_cast<size_t>(axis_id);
    return idx < kAxisCount ? axes_[idx] : 0.0f;
}

bool FixedStepInputBuffer::is_mouse_button_pressed(uint8_t btn) const noexcept {
    return btn < kMouseButtonCount ? held_mouse_[btn] : false;
}

bool FixedStepInputBuffer::just_mouse_button_pressed(uint8_t btn) const noexcept {
    return btn < kMouseButtonCount ? step_mouse_pressed_[btn] : false;
}

bool FixedStepInputBuffer::just_mouse_button_released(uint8_t btn) const noexcept {
    return btn < kMouseButtonCount ? step_mouse_released_[btn] : false;
}

} // namespace stratum::runtime
