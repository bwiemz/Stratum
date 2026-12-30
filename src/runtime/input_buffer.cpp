#include "stratum/runtime/input_buffer.hpp"

#include <algorithm>
#include <bit>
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
    held_keys_.fill(false);
    pending_key_pressed_.fill(false);
    pending_key_released_.fill(false);
    step_key_pressed_.fill(false);
    step_key_released_.fill(false);
    key_mods_ = platform::KeyMod_None;
    ttl_aged_this_step_ = false;
    pending_text_input_.clear();
    step_text_input_.clear();
    pending_touches_.fill(platform::TouchPoint{});
    step_touches_.fill(platform::TouchPoint{});
    pending_gamepads_.fill(platform::GamepadState{});
    step_gamepads_.fill(platform::GamepadState{});
    in_background_ = false;
    pending_low_memory_ = false;
    step_low_memory_ = false;
    pending_lifecycle_events_.clear();
    step_lifecycle_events_.clear();
    step_input_.clear_all();
}

void FixedStepInputBuffer::latch_frame(const platform::InputSystem& raw_input, float /*raw_dt*/) noexcept {
    // Latch discrete edges & continuous states from the rendered frame.
    // Coyote buffer TTL (`buffered_press_ttl_`) is NEVER aged by variable `raw_dt` here;
    // it ages strictly inside `begin_fixed_step(fixed_dt)` so 30/60/120/240 FPS and
    // replay playback behave bit-identically.
    for (size_t i = 0; i < kActionCount; ++i) {
        const auto act = static_cast<platform::ActionId>(i);
        held_actions_[i] = raw_input.is_pressed(act);
        if (raw_input.just_pressed(act)) {
            pending_pressed_[i] = true;
        }
        if (raw_input.just_released(act)) {
            pending_released_[i] = true;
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

    for (size_t sc = 0; sc < kMaxScancodes; ++sc) {
        const int key = static_cast<int>(sc);
        held_keys_[sc] = raw_input.is_key_pressed(key);
        if (raw_input.just_key_pressed(key)) {
            pending_key_pressed_[sc] = true;
        }
        if (raw_input.just_key_released(key)) {
            pending_key_released_[sc] = true;
        }
    }
    key_mods_ = raw_input.key_mods();
    if (!raw_input.text_input().empty()) {
        try {
            pending_text_input_.append(raw_input.text_input());
        } catch (...) {
        }
    }

    // Latch multi-touch points (accumulating per-frame deltas and preserving press/release edges across 0-substep frames)
    const auto raw_touches = raw_input.touch_points();
    for (size_t i = 0; i < kMaxTouchPoints && i < raw_touches.size(); ++i) {
        const platform::TouchPoint& rt = raw_touches[i];
        platform::TouchPoint& pt = pending_touches_[i];
        if (!rt.active && !rt.just_released) {
            if (!pt.just_pressed && !pt.just_released) {
                pt = platform::TouchPoint{};
            }
            continue;
        }
        const bool same_finger = (pt.finger_id == rt.finger_id && (pt.active || pt.just_pressed || pt.just_released));
        pt.finger_id = rt.finger_id;
        pt.position = rt.position;
        pt.delta = same_finger ? Float2{pt.delta.x + rt.delta.x, pt.delta.y + rt.delta.y} : rt.delta;
        pt.pressure = rt.pressure;
        pt.active = rt.active;
        pt.just_pressed = (same_finger && pt.just_pressed) || rt.just_pressed;
        pt.just_released = (same_finger && pt.just_released) || rt.just_released;
    }

    // Latch gamepads (preserving discrete edges across 0-substep frames)
    for (uint32_t s = 0u; s < kMaxGamepads; ++s) {
        const platform::GamepadState& rg = raw_input.gamepad(s);
        platform::GamepadState& pg = pending_gamepads_[s];
        pg.instance_id = rg.instance_id;
        pg.connected = rg.connected;
        pg.deadzone = rg.deadzone;
        pg.axes = rg.axes;
        for (size_t b = 0; b < platform::GamepadState::kButtonCount; ++b) {
            const auto gb = static_cast<platform::GamepadButton>(b);
            pg.curr_buttons[b] = rg.is_pressed(gb);
            if (rg.just_pressed(gb)) pg.step_just_pressed[b] = true;
            if (rg.just_released(gb)) pg.step_just_released[b] = true;
        }
    }

    // Latch mobile lifecycle events
    in_background_ = raw_input.is_in_background();
    if (raw_input.received_low_memory()) {
        pending_low_memory_ = true;
    }
    for (platform::AppLifecycleEvent ev : raw_input.lifecycle_events()) {
        try {
            if (pending_lifecycle_events_.size() < 16u) {
                pending_lifecycle_events_.push_back(ev);
            }
        } catch (...) {
        }
    }
}

void FixedStepInputBuffer::rebuild_step_input_system() noexcept {
    // Synthesize a fixed-step-aligned InputSystem view using explicit per-step edge overrides
    // so simultaneous just_pressed + just_released within the same fixed tick preserves BOTH
    // edges AND reports the true held state without dropping just_released.
    step_input_.clear_all();

    for (size_t i = 0; i < kActionCount; ++i) {
        const auto act = static_cast<platform::ActionId>(i);
        step_input_.inject_action_step_state(
            act, held_actions_[i], step_just_pressed_[i], step_just_released_[i]);
    }
    for (size_t i = 0; i < kAxisCount; ++i) {
        step_input_.inject_axis(static_cast<platform::AxisId>(i), axes_[i]);
    }
    step_input_.inject_mouse_position(mouse_pos_.x, mouse_pos_.y);
    for (uint8_t b = 0; b < kMouseButtonCount; ++b) {
        step_input_.inject_mouse_button_step_state(
            b, held_mouse_[b], step_mouse_pressed_[b], step_mouse_released_[b]);
    }
    for (size_t sc = 0; sc < kMaxScancodes; ++sc) {
        if (held_keys_[sc] || step_key_pressed_[sc] || step_key_released_[sc]) {
            step_input_.inject_key_step_state(
                static_cast<int>(sc), held_keys_[sc], step_key_pressed_[sc], step_key_released_[sc]);
        }
    }
    step_input_.inject_key_mods(key_mods_);
    if (!step_text_input_.empty()) {
        try {
            step_input_.inject_text_input(step_text_input_);
        } catch (...) {
        }
    }
    for (const platform::TouchPoint& tp : step_touches_) {
        if (tp.active || tp.just_released) {
            step_input_.inject_touch_point(tp);
        }
    }
    for (uint32_t s = 0u; s < kMaxGamepads; ++s) {
        const platform::GamepadState& sg = step_gamepads_[s];
        if (!sg.connected) continue;
        step_input_.inject_gamepad_connected(s, sg.instance_id, true);
        step_input_.inject_gamepad_deadzone(s, sg.deadzone);
        for (size_t b = 0; b < platform::GamepadState::kButtonCount; ++b) {
            step_input_.inject_gamepad_button_step_state(
                s, static_cast<platform::GamepadButton>(b),
                sg.curr_buttons[b], sg.step_just_pressed[b], sg.step_just_released[b]);
        }
        for (size_t a = 0; a < platform::GamepadState::kAxisCount; ++a) {
            step_input_.inject_gamepad_axis(s, static_cast<platform::GamepadAxis>(a), sg.axes[a]);
        }
    }
    if (in_background_) {
        step_input_.inject_lifecycle_event(platform::AppLifecycleEvent::Background);
    }
    for (platform::AppLifecycleEvent ev : step_lifecycle_events_) {
        step_input_.inject_lifecycle_event(ev);
    }
}

void FixedStepInputBuffer::begin_fixed_step(float fixed_dt) noexcept {
    // Move pending edges into the current substep snapshot (clearing pending so subsequent
    // substeps in the same rendered frame never double-fire discrete events) and age coyote
    // buffer TTLs strictly once per fixed tick by `fixed_dt`.
    const float safe_dt = (std::isfinite(fixed_dt) && fixed_dt > 0.0f) ? fixed_dt : 0.0f;
    const bool age_now = !ttl_aged_this_step_ && safe_dt > 0.0f;
    for (size_t i = 0; i < kActionCount; ++i) {
        step_just_pressed_[i] = pending_pressed_[i];
        step_just_released_[i] = pending_released_[i];
        pending_pressed_[i] = false;
        pending_released_[i] = false;

        if (step_just_pressed_[i]) {
            if (buffer_window_sec_ > 0.0f) {
                buffered_press_active_[i] = true;
                buffered_press_ttl_[i] = buffer_window_sec_;
            } else {
                buffered_press_active_[i] = false;
                buffered_press_ttl_[i] = 0.0f;
            }
        } else if (buffered_press_active_[i] && age_now) {
            buffered_press_ttl_[i] -= safe_dt;
            if (buffered_press_ttl_[i] <= 0.0f) {
                buffered_press_active_[i] = false;
                buffered_press_ttl_[i] = 0.0f;
            }
        }
    }
    if (safe_dt > 0.0f) {
        ttl_aged_this_step_ = true;
    }

    for (uint8_t b = 0; b < kMouseButtonCount; ++b) {
        step_mouse_pressed_[b] = pending_mouse_pressed_[b];
        step_mouse_released_[b] = pending_mouse_released_[b];
        pending_mouse_pressed_[b] = false;
        pending_mouse_released_[b] = false;
    }

    for (size_t sc = 0; sc < kMaxScancodes; ++sc) {
        step_key_pressed_[sc] = pending_key_pressed_[sc];
        step_key_released_[sc] = pending_key_released_[sc];
        pending_key_pressed_[sc] = false;
        pending_key_released_[sc] = false;
    }

    step_text_input_ = std::move(pending_text_input_);
    pending_text_input_.clear();

    step_touches_ = pending_touches_;
    for (platform::TouchPoint& pt : pending_touches_) {
        if (!pt.active && pt.just_released) {
            pt = platform::TouchPoint{};
        } else {
            pt.just_pressed = false;
            pt.just_released = false;
            pt.delta = Float2{0.0f, 0.0f};
        }
    }

    for (uint32_t s = 0u; s < kMaxGamepads; ++s) {
        platform::GamepadState& sg = step_gamepads_[s];
        platform::GamepadState& pg = pending_gamepads_[s];
        sg.instance_id = pg.instance_id;
        sg.connected = pg.connected;
        sg.deadzone = pg.deadzone;
        sg.axes = pg.axes;
        sg.curr_buttons = pg.curr_buttons;
        sg.step_edge_override.fill(true);
        sg.step_just_pressed = pg.step_just_pressed;
        sg.step_just_released = pg.step_just_released;
        pg.step_just_pressed.fill(false);
        pg.step_just_released.fill(false);
    }

    step_low_memory_ = pending_low_memory_;
    pending_low_memory_ = false;
    step_lifecycle_events_ = std::move(pending_lifecycle_events_);
    pending_lifecycle_events_.clear();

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
    float fixed_dt,
    std::span<const uint16_t> keys_held,
    std::span<const uint16_t> keys_pressed,
    std::span<const uint16_t> keys_released,
    uint8_t key_mods,
    std::string_view text_input) noexcept {
    held_actions_ = held_actions;
    step_just_pressed_ = just_pressed;
    step_just_released_ = just_released;
    pending_pressed_.fill(false);
    pending_released_.fill(false);

    const float safe_dt = (std::isfinite(fixed_dt) && fixed_dt > 0.0f) ? fixed_dt : 0.0f;
    const bool age_now = !ttl_aged_this_step_ && safe_dt > 0.0f;
    for (size_t i = 0; i < kActionCount; ++i) {
        if (just_pressed[i]) {
            if (buffer_window_sec_ > 0.0f) {
                buffered_press_active_[i] = true;
                buffered_press_ttl_[i] = buffer_window_sec_;
            } else {
                buffered_press_active_[i] = false;
                buffered_press_ttl_[i] = 0.0f;
            }
        } else if (buffered_press_active_[i] && age_now) {
            buffered_press_ttl_[i] -= safe_dt;
            if (buffered_press_ttl_[i] <= 0.0f) {
                buffered_press_active_[i] = false;
                buffered_press_ttl_[i] = 0.0f;
            }
        }
    }
    if (safe_dt > 0.0f) {
        ttl_aged_this_step_ = true;
    }

    axes_ = axes;
    mouse_pos_ = mouse_pos;
    held_mouse_ = held_mouse;
    step_mouse_pressed_ = mouse_pressed;
    step_mouse_released_ = mouse_released;
    pending_mouse_pressed_.fill(false);
    pending_mouse_released_.fill(false);

    held_keys_.fill(false);
    step_key_pressed_.fill(false);
    step_key_released_.fill(false);
    pending_key_pressed_.fill(false);
    pending_key_released_.fill(false);
    for (uint16_t sc : keys_held) {
        if (sc < kMaxScancodes) held_keys_[sc] = true;
    }
    for (uint16_t sc : keys_pressed) {
        if (sc < kMaxScancodes) step_key_pressed_[sc] = true;
    }
    for (uint16_t sc : keys_released) {
        if (sc < kMaxScancodes) step_key_released_[sc] = true;
    }
    key_mods_ = key_mods;
    pending_text_input_.clear();
    try {
        step_text_input_.assign(text_input.data(), text_input.size());
    } catch (...) {
        step_text_input_.clear();
    }

    rebuild_step_input_system();
}

void FixedStepInputBuffer::end_fixed_step() noexcept {
    step_just_pressed_.fill(false);
    step_just_released_.fill(false);
    step_mouse_pressed_.fill(false);
    step_mouse_released_.fill(false);
    step_key_pressed_.fill(false);
    step_key_released_.fill(false);
    step_text_input_.clear();
    for (platform::TouchPoint& tp : step_touches_) {
        if (!tp.active && tp.just_released) {
            tp = platform::TouchPoint{};
        } else {
            tp.just_pressed = false;
            tp.just_released = false;
            tp.delta = Float2{0.0f, 0.0f};
        }
    }
    for (platform::GamepadState& sg : step_gamepads_) {
        sg.step_just_pressed.fill(false);
        sg.step_just_released.fill(false);
    }
    step_low_memory_ = false;
    step_lifecycle_events_.clear();
    ttl_aged_this_step_ = false;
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

bool FixedStepInputBuffer::is_key_pressed(int scancode) const noexcept {
    if (scancode < 0 || static_cast<size_t>(scancode) >= kMaxScancodes) {
        return false;
    }
    return held_keys_[static_cast<size_t>(scancode)];
}

bool FixedStepInputBuffer::just_key_pressed(int scancode) const noexcept {
    if (scancode < 0 || static_cast<size_t>(scancode) >= kMaxScancodes) {
        return false;
    }
    return step_key_pressed_[static_cast<size_t>(scancode)];
}

bool FixedStepInputBuffer::just_key_released(int scancode) const noexcept {
    if (scancode < 0 || static_cast<size_t>(scancode) >= kMaxScancodes) {
        return false;
    }
    return step_key_released_[static_cast<size_t>(scancode)];
}

uint32_t FixedStepInputBuffer::active_touch_count() const noexcept {
    uint32_t cnt = 0u;
    for (const platform::TouchPoint& tp : step_touches_) {
        if (tp.active) ++cnt;
    }
    return cnt;
}

const platform::TouchPoint* FixedStepInputBuffer::find_touch(uint64_t finger_id) const noexcept {
    for (const platform::TouchPoint& tp : step_touches_) {
        if ((tp.active || tp.just_released) && tp.finger_id == finger_id) {
            return &tp;
        }
    }
    return nullptr;
}

uint32_t FixedStepInputBuffer::connected_gamepad_count() const noexcept {
    uint32_t cnt = 0u;
    for (const platform::GamepadState& gp : step_gamepads_) {
        if (gp.connected) ++cnt;
    }
    return cnt;
}

const platform::GamepadState& FixedStepInputBuffer::gamepad(uint32_t slot) const noexcept {
    static const platform::GamepadState kEmpty{};
    return (slot < kMaxGamepads) ? step_gamepads_[slot] : kEmpty;
}

bool FixedStepInputBuffer::is_gamepad_button_pressed(platform::GamepadButton btn, uint32_t slot) const noexcept {
    return (slot < kMaxGamepads) && step_gamepads_[slot].is_pressed(btn);
}

bool FixedStepInputBuffer::just_gamepad_button_pressed(platform::GamepadButton btn, uint32_t slot) const noexcept {
    return (slot < kMaxGamepads) && step_gamepads_[slot].just_pressed(btn);
}

bool FixedStepInputBuffer::just_gamepad_button_released(platform::GamepadButton btn, uint32_t slot) const noexcept {
    return (slot < kMaxGamepads) && step_gamepads_[slot].just_released(btn);
}

float FixedStepInputBuffer::gamepad_axis(platform::GamepadAxis ax, uint32_t slot) const noexcept {
    return (slot < kMaxGamepads) ? step_gamepads_[slot].axis(ax) : 0.0f;
}

FixedStepInputBuffer::StateSnapshot FixedStepInputBuffer::capture_snapshot() const {
    StateSnapshot snap{};
    snap.buffer_window_sec = buffer_window_sec_;
    snap.held_actions = held_actions_;
    snap.pending_pressed = pending_pressed_;
    snap.pending_released = pending_released_;
    snap.step_just_pressed = step_just_pressed_;
    snap.step_just_released = step_just_released_;
    snap.buffered_press_active = buffered_press_active_;
    snap.buffered_press_ttl = buffered_press_ttl_;
    snap.axes = axes_;
    snap.mouse_pos = mouse_pos_;
    snap.held_mouse = held_mouse_;
    snap.pending_mouse_pressed = pending_mouse_pressed_;
    snap.pending_mouse_released = pending_mouse_released_;
    snap.step_mouse_pressed = step_mouse_pressed_;
    snap.step_mouse_released = step_mouse_released_;
    for (size_t sc = 0; sc < kMaxScancodes; ++sc) {
        if (held_keys_[sc]) snap.held_keys.push_back(static_cast<uint16_t>(sc));
        if (pending_key_pressed_[sc]) snap.pending_key_pressed.push_back(static_cast<uint16_t>(sc));
        if (pending_key_released_[sc]) snap.pending_key_released.push_back(static_cast<uint16_t>(sc));
        if (step_key_pressed_[sc]) snap.step_key_pressed.push_back(static_cast<uint16_t>(sc));
        if (step_key_released_[sc]) snap.step_key_released.push_back(static_cast<uint16_t>(sc));
    }
    snap.key_mods = key_mods_;
    snap.pending_text_input = pending_text_input_;
    snap.step_text_input = step_text_input_;
    snap.touches = step_touches_;
    snap.gamepads = step_gamepads_;
    snap.in_background = in_background_;
    snap.pending_low_memory = pending_low_memory_;
    snap.step_low_memory = step_low_memory_;
    snap.pending_lifecycle_events = pending_lifecycle_events_;
    snap.step_lifecycle_events = step_lifecycle_events_;
    return snap;
}

void FixedStepInputBuffer::restore_snapshot(const StateSnapshot& snap) {
    set_buffer_window(snap.buffer_window_sec);
    held_actions_ = snap.held_actions;
    pending_pressed_ = snap.pending_pressed;
    pending_released_ = snap.pending_released;
    step_just_pressed_ = snap.step_just_pressed;
    step_just_released_ = snap.step_just_released;
    buffered_press_active_ = snap.buffered_press_active;
    buffered_press_ttl_ = snap.buffered_press_ttl;
    axes_ = snap.axes;
    mouse_pos_ = snap.mouse_pos;
    held_mouse_ = snap.held_mouse;
    pending_mouse_pressed_ = snap.pending_mouse_pressed;
    pending_mouse_released_ = snap.pending_mouse_released;
    step_mouse_pressed_ = snap.step_mouse_pressed;
    step_mouse_released_ = snap.step_mouse_released;

    held_keys_.fill(false);
    pending_key_pressed_.fill(false);
    pending_key_released_.fill(false);
    step_key_pressed_.fill(false);
    step_key_released_.fill(false);
    for (uint16_t sc : snap.held_keys) {
        if (sc < kMaxScancodes) held_keys_[sc] = true;
    }
    for (uint16_t sc : snap.pending_key_pressed) {
        if (sc < kMaxScancodes) pending_key_pressed_[sc] = true;
    }
    for (uint16_t sc : snap.pending_key_released) {
        if (sc < kMaxScancodes) pending_key_released_[sc] = true;
    }
    for (uint16_t sc : snap.step_key_pressed) {
        if (sc < kMaxScancodes) step_key_pressed_[sc] = true;
    }
    for (uint16_t sc : snap.step_key_released) {
        if (sc < kMaxScancodes) step_key_released_[sc] = true;
    }
    key_mods_ = snap.key_mods;
    ttl_aged_this_step_ = false;
    pending_text_input_ = snap.pending_text_input;
    step_text_input_ = snap.step_text_input;
    pending_touches_ = snap.touches;
    step_touches_ = snap.touches;
    pending_gamepads_ = snap.gamepads;
    step_gamepads_ = snap.gamepads;
    in_background_ = snap.in_background;
    pending_low_memory_ = snap.pending_low_memory;
    step_low_memory_ = snap.step_low_memory;
    pending_lifecycle_events_ = snap.pending_lifecycle_events;
    step_lifecycle_events_ = snap.step_lifecycle_events;
    rebuild_step_input_system();
}

uint64_t FixedStepInputBuffer::compute_state_hash() const noexcept {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    uint64_t h = kFnvOffset;
    auto mix_u8 = [&](uint8_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= kFnvPrime;
    };
    auto mix_u16 = [&](uint16_t v) noexcept {
        mix_u8(static_cast<uint8_t>(v & 0xFFu));
        mix_u8(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    };
    auto mix_u32 = [&](uint32_t v) noexcept {
        for (unsigned s = 0u; s < 32u; s += 8u) {
            mix_u8(static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_f32 = [&](float v) noexcept {
        if (v == 0.0f) v = 0.0f;
        mix_u32(std::bit_cast<uint32_t>(v));
    };

    mix_f32(buffer_window_sec_);
    for (size_t i = 0; i < kActionCount; ++i) {
        mix_u8(held_actions_[i] ? 1u : 0u);
        mix_u8(buffered_press_active_[i] ? 1u : 0u);
        mix_f32(buffered_press_active_[i] ? buffered_press_ttl_[i] : 0.0f);
    }
    mix_f32(axes_[static_cast<size_t>(platform::AxisId::MoveX)]);
    mix_f32(axes_[static_cast<size_t>(platform::AxisId::MoveY)]);
    mix_f32(mouse_pos_.x);
    mix_f32(mouse_pos_.y);
    for (uint8_t b = 0; b < kMouseButtonCount; ++b) {
        mix_u8(held_mouse_[b] ? 1u : 0u);
    }
    for (size_t sc = 0; sc < kMaxScancodes; ++sc) {
        if (held_keys_[sc]) {
            mix_u16(static_cast<uint16_t>(sc));
        }
    }
    mix_u8(key_mods_);
    for (const platform::TouchPoint& tp : step_touches_) {
        if (tp.active) {
            mix_u32(static_cast<uint32_t>(tp.finger_id & 0xFFFFFFFFULL));
            mix_f32(tp.position.x);
            mix_f32(tp.position.y);
        }
    }
    for (const platform::GamepadState& gp : step_gamepads_) {
        if (gp.connected) {
            mix_u32(gp.instance_id);
            for (bool b : gp.curr_buttons) mix_u8(b ? 1u : 0u);
            for (float a : gp.axes) mix_f32(a);
        }
    }
    if (in_background_) mix_u8(1u);
    return h;
}

} // namespace stratum::runtime
