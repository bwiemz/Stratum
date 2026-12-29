#include "stratum/platform/input.hpp"

#ifndef STRATUM_NO_SDL3
#include <SDL3/SDL_mouse.h>
#include <SDL3/SDL_scancode.h>
#else
namespace {
// Standard USB HID Usage Table scancodes matching SDL3 values exactly.
constexpr int kHidScancodeA = 4;
constexpr int kHidScancodeD = 7;
constexpr int kHidScancodeS = 22;
constexpr int kHidScancodeW = 26;
constexpr int kHidScancodeEscape = 41;
constexpr int kHidScancodeSpace = 44;
constexpr int kHidScancodeLShift = 225;
constexpr uint8_t kHidButtonLeft = 1;
} // namespace
#endif

namespace stratum::platform {

InputSystem::InputSystem() noexcept {
    key_bindings_.fill(-1);
#ifndef STRATUM_NO_SDL3
    key_bindings_[static_cast<size_t>(ActionId::MoveForward)] = SDL_SCANCODE_W;
    key_bindings_[static_cast<size_t>(ActionId::MoveBackward)] = SDL_SCANCODE_S;
    key_bindings_[static_cast<size_t>(ActionId::MoveLeft)] = SDL_SCANCODE_A;
    key_bindings_[static_cast<size_t>(ActionId::MoveRight)] = SDL_SCANCODE_D;
    key_bindings_[static_cast<size_t>(ActionId::Jump)] = SDL_SCANCODE_SPACE;
    key_bindings_[static_cast<size_t>(ActionId::Boost)] = SDL_SCANCODE_LSHIFT;
    key_bindings_[static_cast<size_t>(ActionId::Quit)] = SDL_SCANCODE_ESCAPE;
#else
    key_bindings_[static_cast<size_t>(ActionId::MoveForward)] = kHidScancodeW;
    key_bindings_[static_cast<size_t>(ActionId::MoveBackward)] = kHidScancodeS;
    key_bindings_[static_cast<size_t>(ActionId::MoveLeft)] = kHidScancodeA;
    key_bindings_[static_cast<size_t>(ActionId::MoveRight)] = kHidScancodeD;
    key_bindings_[static_cast<size_t>(ActionId::Jump)] = kHidScancodeSpace;
    key_bindings_[static_cast<size_t>(ActionId::Boost)] = kHidScancodeLShift;
    key_bindings_[static_cast<size_t>(ActionId::Quit)] = kHidScancodeEscape;
#endif
}

void InputSystem::begin_frame() noexcept {
    prev_actions_ = curr_actions_;
    prev_mouse_buttons_ = curr_mouse_buttons_;
    prev_keys_ = curr_keys_;
    step_action_edge_override_.fill(false);
    step_action_just_pressed_.fill(false);
    step_action_just_released_.fill(false);
    step_mouse_edge_override_.fill(false);
    step_mouse_just_pressed_.fill(false);
    step_mouse_just_released_.fill(false);
    step_key_edge_override_.fill(false);
    step_key_just_pressed_.fill(false);
    step_key_just_released_.fill(false);
    axes_[static_cast<size_t>(AxisId::LookX)] = 0.0f;
    axes_[static_cast<size_t>(AxisId::LookY)] = 0.0f;
    axes_[static_cast<size_t>(AxisId::Zoom)] = 0.0f;
    axis_overridden_.fill(false);
    text_input_.clear();
}

void InputSystem::clear_all() noexcept {
    curr_actions_.fill(false);
    prev_actions_.fill(false);
    step_action_edge_override_.fill(false);
    step_action_just_pressed_.fill(false);
    step_action_just_released_.fill(false);
    axes_.fill(0.0f);
    axis_overridden_.fill(false);
    mouse_pos_ = Float2{0.0f, 0.0f};
    curr_mouse_buttons_.fill(false);
    prev_mouse_buttons_.fill(false);
    step_mouse_edge_override_.fill(false);
    step_mouse_just_pressed_.fill(false);
    step_mouse_just_released_.fill(false);
    curr_keys_.fill(false);
    prev_keys_.fill(false);
    step_key_edge_override_.fill(false);
    step_key_just_pressed_.fill(false);
    step_key_just_released_.fill(false);
    key_mods_ = KeyMod_None;
    text_input_.clear();
}

void InputSystem::bind_key(ActionId action, int sdl_scancode) noexcept {
    const size_t idx = static_cast<size_t>(action);
    if (idx < kActionCount) {
        key_bindings_[idx] = sdl_scancode;
    }
}

void InputSystem::inject_action(ActionId action, bool pressed) noexcept {
    const size_t idx = static_cast<size_t>(action);
    if (idx < kActionCount) {
        curr_actions_[idx] = pressed;
        step_action_edge_override_[idx] = false;
    }
}

void InputSystem::inject_action_step_state(ActionId action,
                                           bool held,
                                           bool just_pressed,
                                           bool just_released) noexcept {
    const size_t idx = static_cast<size_t>(action);
    if (idx < kActionCount) {
        curr_actions_[idx] = held;
        step_action_edge_override_[idx] = true;
        step_action_just_pressed_[idx] = just_pressed;
        step_action_just_released_[idx] = just_released;
    }
}

void InputSystem::inject_axis(AxisId axis, float value) noexcept {
    const size_t idx = static_cast<size_t>(axis);
    if (idx < kAxisCount) {
        axes_[idx] = value;
        axis_overridden_[idx] = true;
    }
}

void InputSystem::inject_mouse_position(float x, float y) noexcept {
    mouse_pos_ = Float2{x, y};
}

void InputSystem::inject_mouse_button(uint8_t btn, bool pressed) noexcept {
    if (btn < kMouseButtonCount) {
        curr_mouse_buttons_[btn] = pressed;
        step_mouse_edge_override_[btn] = false;
    }
}

void InputSystem::inject_mouse_button_step_state(uint8_t btn,
                                                 bool held,
                                                 bool just_pressed,
                                                 bool just_released) noexcept {
    if (btn < kMouseButtonCount) {
        curr_mouse_buttons_[btn] = held;
        step_mouse_edge_override_[btn] = true;
        step_mouse_just_pressed_[btn] = just_pressed;
        step_mouse_just_released_[btn] = just_released;
    }
}

void InputSystem::inject_text_input(std::string_view text) {
    text_input_.append(text);
}

void InputSystem::inject_key(int scancode, bool pressed) noexcept {
    if (scancode >= 0 && static_cast<size_t>(scancode) < kMaxScancodes) {
        const size_t idx = static_cast<size_t>(scancode);
        curr_keys_[idx] = pressed;
        step_key_edge_override_[idx] = false;
    }
    for (size_t i = 0; i < kActionCount; ++i) {
        if (key_bindings_[i] == scancode) {
            curr_actions_[i] = pressed;
            step_action_edge_override_[i] = false;
        }
    }
}

void InputSystem::inject_key_step_state(int scancode,
                                        bool held,
                                        bool just_pressed,
                                        bool just_released) noexcept {
    if (scancode >= 0 && static_cast<size_t>(scancode) < kMaxScancodes) {
        const size_t idx = static_cast<size_t>(scancode);
        curr_keys_[idx] = held;
        step_key_edge_override_[idx] = true;
        step_key_just_pressed_[idx] = just_pressed;
        step_key_just_released_[idx] = just_released;
    }
}

void InputSystem::inject_key_mods(uint8_t mods) noexcept {
    key_mods_ = mods;
}

bool InputSystem::is_key_pressed(int scancode) const noexcept {
    if (scancode < 0 || static_cast<size_t>(scancode) >= kMaxScancodes) {
        return false;
    }
    return curr_keys_[static_cast<size_t>(scancode)];
}

bool InputSystem::just_key_pressed(int scancode) const noexcept {
    if (scancode < 0 || static_cast<size_t>(scancode) >= kMaxScancodes) {
        return false;
    }
    const size_t idx = static_cast<size_t>(scancode);
    if (step_key_edge_override_[idx]) {
        return step_key_just_pressed_[idx];
    }
    return curr_keys_[idx] && !prev_keys_[idx];
}

bool InputSystem::just_key_released(int scancode) const noexcept {
    if (scancode < 0 || static_cast<size_t>(scancode) >= kMaxScancodes) {
        return false;
    }
    const size_t idx = static_cast<size_t>(scancode);
    if (step_key_edge_override_[idx]) {
        return step_key_just_released_[idx];
    }
    return !curr_keys_[idx] && prev_keys_[idx];
}

uint8_t InputSystem::key_mods() const noexcept {
    uint8_t mods = key_mods_;
    if (curr_keys_[static_cast<size_t>(scancode::kLCtrl)] ||
        curr_keys_[static_cast<size_t>(scancode::kRCtrl)]) {
        mods |= KeyMod_Ctrl;
    }
    if (curr_keys_[static_cast<size_t>(scancode::kLShift)] ||
        curr_keys_[static_cast<size_t>(scancode::kRShift)]) {
        mods |= KeyMod_Shift;
    }
    if (curr_keys_[static_cast<size_t>(scancode::kLAlt)] ||
        curr_keys_[static_cast<size_t>(scancode::kRAlt)]) {
        mods |= KeyMod_Alt;
    }
    return mods;
}

bool InputSystem::is_pressed(ActionId action) const noexcept {
    const size_t idx = static_cast<size_t>(action);
    return idx < kActionCount ? curr_actions_[idx] : false;
}

bool InputSystem::just_pressed(ActionId action) const noexcept {
    const size_t idx = static_cast<size_t>(action);
    if (idx >= kActionCount) {
        return false;
    }
    if (step_action_edge_override_[idx]) {
        return step_action_just_pressed_[idx];
    }
    return curr_actions_[idx] && !prev_actions_[idx];
}

bool InputSystem::just_released(ActionId action) const noexcept {
    const size_t idx = static_cast<size_t>(action);
    if (idx >= kActionCount) {
        return false;
    }
    if (step_action_edge_override_[idx]) {
        return step_action_just_released_[idx];
    }
    return !curr_actions_[idx] && prev_actions_[idx];
}

bool InputSystem::is_mouse_button_pressed(uint8_t btn) const noexcept {
    return btn < kMouseButtonCount ? curr_mouse_buttons_[btn] : false;
}

bool InputSystem::just_mouse_button_pressed(uint8_t btn) const noexcept {
    if (btn >= kMouseButtonCount) {
        return false;
    }
    if (step_mouse_edge_override_[btn]) {
        return step_mouse_just_pressed_[btn];
    }
    return curr_mouse_buttons_[btn] && !prev_mouse_buttons_[btn];
}

bool InputSystem::just_mouse_button_released(uint8_t btn) const noexcept {
    if (btn >= kMouseButtonCount) {
        return false;
    }
    if (step_mouse_edge_override_[btn]) {
        return step_mouse_just_released_[btn];
    }
    return !curr_mouse_buttons_[btn] && prev_mouse_buttons_[btn];
}

float InputSystem::axis(AxisId axis_id) const noexcept {
    const size_t idx = static_cast<size_t>(axis_id);
    if (idx >= kAxisCount) {
        return 0.0f;
    }
    if (axis_overridden_[idx]) {
        return axes_[idx];
    }
    if (axis_id == AxisId::MoveX) {
        const float pos = is_pressed(ActionId::MoveRight) ? 1.0f : 0.0f;
        const float neg = is_pressed(ActionId::MoveLeft) ? 1.0f : 0.0f;
        return pos - neg;
    }
    if (axis_id == AxisId::MoveY) {
        const float pos = is_pressed(ActionId::MoveForward) ? 1.0f : 0.0f;
        const float neg = is_pressed(ActionId::MoveBackward) ? 1.0f : 0.0f;
        return pos - neg;
    }
    return axes_[idx];
}

void InputSystem::on_sdl_key(int sdl_scancode, bool pressed, bool repeat, uint8_t mods) noexcept {
    key_mods_ = mods;
    if (repeat) {
        return;
    }
    if (sdl_scancode >= 0 && static_cast<size_t>(sdl_scancode) < kMaxScancodes) {
        curr_keys_[static_cast<size_t>(sdl_scancode)] = pressed;
    }
    for (size_t i = 0; i < kActionCount; ++i) {
        if (key_bindings_[i] == sdl_scancode) {
            curr_actions_[i] = pressed;
        }
    }
}

void InputSystem::on_sdl_mouse_button(uint8_t button, bool pressed) noexcept {
    if (button < kMouseButtonCount) {
        curr_mouse_buttons_[button] = pressed;
    }
#ifndef STRATUM_NO_SDL3
    if (button == SDL_BUTTON_LEFT) {
#else
    if (button == kHidButtonLeft) {
#endif
        curr_actions_[static_cast<size_t>(ActionId::Fire)] = pressed;
    }
}

void InputSystem::on_sdl_mouse_motion(float rel_x, float rel_y) noexcept {
    axes_[static_cast<size_t>(AxisId::LookX)] += rel_x;
    axes_[static_cast<size_t>(AxisId::LookY)] += rel_y;
}

void InputSystem::on_sdl_mouse_motion(float rel_x, float rel_y, float abs_x, float abs_y) noexcept {
    on_sdl_mouse_motion(rel_x, rel_y);
    mouse_pos_ = Float2{abs_x, abs_y};
}

void InputSystem::on_sdl_mouse_wheel(float delta_y) noexcept {
    axes_[static_cast<size_t>(AxisId::Zoom)] += delta_y;
}

void InputSystem::on_sdl_text_input(const char* text) {
    if (text && text[0] != '\0') {
        text_input_.append(text);
    }
}

void InputSystem::on_quit_requested() noexcept {
    curr_actions_[static_cast<size_t>(ActionId::Quit)] = true;
}

} // namespace stratum::platform
