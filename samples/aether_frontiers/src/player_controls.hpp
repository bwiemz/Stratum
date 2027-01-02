#pragma once

// Maps keyboard, mouse and gamepad to PlayerInput.
//
//   Move      W A S D           left stick
//   Look      mouse             right stick
//   Sprint    left Shift        press left stick
//   Jump      Space             A / Cross
//   Dodge     left Ctrl         B / Circle
//   Light     left button       X / Square
//   Heavy     right button      right shoulder
//   Parry     Q                 left shoulder
//   Interact  E                 Y / Triangle
//   Pause     Escape            Start
//
// Gamepad buttons are fed into the same actions, keys and mouse buttons as above. Replays record those, but no gamepad.

#include "player_mode.hpp"

#include "stratum/platform/input.hpp"
#include "stratum/runtime/input_buffer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace frontiers {

class PlayerControls {
public:
    static constexpr float kMouseRadiansPerPixel = 0.0025f;
    static constexpr float kStickRadiansPerSecond = 2.8f;
    static constexpr uint8_t kLeftMouseButton = 1u;
    static constexpr uint8_t kRightMouseButton = 3u;
    static constexpr int kKeyE = 8;
    static constexpr int kKeyQ = 20;

    // Escape closes the window by default. In this mode it opens the pause menu.
    static void bind(stratum::platform::InputSystem& in) noexcept {
        using stratum::platform::ActionId;
        in.bind_key(ActionId::Custom0, kKeyQ);
        in.bind_key(ActionId::Custom1, kKeyE);
        in.bind_key(ActionId::Quit, -1); // no key. 0 is what unknown keys report
    }

    // Call once per rendered frame, before the simulation reads its input.
    void add_gamepad(stratum::platform::InputSystem& in, float frame_dt) noexcept {
        using namespace stratum::platform;
        const GamepadState& pad = in.gamepad(0u);
        const std::array<bool, kButtons> now{
            pad.is_pressed(GamepadButton::LeftStick),     pad.is_pressed(GamepadButton::South),
            pad.is_pressed(GamepadButton::East),          pad.is_pressed(GamepadButton::West),
            pad.is_pressed(GamepadButton::RightShoulder), pad.is_pressed(GamepadButton::LeftShoulder),
            pad.is_pressed(GamepadButton::North),         pad.is_pressed(GamepadButton::Start)};
        // Only changes are passed on, so that an idle gamepad does not release keys held on the keyboard.
        const auto changed = [&](size_t i) { return now[i] != before_[i]; };
        // The engine has its own use for two of these buttons: B also sets Boost, and the right shoulder also sets Fire.
        // So both actions are set again whenever one of those buttons changes.
        if (changed(0u) || changed(2u)) {
            in.inject_action(ActionId::Boost, now[0] || in.is_key_pressed(scancode::kLShift));
        }
        if (changed(1u)) in.inject_action(ActionId::Jump, now[1]);
        if (changed(2u)) in.inject_key(scancode::kLCtrl, now[2]);
        if (changed(3u) || changed(4u)) {
            in.inject_action(ActionId::Fire, now[3] || in.is_mouse_button_pressed(kLeftMouseButton));
        }
        if (changed(4u)) in.inject_mouse_button(kRightMouseButton, now[4]);
        if (changed(5u)) in.inject_action(ActionId::Custom0, now[5]);
        if (changed(6u)) in.inject_action(ActionId::Custom1, now[6]);
        if (changed(7u)) in.inject_key(scancode::kEscape, now[7]);
        before_ = now;

        const float x = pad.axis(GamepadAxis::RightX);
        const float y = pad.axis(GamepadAxis::RightY);
        if (x != 0.0f || y != 0.0f) {
            const float pixels = kStickRadiansPerSecond * frame_dt / kMouseRadiansPerPixel;
            in.inject_axis(AxisId::LookX, in.axis(AxisId::LookX) + x * pixels);
            in.inject_axis(AxisId::LookY, in.axis(AxisId::LookY) + y * pixels);
        }
    }

    [[nodiscard]] static PlayerInput read(const stratum::runtime::FixedStepInputBuffer& in) noexcept {
        using namespace stratum::platform;
        PlayerInput out{};
        out.right = in.axis(AxisId::MoveX);
        out.forward = in.axis(AxisId::MoveY);
        out.turn = in.axis(AxisId::LookX) * kMouseRadiansPerPixel;
        out.tilt = -in.axis(AxisId::LookY) * kMouseRadiansPerPixel; // moving the mouse down is positive
        out.sprint = in.is_pressed(ActionId::Boost);
        out.jump = in.just_pressed(ActionId::Jump);
        out.dodge = in.just_key_pressed(scancode::kLCtrl);
        out.light = in.just_pressed(ActionId::Fire);
        out.heavy = in.just_mouse_button_pressed(kRightMouseButton);
        out.parry = in.just_pressed(ActionId::Custom0);
        out.interact = in.just_pressed(ActionId::Custom1);
        return out;
    }

    // The opposite of read(): operates the controls for one tick, as the test player does.
    static void operate(stratum::platform::InputSystem& in, const PlayerInput& p) noexcept {
        using namespace stratum::platform;
        in.inject_axis(AxisId::MoveX, p.right);
        in.inject_axis(AxisId::MoveY, p.forward);
        in.inject_axis(AxisId::LookX, p.turn / kMouseRadiansPerPixel);
        in.inject_axis(AxisId::LookY, -p.tilt / kMouseRadiansPerPixel);
        in.inject_action(ActionId::Boost, p.sprint);
        in.inject_action(ActionId::Jump, p.jump);
        in.inject_key(scancode::kLCtrl, p.dodge);
        in.inject_action(ActionId::Fire, p.light);
        in.inject_mouse_button(kRightMouseButton, p.heavy);
        in.inject_action(ActionId::Custom0, p.parry);
        in.inject_action(ActionId::Custom1, p.interact);
    }

private:
    static constexpr size_t kButtons = 8u;
    std::array<bool, kButtons> before_{};
};

} // namespace frontiers
