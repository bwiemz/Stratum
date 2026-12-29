#pragma once

#include "stratum/core/math.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace stratum::platform {

enum class ActionId : uint16_t {
    MoveForward = 0,
    MoveBackward,
    MoveLeft,
    MoveRight,
    Jump,
    Fire,
    Boost,
    Quit,
    Custom0,
    Custom1,
    Count
};

enum class AxisId : uint16_t {
    MoveX = 0,
    MoveY,
    LookX,
    LookY,
    Zoom,
    Count
};

enum KeyMod : uint8_t {
    KeyMod_None = 0,
    KeyMod_Ctrl = 1u << 0,
    KeyMod_Shift = 1u << 1,
    KeyMod_Alt = 1u << 2,
};

// Standard USB HID Usage Table scancodes (identical to SDL3 SDL_Scancode values)
// so editor shortcuts and tests stay 100% independent of SDL3 headers.
namespace scancode {
inline constexpr int kA = 4;
inline constexpr int kC = 6;
inline constexpr int kD = 7;
inline constexpr int kS = 22;
inline constexpr int kV = 25;
inline constexpr int kW = 26;
inline constexpr int kY = 28;
inline constexpr int kZ = 29;
inline constexpr int kReturn = 40;
inline constexpr int kEscape = 41;
inline constexpr int kBackspace = 42;
inline constexpr int kTab = 43;
inline constexpr int kSpace = 44;
inline constexpr int kF3 = 60;
inline constexpr int kF4 = 61;
inline constexpr int kF5 = 62;
inline constexpr int kF6 = 63;
inline constexpr int kHome = 74;
inline constexpr int kDelete = 76;
inline constexpr int kEnd = 77;
inline constexpr int kRight = 79;
inline constexpr int kLeft = 80;
inline constexpr int kDown = 81;
inline constexpr int kUp = 82;
inline constexpr int kLCtrl = 224;
inline constexpr int kLShift = 225;
inline constexpr int kLAlt = 226;
inline constexpr int kRCtrl = 228;
inline constexpr int kRShift = 229;
inline constexpr int kRAlt = 230;
} // namespace scancode

class InputSystem {
public:
    static constexpr size_t kActionCount = static_cast<size_t>(ActionId::Count);
    static constexpr size_t kAxisCount = static_cast<size_t>(AxisId::Count);
    static constexpr size_t kMouseButtonCount = 8;
    static constexpr size_t kMaxScancodes = 512;

    InputSystem() noexcept;

    // Begins a new input frame: latches previous action/mouse states for edge detection
    // and clears per-frame relative axes (LookX, LookY, Zoom), text input, and axis overrides.
    void begin_frame() noexcept;

    // Resets all held states, edges, axes, modifiers, and text input (preserving key bindings).
    void clear_all() noexcept;

    // Binds an ActionId to an SDL3 scancode (e.g. SDL_SCANCODE_W).
    void bind_key(ActionId action, int sdl_scancode) noexcept;

    // Synthetic input injection for deterministic headless execution, tests, and AI control.
    void inject_action(ActionId action, bool pressed) noexcept;
    void inject_action_step_state(ActionId action, bool held, bool just_pressed, bool just_released) noexcept;
    void inject_axis(AxisId axis, float value) noexcept;
    void inject_mouse_position(float x, float y) noexcept;
    void inject_mouse_button(uint8_t btn, bool pressed) noexcept;
    void inject_mouse_button_step_state(uint8_t btn, bool held, bool just_pressed, bool just_released) noexcept;
    void inject_text_input(std::string_view text);
    void inject_key(int scancode, bool pressed) noexcept;
    void inject_key_step_state(int scancode, bool held, bool just_pressed, bool just_released) noexcept;
    void inject_key_mods(uint8_t mods) noexcept;

    [[nodiscard]] bool is_pressed(ActionId action) const noexcept;
    [[nodiscard]] bool just_pressed(ActionId action) const noexcept;
    [[nodiscard]] bool just_released(ActionId action) const noexcept;
    [[nodiscard]] float axis(AxisId axis) const noexcept;

    [[nodiscard]] bool is_key_pressed(int scancode) const noexcept;
    [[nodiscard]] bool just_key_pressed(int scancode) const noexcept;
    [[nodiscard]] bool just_key_released(int scancode) const noexcept;
    [[nodiscard]] uint8_t key_mods() const noexcept;
    [[nodiscard]] bool has_mod(uint8_t mod_mask) const noexcept {
        return (key_mods() & mod_mask) == mod_mask;
    }

    [[nodiscard]] Float2 mouse_position() const noexcept { return mouse_pos_; }
    [[nodiscard]] bool is_mouse_button_pressed(uint8_t btn) const noexcept;
    [[nodiscard]] bool just_mouse_button_pressed(uint8_t btn) const noexcept;
    [[nodiscard]] bool just_mouse_button_released(uint8_t btn) const noexcept;
    [[nodiscard]] std::string_view text_input() const noexcept { return text_input_; }

    // Live SDL3 event callbacks invoked by PlatformWindow::poll_events.
    void on_sdl_key(int sdl_scancode, bool pressed, bool repeat, uint8_t mods = 0) noexcept;
    void on_sdl_mouse_button(uint8_t button, bool pressed) noexcept;
    void on_sdl_mouse_motion(float rel_x, float rel_y) noexcept;
    void on_sdl_mouse_motion(float rel_x, float rel_y, float abs_x, float abs_y) noexcept;
    void on_sdl_mouse_wheel(float delta_y) noexcept;
    void on_sdl_text_input(const char* text);
    void on_quit_requested() noexcept;

private:
    std::array<bool, kActionCount> curr_actions_{};
    std::array<bool, kActionCount> prev_actions_{};
    std::array<bool, kActionCount> step_action_edge_override_{};
    std::array<bool, kActionCount> step_action_just_pressed_{};
    std::array<bool, kActionCount> step_action_just_released_{};
    std::array<int, kActionCount> key_bindings_{};

    std::array<float, kAxisCount> axes_{};
    std::array<bool, kAxisCount> axis_overridden_{};

    Float2 mouse_pos_{0.0f, 0.0f};
    std::array<bool, kMouseButtonCount> curr_mouse_buttons_{};
    std::array<bool, kMouseButtonCount> prev_mouse_buttons_{};
    std::array<bool, kMouseButtonCount> step_mouse_edge_override_{};
    std::array<bool, kMouseButtonCount> step_mouse_just_pressed_{};
    std::array<bool, kMouseButtonCount> step_mouse_just_released_{};
    std::array<bool, kMaxScancodes> curr_keys_{};
    std::array<bool, kMaxScancodes> prev_keys_{};
    std::array<bool, kMaxScancodes> step_key_edge_override_{};
    std::array<bool, kMaxScancodes> step_key_just_pressed_{};
    std::array<bool, kMaxScancodes> step_key_just_released_{};
    uint8_t key_mods_ = KeyMod_None;
    std::string text_input_;
};

} // namespace stratum::platform
