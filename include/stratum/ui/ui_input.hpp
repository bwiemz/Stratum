#pragma once

#include "stratum/platform/input.hpp"
#include "stratum/ui/ui_tree.hpp"

#include <cstdint>
#include <functional>

namespace stratum::ui {

enum class UiNavDirection : uint8_t {
    Up = 0,
    Down = 1,
    Left = 2,
    Right = 3,
};

struct UiInputConfig {
    float stick_deadzone = 0.5f;
    bool enable_mouse = true;
    bool enable_keyboard_gamepad = true;
};

// Finds the best next focusable node from `current` in direction `dir`, honoring explicit
// UiFocusNeighbors overrides first and falling back to spatial half-plane scoring.
[[nodiscard]] UiNodeId find_next_focus_node(const UiTree& tree,
                                            UiNodeId current,
                                            UiNavDirection dir) noexcept;

// Routes mouse pointer, keyboard, and gamepad/controller input deterministically against
// a laid-out UiTree (supporting focus navigation, button click, toggle flip, slider drag/step).
class UiInputRouter {
public:
    void reset() noexcept;

    void set_config(const UiInputConfig& cfg) noexcept { config_ = cfg; }
    [[nodiscard]] const UiInputConfig& config() const noexcept { return config_; }

    void set_focus(UiTree& tree, UiNodeId target) noexcept;
    [[nodiscard]] UiNodeId focused_node() const noexcept { return focused_id_; }
    [[nodiscard]] UiNodeId hovered_node() const noexcept { return hovered_id_; }
    [[nodiscard]] UiNodeId active_node() const noexcept { return active_id_; }

    void set_cancel_callback(std::function<void()> cb) { on_cancel_ = std::move(cb); }

    // Processes one frame of input. Returns true if any widget state or callback mutated UI.
    bool process_input(UiTree& tree, const platform::InputSystem& input);

    // Programmatic focus move and hit-testing (useful for gameplay click-through guards & tests).
    bool navigate(UiTree& tree, UiNavDirection dir) noexcept;
    bool cycle_focus(UiTree& tree, bool backwards = false) noexcept;
    [[nodiscard]] UiNodeId hit_test(const UiTree& tree, float px, float py) const noexcept;

private:
    void sync_focus_flags(UiTree& tree) noexcept;
    [[nodiscard]] UiNodeId first_focusable(const UiTree& tree) const noexcept;

    UiInputConfig config_{};
    UiNodeId focused_id_{};
    UiNodeId hovered_id_{};
    UiNodeId active_id_{};
    bool prev_axis_left_ = false;
    bool prev_axis_right_ = false;
    bool prev_axis_up_ = false;
    bool prev_axis_down_ = false;
    std::function<void()> on_cancel_;
};

} // namespace stratum::ui
