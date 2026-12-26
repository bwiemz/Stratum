#pragma once

#include "stratum/ui/ui_tree.hpp"
#include "stratum/ui/ui_types.hpp"

#include <cstdint>
#include <functional>
#include <vector>

namespace stratum::ui {

enum class UiEasing : uint8_t {
    Linear = 0,
    EaseInQuad = 1,
    EaseOutQuad = 2,
    EaseInOutCubic = 3,
    EaseOutBack = 4,
};

enum class UiTweenProperty : uint8_t {
    Opacity = 0,
    OffsetX = 1,
    OffsetY = 2,
    ScaleX = 3,
    ScaleY = 4,
    Color = 5,
    Progress = 6,
};

enum class UiTweenLoop : uint8_t {
    Once = 0,
    Loop = 1,
    PingPong = 2,
};

struct UiTweenHandle {
    uint32_t id = 0;

    [[nodiscard]] constexpr bool is_valid() const noexcept { return id != 0; }
    constexpr bool operator==(const UiTweenHandle&) const = default;
};

struct UiTweenDesc {
    UiNodeId target{};
    UiTweenProperty property = UiTweenProperty::Opacity;
    float from_value = 0.0f;
    float to_value = 1.0f;
    UiColor from_color = UiColor::white();
    UiColor to_color = UiColor::white();
    float duration = 0.25f;
    float delay = 0.0f;
    UiEasing easing = UiEasing::EaseOutQuad;
    UiTweenLoop loop = UiTweenLoop::Once;
    bool use_unscaled_time = false; // True for pause menus & HUDs animating while SimulationClock is paused
    std::function<void(UiNodeId)> on_complete;
};

[[nodiscard]] float evaluate_easing(UiEasing easing, float t) noexcept;

class UiAnimator {
public:
    UiAnimator() = default;
    ~UiAnimator() { clear(); }

    UiAnimator(const UiAnimator&) = delete;
    UiAnimator& operator=(const UiAnimator&) = delete;
    UiAnimator(UiAnimator&&) noexcept = default;
    UiAnimator& operator=(UiAnimator&&) noexcept = default;

    [[nodiscard]] UiTweenHandle start(UiTweenDesc desc);
    bool cancel(UiTweenHandle handle) noexcept;
    void cancel_for_node(UiNodeId target) noexcept;
    void clear() noexcept;

    [[nodiscard]] size_t active_count() const noexcept { return active_.size(); }
    [[nodiscard]] bool is_active(UiTweenHandle handle) const noexcept;

    // Advances all active tweens using scaled_dt for gameplay UI and unscaled_dt for
    // tweens with `use_unscaled_time == true`.
    void update(UiTree& tree, float scaled_dt, float unscaled_dt);

private:
    struct ActiveTween {
        uint32_t id = 0;
        UiTweenDesc desc{};
        float elapsed = 0.0f;
        bool reverse = false;
    };

    void apply_tween(UiTree& tree, const ActiveTween& tw, float u) const;

    std::vector<ActiveTween> active_;
    uint32_t next_id_ = 1u;
};

} // namespace stratum::ui
