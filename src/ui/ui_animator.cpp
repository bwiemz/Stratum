#include "stratum/ui/ui_animator.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace stratum::ui {

float evaluate_easing(UiEasing easing, float t) noexcept {
    const float u = std::clamp(std::isfinite(t) ? t : 0.0f, 0.0f, 1.0f);
    switch (easing) {
        case UiEasing::Linear:
            return u;
        case UiEasing::EaseInQuad:
            return u * u;
        case UiEasing::EaseOutQuad:
            return 1.0f - (1.0f - u) * (1.0f - u);
        case UiEasing::EaseInOutCubic:
            return (u < 0.5f)
                ? (4.0f * u * u * u)
                : (1.0f - std::pow(-2.0f * u + 2.0f, 3.0f) * 0.5f);
        case UiEasing::EaseOutBack: {
            constexpr float c1 = 1.70158f;
            constexpr float c3 = c1 + 1.0f;
            const float x = u - 1.0f;
            return 1.0f + c3 * x * x * x + c1 * x * x;
        }
    }
    return u;
}

UiTweenHandle UiAnimator::start(UiTweenDesc desc) {
    if (!desc.target.is_valid()) {
        return {};
    }
    desc.duration = std::max(0.0f, std::isfinite(desc.duration) ? desc.duration : 0.0f);
    desc.delay = std::max(0.0f, std::isfinite(desc.delay) ? desc.delay : 0.0f);

    // Replace any existing tween targeting the same (node, property) so conflicting tweens never fight
    active_.erase(
        std::remove_if(active_.begin(), active_.end(), [&](const ActiveTween& tw) {
            return tw.desc.target == desc.target && tw.desc.property == desc.property;
        }),
        active_.end());

    const uint32_t id = next_id_++;
    if (next_id_ == 0u) next_id_ = 1u;
    active_.push_back(ActiveTween{id, std::move(desc), 0.0f, false});
    return UiTweenHandle{id};
}

bool UiAnimator::cancel(UiTweenHandle handle) noexcept {
    if (!handle.is_valid()) return false;
    const size_t before = active_.size();
    active_.erase(
        std::remove_if(active_.begin(), active_.end(), [&](const ActiveTween& tw) {
            return tw.id == handle.id;
        }),
        active_.end());
    return active_.size() != before;
}

void UiAnimator::cancel_for_node(UiNodeId target) noexcept {
    if (!target.is_valid()) return;
    active_.erase(
        std::remove_if(active_.begin(), active_.end(), [&](const ActiveTween& tw) {
            return tw.desc.target == target;
        }),
        active_.end());
}

void UiAnimator::clear() noexcept {
    active_.clear();
}

bool UiAnimator::is_active(UiTweenHandle handle) const noexcept {
    if (!handle.is_valid()) return false;
    return std::any_of(active_.begin(), active_.end(), [&](const ActiveTween& tw) {
        return tw.id == handle.id;
    });
}

void UiAnimator::apply_tween(UiTree& tree, const ActiveTween& tw, float u) const {
    UiNode* n = tree.get(tw.desc.target);
    if (!n) return;
    const float e = evaluate_easing(tw.desc.easing, u);
    const float val = tw.desc.from_value + (tw.desc.to_value - tw.desc.from_value) * e;

    switch (tw.desc.property) {
        case UiTweenProperty::Opacity:
            n->anim_opacity = std::clamp(val, 0.0f, 1.0f);
            break;
        case UiTweenProperty::OffsetX:
            n->anim_offset.x = val;
            break;
        case UiTweenProperty::OffsetY:
            n->anim_offset.y = val;
            break;
        case UiTweenProperty::ScaleX:
            n->anim_scale.x = std::max(0.0f, val);
            break;
        case UiTweenProperty::ScaleY:
            n->anim_scale.y = std::max(0.0f, val);
            break;
        case UiTweenProperty::Color:
            n->style.bg_color = UiColor::lerp(tw.desc.from_color, tw.desc.to_color, std::clamp(e, 0.0f, 1.0f));
            break;
        case UiTweenProperty::Progress:
            n->value = std::clamp(val, n->min_value, n->max_value);
            break;
    }
}

void UiAnimator::update(UiTree& tree, float scaled_dt, float unscaled_dt) {
    const float s_dt = (std::isfinite(scaled_dt) && scaled_dt > 0.0f) ? scaled_dt : 0.0f;
    const float u_dt = (std::isfinite(unscaled_dt) && unscaled_dt > 0.0f) ? unscaled_dt : 0.0f;

    std::vector<std::pair<std::function<void(UiNodeId)>, UiNodeId>> completed_cbs;
    std::vector<ActiveTween> survivors;
    survivors.reserve(active_.size());

    for (ActiveTween& tw : active_) {
        if (!tree.is_alive(tw.desc.target)) {
            continue;
        }
        const float dt = tw.desc.use_unscaled_time ? u_dt : s_dt;
        if (dt <= 0.0f) {
            survivors.push_back(std::move(tw));
            continue;
        }
        tw.elapsed += dt;

        if (tw.elapsed < tw.desc.delay) {
            apply_tween(tree, tw, tw.reverse ? 1.0f : 0.0f);
            survivors.push_back(std::move(tw));
            continue;
        }

        const float active_t = tw.elapsed - tw.desc.delay;
        if (tw.desc.duration <= 1e-6f) {
            apply_tween(tree, tw, 1.0f);
            if (tw.desc.on_complete) {
                completed_cbs.emplace_back(std::move(tw.desc.on_complete), tw.desc.target);
            }
            continue;
        }

        if (tw.desc.loop == UiTweenLoop::Once) {
            if (active_t >= tw.desc.duration) {
                apply_tween(tree, tw, 1.0f);
                if (tw.desc.on_complete) {
                    completed_cbs.emplace_back(std::move(tw.desc.on_complete), tw.desc.target);
                }
            } else {
                apply_tween(tree, tw, active_t / tw.desc.duration);
                survivors.push_back(std::move(tw));
            }
        } else if (tw.desc.loop == UiTweenLoop::Loop) {
            const float phase = std::fmod(active_t, tw.desc.duration) / tw.desc.duration;
            apply_tween(tree, tw, phase);
            survivors.push_back(std::move(tw));
        } else { // PingPong (fmod over 2*duration avoids float-cast-overflow UB on large elapsed times)
            const float period = 2.0f * tw.desc.duration;
            const float t_mod = std::fmod(active_t, period);
            const float u = (t_mod <= tw.desc.duration)
                ? (t_mod / tw.desc.duration)
                : (1.0f - (t_mod - tw.desc.duration) / tw.desc.duration);
            apply_tween(tree, tw, u);
            survivors.push_back(std::move(tw));
        }
    }

    active_ = std::move(survivors);

    // Invoke completion callbacks after list update so callbacks can safely start/cancel tweens
    for (auto& [cb, target] : completed_cbs) {
        if (cb) cb(target);
    }
}

} // namespace stratum::ui
