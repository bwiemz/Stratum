#include "stratum/ui/ui_input.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace stratum::ui {

namespace {

bool is_node_interactable(const UiTree& tree, UiNodeId id) noexcept {
    UiNodeId cur = id;
    while (cur.is_valid()) {
        const UiNode* n = tree.get(cur);
        if (!n || !n->visible || !n->enabled) {
            return false;
        }
        cur = n->parent;
    }
    return true;
}

bool is_node_focusable(const UiTree& tree, UiNodeId id) noexcept {
    const UiNode* n = tree.get(id);
    return n && n->focusable && is_node_interactable(tree, id) && !n->screen_rect.empty();
}

} // namespace

UiNodeId find_next_focus_node(const UiTree& tree,
                              UiNodeId current,
                              UiNavDirection dir) noexcept {
    const UiNode* cur = tree.get(current);
    if (!cur) {
        return {};
    }

    // 1. Honor explicit neighbor override if valid & focusable
    UiNodeId explicit_target{};
    switch (dir) {
        case UiNavDirection::Up:    explicit_target = cur->neighbors.up; break;
        case UiNavDirection::Down:  explicit_target = cur->neighbors.down; break;
        case UiNavDirection::Left:  explicit_target = cur->neighbors.left; break;
        case UiNavDirection::Right: explicit_target = cur->neighbors.right; break;
    }
    if (explicit_target.is_valid() && is_node_focusable(tree, explicit_target)) {
        return explicit_target;
    }

    // 2. Spatial directional half-plane search (primary_dist + 2.5 * orthogonal_dist)
    const Float2 orig = cur->screen_rect.center();
    std::vector<UiNodeId> all;
    tree.collect_preorder(all);

    UiNodeId best{};
    float best_score = std::numeric_limits<float>::max();

    for (UiNodeId cand_id : all) {
        if (cand_id == current || !is_node_focusable(tree, cand_id)) {
            continue;
        }
        const UiNode* cand = tree.get(cand_id);
        const Float2 pos = cand->screen_rect.center();
        const float dx = pos.x - orig.x;
        const float dy = pos.y - orig.y;

        float primary = 0.0f;
        float ortho = 0.0f;
        switch (dir) {
            case UiNavDirection::Up:    primary = -dy; ortho = std::abs(dx); break;
            case UiNavDirection::Down:  primary =  dy; ortho = std::abs(dx); break;
            case UiNavDirection::Left:  primary = -dx; ortho = std::abs(dy); break;
            case UiNavDirection::Right: primary =  dx; ortho = std::abs(dy); break;
        }
        if (primary <= 1.0f) {
            continue;
        }
        const float score = primary + 2.5f * ortho;
        if (score < best_score) {
            best_score = score;
            best = cand_id;
        }
    }

    return best;
}

void UiInputRouter::reset() noexcept {
    focused_id_ = {};
    hovered_id_ = {};
    active_id_ = {};
    prev_axis_left_ = false;
    prev_axis_right_ = false;
    prev_axis_up_ = false;
    prev_axis_down_ = false;
}

void UiInputRouter::sync_focus_flags(UiTree& tree) noexcept {
    std::vector<UiNodeId> all;
    tree.collect_preorder(all);
    for (UiNodeId id : all) {
        if (UiNode* n = tree.get(id)) {
            n->focused = (id == focused_id_);
            n->hovered = (id == hovered_id_);
            n->pressed = (id == active_id_);
        }
    }
}

void UiInputRouter::set_focus(UiTree& tree, UiNodeId target) noexcept {
    if (!target.is_valid()) {
        focused_id_ = {};
    } else if (is_node_focusable(tree, target)) {
        focused_id_ = target;
    }
    sync_focus_flags(tree);
}

UiNodeId UiInputRouter::first_focusable(const UiTree& tree) const noexcept {
    std::vector<UiNodeId> all;
    tree.collect_preorder(all);
    for (UiNodeId id : all) {
        if (is_node_focusable(tree, id)) {
            return id;
        }
    }
    return {};
}

UiNodeId UiInputRouter::hit_test(const UiTree& tree, float px, float py) const noexcept {
    // Walk in exact painter's order (identical to build_ui_draw_list); the last matching
    // interactable node drawn at (px, py) is topmost across all stacking contexts.
    UiNodeId hit{};

    auto visit = [&](auto& self, UiNodeId id, bool parent_enabled) -> void {
        const UiNode* n = tree.get(id);
        if (!n || !n->visible) return;
        const bool eff_enabled = parent_enabled && n->enabled;

        if (n->focusable && eff_enabled && n->clip_rect.contains(px, py) && n->screen_rect.contains(px, py)) {
            hit = id;
        }
        if (!n->children.empty()) {
            std::vector<UiNodeId> kids = n->children;
            std::stable_sort(kids.begin(), kids.end(), [&](UiNodeId a, UiNodeId b) {
                const UiNode* na = tree.get(a);
                const UiNode* nb = tree.get(b);
                return (na ? na->layout.z_order : 0) < (nb ? nb->layout.z_order : 0);
            });
            for (UiNodeId cid : kids) {
                self(self, cid, eff_enabled);
            }
        }
    };
    visit(visit, tree.root(), true);
    return hit;
}

bool UiInputRouter::navigate(UiTree& tree, UiNavDirection dir) noexcept {
    if (!is_node_focusable(tree, focused_id_)) {
        focused_id_ = first_focusable(tree);
        sync_focus_flags(tree);
        return focused_id_.is_valid();
    }
    const UiNodeId next = find_next_focus_node(tree, focused_id_, dir);
    if (next.is_valid() && next != focused_id_) {
        focused_id_ = next;
        sync_focus_flags(tree);
        return true;
    }
    return false;
}

bool UiInputRouter::cycle_focus(UiTree& tree, bool backwards) noexcept {
    std::vector<UiNodeId> all;
    tree.collect_preorder(all);
    std::vector<UiNodeId> focusables;
    for (UiNodeId id : all) {
        if (is_node_focusable(tree, id)) {
            focusables.push_back(id);
        }
    }
    if (focusables.empty()) {
        focused_id_ = {};
        sync_focus_flags(tree);
        return false;
    }
    auto it = std::find(focusables.begin(), focusables.end(), focused_id_);
    if (it == focusables.end()) {
        focused_id_ = backwards ? focusables.back() : focusables.front();
    } else {
        const size_t idx = static_cast<size_t>(std::distance(focusables.begin(), it));
        const size_t next_idx = backwards
            ? ((idx + focusables.size() - 1u) % focusables.size())
            : ((idx + 1u) % focusables.size());
        focused_id_ = focusables[next_idx];
    }
    sync_focus_flags(tree);
    return true;
}

bool UiInputRouter::process_input(UiTree& tree, const platform::InputSystem& input) {
    bool mutated = false;

    // Validate live handles in case nodes were destroyed or disabled
    if (focused_id_.is_valid() && !is_node_focusable(tree, focused_id_)) {
        focused_id_ = {};
    }
    if (active_id_.is_valid() && !is_node_focusable(tree, active_id_)) {
        active_id_ = {};
    }

    // 1. Mouse pointer hover, click & slider drag
    if (config_.enable_mouse) {
        const Float2 mp = input.mouse_position();
        hovered_id_ = hit_test(tree, mp.x, mp.y);

        if (input.just_mouse_button_pressed(1u)) {
            if (hovered_id_.is_valid()) {
                active_id_ = hovered_id_;
                focused_id_ = hovered_id_;
                mutated = true;
            } else {
                active_id_ = {};
            }
        }

        if (active_id_.is_valid() && input.is_mouse_button_pressed(1u)) {
            if (UiNode* act = tree.get(active_id_); act && act->kind == UiWidgetKind::Slider) {
                const float span = std::max(1e-6f, act->max_value - act->min_value);
                const float t = std::clamp(
                    (mp.x - act->screen_rect.x) / std::max(1.0f, act->screen_rect.w),
                    0.0f, 1.0f);
                const float nv = act->min_value + t * span;
                if (std::abs(nv - act->value) > 1e-6f) {
                    act->value = nv;
                    mutated = true;
                    auto cb = act->on_value_changed;
                    if (cb) cb(active_id_, nv);
                }
            }
        }

        if (input.just_mouse_button_released(1u)) {
            if (active_id_.is_valid() && active_id_ == hovered_id_) {
                if (UiNode* act = tree.get(active_id_)) {
                    if (act->kind == UiWidgetKind::Button) {
                        auto cb = act->on_click;
                        mutated = true;
                        if (cb) cb(active_id_);
                    } else if (act->kind == UiWidgetKind::Toggle) {
                        act->checked = !act->checked;
                        const bool v = act->checked;
                        auto cb = act->on_toggled;
                        mutated = true;
                        if (cb) cb(active_id_, v);
                    }
                }
            }
            active_id_ = {};
        }
    }

    // 2. Keyboard & Controller directional focus navigation + Confirm/Cancel + Slider stepping
    if (config_.enable_keyboard_gamepad) {
        const float ax = input.axis(platform::AxisId::MoveX);
        const float ay = input.axis(platform::AxisId::MoveY);
        const float dz = config_.stick_deadzone;

        const bool cur_left  = (ax < -dz);
        const bool cur_right = (ax >  dz);
        const bool cur_up    = (ay >  dz);
        const bool cur_down  = (ay < -dz);

        const bool trig_left =
            input.just_key_pressed(platform::scancode::kLeft) ||
            input.just_pressed(platform::ActionId::MoveLeft) ||
            (cur_left && !prev_axis_left_);
        const bool trig_right =
            input.just_key_pressed(platform::scancode::kRight) ||
            input.just_pressed(platform::ActionId::MoveRight) ||
            (cur_right && !prev_axis_right_);
        const bool trig_up =
            input.just_key_pressed(platform::scancode::kUp) ||
            input.just_pressed(platform::ActionId::MoveForward) ||
            (cur_up && !prev_axis_up_);
        const bool trig_down =
            input.just_key_pressed(platform::scancode::kDown) ||
            input.just_pressed(platform::ActionId::MoveBackward) ||
            (cur_down && !prev_axis_down_);

        prev_axis_left_ = cur_left;
        prev_axis_right_ = cur_right;
        prev_axis_up_ = cur_up;
        prev_axis_down_ = cur_down;

        const bool trig_tab = input.just_key_pressed(platform::scancode::kTab);
        const bool shift = input.has_mod(platform::KeyMod_Shift);

        const bool trig_confirm =
            input.just_key_pressed(platform::scancode::kReturn) ||
            input.just_key_pressed(platform::scancode::kSpace) ||
            input.just_pressed(platform::ActionId::Jump) ||
            // A left click triggers Fire too, but it is for the widget under the pointer and was handled above.
            (input.just_pressed(platform::ActionId::Fire) && !input.just_mouse_button_pressed(1u));

        const bool trig_cancel =
            input.just_key_pressed(platform::scancode::kEscape) ||
            input.just_pressed(platform::ActionId::Quit);

        if (trig_tab) {
            mutated |= cycle_focus(tree, shift);
        }

        // Focused Slider intercepts Left/Right for stepping value
        bool slider_consumed_lr = false;
        if ((trig_left || trig_right) && focused_id_.is_valid()) {
            if (UiNode* fn = tree.get(focused_id_); fn && fn->kind == UiWidgetKind::Slider && fn->enabled) {
                const float span = std::max(1e-6f, fn->max_value - fn->min_value);
                const float step = (std::isfinite(fn->step) && fn->step > 0.0f) ? fn->step : (span * 0.1f);
                const float delta = (trig_right ? step : -step);
                const float nv = std::clamp(fn->value + delta, fn->min_value, fn->max_value);
                if (std::abs(nv - fn->value) > 1e-6f) {
                    fn->value = nv;
                    mutated = true;
                    auto cb = fn->on_value_changed;
                    if (cb) cb(focused_id_, nv);
                }
                slider_consumed_lr = true;
            }
        }

        if (!slider_consumed_lr) {
            if (trig_left)  mutated |= navigate(tree, UiNavDirection::Left);
            if (trig_right) mutated |= navigate(tree, UiNavDirection::Right);
        }
        if (trig_up)   mutated |= navigate(tree, UiNavDirection::Up);
        if (trig_down) mutated |= navigate(tree, UiNavDirection::Down);

        if (trig_confirm) {
            if (!focused_id_.is_valid()) {
                focused_id_ = first_focusable(tree);
                mutated |= focused_id_.is_valid();
            } else if (UiNode* fn = tree.get(focused_id_); fn && fn->enabled) {
                if (fn->kind == UiWidgetKind::Button) {
                    auto cb = fn->on_click;
                    mutated = true;
                    if (cb) cb(focused_id_);
                } else if (fn->kind == UiWidgetKind::Toggle) {
                    fn->checked = !fn->checked;
                    const bool v = fn->checked;
                    auto cb = fn->on_toggled;
                    mutated = true;
                    if (cb) cb(focused_id_, v);
                }
            }
        }

        if (trig_cancel && on_cancel_) {
            auto cb = on_cancel_;
            mutated = true;
            cb();
        }
    }

    // Re-validate live handles in case user callbacks destroyed or disabled nodes
    if (focused_id_.is_valid() && !is_node_focusable(tree, focused_id_)) {
        focused_id_ = {};
    }
    if (active_id_.is_valid() && !is_node_focusable(tree, active_id_)) {
        active_id_ = {};
    }
    if (hovered_id_.is_valid() && !is_node_focusable(tree, hovered_id_)) {
        hovered_id_ = {};
    }

    sync_focus_flags(tree);
    return mutated;
}

} // namespace stratum::ui
