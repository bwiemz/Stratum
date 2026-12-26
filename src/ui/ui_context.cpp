#include "stratum/ui/ui_context.hpp"

namespace stratum::ui {

Status UiContext::init(uint32_t sdf_cell_size, float sdf_spread_px) {
    shutdown();
    if (auto st = font_.build_default_sdf(sdf_cell_size, sdf_spread_px); !st) {
        return st;
    }
    tree_.reset_with_root();
    input_router_.reset();
    animator_.clear();
    draw_list_.clear();
    last_scale_ = 1.0f;
    initialized_ = true;
    return {};
}

void UiContext::shutdown() noexcept {
    draw_list_.clear();
    animator_.clear();
    input_router_.reset();
    tree_.clear();
    font_.clear();
    last_scale_ = 1.0f;
    initialized_ = false;
}

void UiContext::clear_widgets() noexcept {
    draw_list_.clear();
    animator_.clear();
    input_router_.reset();
    if (initialized_) {
        tree_.reset_with_root();
    } else {
        tree_.clear();
    }
}

void UiContext::layout_and_build(uint32_t screen_w, uint32_t screen_h) {
    if (!initialized_) return;
    last_scale_ = solve_ui_layout(tree_, font_, screen_w, screen_h, scaler_);
    build_ui_draw_list(tree_, font_, last_scale_, screen_w, screen_h, draw_list_);
}

void UiContext::update(const platform::InputSystem& input,
                       uint32_t screen_w,
                       uint32_t screen_h,
                       float scaled_dt,
                       float unscaled_dt) {
    if (!initialized_) return;
    animator_.update(tree_, scaled_dt, unscaled_dt);
    last_scale_ = solve_ui_layout(tree_, font_, screen_w, screen_h, scaler_);
    if (input_router_.process_input(tree_, input)) {
        last_scale_ = solve_ui_layout(tree_, font_, screen_w, screen_h, scaler_);
    }
    build_ui_draw_list(tree_, font_, last_scale_, screen_w, screen_h, draw_list_);
}

} // namespace stratum::ui
