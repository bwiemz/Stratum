#include "stratum/ui/ui_context.hpp"

#include <bit>
#include <cmath>
#include <string_view>
#include <vector>

namespace stratum::ui {

namespace {

constexpr uint64_t kUiFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kUiFnvPrime = 1099511628211ULL;

void hash_bytes(uint64_t& h, const void* ptr, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0u; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kUiFnvPrime;
    }
}

void hash_u32(uint64_t& h, uint32_t v) noexcept { hash_bytes(h, &v, sizeof(v)); }
void hash_u64(uint64_t& h, uint64_t v) noexcept { hash_bytes(h, &v, sizeof(v)); }
void hash_u8(uint64_t& h, uint8_t v) noexcept { hash_bytes(h, &v, sizeof(v)); }

void hash_f32(uint64_t& h, float v) noexcept {
    if (std::isnan(v)) {
        hash_u32(h, 0x7FC00000u);
        return;
    }
    if (v == 0.0f) v = 0.0f;
    hash_u32(h, std::bit_cast<uint32_t>(v));
}

void hash_str(uint64_t& h, std::string_view s) noexcept {
    hash_u64(h, static_cast<uint64_t>(s.size()));
    if (!s.empty()) {
        hash_bytes(h, s.data(), s.size());
    }
}

} // namespace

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

uint64_t UiContext::compute_state_hash() const {
    uint64_t h = kUiFnvOffset;
    hash_u8(h, initialized_ ? 1u : 0u);
    if (!initialized_) {
        return h;
    }
    hash_f32(h, last_scale_);
    hash_u64(h, static_cast<uint64_t>(animator_.active_count()));

    std::vector<UiNodeId> order;
    tree_.collect_preorder(order);
    hash_u64(h, static_cast<uint64_t>(order.size()));

    auto hash_node_ref = [&](UiNodeId id) {
        if (!id.is_valid()) {
            hash_u32(h, UINT32_MAX);
            return;
        }
        uint32_t ordinal = UINT32_MAX;
        for (size_t i = 0u; i < order.size(); ++i) {
            if (order[i] == id) {
                ordinal = static_cast<uint32_t>(i);
                break;
            }
        }
        hash_u32(h, ordinal);
    };
    hash_node_ref(input_router_.focused_node());
    hash_node_ref(input_router_.hovered_node());
    hash_node_ref(input_router_.active_node());

    for (UiNodeId id : order) {
        const UiNode* node = tree_.get(id);
        if (!node) continue;
        hash_u8(h, static_cast<uint8_t>(node->kind));
        hash_str(h, node->name);
        hash_u8(h, node->visible ? 1u : 0u);
        hash_u8(h, node->enabled ? 1u : 0u);
        hash_u8(h, node->focusable ? 1u : 0u);
        hash_u8(h, node->focused ? 1u : 0u);
        hash_u8(h, node->hovered ? 1u : 0u);
        hash_u8(h, node->pressed ? 1u : 0u);
        hash_u8(h, node->checked ? 1u : 0u);
        hash_f32(h, node->value);
        hash_str(h, node->text);
        hash_f32(h, node->anim_opacity);
        hash_f32(h, node->anim_offset.x);
        hash_f32(h, node->anim_offset.y);
        hash_f32(h, node->anim_scale.x);
        hash_f32(h, node->anim_scale.y);
        hash_f32(h, node->scroll_offset.x);
        hash_f32(h, node->scroll_offset.y);
        hash_f32(h, node->layout_rect.x);
        hash_f32(h, node->layout_rect.y);
        hash_f32(h, node->layout_rect.w);
        hash_f32(h, node->layout_rect.h);
    }
    return h;
}

} // namespace stratum::ui
