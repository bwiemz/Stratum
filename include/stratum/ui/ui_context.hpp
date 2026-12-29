#pragma once

#include "stratum/core/error.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/ui/font_atlas.hpp"
#include "stratum/ui/ui_animator.hpp"
#include "stratum/ui/ui_input.hpp"
#include "stratum/ui/ui_layout.hpp"
#include "stratum/ui/ui_tree.hpp"
#include "stratum/ui/ui_types.hpp"
#include "stratum/ui/ui_widgets.hpp"

#include <cstdint>

namespace stratum::ui {

// Complete pure-CPU runtime UI context owning the retained widget tree, SDF font atlas,
// responsive DPI scaler, focus/pointer input router, tween animator, and per-frame draw list.
// Zero Vulkan/SDL3 dependencies; testable standalone on CPU-only/ASan/TSan builds and
// uploaded to Vulkan via `UiRenderer` when rendering is enabled.
class UiContext {
public:
    UiContext() = default;
    ~UiContext() { shutdown(); }

    UiContext(const UiContext&) = delete;
    UiContext& operator=(const UiContext&) = delete;

    [[nodiscard]] Status init(uint32_t sdf_cell_size = 32u, float sdf_spread_px = 5.0f);
    void shutdown() noexcept;
    void clear_widgets() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }

    // Runs one complete UI frame:
    // 1. Advance tweens (scaled_dt for gameplay HUD, unscaled_dt for pause/menu animations).
    // 2. Solve responsive 2-pass layout at (screen_w, screen_h).
    // 3. Route pointer/keyboard/controller input and callbacks.
    // 4. Re-solve layout if callbacks mutated widget state, then emit clipped UiDrawList.
    void update(const platform::InputSystem& input,
                uint32_t screen_w,
                uint32_t screen_h,
                float scaled_dt,
                float unscaled_dt);

    // Pure layout + draw-list rebuild without processing input (useful for static frames/tests).
    void layout_and_build(uint32_t screen_w, uint32_t screen_h);

    // Deterministic simulation state hash over retained UI tree, focus/hover/active nodes,
    // animator state, and solved layout (independent of internal slot reuse).
    [[nodiscard]] uint64_t compute_state_hash() const;

    [[nodiscard]] UiTree& tree() noexcept { return tree_; }
    [[nodiscard]] const UiTree& tree() const noexcept { return tree_; }
    [[nodiscard]] FontAtlas& font() noexcept { return font_; }
    [[nodiscard]] const FontAtlas& font() const noexcept { return font_; }
    [[nodiscard]] UiScaler& scaler() noexcept { return scaler_; }
    [[nodiscard]] const UiScaler& scaler() const noexcept { return scaler_; }
    [[nodiscard]] UiInputRouter& input_router() noexcept { return input_router_; }
    [[nodiscard]] const UiInputRouter& input_router() const noexcept { return input_router_; }
    [[nodiscard]] UiAnimator& animator() noexcept { return animator_; }
    [[nodiscard]] const UiAnimator& animator() const noexcept { return animator_; }
    [[nodiscard]] const UiDrawList& draw_list() const noexcept { return draw_list_; }
    [[nodiscard]] float last_scale() const noexcept { return last_scale_; }

private:
    FontAtlas font_{};
    UiTree tree_{};
    UiScaler scaler_{};
    UiInputRouter input_router_{};
    UiAnimator animator_{};
    UiDrawList draw_list_{};
    float last_scale_ = 1.0f;
    bool initialized_ = false;
};

} // namespace stratum::ui
