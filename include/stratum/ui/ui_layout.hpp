#pragma once

#include "stratum/core/math.hpp"
#include "stratum/ui/ui_types.hpp"

#include <cstdint>

namespace stratum::ui {

class FontAtlas;
class UiTree;

enum class ScaleMode : uint8_t {
    ConstantPixel = 0,
    ScaleWithScreenMin = 1,
    MatchWidth = 2,
    MatchHeight = 3,
    MatchBlend = 4,
};

struct UiScaler {
    Float2 reference_resolution{1280.0f, 720.0f};
    ScaleMode mode = ScaleMode::ScaleWithScreenMin;
    float match_weight = 0.5f; // 0 = width, 1 = height (for MatchBlend)
    float min_scale = 0.25f;
    float max_scale = 8.0f;

    [[nodiscard]] float compute_scale(float screen_w, float screen_h) const noexcept;
    [[nodiscard]] Float2 virtual_size(float screen_w, float screen_h) const noexcept;
};

enum class FlexDirection : uint8_t {
    None = 0,
    Row = 1,
    Column = 2,
};

enum class JustifyContent : uint8_t {
    Start = 0,
    Center = 1,
    End = 2,
    SpaceBetween = 3,
    SpaceAround = 4,
};

enum class AlignItems : uint8_t {
    Start = 0,
    Center = 1,
    End = 2,
    Stretch = 3,
};

struct UiLayoutProps {
    // Normalized [0, 1] anchors in parent content rect.
    // When anchor_min == anchor_max: positioned at anchor + offset_min with pivot & size.
    // When anchor_min != anchor_max: stretched between anchor edges inset by offset_min / offset_max.
    Float2 anchor_min{0.0f, 0.0f};
    Float2 anchor_max{0.0f, 0.0f};
    Float2 pivot{0.0f, 0.0f};
    Float2 offset_min{0.0f, 0.0f};
    Float2 offset_max{0.0f, 0.0f};
    Float2 size{100.0f, 40.0f};      // <= 0 enables content auto-measurement
    Float2 min_size{0.0f, 0.0f};
    Float2 max_size{0.0f, 0.0f};     // 0 = unbounded
    UiEdges margin{};
    UiEdges padding{};

    FlexDirection flex_direction = FlexDirection::None;
    JustifyContent justify = JustifyContent::Start;
    AlignItems align = AlignItems::Start;
    float gap = 0.0f;
    float flex_grow = 0.0f;
    bool flex_wrap = false;

    bool clip_children = false;
    int32_t z_order = 0;
};

// Executes 2-pass responsive layout (Measure bottom-up -> Arrange top-down) across `tree`,
// populating every node's `layout_rect` (virtual pixels), `screen_rect` (physical pixels),
// and intersected `clip_rect` (physical scissor rect). Returns the resolved scale factor.
float solve_ui_layout(UiTree& tree,
                      const FontAtlas& font,
                      uint32_t screen_w,
                      uint32_t screen_h,
                      const UiScaler& scaler);

} // namespace stratum::ui
