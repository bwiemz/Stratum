#include "stratum/core/memory.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/ui/font_atlas.hpp"
#include "stratum/ui/ui_animator.hpp"
#include "stratum/ui/ui_context.hpp"
#include "stratum/ui/ui_input.hpp"
#include "stratum/ui/ui_layout.hpp"
#include "stratum/ui/ui_tree.hpp"
#include "stratum/ui/ui_types.hpp"
#include "stratum/ui/ui_widgets.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace stratum;
using namespace stratum::ui;

STRATUM_TEST(sdf_font_atlas_generation_measurement_and_wrapping) {
    {
        FontAtlas atlas;
        STRATUM_EXPECT_TRUE(atlas.build_default_sdf(32u, 5.0f).has_value());
        STRATUM_EXPECT_TRUE(atlas.is_built());
        STRATUM_EXPECT_EQ(atlas.width(), 16u * 32u);
        STRATUM_EXPECT_EQ(atlas.height(), 6u * 32u);
        STRATUM_EXPECT_EQ(atlas.sdf_r8().size(), static_cast<size_t>(atlas.width()) * atlas.height());
        STRATUM_EXPECT_TRUE(MemoryTracker::stats(MemoryTag::UI).current_bytes > 0ULL);

        // Verify SDF distance field properties on inked glyph 'H':
        // interior values > 128, exterior values < 128, smooth non-binary gradient!
        const GlyphMetrics& gh = atlas.glyph('H');
        STRATUM_EXPECT_TRUE(gh.has_ink);
        const uint32_t x0 = static_cast<uint32_t>(std::lround(gh.u0 * static_cast<float>(atlas.width())));
        const uint32_t y0 = static_cast<uint32_t>(std::lround(gh.v0 * static_cast<float>(atlas.height())));
        uint8_t min_v = 255u;
        uint8_t max_v = 0u;
        uint32_t mid_count = 0u;
        for (uint32_t dy = 0; dy < atlas.cell_size(); ++dy) {
            for (uint32_t dx = 0; dx < atlas.cell_size(); ++dx) {
                const uint8_t v = atlas.sdf_r8()[(y0 + dy) * atlas.width() + (x0 + dx)];
                min_v = std::min(min_v, v);
                max_v = std::max(max_v, v);
                if (v > 20u && v < 235u) ++mid_count;
            }
        }
        STRATUM_EXPECT_TRUE(min_v < 80u);
        STRATUM_EXPECT_TRUE(max_v > 160u);
        STRATUM_EXPECT_TRUE(mid_count > 30u); // genuine smooth distance ramp, not hard 0/255 bitmap!

        // Proportional advance & kerning
        STRATUM_EXPECT_TRUE(atlas.glyph('M').advance_em > atlas.glyph('i').advance_em);
        STRATUM_EXPECT_TRUE(atlas.kerning_em('A', 'V') < 0.0f);
        STRATUM_EXPECT_NEAR(atlas.kerning_em('H', 'H'), 0.0f, 1e-6f);

        // Measurement & word wrapping
        const TextMeasurement m_single = atlas.measure_text("Hello Stratum World", 20.0f);
        STRATUM_EXPECT_EQ(m_single.line_count, 1u);
        STRATUM_EXPECT_TRUE(m_single.width > 120.0f);
        STRATUM_EXPECT_NEAR(m_single.height, 20.0f, 1e-3f);

        const TextMeasurement m_wrap = atlas.measure_text("Hello Stratum World Engine UI", 20.0f, 120.0f);
        STRATUM_EXPECT_TRUE(m_wrap.line_count >= 2u);
        STRATUM_EXPECT_TRUE(m_wrap.width <= 125.0f);
        STRATUM_EXPECT_TRUE(m_wrap.height > m_single.height);

        const TextMeasurement m_nl = atlas.measure_text("Line1\nLine2\nLine3", 16.0f);
        STRATUM_EXPECT_EQ(m_nl.line_count, 3u);

        // Quad emission emits SDF glyph commands
        UiDrawList dl;
        atlas.emit_text_quads(
            dl, "HUD 100%", UiRect{10, 10, 200, 32}, 20.0f, UiColor::white(),
            UiTextAlignH::Center, UiTextAlignV::Center, false, UiRect{0, 0, 1280, 720}, 0);
        dl.sync_tracked_memory();
        STRATUM_EXPECT_EQ(dl.commands().size(), 1u);
        STRATUM_EXPECT_TRUE(dl.commands()[0].is_sdf);
        // "HUD 100%" has 7 inked chars (space emits no quad) -> 7 * 4 = 28 vertices, 7 * 6 = 42 indices
        STRATUM_EXPECT_EQ(dl.vertices().size(), 28u);
        STRATUM_EXPECT_EQ(dl.indices().size(), 42u);
        STRATUM_EXPECT_EQ(dl.vertices()[0].flags, kUiFlagSdfGlyph);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::UI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(responsive_anchors_flex_and_dpi_scaling_720p_to_4k_and_ultrawide) {
    {
        UiContext ctx;
        STRATUM_EXPECT_TRUE(ctx.init().has_value());

        // Scaler modes check across 720p, 1080p, 4K, ultrawide
        UiScaler scaler{};
        scaler.reference_resolution = {1280.0f, 720.0f};
        scaler.mode = ScaleMode::ScaleWithScreenMin;
        STRATUM_EXPECT_NEAR(scaler.compute_scale(1280, 720), 1.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(scaler.compute_scale(1920, 1080), 1.5f, 1e-5f);
        STRATUM_EXPECT_NEAR(scaler.compute_scale(3840, 2160), 3.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(scaler.compute_scale(2560, 1080), 1.5f, 1e-5f); // ultrawide height-limited

        scaler.mode = ScaleMode::ConstantPixel;
        STRATUM_EXPECT_NEAR(scaler.compute_scale(3840, 2160), 1.0f, 1e-5f);
        scaler.mode = ScaleMode::MatchWidth;
        STRATUM_EXPECT_NEAR(scaler.compute_scale(2560, 1080), 2.0f, 1e-5f);
        scaler.mode = ScaleMode::MatchHeight;
        STRATUM_EXPECT_NEAR(scaler.compute_scale(2560, 1080), 1.5f, 1e-5f);
        scaler.mode = ScaleMode::MatchBlend;
        scaler.match_weight = 0.5f;
        STRATUM_EXPECT_NEAR(scaler.compute_scale(2560, 1080), std::sqrt(3.0f), 1e-4f);

        ctx.scaler().reference_resolution = {1280.0f, 720.0f};
        ctx.scaler().mode = ScaleMode::ScaleWithScreenMin;

        // 1. Stretched top banner: anchor_min=(0,0), anchor_max=(1,0), offset_min=(20,10), offset_max=(20,0), height=50
        const UiNodeId header = ctx.tree().create_panel("Header");
        if (auto* n = ctx.tree().get(header)) {
            n->layout.anchor_min = {0.0f, 0.0f};
            n->layout.anchor_max = {1.0f, 0.0f};
            n->layout.offset_min = {20.0f, 10.0f};
            n->layout.offset_max = {20.0f, 0.0f};
            n->layout.size = {0.0f, 50.0f};
            n->layout.padding = UiEdges::symmetric(10.0f, 5.0f);
            n->layout.flex_direction = FlexDirection::Row;
            n->layout.gap = 10.0f;
            n->layout.align = AlignItems::Center;
        }

        // Flex children inside header: fixed 100px left + flex_grow=1 middle + fixed 100px right
        const UiNodeId left_box = ctx.tree().create_panel("LeftBox", header);
        ctx.tree().get(left_box)->layout.size = {100.0f, 30.0f};

        const UiNodeId grow_box = ctx.tree().create_panel("GrowBox", header);
        ctx.tree().get(grow_box)->layout.size = {50.0f, 30.0f};
        ctx.tree().get(grow_box)->layout.flex_grow = 1.0f;

        const UiNodeId right_box = ctx.tree().create_panel("RightBox", header);
        ctx.tree().get(right_box)->layout.size = {100.0f, 30.0f};

        // 2. Bottom-right anchored minimap (pivot = {1, 1}, inset 16px from bottom-right)
        const UiNodeId minimap = ctx.tree().create_panel("Minimap");
        if (auto* n = ctx.tree().get(minimap)) {
            n->layout.anchor_min = {1.0f, 1.0f};
            n->layout.anchor_max = {1.0f, 1.0f};
            n->layout.pivot = {1.0f, 1.0f};
            n->layout.offset_min = {-16.0f, -16.0f};
            n->layout.size = {180.0f, 180.0f};
        }

        // Solve at 720p (scale = 1.0)
        ctx.layout_and_build(1280, 720);
        STRATUM_EXPECT_NEAR(ctx.last_scale(), 1.0f, 1e-5f);
        const UiRect hdr_720 = ctx.tree().get(header)->screen_rect;
        STRATUM_EXPECT_NEAR(hdr_720.x, 20.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(hdr_720.y, 10.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(hdr_720.w, 1240.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(hdr_720.h, 50.0f, 1e-3f);

        // Header inner content width = 1240 - 20 = 1220; 2 gaps = 20; left=100, right=100 -> grow = 1000!
        const UiRect gb_720 = ctx.tree().get(grow_box)->screen_rect;
        STRATUM_EXPECT_NEAR(gb_720.w, 1000.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(ctx.tree().get(right_box)->screen_rect.right(), 1250.0f, 1e-2f);

        const UiRect mm_720 = ctx.tree().get(minimap)->screen_rect;
        STRATUM_EXPECT_NEAR(mm_720.right(), 1280.0f - 16.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(mm_720.bottom(), 720.0f - 16.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(mm_720.w, 180.0f, 1e-3f);

        // Solve at 4K (3840x2160, scale = 3.0) -> every physical coordinate scales exactly 3x!
        ctx.layout_and_build(3840, 2160);
        STRATUM_EXPECT_NEAR(ctx.last_scale(), 3.0f, 1e-5f);
        const UiRect hdr_4k = ctx.tree().get(header)->screen_rect;
        STRATUM_EXPECT_NEAR(hdr_4k.x, 60.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(hdr_4k.w, 3720.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(hdr_4k.h, 150.0f, 1e-2f);

        const UiRect mm_4k = ctx.tree().get(minimap)->screen_rect;
        STRATUM_EXPECT_NEAR(mm_4k.right(), 3840.0f - 48.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(mm_4k.bottom(), 2160.0f - 48.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(mm_4k.w, 540.0f, 1e-2f);

        // Solve at 2560x1080 ultrawide (scale = 1.5) -> stretched header spans full ultrawide & minimap sticks to corner!
        ctx.layout_and_build(2560, 1080);
        STRATUM_EXPECT_NEAR(ctx.last_scale(), 1.5f, 1e-5f);
        STRATUM_EXPECT_NEAR(ctx.tree().get(header)->screen_rect.w, 2560.0f - 60.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(ctx.tree().get(minimap)->screen_rect.right(), 2560.0f - 24.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(ctx.tree().get(minimap)->screen_rect.bottom(), 1080.0f - 24.0f, 1e-2f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(nineslice_exact_nine_quads_and_border_clamping) {
    {
        UiNineSlice ns{};
        ns.border_px = {12.0f, 10.0f, 14.0f, 8.0f};
        ns.border_uv = {0.2f, 0.2f, 0.2f, 0.2f};
        ns.texture_id = 42ULL;

        auto verify_nineslice_corners = [&](UiRect dest, float scale,
                                            float exp_l, float exp_t, float exp_r, float exp_b) {
            UiDrawList dl;
            emit_nineslice_quads(dl, dest, ns, scale, UiColor::white(), UiColor::white(),
                                 UiRect{0, 0, 4096, 4096}, 0);
            dl.sync_tracked_memory();
            // Exactly 9 quads -> 36 vertices, 54 indices, 1 coalesced command!
            STRATUM_EXPECT_EQ(dl.vertices().size(), 36u);
            STRATUM_EXPECT_EQ(dl.indices().size(), 54u);
            STRATUM_EXPECT_EQ(dl.commands().size(), 1u);
            STRATUM_EXPECT_EQ(dl.commands()[0].texture_id, 42ULL);

            auto quad_rect = [&](size_t q) -> UiRect {
                const UiVertex& v0 = dl.vertices()[q * 4u + 0u];
                const UiVertex& v2 = dl.vertices()[q * 4u + 2u];
                return UiRect{v0.pos[0], v0.pos[1], v2.pos[0] - v0.pos[0], v2.pos[1] - v0.pos[1]};
            };

            // Top-left (q=0), Top-right (q=2), Center (q=4), Bottom-left (q=6), Bottom-right (q=8)
            const UiRect tl = quad_rect(0);
            const UiRect tr = quad_rect(2);
            const UiRect ct = quad_rect(4);
            const UiRect bl = quad_rect(6);
            const UiRect br = quad_rect(8);

            STRATUM_EXPECT_NEAR(tl.w, exp_l, 1e-3f);
            STRATUM_EXPECT_NEAR(tl.h, exp_t, 1e-3f);
            STRATUM_EXPECT_NEAR(tr.w, exp_r, 1e-3f);
            STRATUM_EXPECT_NEAR(tr.h, exp_t, 1e-3f);
            STRATUM_EXPECT_NEAR(bl.w, exp_l, 1e-3f);
            STRATUM_EXPECT_NEAR(bl.h, exp_b, 1e-3f);
            STRATUM_EXPECT_NEAR(br.w, exp_r, 1e-3f);
            STRATUM_EXPECT_NEAR(br.h, exp_b, 1e-3f);
            STRATUM_EXPECT_NEAR(ct.w, dest.w - exp_l - exp_r, 1e-3f);
            STRATUM_EXPECT_NEAR(ct.h, dest.h - exp_t - exp_b, 1e-3f);
        };

        // Corners stay unstretched regardless of panel size (100x80 vs 400x300)!
        verify_nineslice_corners(UiRect{10, 20, 100, 80}, 1.0f, 12, 10, 14, 8);
        verify_nineslice_corners(UiRect{10, 20, 400, 300}, 1.0f, 12, 10, 14, 8);
        verify_nineslice_corners(UiRect{10, 20, 600, 400}, 2.0f, 24, 20, 28, 16);

        // Undersized rect (13x9) clamps borders proportionally without inverting quads!
        UiDrawList small_dl;
        emit_nineslice_quads(small_dl, UiRect{0, 0, 13, 9}, ns, 1.0f,
                             UiColor::white(), UiColor::white(), UiRect{0, 0, 100, 100}, 0);
        small_dl.sync_tracked_memory();
        STRATUM_EXPECT_TRUE(small_dl.vertices().size() >= 16u);
        for (size_t q = 0; q < small_dl.vertices().size() / 4u; ++q) {
            const UiVertex& v0 = small_dl.vertices()[q * 4u + 0u];
            const UiVertex& v2 = small_dl.vertices()[q * 4u + 2u];
            STRATUM_EXPECT_TRUE(v2.pos[0] > v0.pos[0]);
            STRATUM_EXPECT_TRUE(v2.pos[1] > v0.pos[1]);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// The left mouse button also triggers the Fire action, and Fire confirms the focused widget on a controller.
STRATUM_TEST(a_mouse_click_presses_only_the_button_under_the_pointer) {
    {
        UiContext ctx;
        STRATUM_EXPECT_TRUE(ctx.init().has_value());
        int clicks = 0;
        const UiNodeId btn = ctx.tree().create_button("Btn", "Save");
        if (auto* n = ctx.tree().get(btn)) {
            n->layout.offset_min = {100, 100};
            n->layout.size = {160, 44};
            n->on_click = [&](UiNodeId) { ++clicks; };
        }
        platform::InputSystem inp;
        ctx.layout_and_build(1280, 720);
        ctx.input_router().set_focus(ctx.tree(), btn);
        const auto click_at = [&](float x, float y) {
            for (const bool down : {true, false}) {
                inp.begin_frame();
                inp.on_sdl_mouse_motion(0.0f, 0.0f, x, y);
                inp.on_sdl_mouse_button(1u, down);
                ctx.update(inp, 1280, 720, 0.016f, 0.016f);
            }
        };
        click_at(900.0f, 600.0f); // empty space
        STRATUM_EXPECT_EQ(clicks, 0);
        click_at(150.0f, 120.0f);
        STRATUM_EXPECT_EQ(clicks, 1);

        inp.begin_frame();
        inp.inject_action(platform::ActionId::Fire, true); // a controller button
        ctx.update(inp, 1280, 720, 0.016f, 0.016f);
        STRATUM_EXPECT_EQ(clicks, 2);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(mouse_keyboard_and_controller_focus_navigation_and_widgets) {
    {
        UiContext ctx;
        STRATUM_EXPECT_TRUE(ctx.init().has_value());

        int btn_tl_clicks = 0;
        int btn_tr_clicks = 0;
        float slider_val = 0.5f;
        bool toggle_val = false;
        int cancel_count = 0;

        // 2x2 interactive widget grid + disabled widget
        const UiNodeId btn_tl = ctx.tree().create_button("BtnTL", "Play");
        if (auto* n = ctx.tree().get(btn_tl)) {
            n->layout.offset_min = {100, 100};
            n->layout.size = {160, 44};
            n->on_click = [&](UiNodeId) { ++btn_tl_clicks; };
        }

        const UiNodeId btn_tr = ctx.tree().create_button("BtnTR", "Options");
        if (auto* n = ctx.tree().get(btn_tr)) {
            n->layout.offset_min = {340, 100};
            n->layout.size = {160, 44};
            n->on_click = [&](UiNodeId) { ++btn_tr_clicks; };
        }

        const UiNodeId slider_bl = ctx.tree().create_slider("SliderBL", 0.0f, 1.0f, 0.5f);
        if (auto* n = ctx.tree().get(slider_bl)) {
            n->layout.offset_min = {100, 220};
            n->layout.size = {180, 30};
            n->step = 0.1f;
            n->on_value_changed = [&](UiNodeId, float v) { slider_val = v; };
        }

        const UiNodeId toggle_br = ctx.tree().create_toggle("ToggleBR", "Subtitles", false);
        if (auto* n = ctx.tree().get(toggle_br)) {
            n->layout.offset_min = {340, 220};
            n->layout.size = {180, 32};
            n->on_toggled = [&](UiNodeId, bool c) { toggle_val = c; };
        }

        const UiNodeId btn_disabled = ctx.tree().create_button("BtnDis", "Locked");
        if (auto* n = ctx.tree().get(btn_disabled)) {
            n->layout.offset_min = {580, 100};
            n->layout.size = {140, 44};
            n->enabled = false;
        }

        ctx.input_router().set_cancel_callback([&]() { ++cancel_count; });

        platform::InputSystem inp;
        ctx.layout_and_build(1280, 720);
        ctx.input_router().set_focus(ctx.tree(), btn_tl);
        STRATUM_EXPECT_EQ(ctx.input_router().focused_node(), btn_tl);

        // 1. Directional Right -> moves focus BtnTL -> BtnTR (disabled BtnDis not skipped onto)
        inp.begin_frame();
        inp.inject_key(platform::scancode::kRight, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(ctx.input_router().focused_node(), btn_tr);

        // Confirm activates BtnTR
        inp.begin_frame();
        inp.inject_key(platform::scancode::kRight, false);
        inp.inject_key(platform::scancode::kReturn, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(btn_tr_clicks, 1);

        // Directional Down -> moves focus BtnTR -> ToggleBR; Confirm flips toggle!
        inp.begin_frame();
        inp.inject_key(platform::scancode::kReturn, false);
        inp.inject_action(platform::ActionId::MoveBackward, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(ctx.input_router().focused_node(), toggle_br);

        inp.begin_frame();
        inp.inject_action(platform::ActionId::MoveBackward, false);
        inp.inject_action(platform::ActionId::Jump, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(toggle_val);
        STRATUM_EXPECT_TRUE(ctx.tree().get(toggle_br)->checked);

        // Controller analog stick Left -> moves ToggleBR -> SliderBL
        inp.begin_frame();
        inp.inject_action(platform::ActionId::Jump, false);
        inp.inject_axis(platform::AxisId::MoveX, -0.9f);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(ctx.input_router().focused_node(), slider_bl);

        // Focused Slider intercepts Right/Left to step value!
        inp.begin_frame();
        inp.inject_axis(platform::AxisId::MoveX, 0.9f);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(ctx.input_router().focused_node(), slider_bl);
        STRATUM_EXPECT_NEAR(slider_val, 0.6f, 1e-4f);

        // Tab cycling skips disabled button cleanly & Escape triggers cancel
        inp.begin_frame();
        inp.inject_axis(platform::AxisId::MoveX, 0.0f);
        inp.inject_key(platform::scancode::kTab, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(ctx.input_router().focused_node(), toggle_br);

        // Release Tab on one frame, then press Tab again -> wraps back to BtnTL skipping BtnDis!
        inp.begin_frame();
        inp.inject_key(platform::scancode::kTab, false);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);

        inp.begin_frame();
        inp.inject_key(platform::scancode::kTab, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(ctx.input_router().focused_node(), btn_tl); // wrapped skipping BtnDis!

        // Mouse click on BtnTL + mouse drag on SliderBL
        inp.begin_frame();
        inp.inject_key(platform::scancode::kTab, false);
        inp.inject_key(platform::scancode::kEscape, true);
        inp.inject_mouse_position(150.0f, 120.0f);
        inp.inject_mouse_button(1u, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(cancel_count, 1);

        inp.begin_frame();
        inp.inject_key(platform::scancode::kEscape, false);
        inp.inject_mouse_button(1u, false);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(btn_tl_clicks, 1);

        // Drag slider to 75% width (x = 100 + 180 * 0.75 = 235)
        inp.begin_frame();
        inp.inject_mouse_position(235.0f, 235.0f);
        inp.inject_mouse_button(1u, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_NEAR(slider_val, 0.75f, 1e-3f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(tweens_easing_looping_and_unscaled_pause_time) {
    // Pure easing endpoints & EaseOutBack overshoot
    for (UiEasing e : {UiEasing::Linear, UiEasing::EaseInQuad, UiEasing::EaseOutQuad,
                       UiEasing::EaseInOutCubic, UiEasing::EaseOutBack}) {
        STRATUM_EXPECT_NEAR(evaluate_easing(e, 0.0f), 0.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(evaluate_easing(e, 1.0f), 1.0f, 1e-5f);
    }
    STRATUM_EXPECT_TRUE(evaluate_easing(UiEasing::EaseOutBack, 0.7f) > 1.0f);
    STRATUM_EXPECT_NEAR(evaluate_easing(UiEasing::EaseInQuad, 0.5f), 0.25f, 1e-5f);
    STRATUM_EXPECT_NEAR(evaluate_easing(UiEasing::EaseOutQuad, 0.5f), 0.75f, 1e-5f);

    {
        UiContext ctx;
        STRATUM_EXPECT_TRUE(ctx.init().has_value());

        const UiNodeId pause_panel = ctx.tree().create_panel("PauseMenu");
        const UiNodeId hud_bar = ctx.tree().create_progress_bar("GameplayBar", 0.0f);
        ctx.tree().get(pause_panel)->anim_opacity = 0.0f;
        ctx.tree().get(pause_panel)->anim_offset = {0.0f, -80.0f};

        int pause_done = 0;
        UiTweenDesc fade{};
        fade.target = pause_panel;
        fade.property = UiTweenProperty::Opacity;
        fade.from_value = 0.0f;
        fade.to_value = 1.0f;
        fade.duration = 0.25f;
        fade.easing = UiEasing::EaseOutQuad;
        fade.use_unscaled_time = true; // Must run while game is paused!
        fade.on_complete = [&](UiNodeId) { ++pause_done; };
        (void)ctx.animator().start(fade);

        UiTweenDesc slide{};
        slide.target = pause_panel;
        slide.property = UiTweenProperty::OffsetY;
        slide.from_value = -80.0f;
        slide.to_value = 0.0f;
        slide.duration = 0.25f;
        slide.easing = UiEasing::EaseOutBack;
        slide.use_unscaled_time = true;
        (void)ctx.animator().start(slide);

        UiTweenDesc scaled_bar{};
        scaled_bar.target = hud_bar;
        scaled_bar.property = UiTweenProperty::Progress;
        scaled_bar.from_value = 0.0f;
        scaled_bar.to_value = 1.0f;
        scaled_bar.duration = 0.25f;
        scaled_bar.easing = UiEasing::Linear;
        scaled_bar.use_unscaled_time = false; // Must freeze while game is paused!
        (void)ctx.animator().start(scaled_bar);

        platform::InputSystem inp;
        // Simulate 20 paused frames (scaled_dt = 0.0, unscaled_dt = 1/60s -> 0.333s total)
        for (int f = 0; f < 20; ++f) {
            ctx.update(inp, 1280, 720, 0.0f, 1.0f / 60.0f);
        }

        STRATUM_EXPECT_EQ(pause_done, 1);
        STRATUM_EXPECT_NEAR(ctx.tree().get(pause_panel)->anim_opacity, 1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(ctx.tree().get(pause_panel)->anim_offset.y, 0.0f, 1e-4f);
        // Gameplay tween MUST still be frozen at 0.0!
        STRATUM_EXPECT_NEAR(ctx.tree().get(hud_bar)->value, 0.0f, 1e-5f);
        STRATUM_EXPECT_EQ(ctx.animator().active_count(), 1u);

        // Unpause -> scaled tween advances & completes!
        for (int f = 0; f < 20; ++f) {
            ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        }
        STRATUM_EXPECT_NEAR(ctx.tree().get(hud_bar)->value, 1.0f, 1e-4f);
        STRATUM_EXPECT_EQ(ctx.animator().active_count(), 0u);

        // PingPong loop check
        UiTweenDesc pp{};
        pp.target = pause_panel;
        pp.property = UiTweenProperty::ScaleX;
        pp.from_value = 1.0f;
        pp.to_value = 1.5f;
        pp.duration = 0.5f;
        pp.easing = UiEasing::Linear;
        pp.loop = UiTweenLoop::PingPong;
        pp.use_unscaled_time = true;
        const UiTweenHandle hpp = ctx.animator().start(pp);
        ctx.update(inp, 1280, 720, 0.0f, 0.5f);  // peak at 0.5s -> 1.5
        STRATUM_EXPECT_NEAR(ctx.tree().get(pause_panel)->anim_scale.x, 1.5f, 1e-3f);
        ctx.update(inp, 1280, 720, 0.0f, 0.25f); // halfway back -> 1.25
        STRATUM_EXPECT_NEAR(ctx.tree().get(pause_panel)->anim_scale.x, 1.25f, 1e-3f);
        STRATUM_EXPECT_TRUE(ctx.animator().cancel(hpp));
        STRATUM_EXPECT_FALSE(ctx.animator().is_active(hpp));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scissor_clip_hierarchy_z_order_and_zero_leak_teardown) {
    {
        UiContext ctx;
        STRATUM_EXPECT_TRUE(ctx.init().has_value());

        // Nested clip containers: outer [50, 50, 300, 300], inner [200, 200, 300, 300]
        // Intersection MUST be [200, 200, 150, 150]!
        const UiNodeId outer = ctx.tree().create_panel("OuterClip");
        if (auto* n = ctx.tree().get(outer)) {
            n->layout.offset_min = {50, 50};
            n->layout.size = {300, 300};
            n->layout.clip_children = true;
        }
        const UiNodeId inner = ctx.tree().create_panel("InnerClip", outer);
        if (auto* n = ctx.tree().get(inner)) {
            n->layout.offset_min = {150, 150}; // world = (200, 200)
            n->layout.size = {300, 300};
            n->layout.clip_children = true;
        }
        const UiNodeId leaf = ctx.tree().create_panel("ClippedLeaf", inner);
        if (auto* n = ctx.tree().get(leaf)) {
            n->layout.offset_min = {10, 10};
            n->layout.size = {200, 200};
            n->layout.z_order = 5;
        }

        // Z-order test on sibling panels
        const UiNodeId back = ctx.tree().create_panel("BackZ");
        ctx.tree().get(back)->layout.z_order = 20;
        ctx.tree().get(back)->style.bg_color = UiColor::from_rgba8(255, 0, 0, 255);

        const UiNodeId front = ctx.tree().create_panel("FrontZ");
        ctx.tree().get(front)->layout.z_order = -5;
        ctx.tree().get(front)->style.bg_color = UiColor::from_rgba8(0, 255, 0, 255);

        ctx.layout_and_build(1280, 720);

        const UiRect leaf_clip = ctx.tree().get(leaf)->clip_rect;
        STRATUM_EXPECT_NEAR(leaf_clip.x, 200.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(leaf_clip.y, 200.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(leaf_clip.w, 150.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(leaf_clip.h, 150.0f, 1e-3f);

        // Verify z=-5 command precedes z=20 command in draw list!
        int idx_neg = -1;
        int idx_pos = -1;
        const auto& cmds = ctx.draw_list().commands();
        for (size_t i = 0; i < cmds.size(); ++i) {
            if (cmds[i].z_order == -5 && idx_neg < 0) idx_neg = static_cast<int>(i);
            if (cmds[i].z_order == 20 && idx_pos < 0) idx_pos = static_cast<int>(i);
        }
        STRATUM_EXPECT_TRUE(idx_neg >= 0 && idx_pos >= 0 && idx_neg < idx_pos);

        // Destroy node + verify stale handle invalidation & parent cycle rejection
        STRATUM_EXPECT_FALSE(ctx.tree().set_parent(outer, leaf)); // cycle rejected!
        STRATUM_EXPECT_TRUE(ctx.tree().destroy_node(outer));
        STRATUM_EXPECT_FALSE(ctx.tree().is_alive(outer));
        STRATUM_EXPECT_FALSE(ctx.tree().is_alive(inner));
        STRATUM_EXPECT_FALSE(ctx.tree().is_alive(leaf));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::UI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(adversarial_edge_cases_non_ascii_clamping_clip_hittest_neighbors_and_scrollview) {
    {
        UiContext ctx;
        STRATUM_EXPECT_TRUE(ctx.init().has_value());

        // 1. Non-ASCII / negative char / control chars & super-long word after short word wrap safely
        const std::string weird = "Hi \xC3\xA9\xFF\x01 SUPERLONGUNBREAKABLETOKEN123456";
        const auto lines = ctx.font().wrap_text(weird, 18.0f, 90.0f);
        STRATUM_EXPECT_TRUE(lines.size() >= 3u);
        for (const auto& ln : lines) {
            STRATUM_EXPECT_TRUE(std::isfinite(ln.width));
            STRATUM_EXPECT_TRUE(ln.width <= 95.0f);
        }
        const auto nan_meas = ctx.font().measure_text("Test", std::numeric_limits<float>::quiet_NaN(),
                                                      std::numeric_limits<float>::quiet_NaN(),
                                                      std::numeric_limits<float>::quiet_NaN());
        STRATUM_EXPECT_TRUE(std::isfinite(nan_meas.width) && std::isfinite(nan_meas.height));

        // 2. Inverted / NaN UiScaler bounds never trigger std::clamp UB
        UiScaler bad_scaler{};
        bad_scaler.min_scale = 0.01f;
        bad_scaler.max_scale = 0.02f;
        const float clamped_s = bad_scaler.compute_scale(1920.0f, 1080.0f);
        STRATUM_EXPECT_TRUE(std::isfinite(clamped_s) && clamped_s >= 0.05f);

        // 3. Very narrow Slider & tiny Toggle emit quads cleanly without std::clamp UB
        const UiNodeId tiny_slider = ctx.tree().create_slider("TinySlider", 0.0f, 1.0f, 0.5f);
        ctx.tree().get(tiny_slider)->layout.offset_min = {10, 10};
        ctx.tree().get(tiny_slider)->layout.size = {12, 8};
        const UiNodeId tiny_toggle = ctx.tree().create_toggle("TinyToggle", "X", true);
        ctx.tree().get(tiny_toggle)->layout.offset_min = {30, 10};
        ctx.tree().get(tiny_toggle)->layout.size = {8, 6};

        // 4. Clipped ScrollView: child scrolled outside viewport MUST NOT receive mouse hit_test
        const UiNodeId sv = ctx.tree().create_node(UiWidgetKind::ScrollView, "Scroll");
        ctx.tree().get(sv)->layout.offset_min = {100, 100};
        ctx.tree().get(sv)->layout.size = {120, 60};
        ctx.tree().get(sv)->scroll_offset = {0.0f, 80.0f};
        const UiNodeId sv_btn = ctx.tree().create_button("ScrollBtn", "Hidden", sv);
        ctx.tree().get(sv_btn)->layout.offset_min = {0, 0};
        ctx.tree().get(sv_btn)->layout.size = {100, 40}; // shifted to y=20 (outside ScrollView [100..160])

        // 5. Disabled parent blocks child hit_test and focus
        const UiNodeId dis_parent = ctx.tree().create_panel("DisabledParent");
        ctx.tree().get(dis_parent)->layout.offset_min = {300, 100};
        ctx.tree().get(dis_parent)->layout.size = {160, 80};
        ctx.tree().get(dis_parent)->enabled = false;
        const UiNodeId dis_child = ctx.tree().create_button("ChildOfDisabled", "NoHit", dis_parent);
        ctx.tree().get(dis_child)->layout.offset_min = {10, 10};
        ctx.tree().get(dis_child)->layout.size = {120, 40};

        // 6. Explicit UiFocusNeighbors override + self-destroying on_click callback!
        const UiNodeId nav_a = ctx.tree().create_button("NavA", "A");
        ctx.tree().get(nav_a)->layout.offset_min = {500, 100};
        ctx.tree().get(nav_a)->layout.size = {100, 40};
        const UiNodeId nav_b = ctx.tree().create_button("NavB", "B");
        ctx.tree().get(nav_b)->layout.offset_min = {500, 300}; // spatially below, NOT right!
        ctx.tree().get(nav_b)->layout.size = {100, 40};
        ctx.tree().get(nav_a)->neighbors.right = nav_b; // explicit override!

        bool destroyed_self = false;
        ctx.tree().get(nav_b)->on_click = [&](UiNodeId self_id) {
            destroyed_self = ctx.tree().destroy_node(self_id);
        };

        ctx.layout_and_build(1280, 720);
        STRATUM_EXPECT_FALSE(ctx.input_router().hit_test(ctx.tree(), 140.0f, 40.0f).is_valid());  // clipped ScrollBtn!
        STRATUM_EXPECT_FALSE(ctx.input_router().hit_test(ctx.tree(), 350.0f, 130.0f).is_valid()); // disabled parent!

        // Explicit neighbor Right jumps from NavA -> NavB, then Confirm destroys NavB cleanly!
        ctx.input_router().set_focus(ctx.tree(), nav_a);
        platform::InputSystem inp;
        inp.begin_frame();
        inp.inject_key(platform::scancode::kRight, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(ctx.input_router().focused_node(), nav_b);

        inp.begin_frame();
        inp.inject_key(platform::scancode::kRight, false);
        inp.inject_key(platform::scancode::kReturn, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(destroyed_self);
        STRATUM_EXPECT_FALSE(ctx.tree().is_alive(nav_b));
        STRATUM_EXPECT_FALSE(ctx.input_router().focused_node().is_valid()); // cleared safely!

        // 7. Paused duration=0 scaled tween stays frozen when scaled_dt==0, and large-time PingPong has 0 UB
        int instant_done = 0;
        UiTweenDesc inst{};
        inst.target = nav_a;
        inst.property = UiTweenProperty::Opacity;
        inst.from_value = 0.0f;
        inst.to_value = 1.0f;
        inst.duration = 0.0f;
        inst.use_unscaled_time = false;
        inst.on_complete = [&](UiNodeId) { ++instant_done; };
        (void)ctx.animator().start(inst);
        ctx.animator().update(ctx.tree(), 0.0f, 0.5f); // paused!
        STRATUM_EXPECT_EQ(instant_done, 0);
        ctx.animator().update(ctx.tree(), 0.016f, 0.016f); // unpaused!
        STRATUM_EXPECT_EQ(instant_done, 1);

        UiTweenDesc big_pp{};
        big_pp.target = nav_a;
        big_pp.property = UiTweenProperty::OffsetX;
        big_pp.from_value = 0.0f;
        big_pp.to_value = 10.0f;
        big_pp.duration = 0.01f;
        big_pp.loop = UiTweenLoop::PingPong;
        (void)ctx.animator().start(big_pp);
        ctx.animator().update(ctx.tree(), 1e12f, 1e12f); // huge elapsed -> no float-cast-overflow UB!
        STRATUM_EXPECT_TRUE(std::isfinite(ctx.tree().get(nav_a)->anim_offset.x));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::UI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(regression_anim_transform_propagation_stacking_hittest_nineslice_tint_and_padded_wrap) {
    {
        UiContext ctx;
        STRATUM_EXPECT_TRUE(ctx.init().has_value());
        ctx.scaler().mode = ScaleMode::ConstantPixel;

        // --- Regression 1: Parent anim_offset & anim_scale propagate to children, grandchildren, clips & hit_test ---
        const UiNodeId menu = ctx.tree().create_panel("AnimMenu");
        if (auto* n = ctx.tree().get(menu)) {
            n->layout.offset_min = {200, 200};
            n->layout.size = {300, 200};
            n->layout.pivot = {0.5f, 0.5f};
            n->layout.clip_children = true;
        }
        const UiNodeId child_btn = ctx.tree().create_button("ChildBtn", "Play", menu);
        if (auto* n = ctx.tree().get(child_btn)) {
            n->layout.offset_min = {20, 20};
            n->layout.size = {200, 50};
        }
        const UiNodeId grand_lbl = ctx.tree().create_label("GrandLbl", "Sub", 14.0f, child_btn);
        if (auto* n = ctx.tree().get(grand_lbl)) {
            n->layout.offset_min = {10, 10};
            n->layout.size = {100, 20};
        }

        // Slide parent by {30, -150}: menu (pivot 0.5,0.5 -> un-animated rect {50,100,300,200}) shifts to {80,-50,300,200}
        ctx.tree().get(menu)->anim_offset = {30.0f, -150.0f};
        ctx.tree().get(menu)->anim_scale = {1.0f, 1.0f};
        ctx.layout_and_build(1280, 720);

        const UiRect menu_slid = ctx.tree().get(menu)->screen_rect;
        const UiRect btn_slid = ctx.tree().get(child_btn)->screen_rect;
        const UiRect lbl_slid = ctx.tree().get(grand_lbl)->screen_rect;
        STRATUM_EXPECT_NEAR(menu_slid.x, 80.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(menu_slid.y, -50.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(btn_slid.x, menu_slid.x + 20.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(btn_slid.y, menu_slid.y + 20.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(lbl_slid.x, btn_slid.x + 10.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(lbl_slid.y, btn_slid.y + 10.0f, 1e-3f);
        // Hit test hits shifted button inside visible portion (y in [0..20]) and misses old unshifted spot (170, 145)
        STRATUM_EXPECT_EQ(ctx.input_router().hit_test(ctx.tree(), 150.0f, 10.0f), child_btn);
        STRATUM_EXPECT_FALSE(ctx.input_router().hit_test(ctx.tree(), 170.0f, 145.0f).is_valid());

        // Scale + slide parent ({0.5, 0.5} + {30, 100}) around pivot (200, 200):
        // menu_rect: x = 200 + 30 - 150/2 = 155, y = 200 + 100 - 100/2 = 250, w = 150, h = 100
        // child_btn: x = 155 + 10 = 165, y = 250 + 10 = 260, w = 100, h = 25
        // grand_lbl: x = 165 + 5 = 170, y = 260 + 5 = 265, w = 50, h = 10
        ctx.tree().get(menu)->anim_offset = {30.0f, 100.0f};
        ctx.tree().get(menu)->anim_scale = {0.5f, 0.5f};
        ctx.layout_and_build(1280, 720);

        const UiRect menu_sc = ctx.tree().get(menu)->screen_rect;
        const UiRect btn_sc = ctx.tree().get(child_btn)->screen_rect;
        const UiRect lbl_sc = ctx.tree().get(grand_lbl)->screen_rect;
        STRATUM_EXPECT_NEAR(menu_sc.x, 155.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(menu_sc.y, 250.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(menu_sc.w, 150.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(menu_sc.h, 100.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(btn_sc.x, 165.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(btn_sc.y, 260.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(btn_sc.w, 100.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(btn_sc.h, 25.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(lbl_sc.x, 170.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(lbl_sc.y, 265.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(lbl_sc.w, 50.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(lbl_sc.h, 10.0f, 1e-3f);
        STRATUM_EXPECT_EQ(ctx.input_router().hit_test(ctx.tree(), 215.0f, 272.0f), child_btn);
        STRATUM_EXPECT_FALSE(ctx.input_router().hit_test(ctx.tree(), 280.0f, 272.0f).is_valid());

        // Also check 2x DPI scaling composition (3840x2160 on 1920x1080 ref)
        ctx.scaler().reference_resolution = {1920.0f, 1080.0f};
        ctx.scaler().mode = ScaleMode::ScaleWithScreenMin;
        ctx.layout_and_build(3840, 2160);
        STRATUM_EXPECT_NEAR(ctx.tree().get(child_btn)->screen_rect.x, 330.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(ctx.tree().get(child_btn)->screen_rect.y, 520.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(ctx.tree().get(child_btn)->screen_rect.w, 200.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(ctx.tree().get(child_btn)->screen_rect.h, 50.0f, 1e-2f);

        ctx.clear_widgets();
        ctx.scaler().mode = ScaleMode::ConstantPixel;

        // --- Regression 2: Cross-stacking-context hit_test matches build_ui_draw_list painter's order ---
        int clicks_a = 0;
        int clicks_b = 0;
        const UiNodeId panel_a = ctx.tree().create_panel("PanelA");
        ctx.tree().get(panel_a)->layout.z_order = 0;
        ctx.tree().get(panel_a)->layout.offset_min = {100, 100};
        ctx.tree().get(panel_a)->layout.size = {200, 100};
        const UiNodeId btn_a = ctx.tree().create_button("BtnA", "Under", panel_a);
        ctx.tree().get(btn_a)->layout.z_order = 10; // High local z, but parent PanelA has z=0!
        ctx.tree().get(btn_a)->layout.offset_min = {0, 0};
        ctx.tree().get(btn_a)->layout.size = {140, 50};
        ctx.tree().get(btn_a)->on_click = [&](UiNodeId) { ++clicks_a; };

        const UiNodeId panel_b = ctx.tree().create_panel("PanelB");
        ctx.tree().get(panel_b)->layout.z_order = 5; // Drawn ON TOP of PanelA + BtnA!
        ctx.tree().get(panel_b)->layout.offset_min = {100, 100};
        ctx.tree().get(panel_b)->layout.size = {200, 100};
        const UiNodeId btn_b = ctx.tree().create_button("BtnB", "Top", panel_b);
        ctx.tree().get(btn_b)->layout.z_order = 0;
        ctx.tree().get(btn_b)->layout.offset_min = {0, 0};
        ctx.tree().get(btn_b)->layout.size = {140, 50};
        ctx.tree().get(btn_b)->on_click = [&](UiNodeId) { ++clicks_b; };

        ctx.layout_and_build(1280, 720);
        STRATUM_EXPECT_EQ(ctx.input_router().hit_test(ctx.tree(), 150.0f, 125.0f), btn_b);

        platform::InputSystem inp;
        inp.begin_frame();
        inp.inject_mouse_position(150.0f, 125.0f);
        inp.inject_mouse_button(1u, true);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        inp.begin_frame();
        inp.inject_mouse_button(1u, false);
        ctx.update(inp, 1280, 720, 1.0f / 60.0f, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(clicks_a, 0);
        STRATUM_EXPECT_EQ(clicks_b, 1);

        ctx.clear_widgets();

        // --- Regression 3: Textured NineSlice uses ns.tint directly (not darkened by default dark style.bg_color) ---
        UiNineSlice ns_tex{};
        ns_tex.texture_id = 77ULL;
        ns_tex.border_px = {10, 10, 10, 10};
        ns_tex.border_uv = {0.25f, 0.25f, 0.25f, 0.25f};
        ns_tex.tint = UiColor::white();
        const UiNodeId tex_frame = ctx.tree().create_nineslice("TexFrame", ns_tex);
        ctx.tree().get(tex_frame)->layout.offset_min = {10, 10};
        ctx.tree().get(tex_frame)->layout.size = {100, 100};

        ctx.layout_and_build(1280, 720);
        STRATUM_EXPECT_EQ(ctx.draw_list().vertices().size(), 36u);
        const uint32_t white_packed = UiColor::white().pack_rgba8();
        for (const UiVertex& v : ctx.draw_list().vertices()) {
            STRATUM_EXPECT_EQ(v.color, white_packed);
            STRATUM_EXPECT_EQ(v.flags, kUiFlagTextured);
        }

        // Untextured NineSlice still respects style.bg_color
        ctx.clear_widgets();
        UiNineSlice ns_solid{};
        ns_solid.texture_id = 0ULL;
        ns_solid.border_px = {10, 10, 10, 10};
        ns_solid.tint = UiColor::white();
        const UiNodeId solid_frame = ctx.tree().create_nineslice("SolidFrame", ns_solid);
        ctx.tree().get(solid_frame)->layout.offset_min = {10, 10};
        ctx.tree().get(solid_frame)->layout.size = {100, 100};
        const UiColor custom_bg = UiColor::from_rgba8(40, 80, 160, 255);
        ctx.tree().get(solid_frame)->style.bg_color = custom_bg;
        ctx.layout_and_build(1280, 720);
        STRATUM_EXPECT_EQ(ctx.draw_list().vertices().size(), 36u);
        // Center quad is quad index 4 (row=1, col=1) -> vertex index 16..19
        STRATUM_EXPECT_EQ(ctx.draw_list().vertices()[16].color, custom_bg.pack_rgba8());

        ctx.clear_widgets();

        // --- Regression 4: Auto-height wrapped Label subtracts horizontal padding in measure_node() ---
        const std::string wrap_txt = "Alpha Beta Gamma Delta Epsilon Zeta";
        const UiNodeId lbl = ctx.tree().create_label("PaddedWrap", wrap_txt, 16.0f);
        if (auto* n = ctx.tree().get(lbl)) {
            n->text_wrap = true;
            n->layout.offset_min = {20, 20};
            n->layout.size = {140.0f, 0.0f}; // auto height!
            n->layout.padding = {25.0f, 8.0f, 25.0f, 8.0f}; // inner wrap width = 90px
        }
        ctx.layout_and_build(1280, 720);

        const TextMeasurement expected_inner = ctx.font().measure_text(wrap_txt, 16.0f, 90.0f);
        const TextMeasurement raw_outer = ctx.font().measure_text(wrap_txt, 16.0f, 140.0f);
        STRATUM_EXPECT_TRUE(expected_inner.line_count > raw_outer.line_count);
        STRATUM_EXPECT_NEAR(ctx.tree().get(lbl)->measured_size.y, expected_inner.height + 16.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(ctx.tree().get(lbl)->screen_rect.h, expected_inner.height + 16.0f, 1e-3f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::UI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
