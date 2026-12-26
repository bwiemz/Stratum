#include "stratum/ui/ui_widgets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace stratum::ui {

void emit_nineslice_quads(UiDrawList& draw_list,
                          const UiRect& dest_rect,
                          const UiNineSlice& ns,
                          float scale,
                          const UiColor& color_mod,
                          const UiColor& border_tint,
                          const UiRect& clip_rect,
                          int32_t z_order) {
    if (dest_rect.empty() || clip_rect.empty() || color_mod.a <= 1e-4f) {
        return;
    }

    const float s = std::max(0.05f, scale);
    float bl = std::max(0.0f, ns.border_px.left * s);
    float br = std::max(0.0f, ns.border_px.right * s);
    float bt = std::max(0.0f, ns.border_px.top * s);
    float bb = std::max(0.0f, ns.border_px.bottom * s);

    // Clamp borders proportionally if destination rect is narrower/shorter than corners combined
    if (bl + br > dest_rect.w && (bl + br) > 1e-5f) {
        const float k = dest_rect.w / (bl + br);
        bl *= k;
        br *= k;
    }
    if (bt + bb > dest_rect.h && (bt + bb) > 1e-5f) {
        const float k = dest_rect.h / (bt + bb);
        bt *= k;
        bb *= k;
    }

    const std::array<float, 4> xs = {
        dest_rect.x,
        dest_rect.x + bl,
        dest_rect.right() - br,
        dest_rect.right()
    };
    const std::array<float, 4> ys = {
        dest_rect.y,
        dest_rect.y + bt,
        dest_rect.bottom() - bb,
        dest_rect.bottom()
    };

    const float u0 = ns.uv_rect.x;
    const float v0 = ns.uv_rect.y;
    const float u1 = ns.uv_rect.z;
    const float v1 = ns.uv_rect.w;
    const float du = u1 - u0;
    const float dv = v1 - v0;

    const float ubl = std::clamp(ns.border_uv.left, 0.0f, 0.499f);
    const float ubr = std::clamp(ns.border_uv.right, 0.0f, 0.499f);
    const float vbt = std::clamp(ns.border_uv.top, 0.0f, 0.499f);
    const float vbb = std::clamp(ns.border_uv.bottom, 0.0f, 0.499f);

    const std::array<float, 4> us = {u0, u0 + du * ubl, u1 - du * ubr, u1};
    const std::array<float, 4> vs = {v0, v0 + dv * vbt, v1 - dv * vbb, v1};

    const bool textured = (ns.texture_id != 0ULL);
    const uint32_t flags = textured ? kUiFlagTextured : kUiFlagSolid;

    const UiColor final_tint{
        color_mod.r * ns.tint.r,
        color_mod.g * ns.tint.g,
        color_mod.b * ns.tint.b,
        color_mod.a * ns.tint.a
    };
    const uint32_t center_col = final_tint.pack_rgba8();
    const uint32_t edge_col = textured
        ? center_col
        : UiColor::lerp(final_tint, border_tint.with_alpha_mul(final_tint.a), 0.55f).pack_rgba8();
    const uint32_t corner_col = textured
        ? center_col
        : border_tint.with_alpha_mul(final_tint.a).pack_rgba8();

    for (size_t row = 0; row < 3u; ++row) {
        const float qh = ys[row + 1u] - ys[row];
        if (qh <= 1e-4f) continue;
        for (size_t col = 0; col < 3u; ++col) {
            const float qw = xs[col + 1u] - xs[col];
            if (qw <= 1e-4f) continue;

            const bool is_corner = (row != 1u && col != 1u);
            const bool is_center = (row == 1u && col == 1u);
            const uint32_t qcol = is_center ? center_col : (is_corner ? corner_col : edge_col);

            draw_list.push_quad(
                UiRect{xs[col], ys[row], qw, qh},
                Float4{us[col], vs[row], us[col + 1u], vs[row + 1u]},
                qcol,
                flags,
                clip_rect,
                ns.texture_id,
                z_order);
        }
    }
}

namespace {

void emit_node_recursive(const UiTree& tree,
                         UiNodeId id,
                         const FontAtlas& font,
                         float ui_scale,
                         float parent_alpha,
                         int32_t inherited_z,
                         UiDrawList& out) {
    const UiNode* n = tree.get(id);
    if (!n || !n->visible) {
        return;
    }

    const float raw_alpha = parent_alpha * n->style.opacity * n->anim_opacity;
    const float alpha = std::clamp(std::isfinite(raw_alpha) ? raw_alpha : 0.0f, 0.0f, 1.0f);
    if (alpha <= 1e-4f) {
        return;
    }

    const float lsx = (std::isfinite(n->anim_scale.x) && n->anim_scale.x > 0.0f) ? n->anim_scale.x : 0.0f;
    const float lsy = (std::isfinite(n->anim_scale.y) && n->anim_scale.y > 0.0f) ? n->anim_scale.y : 0.0f;
    const float eff_scale = ui_scale * std::min(lsx, lsy);
    if (eff_scale <= 1e-4f) {
        return;
    }

    const int32_t z = inherited_z + n->layout.z_order;
    const UiRect& r = n->screen_rect;
    const UiRect& clip = n->clip_rect;
    const float border_px = std::max(0.0f, n->style.border_width * eff_scale);
    const UiColor border_col = (n->focused ? n->style.focused_border_color : n->style.border_color)
                                   .with_alpha_mul(alpha);

    if (!r.empty() && !clip.empty() && eff_scale > 1e-4f) {
        switch (n->kind) {
            case UiWidgetKind::Container:
            case UiWidgetKind::ScrollView:
                break;

            case UiWidgetKind::Panel: {
                const UiColor bg = n->style.bg_color.with_alpha_mul(alpha);
                out.push_solid_rect(r, bg, clip, z);
                if (border_px > 0.0f) {
                    out.push_rect_border(r, border_px, border_col, clip, z);
                }
                break;
            }

            case UiWidgetKind::Image: {
                const UiColor tc = n->tint.with_alpha_mul(alpha);
                const uint32_t flags = (n->texture_id != 0ULL) ? kUiFlagTextured : kUiFlagSolid;
                out.push_quad(r, n->uv_rect, tc.pack_rgba8(), flags, clip, n->texture_id, z);
                if (border_px > 0.0f && n->focused) {
                    out.push_rect_border(r, std::max(2.0f * eff_scale, border_px), border_col, clip, z);
                }
                break;
            }

            case UiWidgetKind::NineSlice: {
                // Textured nine-slices use ns.tint directly (matching Image::tint) rather than
                // multiplying by default dark style.bg_color; untextured procedural nine-slices
                // keep style.bg_color.
                const UiColor color_mod = (n->nine_slice.texture_id != 0ULL)
                    ? UiColor::white().with_alpha_mul(alpha)
                    : n->style.bg_color.with_alpha_mul(alpha);
                emit_nineslice_quads(out, r, n->nine_slice, eff_scale, color_mod, border_col, clip, z);
                break;
            }

            case UiWidgetKind::Label: {
                const UiRect inner{
                    r.x + n->layout.padding.left * eff_scale,
                    r.y + n->layout.padding.top * eff_scale,
                    std::max(0.0f, r.w - n->layout.padding.horizontal() * eff_scale),
                    std::max(0.0f, r.h - n->layout.padding.vertical() * eff_scale)
                };
                font.emit_text_quads(
                    out,
                    n->text,
                    inner,
                    n->font_size * eff_scale,
                    n->style.text_color.with_alpha_mul(alpha),
                    n->text_align_h,
                    n->text_align_v,
                    n->text_wrap,
                    clip,
                    z);
                break;
            }

            case UiWidgetKind::Button: {
                UiColor bg = n->style.bg_color;
                if (!n->enabled) bg = n->style.disabled_color;
                else if (n->pressed) bg = n->style.pressed_color;
                else if (n->hovered || n->focused) bg = n->style.hover_color;
                out.push_solid_rect(r, bg.with_alpha_mul(alpha), clip, z);

                const float eff_bw = n->focused ? std::max(2.0f * eff_scale, border_px) : border_px;
                if (eff_bw > 0.0f) {
                    out.push_rect_border(r, eff_bw, border_col, clip, z);
                }

                if (!n->text.empty()) {
                    font.emit_text_quads(
                        out,
                        n->text,
                        r,
                        n->font_size * eff_scale,
                        n->style.text_color.with_alpha_mul(n->enabled ? alpha : alpha * 0.6f),
                        n->text_align_h,
                        n->text_align_v,
                        false,
                        clip,
                        z);
                }
                break;
            }

            case UiWidgetKind::Slider: {
                const float span = std::max(1e-6f, n->max_value - n->min_value);
                const float frac = std::clamp((n->value - n->min_value) / span, 0.0f, 1.0f);

                const UiColor track_bg = (n->enabled ? n->style.bg_color : n->style.disabled_color)
                                             .with_alpha_mul(alpha);
                out.push_solid_rect(r, track_bg, clip, z);

                const UiRect fill_rect{r.x, r.y, r.w * frac, r.h};
                if (!fill_rect.empty()) {
                    out.push_solid_rect(fill_rect, n->style.fill_color.with_alpha_mul(alpha), clip, z);
                }

                // Thumb knob (guard lo <= hi even on very narrow sliders)
                const float knob_hi = std::max(1.0f, r.w * 0.25f);
                const float knob_lo = std::min(6.0f * eff_scale, knob_hi);
                const float knob_w = std::clamp(r.h * 0.6f, knob_lo, knob_hi);
                const float knob_max_x = std::max(r.x, r.right() - knob_w);
                const float knob_x = std::clamp(r.x + r.w * frac - knob_w * 0.5f, r.x, knob_max_x);
                const UiColor knob_col = (n->pressed ? n->style.pressed_color
                                          : (n->hovered || n->focused ? UiColor::white() : n->style.text_color))
                                             .with_alpha_mul(alpha);
                out.push_solid_rect(UiRect{knob_x, r.y, knob_w, r.h}, knob_col, clip, z);

                const float eff_bw = n->focused ? std::max(2.0f * eff_scale, border_px) : border_px;
                if (eff_bw > 0.0f) {
                    out.push_rect_border(r, eff_bw, border_col, clip, z);
                }
                break;
            }

            case UiWidgetKind::Toggle: {
                const float max_box = std::max(1.0f, std::min(r.w, r.h));
                const float desired_box = std::max(10.0f * eff_scale, std::min(r.h - 4.0f * eff_scale, 24.0f * eff_scale));
                const float box_sz = std::min(max_box, desired_box);
                const UiRect box{r.x + std::min(2.0f * eff_scale, (r.w - box_sz) * 0.5f),
                                 r.y + (r.h - box_sz) * 0.5f, box_sz, box_sz};

                const UiColor box_bg = (n->checked ? n->style.fill_color : n->style.bg_color)
                                           .with_alpha_mul(n->enabled ? alpha : alpha * 0.6f);
                out.push_solid_rect(box, box_bg, clip, z);
                const float eff_bw = n->focused ? std::max(2.0f * eff_scale, border_px) : std::max(1.0f * eff_scale, border_px);
                out.push_rect_border(box, eff_bw, border_col, clip, z);

                if (n->checked) {
                    const float inset = box_sz * 0.25f;
                    out.push_solid_rect(
                        UiRect{box.x + inset, box.y + inset, box.w - 2.0f * inset, box.h - 2.0f * inset},
                        n->style.text_color.with_alpha_mul(alpha), clip, z);
                }

                if (!n->text.empty()) {
                    const float tx = box.right() + 8.0f * eff_scale;
                    const UiRect text_rect{tx, r.y, std::max(0.0f, r.right() - tx), r.h};
                    font.emit_text_quads(
                        out,
                        n->text,
                        text_rect,
                        n->font_size * eff_scale,
                        n->style.text_color.with_alpha_mul(n->enabled ? alpha : alpha * 0.6f),
                        UiTextAlignH::Left,
                        UiTextAlignV::Center,
                        false,
                        clip,
                        z);
                }
                break;
            }

            case UiWidgetKind::ProgressBar: {
                const float span = std::max(1e-6f, n->max_value - n->min_value);
                const float frac = std::clamp((n->value - n->min_value) / span, 0.0f, 1.0f);
                out.push_solid_rect(r, n->style.bg_color.with_alpha_mul(alpha), clip, z);
                const UiRect fill{r.x, r.y, r.w * frac, r.h};
                if (!fill.empty()) {
                    out.push_solid_rect(fill, n->style.fill_color.with_alpha_mul(alpha), clip, z);
                }
                if (border_px > 0.0f) {
                    out.push_rect_border(r, border_px, border_col, clip, z);
                }
                if (!n->text.empty()) {
                    font.emit_text_quads(
                        out,
                        n->text,
                        r,
                        n->font_size * eff_scale,
                        n->style.text_color.with_alpha_mul(alpha),
                        UiTextAlignH::Center,
                        UiTextAlignV::Center,
                        false,
                        clip,
                        z);
                }
                break;
            }
        }
    }

    // Sort children stably by z_order so deterministic painter's order is guaranteed
    if (!n->children.empty()) {
        std::vector<UiNodeId> sorted_kids = n->children;
        std::stable_sort(sorted_kids.begin(), sorted_kids.end(), [&](UiNodeId a, UiNodeId b) {
            const UiNode* na = tree.get(a);
            const UiNode* nb = tree.get(b);
            const int32_t za = na ? na->layout.z_order : 0;
            const int32_t zb = nb ? nb->layout.z_order : 0;
            return za < zb;
        });
        for (UiNodeId cid : sorted_kids) {
            emit_node_recursive(tree, cid, font, eff_scale, alpha, z, out);
        }
    }
}

} // namespace

void build_ui_draw_list(const UiTree& tree,
                        const FontAtlas& font,
                        float ui_scale,
                        uint32_t fb_width,
                        uint32_t fb_height,
                        UiDrawList& out_draw_list) {
    out_draw_list.clear();
    if (fb_width == 0u || fb_height == 0u || !tree.is_alive(tree.root())) {
        return;
    }
    emit_node_recursive(tree, tree.root(), font, std::max(0.05f, ui_scale), 1.0f, 0, out_draw_list);
    out_draw_list.sync_tracked_memory();
}

} // namespace stratum::ui
