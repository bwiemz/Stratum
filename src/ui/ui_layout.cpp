#include "stratum/ui/ui_layout.hpp"
#include "stratum/ui/font_atlas.hpp"
#include "stratum/ui/ui_tree.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace stratum::ui {

namespace {

float clamp_dim(float v, float min_v, float max_v) noexcept {
    float r = std::max(0.0f, std::isfinite(v) ? v : 0.0f);
    if (min_v > 0.0f) r = std::max(r, min_v);
    if (max_v > 0.0f) r = std::min(r, max_v);
    return r;
}

Float2 measure_node(UiTree& tree, UiNodeId id, const FontAtlas& font) {
    UiNode* n = tree.get(id);
    if (!n || !n->visible) {
        return {0.0f, 0.0f};
    }

    // Measure children first (bottom-up pass)
    std::vector<Float2> child_sizes;
    child_sizes.reserve(n->children.size());
    for (UiNodeId cid : n->children) {
        const UiNode* c = tree.get(cid);
        if (!c || !c->visible) continue;
        const Float2 cs = measure_node(tree, cid, font);
        child_sizes.push_back({
            cs.x + c->layout.margin.horizontal(),
            cs.y + c->layout.margin.vertical()
        });
    }

    float w = n->layout.size.x;
    float h = n->layout.size.y;

    if (n->kind == UiWidgetKind::Label && (w <= 0.0f || h <= 0.0f)) {
        const float wrap_w = (n->text_wrap && w > 0.0f)
            ? std::max(1.0f, w - n->layout.padding.horizontal())
            : 0.0f;
        const TextMeasurement tm = font.measure_text(n->text, n->font_size, wrap_w);
        if (w <= 0.0f) w = tm.width + n->layout.padding.horizontal();
        if (h <= 0.0f) h = tm.height + n->layout.padding.vertical();
    } else if (n->layout.flex_direction != FlexDirection::None && (w <= 0.0f || h <= 0.0f)) {
        float sum_main = 0.0f;
        float max_cross = 0.0f;
        const float gap = std::max(0.0f, n->layout.gap);
        for (size_t i = 0; i < child_sizes.size(); ++i) {
            const float main_s = (n->layout.flex_direction == FlexDirection::Row) ? child_sizes[i].x : child_sizes[i].y;
            const float cross_s = (n->layout.flex_direction == FlexDirection::Row) ? child_sizes[i].y : child_sizes[i].x;
            sum_main += main_s + (i > 0 ? gap : 0.0f);
            max_cross = std::max(max_cross, cross_s);
        }
        if (n->layout.flex_direction == FlexDirection::Row) {
            if (w <= 0.0f) w = sum_main + n->layout.padding.horizontal();
            if (h <= 0.0f) h = max_cross + n->layout.padding.vertical();
        } else {
            if (w <= 0.0f) w = max_cross + n->layout.padding.horizontal();
            if (h <= 0.0f) h = sum_main + n->layout.padding.vertical();
        }
    }

    w = clamp_dim(w, n->layout.min_size.x, n->layout.max_size.x);
    h = clamp_dim(h, n->layout.min_size.y, n->layout.max_size.y);
    n->measured_size = {w, h};
    return n->measured_size;
}

struct VisualTransform2D {
    float sx = 1.0f;
    float sy = 1.0f;
    float tx = 0.0f;
    float ty = 0.0f;

    [[nodiscard]] UiRect apply_rect(const UiRect& r) const noexcept {
        return UiRect{r.x * sx + tx, r.y * sy + ty, r.w * sx, r.h * sy};
    }
};

void arrange_node(UiTree& tree,
                  UiNodeId id,
                  const UiRect& assigned_virtual_rect,
                  const UiRect& parent_clip_phys,
                  const VisualTransform2D& parent_xf) {
    UiNode* n = tree.get(id);
    if (!n || !n->visible) {
        return;
    }

    n->layout_rect = assigned_virtual_rect;

    // Compose this node's local visual animation (scale around pivot + offset) with the
    // inherited parent transform so animated containers move/scale cohesively with their subtree.
    const float lsx = (std::isfinite(n->anim_scale.x) && n->anim_scale.x > 0.0f) ? n->anim_scale.x : 0.0f;
    const float lsy = (std::isfinite(n->anim_scale.y) && n->anim_scale.y > 0.0f) ? n->anim_scale.y : 0.0f;
    const float ox = std::isfinite(n->anim_offset.x) ? n->anim_offset.x : 0.0f;
    const float oy = std::isfinite(n->anim_offset.y) ? n->anim_offset.y : 0.0f;

    const float vpiv_x = assigned_virtual_rect.x + assigned_virtual_rect.w * n->layout.pivot.x;
    const float vpiv_y = assigned_virtual_rect.y + assigned_virtual_rect.h * n->layout.pivot.y;

    const VisualTransform2D node_xf{
        parent_xf.sx * lsx,
        parent_xf.sy * lsy,
        parent_xf.tx + (vpiv_x * (1.0f - lsx) + ox) * parent_xf.sx,
        parent_xf.ty + (vpiv_y * (1.0f - lsy) + oy) * parent_xf.sy
    };

    n->screen_rect = node_xf.apply_rect(assigned_virtual_rect);

    const bool clips = n->layout.clip_children || (n->kind == UiWidgetKind::ScrollView);
    n->clip_rect = parent_clip_phys;
    const UiRect child_clip = clips ? parent_clip_phys.intersect(n->screen_rect) : parent_clip_phys;

    if (n->children.empty()) {
        return;
    }

    const UiRect content{
        assigned_virtual_rect.x + n->layout.padding.left - (n->kind == UiWidgetKind::ScrollView ? n->scroll_offset.x : 0.0f),
        assigned_virtual_rect.y + n->layout.padding.top - (n->kind == UiWidgetKind::ScrollView ? n->scroll_offset.y : 0.0f),
        std::max(0.0f, assigned_virtual_rect.w - n->layout.padding.horizontal()),
        std::max(0.0f, assigned_virtual_rect.h - n->layout.padding.vertical())
    };

    // Snapshot child list so layout reads cleanly without pointer invalidation
    const std::vector<UiNodeId> kids = n->children;
    const FlexDirection dir = n->layout.flex_direction;
    const JustifyContent justify = n->layout.justify;
    const AlignItems align = n->layout.align;
    const float gap = std::max(0.0f, n->layout.gap);
    const bool wrap = n->layout.flex_wrap;

    if (dir == FlexDirection::None) {
        for (UiNodeId cid : kids) {
            const UiNode* c = tree.get(cid);
            if (!c || !c->visible) continue;
            const UiLayoutProps& cl = c->layout;

            UiRect cr{};
            // Horizontal axis
            if (std::abs(cl.anchor_max.x - cl.anchor_min.x) < 1e-5f) {
                const float w = clamp_dim(c->measured_size.x, cl.min_size.x, cl.max_size.x);
                const float ax = content.x + cl.anchor_min.x * content.w + cl.offset_min.x;
                cr.x = ax - cl.pivot.x * w + cl.margin.left;
                cr.w = w;
            } else {
                const float x0 = content.x + cl.anchor_min.x * content.w + cl.offset_min.x + cl.margin.left;
                const float x1 = content.x + cl.anchor_max.x * content.w - cl.offset_max.x - cl.margin.right;
                cr.x = x0;
                cr.w = clamp_dim(x1 - x0, cl.min_size.x, cl.max_size.x);
            }

            // Vertical axis
            if (std::abs(cl.anchor_max.y - cl.anchor_min.y) < 1e-5f) {
                const float h = clamp_dim(c->measured_size.y, cl.min_size.y, cl.max_size.y);
                const float ay = content.y + cl.anchor_min.y * content.h + cl.offset_min.y;
                cr.y = ay - cl.pivot.y * h + cl.margin.top;
                cr.h = h;
            } else {
                const float y0 = content.y + cl.anchor_min.y * content.h + cl.offset_min.y + cl.margin.top;
                const float y1 = content.y + cl.anchor_max.y * content.h - cl.offset_max.y - cl.margin.bottom;
                cr.y = y0;
                cr.h = clamp_dim(y1 - y0, cl.min_size.y, cl.max_size.y);
            }

            arrange_node(tree, cid, cr, child_clip, node_xf);
        }
        return;
    }

    // Flexbox Row / Column arrangement
    const bool is_row = (dir == FlexDirection::Row);
    const float avail_main = is_row ? content.w : content.h;
    const float avail_cross = is_row ? content.h : content.w;

    struct FlexItem {
        UiNodeId id;
        float base_main = 0.0f;
        float base_cross = 0.0f;
        float grow = 0.0f;
        UiEdges margin{};
        Float2 min_sz{};
        Float2 max_sz{};
    };
    struct FlexLine {
        std::vector<FlexItem> items;
        float sum_main = 0.0f;
        float max_cross = 0.0f;
        float total_grow = 0.0f;
    };

    std::vector<FlexLine> lines;
    lines.emplace_back();

    for (UiNodeId cid : kids) {
        const UiNode* c = tree.get(cid);
        if (!c || !c->visible) continue;
        FlexItem item{};
        item.id = cid;
        item.margin = c->layout.margin;
        item.min_sz = c->layout.min_size;
        item.max_sz = c->layout.max_size;
        item.grow = std::max(0.0f, c->layout.flex_grow);
        if (is_row) {
            item.base_main = c->measured_size.x + item.margin.horizontal();
            item.base_cross = c->measured_size.y + item.margin.vertical();
        } else {
            item.base_main = c->measured_size.y + item.margin.vertical();
            item.base_cross = c->measured_size.x + item.margin.horizontal();
        }

        FlexLine& cur_line = lines.back();
        const float add_gap = cur_line.items.empty() ? 0.0f : gap;
        if (wrap && !cur_line.items.empty() && (cur_line.sum_main + add_gap + item.base_main > avail_main + 1e-3f)) {
            lines.emplace_back();
        }
        FlexLine& dst = lines.back();
        const float g = dst.items.empty() ? 0.0f : gap;
        dst.sum_main += g + item.base_main;
        dst.max_cross = std::max(dst.max_cross, item.base_cross);
        dst.total_grow += item.grow;
        dst.items.push_back(item);
    }

    float cross_cursor = 0.0f;
    for (size_t li = 0; li < lines.size(); ++li) {
        const FlexLine& line = lines[li];
        if (line.items.empty()) continue;

        const float line_cross = (lines.size() == 1u) ? avail_cross : line.max_cross;
        const float extra_main = std::max(0.0f, avail_main - line.sum_main);

        float main_cursor = 0.0f;
        float item_gap = gap;
        if (line.total_grow <= 1e-6f && extra_main > 0.0f) {
            if (justify == JustifyContent::Center) {
                main_cursor = extra_main * 0.5f;
            } else if (justify == JustifyContent::End) {
                main_cursor = extra_main;
            } else if (justify == JustifyContent::SpaceBetween && line.items.size() > 1u) {
                item_gap = gap + extra_main / static_cast<float>(line.items.size() - 1u);
            } else if (justify == JustifyContent::SpaceAround) {
                const float slice = extra_main / static_cast<float>(line.items.size());
                main_cursor = slice * 0.5f;
                item_gap = gap + slice;
            }
        }

        for (size_t ii = 0; ii < line.items.size(); ++ii) {
            const FlexItem& it = line.items[ii];
            float alloc_main = it.base_main;
            if (line.total_grow > 1e-6f && extra_main > 0.0f) {
                alloc_main += extra_main * (it.grow / line.total_grow);
            }

            float alloc_cross = it.base_cross;
            float cross_off = 0.0f;
            if (align == AlignItems::Stretch) {
                alloc_cross = line_cross;
            } else if (align == AlignItems::Center) {
                cross_off = (line_cross - alloc_cross) * 0.5f;
            } else if (align == AlignItems::End) {
                cross_off = line_cross - alloc_cross;
            }

            UiRect cr{};
            if (is_row) {
                cr.x = content.x + main_cursor + it.margin.left;
                cr.y = content.y + cross_cursor + cross_off + it.margin.top;
                cr.w = clamp_dim(alloc_main - it.margin.horizontal(), it.min_sz.x, it.max_sz.x);
                cr.h = clamp_dim(alloc_cross - it.margin.vertical(), it.min_sz.y, it.max_sz.y);
            } else {
                cr.x = content.x + cross_cursor + cross_off + it.margin.left;
                cr.y = content.y + main_cursor + it.margin.top;
                cr.w = clamp_dim(alloc_cross - it.margin.horizontal(), it.min_sz.x, it.max_sz.x);
                cr.h = clamp_dim(alloc_main - it.margin.vertical(), it.min_sz.y, it.max_sz.y);
            }

            arrange_node(tree, it.id, cr, child_clip, node_xf);
            main_cursor += alloc_main + item_gap;
        }
        cross_cursor += line_cross + gap;
    }
}

} // namespace

float UiScaler::compute_scale(float screen_w, float screen_h) const noexcept {
    const float sw = (std::isfinite(screen_w) && screen_w >= 1.0f) ? screen_w : 1.0f;
    const float sh = (std::isfinite(screen_h) && screen_h >= 1.0f) ? screen_h : 1.0f;
    const float rw = (std::isfinite(reference_resolution.x) && reference_resolution.x >= 1.0f) ? reference_resolution.x : 1.0f;
    const float rh = (std::isfinite(reference_resolution.y) && reference_resolution.y >= 1.0f) ? reference_resolution.y : 1.0f;

    float s = 1.0f;
    switch (mode) {
        case ScaleMode::ConstantPixel:
            s = 1.0f;
            break;
        case ScaleMode::ScaleWithScreenMin:
            s = std::min(sw / rw, sh / rh);
            break;
        case ScaleMode::MatchWidth:
            s = sw / rw;
            break;
        case ScaleMode::MatchHeight:
            s = sh / rh;
            break;
        case ScaleMode::MatchBlend: {
            const float lx = std::log2(sw / rw);
            const float ly = std::log2(sh / rh);
            const float w = std::clamp(std::isfinite(match_weight) ? match_weight : 0.5f, 0.0f, 1.0f);
            s = std::exp2(lx * (1.0f - w) + ly * w);
            break;
        }
    }
    const float lo = std::max(0.05f, std::isfinite(min_scale) ? min_scale : 0.05f);
    const float hi = std::max(lo, std::isfinite(max_scale) ? max_scale : lo);
    return std::clamp(std::isfinite(s) ? s : 1.0f, lo, hi);
}

Float2 UiScaler::virtual_size(float screen_w, float screen_h) const noexcept {
    const float s = compute_scale(screen_w, screen_h);
    return {std::max(1.0f, screen_w) / s, std::max(1.0f, screen_h) / s};
}

float solve_ui_layout(UiTree& tree,
                      const FontAtlas& font,
                      uint32_t screen_w,
                      uint32_t screen_h,
                      const UiScaler& scaler) {
    const float sw = static_cast<float>(std::max(1u, screen_w));
    const float sh = static_cast<float>(std::max(1u, screen_h));
    const float scale = scaler.compute_scale(sw, sh);
    const Float2 virt = scaler.virtual_size(sw, sh);

    const UiNodeId root = tree.root();
    if (!tree.is_alive(root)) {
        return scale;
    }

    (void)measure_node(tree, root, font);
    const UiRect root_virt{0.0f, 0.0f, virt.x, virt.y};
    const UiRect root_clip{0.0f, 0.0f, sw, sh};
    const VisualTransform2D root_xf{scale, scale, 0.0f, 0.0f};
    arrange_node(tree, root, root_virt, root_clip, root_xf);
    return scale;
}

} // namespace stratum::ui
