#include "stratum/editor/node_graph_ui.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace stratum::editor {

namespace {

Float2 eval_cubic_bezier(Float2 p0, Float2 p1, Float2 p2, Float2 p3, float t) noexcept {
    const float u = 1.0f - t;
    const float u2 = u * u;
    const float u3 = u2 * u;
    const float t2 = t * t;
    const float t3 = t2 * t;
    return Float2{
        u3 * p0.x + 3.0f * u2 * t * p1.x + 3.0f * u * t2 * p2.x + t3 * p3.x,
        u3 * p0.y + 3.0f * u2 * t * p1.y + 3.0f * u * t2 * p2.y + t3 * p3.y
    };
}

float point_segment_dist(Float2 p, Float2 a, Float2 b) noexcept {
    const float abx = b.x - a.x;
    const float aby = b.y - a.y;
    const float apx = p.x - a.x;
    const float apy = p.y - a.y;
    const float len_sq = abx * abx + aby * aby;
    float t = (len_sq > 1e-6f) ? ((apx * abx + apy * aby) / len_sq) : 0.0f;
    t = std::clamp(t, 0.0f, 1.0f);
    const float cx = a.x + abx * t;
    const float cy = a.y + aby * t;
    const float dx = p.x - cx;
    const float dy = p.y - cy;
    return std::sqrt(dx * dx + dy * dy);
}

bool rects_overlap(const UiRect& a, const UiRect& b) noexcept {
    return a.x <= (b.x + b.w) && (a.x + a.w) >= b.x &&
           a.y <= (b.y + b.h) && (a.y + a.h) >= b.y;
}

} // namespace

void NodeGraphCanvas::set_zoom(float zoom) noexcept {
    if (std::isfinite(zoom)) {
        zoom_ = std::clamp(zoom, kMinZoom, kMaxZoom);
    }
}

void NodeGraphCanvas::select_node(uint32_t node_id, bool additive) {
    if (!additive) {
        selected_nodes_.clear();
    }
    if (node_id != 0u) {
        selected_nodes_.insert(node_id);
    }
}

void NodeGraphCanvas::cancel_interactions() noexcept {
    panning_ = false;
    dragging_nodes_ = false;
    drag_start_positions_.clear();
    wiring_ = false;
    wire_src_node_ = 0u;
    wire_src_pin_.clear();
    box_selecting_ = false;
}

Float2 NodeGraphCanvas::world_to_screen(const UiRect& rect, Float2 world_pos) const noexcept {
    return Float2{
        rect.x + (world_pos.x + pan_.x) * zoom_,
        rect.y + (world_pos.y + pan_.y) * zoom_
    };
}

Float2 NodeGraphCanvas::screen_to_world(const UiRect& rect, Float2 screen_pos) const noexcept {
    const float inv_z = (zoom_ > 1e-4f) ? (1.0f / zoom_) : 1.0f;
    return Float2{
        (screen_pos.x - rect.x) * inv_z - pan_.x,
        (screen_pos.y - rect.y) * inv_z - pan_.y
    };
}

UiRect NodeGraphCanvas::compute_node_screen_rect(const UiRect& canvas_rect,
                                                 const NodeGraphNodeView& node) const noexcept {
    const size_t pin_rows = std::max(node.inputs.size(), node.outputs.size());
    const float min_h = kHeaderHeight + 12.0f + static_cast<float>(std::max<size_t>(pin_rows, 1u)) * kPinRowHeight;
    const float w_world = std::max(node.size.x, 140.0f);
    const float h_world = std::max(node.size.y, min_h);
    const Float2 p = world_to_screen(canvas_rect, node.pos);
    return UiRect{p.x, p.y, w_world * zoom_, h_world * zoom_};
}

Float2 NodeGraphCanvas::compute_pin_screen_pos(const UiRect& canvas_rect,
                                               const NodeGraphNodeView& node,
                                               bool is_output,
                                               size_t pin_index) const noexcept {
    const UiRect nr = compute_node_screen_rect(canvas_rect, node);
    const float px = is_output ? (nr.x + nr.w) : nr.x;
    const float py = nr.y + (kHeaderHeight + 10.0f + static_cast<float>(pin_index) * kPinRowHeight) * zoom_;
    return Float2{px, py};
}

void NodeGraphCanvas::draw_bezier_wire(UiCanvas& ui,
                                       Float2 p0,
                                       Float2 p3,
                                       float thickness,
                                       uint32_t color,
                                       uint32_t segments) {
    const uint32_t segs = std::clamp(segments, 4u, 48u);
    const float dx = std::max(45.0f, std::abs(p3.x - p0.x) * 0.5f);
    const Float2 p1{p0.x + dx, p0.y};
    const Float2 p2{p3.x - dx, p3.y};
    Float2 prev = p0;
    for (uint32_t i = 1u; i <= segs; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(segs);
        const Float2 cur = eval_cubic_bezier(p0, p1, p2, p3, t);
        ui.add_line(prev.x, prev.y, cur.x, cur.y, thickness, color);
        prev = cur;
    }
}

float NodeGraphCanvas::distance_to_bezier_wire(Float2 pt,
                                               Float2 p0,
                                               Float2 p3,
                                               uint32_t segments) noexcept {
    const uint32_t segs = std::clamp(segments, 4u, 48u);
    const float dx = std::max(45.0f, std::abs(p3.x - p0.x) * 0.5f);
    const Float2 p1{p0.x + dx, p0.y};
    const Float2 p2{p3.x - dx, p3.y};
    float best = std::numeric_limits<float>::max();
    Float2 prev = p0;
    for (uint32_t i = 1u; i <= segs; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(segs);
        const Float2 cur = eval_cubic_bezier(p0, p1, p2, p3, t);
        best = std::min(best, point_segment_dist(pt, prev, cur));
        prev = cur;
    }
    return best;
}

NodeGraphInteraction NodeGraphCanvas::draw_and_update(
    UiCanvas& ui,
    const platform::InputSystem& input,
    const UiRect& rect,
    const std::vector<NodeGraphNodeView>& nodes,
    const std::vector<NodeGraphLinkView>& links,
    const NodeGraphCallbacks& callbacks,
    bool read_only) {
    NodeGraphInteraction result{};
    if (rect.w <= 4.0f || rect.h <= 4.0f) {
        return result;
    }

    const Float2 mpos = input.mouse_position();
    const bool in_canvas = rect.contains(mpos.x, mpos.y);
    const bool lmb_pressed = input.just_mouse_button_pressed(1);
    const bool lmb_down = input.is_mouse_button_pressed(1);
    const bool lmb_released = input.just_mouse_button_released(1);
    const bool mmb_pressed = input.just_mouse_button_pressed(2);
    const bool mmb_down = input.is_mouse_button_pressed(2);
    const bool rmb_pressed = input.just_mouse_button_pressed(3);
    const bool rmb_down = input.is_mouse_button_pressed(3);
    const bool ctrl_held = input.has_mod(platform::KeyMod_Ctrl);

    // Build lookup tables for node & pin screen positions
    std::unordered_map<uint32_t, const NodeGraphNodeView*> node_by_id;
    node_by_id.reserve(nodes.size());
    for (const NodeGraphNodeView& n : nodes) {
        node_by_id.emplace(n.id, &n);
    }

    auto find_pin_pos = [&](uint32_t nid, std::string_view pname, bool is_output, Float2& out_pos) -> bool {
        auto it = node_by_id.find(nid);
        if (it == node_by_id.end()) return false;
        const auto& vec = is_output ? it->second->outputs : it->second->inputs;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i].name == pname) {
                out_pos = compute_pin_screen_pos(rect, *it->second, is_output, i);
                return true;
            }
        }
        return false;
    };

    // 1. Zoom around cursor with mouse wheel when hovered
    if (in_canvas) {
        const float wheel = input.axis(platform::AxisId::Zoom);
        if (std::abs(wheel) > 1e-4f) {
            const Float2 world_before = screen_to_world(rect, mpos);
            set_zoom(zoom_ * (wheel > 0.0f ? 1.1f : 0.90909f));
            const Float2 world_after = screen_to_world(rect, mpos);
            pan_.x += (world_after.x - world_before.x);
            pan_.y += (world_after.y - world_before.y);
        }
    }

    // 2. Panning with Middle-Mouse or Right-Mouse drag
    if (in_canvas && (mmb_pressed || rmb_pressed)) {
        panning_ = true;
        pan_anchor_mouse_ = mpos;
        pan_anchor_offset_ = pan_;
    }
    if (panning_) {
        if (mmb_down || rmb_down) {
            const float inv_z = (zoom_ > 1e-4f) ? (1.0f / zoom_) : 1.0f;
            pan_.x = pan_anchor_offset_.x + (mpos.x - pan_anchor_mouse_.x) * inv_z;
            pan_.y = pan_anchor_offset_.y + (mpos.y - pan_anchor_mouse_.y) * inv_z;
        } else {
            panning_ = false;
        }
    }

    // 3. Draw background & clipped panning/zooming grid
    ui.add_rect_filled(rect.x, rect.y, rect.w, rect.h, pack_rgba(18, 21, 28, 244));
    ui.add_rect_border(rect.x, rect.y, rect.w, rect.h, 1.0f, pack_rgba(58, 66, 82, 255));
    ui.push_clip_rect(rect.x + 1.0f, rect.y + 1.0f, rect.w - 2.0f, rect.h - 2.0f);

    const float grid_step = 32.0f * zoom_;
    if (grid_step >= 8.0f) {
        const float off_x = std::fmod(pan_.x * zoom_, grid_step);
        const float off_y = std::fmod(pan_.y * zoom_, grid_step);
        const float start_x = rect.x + (off_x < 0.0f ? off_x + grid_step : off_x);
        const float start_y = rect.y + (off_y < 0.0f ? off_y + grid_step : off_y);
        const uint32_t grid_col = pack_rgba(32, 37, 48, 210);
        for (float gx = start_x; gx < rect.x + rect.w; gx += grid_step) {
            ui.add_line(gx, rect.y, gx, rect.y + rect.h, 1.0f, grid_col);
        }
        for (float gy = start_y; gy < rect.y + rect.h; gy += grid_step) {
            ui.add_line(rect.x, gy, rect.x + rect.w, gy, 1.0f, grid_col);
        }
    }

    // 4. Pin hit-testing
    struct HoveredPin {
        bool valid = false;
        uint32_t node_id = 0u;
        std::string pin_name;
        bool is_output = false;
        Float2 screen_pos{0.0f, 0.0f};
    } hovered_pin{};

    const float pin_hit_r = std::max(7.0f, kPinRadius * zoom_ + 3.0f);
    if (in_canvas) {
        for (auto it = nodes.rbegin(); it != nodes.rend() && !hovered_pin.valid; ++it) {
            const NodeGraphNodeView& n = *it;
            for (size_t i = 0; i < n.outputs.size(); ++i) {
                const Float2 pp = compute_pin_screen_pos(rect, n, true, i);
                const float dx = mpos.x - pp.x;
                const float dy = mpos.y - pp.y;
                if (dx * dx + dy * dy <= pin_hit_r * pin_hit_r) {
                    hovered_pin = {true, n.id, n.outputs[i].name, true, pp};
                    break;
                }
            }
            if (hovered_pin.valid) break;
            for (size_t i = 0; i < n.inputs.size(); ++i) {
                const Float2 pp = compute_pin_screen_pos(rect, n, false, i);
                const float dx = mpos.x - pp.x;
                const float dy = mpos.y - pp.y;
                if (dx * dx + dy * dy <= pin_hit_r * pin_hit_r) {
                    hovered_pin = {true, n.id, n.inputs[i].name, false, pp};
                    break;
                }
            }
        }
    }

    // 5. Render Bezier wires + click-to-disconnect hit test
    uint32_t hovered_link_id = 0u;
    float best_link_dist = 7.0f;
    for (const NodeGraphLinkView& lk : links) {
        Float2 p0{}, p3{};
        if (!find_pin_pos(lk.from_node, lk.from_pin, true, p0) ||
            !find_pin_pos(lk.to_node, lk.to_pin, false, p3)) {
            continue;
        }
        const float d = in_canvas ? distance_to_bezier_wire(mpos, p0, p3) : 999.0f;
        const bool is_hov = (!hovered_pin.valid && d < best_link_dist);
        if (is_hov) {
            best_link_dist = d;
            hovered_link_id = lk.id;
        }
        const uint32_t col = is_hov ? pack_rgba(255, 130, 110, 255) : lk.color;
        draw_bezier_wire(ui, p0, p3, is_hov ? 3.0f : 2.0f, col);
    }

    // 6. Render Nodes & Pins
    uint32_t hovered_node_id = 0u;
    for (const NodeGraphNodeView& n : nodes) {
        const UiRect nr = compute_node_screen_rect(rect, n);
        if (in_canvas && nr.contains(mpos.x, mpos.y)) {
            hovered_node_id = n.id;
        }
        const bool sel = selected_nodes_.contains(n.id);
        ui.add_rect_filled(nr.x, nr.y, nr.w, nr.h, pack_rgba(32, 36, 46, 238));
        ui.add_rect_filled(nr.x, nr.y, nr.w, kHeaderHeight * zoom_, n.header_color);
        if (n.border_color != 0u) {
            const float bw = (n.border_width > 0.0f) ? n.border_width : 2.5f;
            ui.add_rect_border(nr.x - 2.0f, nr.y - 2.0f, nr.w + 4.0f, nr.h + 4.0f, bw, n.border_color);
        }
        ui.add_rect_border(
            nr.x, nr.y, nr.w, nr.h, sel ? 2.0f : 1.0f,
            sel ? pack_rgba(110, 195, 255, 255) : pack_rgba(74, 82, 98, 255));

        const float text_scale = std::clamp(zoom_, 0.65f, 1.15f);
        ui.add_text(nr.x + 6.0f * zoom_, nr.y + 6.0f * zoom_, n.title, pack_rgba(245, 248, 255, 255), text_scale);
        if (!n.subtitle.empty()) {
            const float sub_scale = text_scale * 0.75f;
            const float sub_w = static_cast<float>(n.subtitle.size()) * 6.0f * sub_scale;
            if (nr.w > sub_w + 68.0f * zoom_) {
                ui.add_text(nr.x + nr.w - sub_w - 6.0f * zoom_, nr.y + 7.5f * zoom_,
                            n.subtitle, pack_rgba(210, 224, 245, 210), sub_scale);
            }
        }

        const float pr = std::max(3.0f, kPinRadius * zoom_);
        for (size_t i = 0; i < n.inputs.size(); ++i) {
            const NodeGraphPinView& pin = n.inputs[i];
            const Float2 pp = compute_pin_screen_pos(rect, n, false, i);
            const bool ph = hovered_pin.valid && !hovered_pin.is_output &&
                            hovered_pin.node_id == n.id && hovered_pin.pin_name == pin.name;
            ui.add_rect_filled(pp.x - pr, pp.y - pr, pr * 2.0f, pr * 2.0f,
                               ph ? pack_rgba(255, 240, 140, 255) : pin.color);
            ui.add_text(pp.x + pr + 4.0f * zoom_, pp.y - 4.0f * zoom_,
                        pin.label.empty() ? pin.name : pin.label,
                        pack_rgba(210, 218, 232, 255), text_scale * 0.9f);
        }
        for (size_t i = 0; i < n.outputs.size(); ++i) {
            const NodeGraphPinView& pin = n.outputs[i];
            const Float2 pp = compute_pin_screen_pos(rect, n, true, i);
            const bool ph = hovered_pin.valid && hovered_pin.is_output &&
                            hovered_pin.node_id == n.id && hovered_pin.pin_name == pin.name;
            ui.add_rect_filled(pp.x - pr, pp.y - pr, pr * 2.0f, pr * 2.0f,
                               ph ? pack_rgba(255, 240, 140, 255) : pin.color);
            const std::string_view lbl = pin.label.empty() ? std::string_view(pin.name) : std::string_view(pin.label);
            const float approx_w = static_cast<float>(lbl.size()) * 6.0f * text_scale * 0.9f;
            ui.add_text(pp.x - pr - 4.0f * zoom_ - approx_w, pp.y - 4.0f * zoom_,
                        lbl, pack_rgba(210, 218, 232, 255), text_scale * 0.9f);
        }
    }

    // 7. Interactive LMB state machine (wiring, node drag, link disconnect, box select)
    if (read_only) {
        cancel_interactions();
    }
    if (!read_only && in_canvas && lmb_pressed && !panning_) {
        if (hovered_pin.valid) {
            wiring_ = true;
            wiring_from_output_ = hovered_pin.is_output;
            wire_src_node_ = hovered_pin.node_id;
            wire_src_pin_ = hovered_pin.pin_name;
            wire_start_screen_ = hovered_pin.screen_pos;
        } else if (hovered_node_id != 0u) {
            result.clicked_node_id = hovered_node_id;
            if (ctrl_held) {
                if (selected_nodes_.contains(hovered_node_id)) {
                    selected_nodes_.erase(hovered_node_id);
                } else {
                    selected_nodes_.insert(hovered_node_id);
                }
                result.selection_changed = true;
            } else if (!selected_nodes_.contains(hovered_node_id)) {
                selected_nodes_.clear();
                selected_nodes_.insert(hovered_node_id);
                result.selection_changed = true;
            }
            dragging_nodes_ = true;
            drag_start_mouse_world_ = screen_to_world(rect, mpos);
            drag_start_positions_.clear();
            for (const NodeGraphNodeView& n : nodes) {
                if (selected_nodes_.contains(n.id)) {
                    drag_start_positions_.emplace_back(n.id, n.pos);
                }
            }
        } else if (hovered_link_id != 0u) {
            result.link_deleted = true;
            result.deleted_link_id = hovered_link_id;
        } else {
            if (!ctrl_held && !selected_nodes_.empty()) {
                selected_nodes_.clear();
                result.selection_changed = true;
            }
            box_selecting_ = true;
            box_start_screen_ = mpos;
            box_end_screen_ = mpos;
        }
    }

    if (dragging_nodes_) {
        const Float2 cur_world = screen_to_world(rect, mpos);
        const Float2 delta{cur_world.x - drag_start_mouse_world_.x,
                           cur_world.y - drag_start_mouse_world_.y};
        if (std::abs(delta.x) > 0.25f || std::abs(delta.y) > 0.25f) {
            result.nodes_moved = true;
            result.moved_nodes.reserve(drag_start_positions_.size());
            for (const auto& [nid, start_pos] : drag_start_positions_) {
                result.moved_nodes.emplace_back(nid, Float2{start_pos.x + delta.x, start_pos.y + delta.y});
            }
        }
        if (lmb_released || !lmb_down) {
            result.drag_finished = true;
            dragging_nodes_ = false;
            drag_start_positions_.clear();
        }
    }

    if (wiring_) {
        Float2 p0 = wiring_from_output_ ? wire_start_screen_ : mpos;
        Float2 p3 = wiring_from_output_ ? mpos : wire_start_screen_;
        uint32_t preview_col = pack_rgba(140, 215, 255, 230);

        bool can_drop = false;
        uint32_t cand_from_n = 0u;
        std::string cand_from_p;
        uint32_t cand_to_n = 0u;
        std::string cand_to_p;

        if (hovered_pin.valid && hovered_pin.is_output != wiring_from_output_ &&
            hovered_pin.node_id != wire_src_node_) {
            cand_from_n = wiring_from_output_ ? wire_src_node_ : hovered_pin.node_id;
            cand_from_p = wiring_from_output_ ? wire_src_pin_ : hovered_pin.pin_name;
            cand_to_n   = wiring_from_output_ ? hovered_pin.node_id : wire_src_node_;
            cand_to_p   = wiring_from_output_ ? hovered_pin.pin_name : wire_src_pin_;
            can_drop = callbacks.can_connect
                ? callbacks.can_connect(cand_from_n, cand_from_p, cand_to_n, cand_to_p)
                : true;
            preview_col = can_drop ? pack_rgba(105, 240, 145, 255) : pack_rgba(255, 95, 95, 255);
        }

        draw_bezier_wire(ui, p0, p3, 2.5f, preview_col);

        if (lmb_released || !lmb_down) {
            if (hovered_pin.valid && hovered_pin.is_output != wiring_from_output_ &&
                hovered_pin.node_id != wire_src_node_) {
                if (can_drop) {
                    result.link_created = true;
                    result.new_link_from_node = cand_from_n;
                    result.new_link_from_pin = std::move(cand_from_p);
                    result.new_link_to_node = cand_to_n;
                    result.new_link_to_pin = std::move(cand_to_p);
                } else {
                    result.link_rejected = true;
                }
            }
            wiring_ = false;
            wire_src_node_ = 0u;
            wire_src_pin_.clear();
        }
    }

    if (box_selecting_) {
        box_end_screen_ = mpos;
        const UiRect sel_box{
            std::min(box_start_screen_.x, box_end_screen_.x),
            std::min(box_start_screen_.y, box_end_screen_.y),
            std::abs(box_end_screen_.x - box_start_screen_.x),
            std::abs(box_end_screen_.y - box_start_screen_.y)
        };
        ui.add_rect_filled(sel_box.x, sel_box.y, sel_box.w, sel_box.h, pack_rgba(75, 155, 245, 50));
        ui.add_rect_border(sel_box.x, sel_box.y, sel_box.w, sel_box.h, 1.5f, pack_rgba(120, 195, 255, 235));

        if (lmb_released || !lmb_down) {
            if (sel_box.w > 3.0f || sel_box.h > 3.0f) {
                for (const NodeGraphNodeView& n : nodes) {
                    const UiRect nr = compute_node_screen_rect(rect, n);
                    if (rects_overlap(sel_box, nr)) {
                        selected_nodes_.insert(n.id);
                        result.selection_changed = true;
                    }
                }
            }
            box_selecting_ = false;
        }
    }

    ui.pop_clip_rect();
    return result;
}

} // namespace stratum::editor
