#pragma once

#include "stratum/core/math.hpp"
#include "stratum/editor/editor_ui.hpp"
#include "stratum/platform/input.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stratum::editor {

// Shared reusable visual node-graph canvas widget built on UiCanvas
// (used by Rank 20 Visual Material Editor and Rank 21 Animation Graph Editor).
struct NodeGraphPinView {
    std::string name;
    std::string label;
    uint32_t type_id = 0u;
    uint32_t color = pack_rgba(140, 200, 255, 255);
    bool is_output = false;
};

struct NodeGraphNodeView {
    uint32_t id = 0u;
    std::string title;
    std::string subtitle;
    Float2 pos{0.0f, 0.0f};
    Float2 size{172.0f, 84.0f};
    uint32_t header_color = pack_rgba(52, 92, 148, 255);
    uint32_t border_color = 0u; // Optional override glow border (e.g., live Blueprint execution highlight)
    float border_width = 0.0f;
    std::vector<NodeGraphPinView> inputs;
    std::vector<NodeGraphPinView> outputs;
};

struct NodeGraphLinkView {
    uint32_t id = 0u;
    uint32_t from_node = 0u;
    std::string from_pin;
    uint32_t to_node = 0u;
    std::string to_pin;
    uint32_t color = pack_rgba(145, 210, 255, 235);
};

struct NodeGraphCallbacks {
    // Returns true if connecting (from_node.from_pin -> to_node.to_pin) is valid
    // (compatible types and acyclic).
    std::function<bool(uint32_t from_node, std::string_view from_pin,
                       uint32_t to_node, std::string_view to_pin)> can_connect;
};

struct NodeGraphInteraction {
    bool nodes_moved = false;
    bool drag_finished = false;
    std::vector<std::pair<uint32_t, Float2>> moved_nodes;

    bool link_created = false;
    uint32_t new_link_from_node = 0u;
    std::string new_link_from_pin;
    uint32_t new_link_to_node = 0u;
    std::string new_link_to_pin;
    bool link_rejected = false;

    bool link_deleted = false;
    uint32_t deleted_link_id = 0u;

    uint32_t clicked_node_id = 0u;
    bool selection_changed = false;
};

class NodeGraphCanvas {
public:
    static constexpr float kMinZoom = 0.35f;
    static constexpr float kMaxZoom = 2.25f;
    static constexpr float kHeaderHeight = 24.0f;
    static constexpr float kPinRowHeight = 18.0f;
    static constexpr float kPinRadius = 5.0f;

    NodeGraphCanvas() = default;

    void reset_view() noexcept {
        pan_ = Float2{0.0f, 0.0f};
        zoom_ = 1.0f;
        clear_selection();
        cancel_interactions();
    }

    void set_pan(Float2 pan) noexcept { pan_ = pan; }
    [[nodiscard]] Float2 pan() const noexcept { return pan_; }

    void set_zoom(float zoom) noexcept;
    [[nodiscard]] float zoom() const noexcept { return zoom_; }

    void clear_selection() noexcept { selected_nodes_.clear(); }
    void select_node(uint32_t node_id, bool additive = false);
    [[nodiscard]] bool is_node_selected(uint32_t node_id) const noexcept {
        return selected_nodes_.contains(node_id);
    }
    [[nodiscard]] const std::unordered_set<uint32_t>& selected_nodes() const noexcept {
        return selected_nodes_;
    }

    // Coordinate transforms between graph world space and screen space inside `rect`
    [[nodiscard]] Float2 world_to_screen(const UiRect& rect, Float2 world_pos) const noexcept;
    [[nodiscard]] Float2 screen_to_world(const UiRect& rect, Float2 screen_pos) const noexcept;

    // Computes canonical node screen rect and pin screen center for hit-testing & wire drawing
    [[nodiscard]] UiRect compute_node_screen_rect(const UiRect& canvas_rect,
                                                  const NodeGraphNodeView& node) const noexcept;
    [[nodiscard]] Float2 compute_pin_screen_pos(const UiRect& canvas_rect,
                                                const NodeGraphNodeView& node,
                                                bool is_output,
                                                size_t pin_index) const noexcept;

    // Renders grid, Bezier wires, typed nodes/pins, box-select marquee, and processes mouse interaction.
    [[nodiscard]] NodeGraphInteraction draw_and_update(
        UiCanvas& ui,
        const platform::InputSystem& input,
        const UiRect& rect,
        const std::vector<NodeGraphNodeView>& nodes,
        const std::vector<NodeGraphLinkView>& links,
        const NodeGraphCallbacks& callbacks = {},
        bool read_only = false);

    // Draws a smooth cubic Bezier wire between two screen-space points on UiCanvas.
    static void draw_bezier_wire(UiCanvas& ui,
                                 Float2 p0,
                                 Float2 p3,
                                 float thickness,
                                 uint32_t color,
                                 uint32_t segments = 16u);

    // Minimum distance from screen point `pt` to a cubic Bezier wire (for link click-to-delete).
    [[nodiscard]] static float distance_to_bezier_wire(Float2 pt,
                                                       Float2 p0,
                                                       Float2 p3,
                                                       uint32_t segments = 16u) noexcept;

private:
    void cancel_interactions() noexcept;

    Float2 pan_{0.0f, 0.0f};
    float zoom_ = 1.0f;
    std::unordered_set<uint32_t> selected_nodes_;

    // Pan state
    bool panning_ = false;
    Float2 pan_anchor_mouse_{0.0f, 0.0f};
    Float2 pan_anchor_offset_{0.0f, 0.0f};

    // Node group drag state
    bool dragging_nodes_ = false;
    Float2 drag_start_mouse_world_{0.0f, 0.0f};
    std::vector<std::pair<uint32_t, Float2>> drag_start_positions_;

    // Wire creation drag state
    bool wiring_ = false;
    bool wiring_from_output_ = true;
    uint32_t wire_src_node_ = 0u;
    std::string wire_src_pin_;
    Float2 wire_start_screen_{0.0f, 0.0f};

    // Multi-node box select state
    bool box_selecting_ = false;
    Float2 box_start_screen_{0.0f, 0.0f};
    Float2 box_end_screen_{0.0f, 0.0f};
};

} // namespace stratum::editor
