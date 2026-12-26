#pragma once

#include "stratum/ui/font_atlas.hpp"
#include "stratum/ui/ui_layout.hpp"
#include "stratum/ui/ui_types.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::ui {

enum class UiWidgetKind : uint8_t {
    Container = 0,
    Panel = 1,
    Image = 2,
    NineSlice = 3,
    Label = 4,
    Button = 5,
    Slider = 6,
    Toggle = 7,
    ProgressBar = 8,
    ScrollView = 9,
};

struct UiNineSlice {
    UiEdges border_px{10.0f, 10.0f, 10.0f, 10.0f}; // virtual pixel corner/border thickness
    UiEdges border_uv{0.25f, 0.25f, 0.25f, 0.25f}; // UV border fraction inside uv_rect
    uint64_t texture_id = 0;                       // 0 = crisp procedural solid+bevel 9-slice
    Float4 uv_rect{0.0f, 0.0f, 1.0f, 1.0f};
    UiColor tint = UiColor::white();
};

struct UiFocusNeighbors {
    UiNodeId up{};
    UiNodeId down{};
    UiNodeId left{};
    UiNodeId right{};
};

struct UiStyle {
    UiColor bg_color = UiColor::from_rgba8(28, 34, 46, 230);
    UiColor hover_color = UiColor::from_rgba8(48, 60, 82, 245);
    UiColor pressed_color = UiColor::from_rgba8(32, 96, 178, 255);
    UiColor border_color = UiColor::from_rgba8(92, 108, 134, 255);
    UiColor focused_border_color = UiColor::from_rgba8(246, 198, 56, 255);
    UiColor text_color = UiColor::from_rgba8(242, 246, 252, 255);
    UiColor fill_color = UiColor::from_rgba8(54, 186, 108, 255);
    UiColor disabled_color = UiColor::from_rgba8(64, 68, 76, 150);
    float border_width = 1.0f;
    float opacity = 1.0f;
};

struct UiNode {
    UiNodeId id{};
    std::string name;
    UiWidgetKind kind = UiWidgetKind::Container;

    UiNodeId parent{};
    std::vector<UiNodeId> children;

    bool visible = true;
    bool enabled = true;
    bool focusable = false;

    UiLayoutProps layout{};
    UiStyle style{};

    // Label / Button / Toggle text payload
    std::string text;
    float font_size = 18.0f;
    UiTextAlignH text_align_h = UiTextAlignH::Left;
    UiTextAlignV text_align_v = UiTextAlignV::Center;
    bool text_wrap = false;

    // Image payload
    uint64_t texture_id = 0;
    Float4 uv_rect{0.0f, 0.0f, 1.0f, 1.0f};
    UiColor tint = UiColor::white();

    // NineSlice payload
    UiNineSlice nine_slice{};

    // Slider / ProgressBar payload
    float value = 0.0f;
    float min_value = 0.0f;
    float max_value = 1.0f;
    float step = 0.1f;

    // Toggle payload
    bool checked = false;

    // ScrollView offset (virtual pixels)
    Float2 scroll_offset{0.0f, 0.0f};

    // Callbacks
    std::function<void(UiNodeId)> on_click;
    std::function<void(UiNodeId, float)> on_value_changed;
    std::function<void(UiNodeId, bool)> on_toggled;

    // Navigation & interactive state
    UiFocusNeighbors neighbors{};
    bool hovered = false;
    bool pressed = false;
    bool focused = false;

    // Animated visual transforms (applied on top of solved layout without mutating author props)
    Float2 anim_offset{0.0f, 0.0f};
    Float2 anim_scale{1.0f, 1.0f};
    float anim_opacity = 1.0f;

    // Layout solver outputs (updated every frame by solve_ui_layout)
    Float2 measured_size{0.0f, 0.0f};
    UiRect layout_rect{}; // virtual pixels
    UiRect screen_rect{}; // physical framebuffer pixels (with anim_offset & anim_scale applied)
    UiRect clip_rect{};   // physical framebuffer scissor rect
};

// Retained generational-handle UI tree tracked cleanly under MemoryTag::UI.
class UiTree {
public:
    UiTree();
    ~UiTree();

    UiTree(const UiTree&) = delete;
    UiTree& operator=(const UiTree&) = delete;
    UiTree(UiTree&& other) noexcept;
    UiTree& operator=(UiTree&& other) noexcept;

    void clear() noexcept;
    void reset_with_root();

    [[nodiscard]] UiNodeId root() const noexcept { return root_id_; }
    [[nodiscard]] bool is_alive(UiNodeId id) const noexcept;
    [[nodiscard]] size_t live_count() const noexcept { return live_count_; }
    [[nodiscard]] uint64_t tracked_bytes() const noexcept { return tracked_bytes_; }

    [[nodiscard]] UiNodeId create_node(UiWidgetKind kind,
                                       std::string_view name = {},
                                       UiNodeId parent = {});
    bool destroy_node(UiNodeId id) noexcept;
    bool set_parent(UiNodeId child, UiNodeId new_parent);

    [[nodiscard]] UiNode* get(UiNodeId id) noexcept;
    [[nodiscard]] const UiNode* get(UiNodeId id) const noexcept;
    [[nodiscard]] UiNodeId find_by_name(std::string_view name) const noexcept;

    // Collects all live node IDs in deterministic pre-order traversal from root.
    void collect_preorder(std::vector<UiNodeId>& out) const;

    // Convenience typed widget builders
    [[nodiscard]] UiNodeId create_panel(std::string_view name, UiNodeId parent = {});
    [[nodiscard]] UiNodeId create_image(std::string_view name, uint64_t texture_id, UiNodeId parent = {});
    [[nodiscard]] UiNodeId create_nineslice(std::string_view name, const UiNineSlice& ns, UiNodeId parent = {});
    [[nodiscard]] UiNodeId create_label(std::string_view name, std::string_view text, float font_size = 18.0f, UiNodeId parent = {});
    [[nodiscard]] UiNodeId create_button(std::string_view name, std::string_view label, UiNodeId parent = {});
    [[nodiscard]] UiNodeId create_slider(std::string_view name, float min_v, float max_v, float initial_v, UiNodeId parent = {});
    [[nodiscard]] UiNodeId create_toggle(std::string_view name, std::string_view label, bool initial_checked = false, UiNodeId parent = {});
    [[nodiscard]] UiNodeId create_progress_bar(std::string_view name, float initial_frac = 1.0f, UiNodeId parent = {});

private:
    struct Slot {
        uint32_t generation = 0;
        bool alive = false;
        UiNode node{};
    };

    void destroy_subtree_recursive(UiNodeId id) noexcept;
    void detach_from_parent(UiNodeId child) noexcept;
    void sync_tracked_memory() noexcept;

    std::vector<Slot> slots_;
    std::vector<uint32_t> free_indices_;
    UiNodeId root_id_{};
    size_t live_count_ = 0;
    uint64_t tracked_bytes_ = 0;
};

} // namespace stratum::ui
