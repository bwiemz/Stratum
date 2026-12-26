#include "stratum/ui/ui_tree.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace stratum::ui {

// --- UiDrawList ---

UiDrawList::UiDrawList(UiDrawList&& other) noexcept
    : vertices_(std::move(other.vertices_)),
      indices_(std::move(other.indices_)),
      commands_(std::move(other.commands_)),
      tracked_bytes_(std::exchange(other.tracked_bytes_, 0ULL)) {}

UiDrawList& UiDrawList::operator=(UiDrawList&& other) noexcept {
    if (this != &other) {
        clear();
        vertices_ = std::move(other.vertices_);
        indices_ = std::move(other.indices_);
        commands_ = std::move(other.commands_);
        tracked_bytes_ = std::exchange(other.tracked_bytes_, 0ULL);
    }
    return *this;
}

void UiDrawList::clear() noexcept {
    vertices_.clear();
    indices_.clear();
    commands_.clear();
    if (tracked_bytes_ > 0) {
        MemoryTracker::record_free(MemoryTag::UI, static_cast<size_t>(tracked_bytes_));
        tracked_bytes_ = 0;
    }
}

void UiDrawList::sync_tracked_memory() noexcept {
    const uint64_t next_bytes =
        static_cast<uint64_t>(vertices_.size()) * sizeof(UiVertex) +
        static_cast<uint64_t>(indices_.size()) * sizeof(uint32_t) +
        static_cast<uint64_t>(commands_.size()) * sizeof(UiDrawCmd);
    if (next_bytes > tracked_bytes_) {
        MemoryTracker::record_alloc(MemoryTag::UI, static_cast<size_t>(next_bytes - tracked_bytes_));
    } else if (next_bytes < tracked_bytes_) {
        MemoryTracker::record_free(MemoryTag::UI, static_cast<size_t>(tracked_bytes_ - next_bytes));
    }
    tracked_bytes_ = next_bytes;
}

void UiDrawList::push_quad(const UiRect& rect,
                           const Float4& uv_rect,
                           uint32_t color_rgba8,
                           uint32_t flags,
                           const UiRect& clip_rect,
                           uint64_t texture_id,
                           int32_t z_order) {
    if (rect.empty() || clip_rect.empty() || ((color_rgba8 >> 24u) == 0u)) {
        return;
    }
    const bool is_sdf = (flags == kUiFlagSdfGlyph);
    const uint64_t eff_tex = (flags == kUiFlagTextured) ? texture_id : 0ULL;

    const uint32_t base_v = static_cast<uint32_t>(vertices_.size());
    const uint32_t idx_off = static_cast<uint32_t>(indices_.size());

    vertices_.push_back(UiVertex{{rect.x, rect.y}, {uv_rect.x, uv_rect.y}, color_rgba8, flags});
    vertices_.push_back(UiVertex{{rect.right(), rect.y}, {uv_rect.z, uv_rect.y}, color_rgba8, flags});
    vertices_.push_back(UiVertex{{rect.right(), rect.bottom()}, {uv_rect.z, uv_rect.w}, color_rgba8, flags});
    vertices_.push_back(UiVertex{{rect.x, rect.bottom()}, {uv_rect.x, uv_rect.w}, color_rgba8, flags});

    indices_.push_back(base_v + 0u);
    indices_.push_back(base_v + 1u);
    indices_.push_back(base_v + 2u);
    indices_.push_back(base_v + 0u);
    indices_.push_back(base_v + 2u);
    indices_.push_back(base_v + 3u);

    if (!commands_.empty()) {
        UiDrawCmd& back = commands_.back();
        if (back.clip_rect == clip_rect &&
            back.texture_id == eff_tex &&
            back.is_sdf == is_sdf &&
            back.z_order == z_order &&
            (back.index_offset + back.index_count) == idx_off) {
            back.index_count += 6u;
            return;
        }
    }

    commands_.push_back(UiDrawCmd{
        .index_offset = idx_off,
        .index_count = 6u,
        .clip_rect = clip_rect,
        .texture_id = eff_tex,
        .is_sdf = is_sdf,
        .z_order = z_order
    });
}

void UiDrawList::push_solid_rect(const UiRect& rect,
                                 const UiColor& color,
                                 const UiRect& clip_rect,
                                 int32_t z_order) {
    push_quad(rect, Float4{0.0f, 0.0f, 1.0f, 1.0f}, color.pack_rgba8(), kUiFlagSolid, clip_rect, 0ULL, z_order);
}

void UiDrawList::push_rect_border(const UiRect& rect,
                                  float thickness,
                                  const UiColor& color,
                                  const UiRect& clip_rect,
                                  int32_t z_order) {
    if (thickness <= 0.0f || rect.empty() || color.a <= 1e-4f) {
        return;
    }
    const float t = std::min(thickness, std::min(rect.w, rect.h) * 0.5f);
    if (t <= 0.0f) return;
    push_solid_rect(UiRect{rect.x, rect.y, rect.w, t}, color, clip_rect, z_order);
    push_solid_rect(UiRect{rect.x, rect.bottom() - t, rect.w, t}, color, clip_rect, z_order);
    const float mid_h = std::max(0.0f, rect.h - 2.0f * t);
    if (mid_h > 0.0f) {
        push_solid_rect(UiRect{rect.x, rect.y + t, t, mid_h}, color, clip_rect, z_order);
        push_solid_rect(UiRect{rect.right() - t, rect.y + t, t, mid_h}, color, clip_rect, z_order);
    }
}

// --- UiTree ---

UiTree::UiTree() {
    reset_with_root();
}

UiTree::~UiTree() {
    clear();
}

UiTree::UiTree(UiTree&& other) noexcept
    : slots_(std::move(other.slots_)),
      free_indices_(std::move(other.free_indices_)),
      root_id_(std::exchange(other.root_id_, UiNodeId{})),
      live_count_(std::exchange(other.live_count_, 0u)),
      tracked_bytes_(std::exchange(other.tracked_bytes_, 0ULL)) {}

UiTree& UiTree::operator=(UiTree&& other) noexcept {
    if (this != &other) {
        clear();
        slots_ = std::move(other.slots_);
        free_indices_ = std::move(other.free_indices_);
        root_id_ = std::exchange(other.root_id_, UiNodeId{});
        live_count_ = std::exchange(other.live_count_, 0u);
        tracked_bytes_ = std::exchange(other.tracked_bytes_, 0ULL);
    }
    return *this;
}

void UiTree::clear() noexcept {
    slots_.clear();
    free_indices_.clear();
    root_id_ = {};
    live_count_ = 0;
    if (tracked_bytes_ > 0) {
        MemoryTracker::record_free(MemoryTag::UI, static_cast<size_t>(tracked_bytes_));
        tracked_bytes_ = 0;
    }
}

void UiTree::reset_with_root() {
    clear();
    root_id_ = create_node(UiWidgetKind::Container, "CanvasRoot", {});
    if (UiNode* root = get(root_id_)) {
        root->layout.anchor_min = {0.0f, 0.0f};
        root->layout.anchor_max = {1.0f, 1.0f};
        root->layout.offset_min = {0.0f, 0.0f};
        root->layout.offset_max = {0.0f, 0.0f};
    }
}

void UiTree::sync_tracked_memory() noexcept {
    const uint64_t next_bytes = static_cast<uint64_t>(live_count_) * sizeof(UiNode);
    if (next_bytes > tracked_bytes_) {
        MemoryTracker::record_alloc(MemoryTag::UI, static_cast<size_t>(next_bytes - tracked_bytes_));
    } else if (next_bytes < tracked_bytes_) {
        MemoryTracker::record_free(MemoryTag::UI, static_cast<size_t>(tracked_bytes_ - next_bytes));
    }
    tracked_bytes_ = next_bytes;
}

bool UiTree::is_alive(UiNodeId id) const noexcept {
    if (!id.is_valid() || id.index >= slots_.size()) {
        return false;
    }
    const Slot& s = slots_[id.index];
    return s.alive && s.generation == id.generation;
}

UiNode* UiTree::get(UiNodeId id) noexcept {
    return is_alive(id) ? &slots_[id.index].node : nullptr;
}

const UiNode* UiTree::get(UiNodeId id) const noexcept {
    return is_alive(id) ? &slots_[id.index].node : nullptr;
}

UiNodeId UiTree::find_by_name(std::string_view name) const noexcept {
    if (name.empty()) return {};
    for (const Slot& s : slots_) {
        if (s.alive && s.node.name == name) {
            return s.node.id;
        }
    }
    return {};
}

UiNodeId UiTree::create_node(UiWidgetKind kind, std::string_view name, UiNodeId parent) {
    uint32_t idx = 0;
    if (!free_indices_.empty()) {
        idx = free_indices_.back();
        free_indices_.pop_back();
    } else {
        idx = static_cast<uint32_t>(slots_.size());
        slots_.emplace_back();
    }

    Slot& slot = slots_[idx];
    slot.generation = std::max<uint32_t>(slot.generation + 1u, 1u);
    slot.alive = true;
    slot.node = UiNode{};
    slot.node.id = UiNodeId{idx, slot.generation};
    slot.node.name = std::string(name);
    slot.node.kind = kind;
    slot.node.focusable = (kind == UiWidgetKind::Button ||
                           kind == UiWidgetKind::Slider ||
                           kind == UiWidgetKind::Toggle);
    if (kind == UiWidgetKind::Button) {
        slot.node.text_align_h = UiTextAlignH::Center;
        slot.node.text_align_v = UiTextAlignV::Center;
    }
    if (kind == UiWidgetKind::ScrollView) {
        slot.node.layout.clip_children = true;
    }

    ++live_count_;
    sync_tracked_memory();

    const UiNodeId effective_parent = parent.is_valid() ? parent : root_id_;
    if (effective_parent.is_valid() && effective_parent != slot.node.id && is_alive(effective_parent)) {
        slot.node.parent = effective_parent;
        slots_[effective_parent.index].node.children.push_back(slot.node.id);
    }

    return slot.node.id;
}

void UiTree::detach_from_parent(UiNodeId child) noexcept {
    UiNode* cn = get(child);
    if (!cn || !cn->parent.is_valid()) return;
    if (UiNode* pn = get(cn->parent)) {
        auto& kids = pn->children;
        kids.erase(std::remove(kids.begin(), kids.end(), child), kids.end());
    }
    cn->parent = {};
}

void UiTree::destroy_subtree_recursive(UiNodeId id) noexcept {
    if (!is_alive(id)) return;
    const std::vector<UiNodeId> kids = slots_[id.index].node.children;
    for (UiNodeId cid : kids) {
        destroy_subtree_recursive(cid);
    }
    Slot& s = slots_[id.index];
    s.alive = false;
    s.node = UiNode{};
    free_indices_.push_back(id.index);
    if (live_count_ > 0) --live_count_;
}

bool UiTree::destroy_node(UiNodeId id) noexcept {
    if (!is_alive(id) || id == root_id_) {
        return false;
    }
    detach_from_parent(id);
    destroy_subtree_recursive(id);
    sync_tracked_memory();
    return true;
}

bool UiTree::set_parent(UiNodeId child, UiNodeId new_parent) {
    if (!is_alive(child) || child == root_id_) {
        return false;
    }
    const UiNodeId eff_parent = new_parent.is_valid() ? new_parent : root_id_;
    if (!is_alive(eff_parent) || child == eff_parent) {
        return false;
    }
    // Cycle guard: ensure eff_parent is not a descendant of child
    UiNodeId cur = eff_parent;
    while (cur.is_valid()) {
        if (cur == child) return false;
        const UiNode* n = get(cur);
        cur = n ? n->parent : UiNodeId{};
    }
    detach_from_parent(child);
    slots_[child.index].node.parent = eff_parent;
    slots_[eff_parent.index].node.children.push_back(child);
    return true;
}

void UiTree::collect_preorder(std::vector<UiNodeId>& out) const {
    out.clear();
    if (!is_alive(root_id_)) return;
    out.reserve(live_count_);
    auto visit = [&](auto& self, UiNodeId id) -> void {
        const UiNode* n = get(id);
        if (!n) return;
        out.push_back(id);
        for (UiNodeId cid : n->children) {
            self(self, cid);
        }
    };
    visit(visit, root_id_);
}

UiNodeId UiTree::create_panel(std::string_view name, UiNodeId parent) {
    return create_node(UiWidgetKind::Panel, name, parent);
}

UiNodeId UiTree::create_image(std::string_view name, uint64_t texture_id, UiNodeId parent) {
    const UiNodeId id = create_node(UiWidgetKind::Image, name, parent);
    if (UiNode* n = get(id)) {
        n->texture_id = texture_id;
    }
    return id;
}

UiNodeId UiTree::create_nineslice(std::string_view name, const UiNineSlice& ns, UiNodeId parent) {
    const UiNodeId id = create_node(UiWidgetKind::NineSlice, name, parent);
    if (UiNode* n = get(id)) {
        n->nine_slice = ns;
    }
    return id;
}

UiNodeId UiTree::create_label(std::string_view name, std::string_view text, float font_size, UiNodeId parent) {
    const UiNodeId id = create_node(UiWidgetKind::Label, name, parent);
    if (UiNode* n = get(id)) {
        n->text = std::string(text);
        n->font_size = font_size;
        n->layout.size = {0.0f, 0.0f}; // auto-measure by default
    }
    return id;
}

UiNodeId UiTree::create_button(std::string_view name, std::string_view label, UiNodeId parent) {
    const UiNodeId id = create_node(UiWidgetKind::Button, name, parent);
    if (UiNode* n = get(id)) {
        n->text = std::string(label);
        n->layout.size = {160.0f, 44.0f};
    }
    return id;
}

UiNodeId UiTree::create_slider(std::string_view name, float min_v, float max_v, float initial_v, UiNodeId parent) {
    const UiNodeId id = create_node(UiWidgetKind::Slider, name, parent);
    if (UiNode* n = get(id)) {
        const float lo = std::isfinite(min_v) ? min_v : 0.0f;
        const float hi_raw = std::isfinite(max_v) ? max_v : (lo + 1.0f);
        n->min_value = lo;
        n->max_value = std::max(hi_raw, lo + 1e-4f);
        const float init = std::isfinite(initial_v) ? initial_v : lo;
        n->value = std::clamp(init, n->min_value, n->max_value);
        n->step = (n->max_value - n->min_value) * 0.1f;
        n->layout.size = {200.0f, 28.0f};
    }
    return id;
}

UiNodeId UiTree::create_toggle(std::string_view name, std::string_view label, bool initial_checked, UiNodeId parent) {
    const UiNodeId id = create_node(UiWidgetKind::Toggle, name, parent);
    if (UiNode* n = get(id)) {
        n->text = std::string(label);
        n->checked = initial_checked;
        n->layout.size = {180.0f, 32.0f};
    }
    return id;
}

UiNodeId UiTree::create_progress_bar(std::string_view name, float initial_frac, UiNodeId parent) {
    const UiNodeId id = create_node(UiWidgetKind::ProgressBar, name, parent);
    if (UiNode* n = get(id)) {
        n->min_value = 0.0f;
        n->max_value = 1.0f;
        n->value = std::clamp(initial_frac, 0.0f, 1.0f);
        n->layout.size = {220.0f, 22.0f};
    }
    return id;
}

} // namespace stratum::ui
