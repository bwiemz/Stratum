#include "stratum/physics/bvh.hpp"

#include <cassert>

namespace stratum::physics {

DynamicBvh::DynamicBvh(float fat_margin)
    : fat_margin_(std::max(fat_margin, 0.0f)) {}

int32_t DynamicBvh::allocate_node() {
    if (free_head_ >= 0) {
        const int32_t id = free_head_;
        Node& n = nodes_[static_cast<size_t>(id)];
        free_head_ = n.next_free;
        n = Node{};
        n.height = 0;
        ++active_node_count_;
        return id;
    }

    const int32_t id = static_cast<int32_t>(nodes_.size());
    nodes_.push_back(Node{});
    nodes_[static_cast<size_t>(id)].height = 0;
    ++active_node_count_;
    return id;
}

void DynamicBvh::free_node(int32_t node_id) noexcept {
    assert(node_id >= 0 && static_cast<size_t>(node_id) < nodes_.size());
    Node& n = nodes_[static_cast<size_t>(node_id)];
    n.parent = -1;
    n.left = -1;
    n.right = -1;
    n.user_id = UINT32_MAX;
    n.height = -1;
    n.next_free = free_head_;
    free_head_ = node_id;
    --active_node_count_;
}

int32_t DynamicBvh::insert(uint32_t user_id, const AABB& tight_aabb) {
    const int32_t leaf_id = allocate_node();
    Node& leaf = nodes_[static_cast<size_t>(leaf_id)];
    leaf.user_id = user_id;
    leaf.fat_aabb = tight_aabb;
    leaf.fat_aabb.expand(fat_margin_);
    leaf.height = 0;
    leaf.left = -1;
    leaf.right = -1;
    leaf.parent = -1;

    insert_leaf(leaf_id);
    ++leaf_count_;
    return leaf_id;
}

void DynamicBvh::remove(int32_t node_id) {
    if (!is_valid_node(node_id) || !nodes_[static_cast<size_t>(node_id)].is_leaf()) {
        return;
    }
    remove_leaf(node_id);
    free_node(node_id);
    --leaf_count_;
}

bool DynamicBvh::update(int32_t node_id, const AABB& new_tight_aabb, Vec3 displacement) {
    if (!is_valid_node(node_id) || !nodes_[static_cast<size_t>(node_id)].is_leaf()) {
        return false;
    }

    const AABB& current_fat = nodes_[static_cast<size_t>(node_id)].fat_aabb;
    AABB expanded = new_tight_aabb;
    expanded.expand(fat_margin_);

    if (contains_aabb(current_fat, new_tight_aabb)) {
        // Also check if fat_aabb became excessively oversized (e.g., > 4x margin)
        AABB huge = expanded;
        huge.expand(fat_margin_ * 4.0f);
        if (contains_aabb(huge, current_fat)) {
            return false;
        }
    }

    remove_leaf(node_id);

    // Predict future movement along displacement
    const Vec3 d = displacement * kDisplacementMultiplier;
    if (d.x < 0.0f) expanded.min.x += d.x; else expanded.max.x += d.x;
    if (d.y < 0.0f) expanded.min.y += d.y; else expanded.max.y += d.y;
    if (d.z < 0.0f) expanded.min.z += d.z; else expanded.max.z += d.z;

    nodes_[static_cast<size_t>(node_id)].fat_aabb = expanded;
    insert_leaf(node_id);
    return true;
}

void DynamicBvh::clear() noexcept {
    nodes_.clear();
    root_ = -1;
    free_head_ = -1;
    active_node_count_ = 0;
    leaf_count_ = 0;
}

void DynamicBvh::query_aabb(const AABB& aabb, std::vector<uint32_t>& out_user_ids) const {
    query_aabb(aabb, [&](uint32_t uid) {
        out_user_ids.push_back(uid);
        return true;
    });
}

void DynamicBvh::insert_leaf(int32_t leaf_id) {
    if (root_ < 0) {
        root_ = leaf_id;
        nodes_[static_cast<size_t>(leaf_id)].parent = -1;
        return;
    }

    const AABB leaf_aabb = nodes_[static_cast<size_t>(leaf_id)].fat_aabb;

    // Stage 1: O(log N) greedy SAH descent for best sibling
    int32_t index = root_;
    while (!nodes_[static_cast<size_t>(index)].is_leaf()) {
        const Node& n = nodes_[static_cast<size_t>(index)];
        const int32_t child1 = n.left;
        const int32_t child2 = n.right;

        const float area = surface_area(n.fat_aabb);
        AABB combined = n.fat_aabb;
        combined.merge(leaf_aabb);
        const float combined_area = surface_area(combined);

        const float cost = 2.0f * combined_area;
        const float inheritance_cost = 2.0f * (combined_area - area);

        auto child_cost = [&](int32_t child) -> float {
            const Node& ch = nodes_[static_cast<size_t>(child)];
            AABB aabb = ch.fat_aabb;
            aabb.merge(leaf_aabb);
            const float new_area = surface_area(aabb);
            if (ch.is_leaf()) {
                return new_area + inheritance_cost;
            }
            const float old_area = surface_area(ch.fat_aabb);
            return (new_area - old_area) + inheritance_cost;
        };

        const float cost1 = child_cost(child1);
        const float cost2 = child_cost(child2);

        if (cost < cost1 && cost < cost2) {
            break;
        }
        index = (cost1 < cost2) ? child1 : child2;
    }

    const int32_t best_sibling = index;

    // Create new internal parent combining best_sibling and leaf_id
    const int32_t old_parent = nodes_[static_cast<size_t>(best_sibling)].parent;
    const int32_t new_parent = allocate_node();

    Node& np = nodes_[static_cast<size_t>(new_parent)];
    np.parent = old_parent;
    np.fat_aabb = nodes_[static_cast<size_t>(best_sibling)].fat_aabb;
    np.fat_aabb.merge(leaf_aabb);
    np.height = nodes_[static_cast<size_t>(best_sibling)].height + 1;
    np.left = best_sibling;
    np.right = leaf_id;

    nodes_[static_cast<size_t>(best_sibling)].parent = new_parent;
    nodes_[static_cast<size_t>(leaf_id)].parent = new_parent;

    if (old_parent >= 0) {
        Node& op = nodes_[static_cast<size_t>(old_parent)];
        if (op.left == best_sibling) {
            op.left = new_parent;
        } else {
            op.right = new_parent;
        }
    } else {
        root_ = new_parent;
    }

    refit_ancestors(new_parent);
}

void DynamicBvh::remove_leaf(int32_t leaf_id) {
    if (leaf_id == root_) {
        root_ = -1;
        nodes_[static_cast<size_t>(leaf_id)].parent = -1;
        return;
    }

    const int32_t parent = nodes_[static_cast<size_t>(leaf_id)].parent;
    const int32_t grand_parent = nodes_[static_cast<size_t>(parent)].parent;
    const int32_t sibling = (nodes_[static_cast<size_t>(parent)].left == leaf_id)
                                ? nodes_[static_cast<size_t>(parent)].right
                                : nodes_[static_cast<size_t>(parent)].left;

    nodes_[static_cast<size_t>(leaf_id)].parent = -1;

    if (grand_parent >= 0) {
        Node& gp = nodes_[static_cast<size_t>(grand_parent)];
        if (gp.left == parent) {
            gp.left = sibling;
        } else {
            gp.right = sibling;
        }
        nodes_[static_cast<size_t>(sibling)].parent = grand_parent;
        free_node(parent);
        refit_ancestors(grand_parent);
    } else {
        root_ = sibling;
        nodes_[static_cast<size_t>(sibling)].parent = -1;
        free_node(parent);
    }
}

int32_t DynamicBvh::balance(int32_t iA) {
    Node& A = nodes_[static_cast<size_t>(iA)];
    if (A.is_leaf() || A.height < 2) {
        return iA;
    }

    const int32_t iB = A.left;
    const int32_t iC = A.right;
    Node& B = nodes_[static_cast<size_t>(iB)];
    Node& C = nodes_[static_cast<size_t>(iC)];

    const int32_t bal = C.height - B.height;

    // Rotate C up
    if (bal > 1) {
        const int32_t iF = C.left;
        const int32_t iG = C.right;
        Node& F = nodes_[static_cast<size_t>(iF)];
        Node& G = nodes_[static_cast<size_t>(iG)];

        C.left = iA;
        C.parent = A.parent;
        A.parent = iC;

        if (C.parent >= 0) {
            Node& P = nodes_[static_cast<size_t>(C.parent)];
            if (P.left == iA) {
                P.left = iC;
            } else {
                P.right = iC;
            }
        } else {
            root_ = iC;
        }

        if (F.height > G.height) {
            C.right = iF;
            A.right = iG;
            G.parent = iA;
            A.fat_aabb = B.fat_aabb;
            A.fat_aabb.merge(G.fat_aabb);
            C.fat_aabb = A.fat_aabb;
            C.fat_aabb.merge(F.fat_aabb);
            A.height = 1 + std::max(B.height, G.height);
            C.height = 1 + std::max(A.height, F.height);
        } else {
            C.right = iG;
            A.right = iF;
            F.parent = iA;
            A.fat_aabb = B.fat_aabb;
            A.fat_aabb.merge(F.fat_aabb);
            C.fat_aabb = A.fat_aabb;
            C.fat_aabb.merge(G.fat_aabb);
            A.height = 1 + std::max(B.height, F.height);
            C.height = 1 + std::max(A.height, G.height);
        }
        return iC;
    }

    // Rotate B up
    if (bal < -1) {
        const int32_t iD = B.left;
        const int32_t iE = B.right;
        Node& D = nodes_[static_cast<size_t>(iD)];
        Node& E = nodes_[static_cast<size_t>(iE)];

        B.right = iA;
        B.parent = A.parent;
        A.parent = iB;

        if (B.parent >= 0) {
            Node& P = nodes_[static_cast<size_t>(B.parent)];
            if (P.left == iA) {
                P.left = iB;
            } else {
                P.right = iB;
            }
        } else {
            root_ = iB;
        }

        if (D.height > E.height) {
            B.left = iD;
            A.left = iE;
            E.parent = iA;
            A.fat_aabb = C.fat_aabb;
            A.fat_aabb.merge(E.fat_aabb);
            B.fat_aabb = A.fat_aabb;
            B.fat_aabb.merge(D.fat_aabb);
            A.height = 1 + std::max(C.height, E.height);
            B.height = 1 + std::max(A.height, D.height);
        } else {
            B.left = iE;
            A.left = iD;
            D.parent = iA;
            A.fat_aabb = C.fat_aabb;
            A.fat_aabb.merge(D.fat_aabb);
            B.fat_aabb = A.fat_aabb;
            B.fat_aabb.merge(E.fat_aabb);
            A.height = 1 + std::max(C.height, D.height);
            B.height = 1 + std::max(A.height, E.height);
        }
        return iB;
    }

    return iA;
}

void DynamicBvh::refit_ancestors(int32_t node_id) {
    int32_t index = node_id;
    while (index >= 0) {
        index = balance(index);
        Node& n = nodes_[static_cast<size_t>(index)];
        const Node& l = nodes_[static_cast<size_t>(n.left)];
        const Node& r = nodes_[static_cast<size_t>(n.right)];
        n.height = 1 + std::max(l.height, r.height);
        n.fat_aabb = l.fat_aabb;
        n.fat_aabb.merge(r.fat_aabb);
        index = n.parent;
    }
}

int32_t DynamicBvh::height() const noexcept {
    if (root_ < 0) {
        return 0;
    }
    return nodes_[static_cast<size_t>(root_)].height;
}

bool DynamicBvh::is_valid_node(int32_t node_id) const noexcept {
    return node_id >= 0 &&
           static_cast<size_t>(node_id) < nodes_.size() &&
           nodes_[static_cast<size_t>(node_id)].height >= 0;
}

const AABB& DynamicBvh::get_fat_aabb(int32_t node_id) const {
    return nodes_[static_cast<size_t>(node_id)].fat_aabb;
}

uint32_t DynamicBvh::get_user_id(int32_t node_id) const {
    return nodes_[static_cast<size_t>(node_id)].user_id;
}

void DynamicBvh::rebase_origin(Vec3 local_shift) noexcept {
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }
    for (Node& node : nodes_) {
        if (node.height >= 0) {
            node.fat_aabb.min += local_shift;
            node.fat_aabb.max += local_shift;
        }
    }
}

} // namespace stratum::physics
