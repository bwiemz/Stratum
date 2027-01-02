#pragma once

#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace stratum::physics {

namespace detail {

template <typename T>
class PhysicsAllocator {
public:
    using value_type = T;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::true_type;

    constexpr PhysicsAllocator() noexcept = default;

    template <typename U>
    constexpr PhysicsAllocator(const PhysicsAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        const size_t align = std::max<size_t>(alignof(T), 16);
        return tracked_container_alloc<T>(n * sizeof(T), align, MemoryTag::Physics);
    }

    void deallocate(T* p, size_t n) noexcept {
        tracked_container_free(p, n * sizeof(T), MemoryTag::Physics);
    }

    template <typename U>
    constexpr bool operator==(const PhysicsAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using PhysicsVector = std::vector<T, PhysicsAllocator<T>>;

} // namespace detail

class DynamicBvh {
public:
    static constexpr float kDefaultFatMargin = 0.08f;
    static constexpr float kDisplacementMultiplier = 2.0f;

    struct Node {
        AABB fat_aabb = AABB::empty();
        uint32_t user_id = UINT32_MAX;
        int32_t parent = -1;
        int32_t left = -1;
        int32_t right = -1;
        int32_t height = -1; // -1 indicates free node in freelist; 0 = leaf; >=1 = internal
        int32_t next_free = -1;

        [[nodiscard]] constexpr bool is_leaf() const noexcept {
            return left < 0;
        }
    };

    explicit DynamicBvh(float fat_margin = kDefaultFatMargin);
    ~DynamicBvh() = default;

    DynamicBvh(const DynamicBvh&) = default;
    DynamicBvh& operator=(const DynamicBvh&) = default;
    DynamicBvh(DynamicBvh&&) noexcept = default;
    DynamicBvh& operator=(DynamicBvh&&) noexcept = default;

    // Inserts a finite AABB with associated user_id and returns its leaf node handle.
    [[nodiscard]] int32_t insert(uint32_t user_id, const AABB& tight_aabb);

    // Removes a leaf node from the tree and frees it.
    void remove(int32_t node_id);

    // Updates a leaf's AABB. Returns true if the fat AABB changed and the node was reinserted.
    // Preserves node_id.
    bool update(int32_t node_id, const AABB& new_tight_aabb, Vec3 displacement = Vec3::zero());

    void clear() noexcept;

    // Translates all active BVH node fat AABBs in-place without mutating tree topology.
    void rebase_origin(Vec3 local_shift) noexcept;

    void query_aabb(const AABB& aabb, std::vector<uint32_t>& out_user_ids) const;

    template <typename Fn>
    void query_aabb(const AABB& aabb, Fn&& callback) const {
        if (root_ < 0) {
            return;
        }
        int32_t stack[512];
        int32_t sp = 0;
        stack[sp++] = root_;
        const Node* const nodes = nodes_.data();

        while (sp > 0) {
            const int32_t idx = stack[--sp];
            const Node& node = nodes[idx];
            if (!node.fat_aabb.intersects(aabb)) {
                continue;
            }
            if (node.is_leaf()) {
                if (!callback(node.user_id)) {
                    return;
                }
            } else {
                if (node.left >= 0 && sp < 512) {
                    stack[sp++] = node.left;
                }
                if (node.right >= 0 && sp < 512) {
                    stack[sp++] = node.right;
                }
            }
        }
    }

    // Raycasts through the BVH. `callback(uint32_t user_id, float current_max_t) -> float`
    // returns the clamped max_t (typically hit distance if closer, else current_max_t).
    // Returning <= 0 terminates traversal early.
    template <typename Fn>
    void raycast(Vec3 origin, Vec3 dir, float max_dist, Fn&& callback) const {
        if (root_ < 0 || max_dist <= 0.0f) {
            return;
        }

        float max_t = max_dist;
        int32_t stack[512];
        int32_t sp = 0;
        stack[sp++] = root_;
        const Node* const nodes = nodes_.data();

        while (sp > 0) {
            const int32_t idx = stack[--sp];
            const Node& node = nodes[idx];
            float t_min = 0.0f;
            if (!ray_intersects_aabb(origin, dir, max_t, node.fat_aabb, t_min)) {
                continue;
            }

            if (node.is_leaf()) {
                max_t = callback(node.user_id, max_t);
                if (max_t <= 0.0f) {
                    return;
                }
            } else {
                // Push farther child first so nearer child is popped first
                float t_left = 0.0f;
                float t_right = 0.0f;
                const bool hit_left = node.left >= 0 &&
                    ray_intersects_aabb(origin, dir, max_t, nodes[node.left].fat_aabb, t_left);
                const bool hit_right = node.right >= 0 &&
                    ray_intersects_aabb(origin, dir, max_t, nodes[node.right].fat_aabb, t_right);

                if (hit_left && hit_right) {
                    if (t_left <= t_right) {
                        if (sp < 512) stack[sp++] = node.right;
                        if (sp < 512) stack[sp++] = node.left;
                    } else {
                        if (sp < 512) stack[sp++] = node.left;
                        if (sp < 512) stack[sp++] = node.right;
                    }
                } else if (hit_left) {
                    if (sp < 512) stack[sp++] = node.left;
                } else if (hit_right) {
                    if (sp < 512) stack[sp++] = node.right;
                }
            }
        }
    }

    [[nodiscard]] int32_t height() const noexcept;
    [[nodiscard]] size_t node_count() const noexcept { return active_node_count_; }
    [[nodiscard]] size_t leaf_count() const noexcept { return leaf_count_; }
    [[nodiscard]] float fat_margin() const noexcept { return fat_margin_; }
    [[nodiscard]] bool is_valid_node(int32_t node_id) const noexcept;
    [[nodiscard]] const AABB& get_fat_aabb(int32_t node_id) const;
    [[nodiscard]] uint32_t get_user_id(int32_t node_id) const;

private:
    [[nodiscard]] int32_t allocate_node();
    void free_node(int32_t node_id) noexcept;
    void insert_leaf(int32_t leaf_id);
    void remove_leaf(int32_t leaf_id);
    [[nodiscard]] int32_t balance(int32_t node_id);
    void refit_ancestors(int32_t node_id);

    [[nodiscard]] static float surface_area(const AABB& aabb) noexcept {
        const Vec3 s = aabb.size();
        return 2.0f * (s.x * s.y + s.y * s.z + s.z * s.x);
    }

    [[nodiscard]] static bool contains_aabb(const AABB& outer, const AABB& inner) noexcept {
        return outer.min.x <= inner.min.x && outer.min.y <= inner.min.y && outer.min.z <= inner.min.z &&
               outer.max.x >= inner.max.x && outer.max.y >= inner.max.y && outer.max.z >= inner.max.z;
    }

    [[nodiscard]] static bool ray_intersects_aabb(Vec3 origin, Vec3 dir, float max_t,
                                                  const AABB& aabb, float& out_tmin) noexcept {
        float tmin = 0.0f;
        float tmax = max_t;
        for (int i = 0; i < 3; ++i) {
            const float o = origin[i];
            const float d = dir[i];
            const float bmin = aabb.min[i];
            const float bmax = aabb.max[i];
            if (std::abs(d) <= 1e-12f) {
                if (o < bmin || o > bmax) {
                    return false;
                }
            } else {
                const float inv_d = 1.0f / d;
                float t1 = (bmin - o) * inv_d;
                float t2 = (bmax - o) * inv_d;
                if (t1 > t2) {
                    std::swap(t1, t2);
                }
                tmin = std::max(tmin, t1);
                tmax = std::min(tmax, t2);
                if (tmin > tmax) {
                    return false;
                }
            }
        }
        out_tmin = tmin;
        return true;
    }

    detail::PhysicsVector<Node> nodes_;
    int32_t root_ = -1;
    int32_t free_head_ = -1;
    size_t active_node_count_ = 0;
    size_t leaf_count_ = 0;
    float fat_margin_ = kDefaultFatMargin;
};

} // namespace stratum::physics
