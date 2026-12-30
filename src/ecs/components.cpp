#include "stratum/ecs/components.hpp"

#include <cstdint>
#include <vector>

namespace stratum::ecs {

namespace {

bool would_create_cycle(const World& world, Entity child, Entity candidate_parent) {
    Entity cur = candidate_parent;
    const uint32_t max_steps = world.slot_capacity() + 1;
    for (uint32_t step = 0; step < max_steps && world.is_alive(cur); ++step) {
        if (cur == child) {
            return true;
        }
        const auto* h = world.get<HierarchyComponent>(cur);
        if (!h) {
            break;
        }
        cur = h->parent;
    }
    return false;
}

void detach_from_parent(World& world, Entity child) {
    auto* child_h = world.get<HierarchyComponent>(child);
    if (!child_h) {
        return;
    }
    const Entity old_parent = child_h->parent;
    const Entity old_next = child_h->next_sibling;
    child_h->parent = Entity::null();
    child_h->next_sibling = Entity::null();

    if (!world.is_alive(old_parent)) {
        return;
    }
    auto* parent_h = world.get<HierarchyComponent>(old_parent);
    if (!parent_h) {
        return;
    }

    if (parent_h->first_child == child) {
        parent_h->first_child = old_next;
        return;
    }

    Entity prev = parent_h->first_child;
    const uint32_t max_steps = world.slot_capacity() + 1;
    for (uint32_t step = 0; step < max_steps && world.is_alive(prev); ++step) {
        auto* prev_h = world.get<HierarchyComponent>(prev);
        if (!prev_h) {
            break;
        }
        if (prev_h->next_sibling == child) {
            prev_h->next_sibling = old_next;
            return;
        }
        prev = prev_h->next_sibling;
    }
}

} // namespace

void attach_child(World& world, Entity child, Entity parent) {
    if (!world.is_alive(child)) {
        return;
    }
    if (!world.is_alive(parent)) {
        detach_from_parent(world, child);
        return;
    }
    if (child == parent || would_create_cycle(world, child, parent)) {
        return;
    }

    if (!world.has<HierarchyComponent>(child)) {
        world.add_component<HierarchyComponent>(child);
    } else {
        detach_from_parent(world, child);
    }

    if (!world.has<HierarchyComponent>(parent)) {
        world.add_component<HierarchyComponent>(parent);
    }

    auto* child_h = world.get<HierarchyComponent>(child);
    auto* parent_h = world.get<HierarchyComponent>(parent);
    if (!child_h || !parent_h) {
        return;
    }

    child_h->parent = parent;
    child_h->next_sibling = parent_h->first_child;
    parent_h->first_child = child;

    if (auto* t = world.get<TransformComponent>(child)) {
        t->dirty = true;
    }
}

void unlink_hierarchy(World& world, Entity e) {
    if (!world.is_alive(e)) {
        return;
    }
    auto* h = world.get<HierarchyComponent>(e);
    if (!h) {
        return;
    }

    // Snapshot first_child before detaching from parent
    Entity child = h->first_child;
    h->first_child = Entity::null();

    detach_from_parent(world, e);

    // Orphan direct children safely with cycle guard
    const uint32_t max_steps = world.slot_capacity() + 1;
    for (uint32_t step = 0; step < max_steps && world.is_alive(child); ++step) {
        auto* ch = world.get<HierarchyComponent>(child);
        if (!ch) {
            break;
        }
        const Entity next = ch->next_sibling;
        ch->parent = Entity::null();
        ch->next_sibling = Entity::null();
        if (auto* ct = world.get<TransformComponent>(child)) {
            ct->dirty = true;
        }
        child = next;
    }
}

void propagate_transforms(World& world) {
    const uint32_t cap = world.slot_capacity();
    if (cap == 0) {
        return;
    }

    // Fast path for flat worlds (zero HierarchyComponent entities): direct SoA chunk scan
    // with zero heap allocations and zero per-entity slot/archetype lookups.
    if (!world.has_any<HierarchyComponent>()) {
        world.each_chunk<TransformComponent>(
            [](std::span<Entity>, std::span<TransformComponent> tfs) {
                for (TransformComponent& tf : tfs) {
                    if (tf.dirty) {
                        tf.world_matrix = Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(tf.scale));
                        tf.dirty = false;
                    }
                }
            });
        return;
    }

    // state: 0 = unvisited, 1 = visiting (cycle guard), 2 = resolved
    std::vector<uint8_t> state(cap, 0);
    std::vector<uint8_t> updated(cap, 0);
    std::vector<Entity> chain;
    chain.reserve(32);

    world.each<TransformComponent>([&](Entity e, TransformComponent& root_tf) {
        if (!e.is_valid() || e.index >= cap || state[e.index] == 2) {
            return;
        }

        // Iterative ancestor walk to handle arbitrary depth without stack overflow
        // and guard against any cycle or dead parent entity.
        chain.clear();
        Entity cur = e;
        bool cycle_detected = false;

        while (world.is_alive(cur) && cur.index < cap) {
            if (state[cur.index] == 2) {
                break;
            }
            if (state[cur.index] == 1) {
                cycle_detected = true;
                break;
            }
            if (!world.has<TransformComponent>(cur)) {
                break;
            }
            state[cur.index] = 1;
            chain.push_back(cur);

            const auto* h = world.get<HierarchyComponent>(cur);
            if (!h || !world.is_alive(h->parent) || !world.has<TransformComponent>(h->parent)) {
                break;
            }
            cur = h->parent;
        }

        // Resolve from top-most ancestor down to `e`
        for (size_t i = chain.size(); i > 0; --i) {
            const Entity node = chain[i - 1];
            TransformComponent* tf = world.get<TransformComponent>(node);
            if (!tf) {
                state[node.index] = 2;
                continue;
            }

            const auto* h = world.get<HierarchyComponent>(node);
            bool has_valid_parent = false;
            Entity parent = Entity::null();
            if (h && world.is_alive(h->parent) && h->parent.index < cap &&
                world.has<TransformComponent>(h->parent) &&
                !(cycle_detected && i == chain.size() && h->parent == cur)) {
                // Only treat parent as valid if it was already resolved (state == 2)
                if (state[h->parent.index] == 2) {
                    has_valid_parent = true;
                    parent = h->parent;
                }
            }

            const bool parent_updated = has_valid_parent && (updated[parent.index] != 0);
            if (tf->dirty || parent_updated) {
                const Mat4 local = Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale));
                if (has_valid_parent) {
                    const TransformComponent* ptf = world.get<TransformComponent>(parent);
                    tf->world_matrix = ptf->world_matrix * local;
                } else {
                    tf->world_matrix = local;
                }
                tf->dirty = false;
                updated[node.index] = 1;
            }
            state[node.index] = 2;
        }

        (void)root_tf;
    });
}

} // namespace stratum::ecs
