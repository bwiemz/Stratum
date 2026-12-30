#include "stratum/ecs/world.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <cstring>
#include <new>

namespace stratum::ecs {

World::World() {
    empty_archetype_ = find_or_create_archetype({});
}

World::~World() {
    clear();
}

void World::clear() noexcept {
    for (auto& arch : archetypes_) {
        arch->release_all_chunks();
    }
    archetypes_.clear();
    signature_buckets_.clear();
    component_metas_.clear();
    slots_.clear();
    free_indices_.clear();
    alive_count_ = 0;
    recycled_count_ = 0ULL;
    max_generation_ = 0u;
    empty_archetype_ = nullptr;
}

Entity World::create_entity() {
    if (!empty_archetype_) {
        empty_archetype_ = find_or_create_archetype({});
    }

    uint32_t idx = 0;
    if (!free_indices_.empty()) {
        idx = free_indices_.back();
        free_indices_.pop_back();
        ++recycled_count_;
    } else {
        idx = static_cast<uint32_t>(slots_.size());
        slots_.push_back(EntitySlot{});
    }

    EntitySlot& slot = slots_[idx];
    const Entity e{idx, slot.generation};

    Chunk* chunk = empty_archetype_->ensure_chunk_with_space();
    const uint32_t row = chunk->count++;
    chunk->entities()[row] = e;

    slot.alive = true;
    slot.archetype = empty_archetype_;
    slot.chunk = chunk;
    slot.row_index = row;
    ++alive_count_;
    return e;
}

void World::destroy_entity(Entity e) {
    if (!is_alive(e)) {
        return;
    }

    // Safely unlink from any parent/child/sibling chain before destroying components
    if (has<HierarchyComponent>(e)) {
        unlink_hierarchy(*this, e);
    }

    EntitySlot& slot = slots_[e.index];
    Archetype* arch = slot.archetype;
    Chunk* chunk = slot.chunk;
    const uint32_t row = slot.row_index;

    // Destroy all components belonging to the destroyed entity
    for (size_t i = 0; i < arch->metas.size(); ++i) {
        const ComponentMeta& m = arch->metas[i];
        if (!m.is_trivially_relocatable && m.destruct_fn) {
            uint8_t* ptr = static_cast<uint8_t*>(chunk->column_raw(static_cast<uint32_t>(i))) +
                           static_cast<size_t>(row) * m.size;
            m.destruct_fn(ptr, 1);
        }
    }

    compact_moved_out_row(arch, chunk, row);

    slot.alive = false;
    ++slot.generation;
    if (slot.generation > max_generation_) {
        max_generation_ = slot.generation;
    }
    slot.archetype = nullptr;
    slot.chunk = nullptr;
    slot.row_index = 0;
    free_indices_.push_back(e.index);
    --alive_count_;
}

bool World::is_alive(Entity e) const noexcept {
    return e.index < slots_.size() &&
           slots_[e.index].alive &&
           slots_[e.index].generation == e.generation;
}

const Archetype* World::entity_archetype(Entity e) const noexcept {
    if (!is_alive(e)) {
        return nullptr;
    }
    return slots_[e.index].archetype;
}

const Chunk* World::entity_chunk(Entity e) const noexcept {
    if (!is_alive(e)) {
        return nullptr;
    }
    return slots_[e.index].chunk;
}

Archetype* World::find_or_create_archetype(std::vector<ComponentMeta> sorted_metas) {
    std::vector<ComponentId> ids;
    ids.reserve(sorted_metas.size());
    for (const ComponentMeta& m : sorted_metas) {
        ids.push_back(m.id);
    }
    const uint64_t sig_hash = hash_component_signature(ids);

    auto& bucket = signature_buckets_[sig_hash];
    for (Archetype* existing : bucket) {
        if (existing->component_ids == ids) {
            return existing;
        }
    }

    auto arch = std::make_unique<Archetype>();
    arch->init_layout(std::move(sorted_metas));
    Archetype* raw = arch.get();
    archetypes_.push_back(std::move(arch));
    bucket.push_back(raw);
    return raw;
}

Archetype* World::find_or_create_add_archetype(Archetype* src, const ComponentMeta& added) {
    if (auto it = src->add_edges.find(added.id); it != src->add_edges.end()) {
        return it->second;
    }

    std::vector<ComponentMeta> next_metas = src->metas;
    auto pos = std::lower_bound(
        next_metas.begin(), next_metas.end(), added.id,
        [](const ComponentMeta& m, ComponentId id) { return m.id < id; });
    next_metas.insert(pos, added);

    Archetype* dst = find_or_create_archetype(std::move(next_metas));
    src->add_edges.emplace(added.id, dst);
    dst->remove_edges.emplace(added.id, src);
    return dst;
}

Archetype* World::find_or_create_remove_archetype(Archetype* src, ComponentId removed_id) {
    if (auto it = src->remove_edges.find(removed_id); it != src->remove_edges.end()) {
        return it->second;
    }

    std::vector<ComponentMeta> next_metas;
    next_metas.reserve(src->metas.size() > 0 ? src->metas.size() - 1 : 0);
    for (const ComponentMeta& m : src->metas) {
        if (m.id != removed_id) {
            next_metas.push_back(m);
        }
    }

    Archetype* dst = find_or_create_archetype(std::move(next_metas));
    src->remove_edges.emplace(removed_id, dst);
    dst->add_edges.emplace(removed_id, src);
    return dst;
}

void World::move_shared_columns(Archetype* dst_arch, Chunk* dst_chunk, uint32_t dst_row,
                                Archetype* src_arch, Chunk* src_chunk, uint32_t src_row) {
    // Both component_ids vectors are sorted ascending; merge-walk in O(N + M)
    size_t si = 0;
    size_t di = 0;
    const size_t sn = src_arch->metas.size();
    const size_t dn = dst_arch->metas.size();

    while (si < sn && di < dn) {
        const ComponentId sid = src_arch->component_ids[si];
        const ComponentId did = dst_arch->component_ids[di];
        if (sid < did) {
            ++si;
        } else if (did < sid) {
            ++di;
        } else {
            const ComponentMeta& m = src_arch->metas[si];
            uint8_t* src_ptr = static_cast<uint8_t*>(src_chunk->column_raw(static_cast<uint32_t>(si))) +
                               static_cast<size_t>(src_row) * m.size;
            uint8_t* dst_ptr = static_cast<uint8_t*>(dst_chunk->column_raw(static_cast<uint32_t>(di))) +
                               static_cast<size_t>(dst_row) * m.size;
            if (m.is_trivially_relocatable) {
                std::memcpy(dst_ptr, src_ptr, m.size);
            } else if (m.move_fn) {
                m.move_fn(dst_ptr, src_ptr, 1);
            }
            ++si;
            ++di;
        }
    }
}

void World::compact_moved_out_row(Archetype* arch, Chunk* chunk, uint32_t removed_row) {
    const uint32_t last_row = chunk->count - 1;
    if (removed_row != last_row) {
        Entity* ents = chunk->entities();
        const Entity moved_entity = ents[last_row];
        ents[removed_row] = moved_entity;

        for (size_t i = 0; i < arch->metas.size(); ++i) {
            const ComponentMeta& m = arch->metas[i];
            uint8_t* col_base = static_cast<uint8_t*>(chunk->column_raw(static_cast<uint32_t>(i)));
            uint8_t* dst_ptr = col_base + static_cast<size_t>(removed_row) * m.size;
            uint8_t* src_ptr = col_base + static_cast<size_t>(last_row) * m.size;
            if (m.is_trivially_relocatable) {
                std::memcpy(dst_ptr, src_ptr, m.size);
            } else if (m.move_fn) {
                m.move_fn(dst_ptr, src_ptr, 1);
            }
        }

        if (is_alive(moved_entity)) {
            slots_[moved_entity.index].row_index = removed_row;
        }
    }
    --chunk->count;
    if (chunk->count == 0) {
        arch->reclaim_empty_chunk(chunk);
    }
}

} // namespace stratum::ecs
