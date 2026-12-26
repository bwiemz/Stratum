#include "stratum/ecs/archetype.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/log.hpp"

#include <cstring>
#include <new>

namespace stratum::ecs {

uint64_t hash_component_signature(const std::vector<ComponentId>& sorted_ids) noexcept {
    uint64_t h = stratum::kFnv1a64OffsetBasis;
    for (ComponentId id : sorted_ids) {
        h = stratum::hash_combine(h, static_cast<uint64_t>(id));
    }
    return h;
}

Archetype::~Archetype() {
    release_all_chunks();
}

void Archetype::init_layout(std::vector<ComponentMeta> sorted_metas) {
    metas = std::move(sorted_metas);
    component_ids.clear();
    component_ids.reserve(metas.size());
    col_offsets.assign(metas.size(), 0);

    size_t per_entity_bytes = sizeof(Entity);
    uint32_t computed_max_align = 64;
    for (const ComponentMeta& m : metas) {
        component_ids.push_back(m.id);
        per_entity_bytes += m.size;
        computed_max_align = std::max(computed_max_align, std::max<uint32_t>(16u, m.align));
    }
    max_align = computed_max_align;
    signature_hash = hash_component_signature(component_ids);

    const size_t header_end = align_up(sizeof(Chunk), 16);
    if (header_end >= kChunkSize) {
        chunk_capacity = 0;
        chunk_last_byte = static_cast<uint32_t>(sizeof(Chunk));
        return;
    }

    uint32_t cap = static_cast<uint32_t>((kChunkSize - header_end) / std::max<size_t>(per_entity_bytes, 1));
    uint32_t best_entities_off = static_cast<uint32_t>(header_end);
    uint32_t best_last_byte = static_cast<uint32_t>(header_end);
    std::vector<uint32_t> trial_offsets(metas.size(), 0);

    while (cap > 0) {
        size_t off = header_end;
        best_entities_off = static_cast<uint32_t>(off);
        off += static_cast<size_t>(cap) * sizeof(Entity);

        for (size_t i = 0; i < metas.size(); ++i) {
            const size_t col_align = std::max<size_t>(16u, metas[i].align);
            off = align_up(off, col_align);
            trial_offsets[i] = static_cast<uint32_t>(off);
            off += static_cast<size_t>(cap) * metas[i].size;
        }

        if (off <= kChunkSize) {
            best_last_byte = static_cast<uint32_t>(off);
            col_offsets = std::move(trial_offsets);
            break;
        }
        --cap;
    }

    if (cap == 0) {
        log_error("ecs", "Component set exceeds 16 KiB chunk capacity");
    }

    chunk_capacity = cap;
    entities_offset = best_entities_off;
    chunk_last_byte = best_last_byte;
}

int32_t Archetype::column_index(ComponentId id) const noexcept {
    // Component counts per entity are small (typically <= 16), so binary search
    // on sorted component_ids is fast and branch-predictable.
    auto it = std::lower_bound(component_ids.begin(), component_ids.end(), id);
    if (it != component_ids.end() && *it == id) {
        return static_cast<int32_t>(it - component_ids.begin());
    }
    return -1;
}

Chunk* Archetype::allocate_chunk() {
    void* block = tracked_alloc(kChunkSize, max_align, MemoryTag::ECS);
    Chunk* chunk = std::construct_at(static_cast<Chunk*>(block));
    chunk->count = 0;
    chunk->capacity = chunk_capacity;
    chunk->archetype = this;
    chunk->byte_offset_of_last_byte = chunk_last_byte;
    chunks.push_back(chunk);
    return chunk;
}

void Archetype::free_chunk(Chunk* c) noexcept {
    if (!c) {
        return;
    }
    if (c->count > 0) {
        for (size_t i = 0; i < metas.size(); ++i) {
            if (!metas[i].is_trivially_relocatable && metas[i].destruct_fn) {
                metas[i].destruct_fn(c->column_raw(static_cast<uint32_t>(i)), c->count);
            }
        }
        c->count = 0;
    }
    std::destroy_at(c);
    tracked_free(c, kChunkSize, MemoryTag::ECS);
}

void Archetype::reclaim_empty_chunk(Chunk* c) noexcept {
    if (!c || c->count != 0) {
        return;
    }
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (chunks[i] == c) {
            chunks[i] = chunks.back();
            chunks.pop_back();
            free_chunk(c);
            return;
        }
    }
}

Chunk* Archetype::ensure_chunk_with_space() {
    for (Chunk* c : chunks) {
        if (c->count < c->capacity) {
            return c;
        }
    }
    return allocate_chunk();
}

void Archetype::release_all_chunks() noexcept {
    for (Chunk* c : chunks) {
        free_chunk(c);
    }
    chunks.clear();
}

} // namespace stratum::ecs
