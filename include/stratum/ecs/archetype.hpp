#pragma once

#include "stratum/core/memory.hpp"
#include "stratum/ecs/component.hpp"
#include "stratum/ecs/entity.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace stratum::ecs {

inline constexpr size_t kChunkSize = 16384;

struct Archetype;

struct Chunk {
    uint32_t count = 0;
    uint32_t capacity = 0;
    Archetype* archetype = nullptr;
    uint32_t byte_offset_of_last_byte = 0;

    [[nodiscard]] uint8_t* raw_bytes() noexcept {
        return reinterpret_cast<uint8_t*>(this);
    }
    [[nodiscard]] const uint8_t* raw_bytes() const noexcept {
        return reinterpret_cast<const uint8_t*>(this);
    }

    [[nodiscard]] Entity* entities() noexcept;
    [[nodiscard]] const Entity* entities() const noexcept;

    [[nodiscard]] void* column_raw(uint32_t col_idx) noexcept;
    [[nodiscard]] const void* column_raw(uint32_t col_idx) const noexcept;

    template <typename T>
    [[nodiscard]] T* column(uint32_t col_idx) noexcept {
        return static_cast<T*>(column_raw(col_idx));
    }

    template <typename T>
    [[nodiscard]] const T* column(uint32_t col_idx) const noexcept {
        return static_cast<const T*>(column_raw(col_idx));
    }
};

static_assert(sizeof(Chunk) <= 64);

struct Archetype {
    std::vector<ComponentId> component_ids;
    std::vector<ComponentMeta> metas;
    uint32_t entities_offset = 0;
    std::vector<uint32_t> col_offsets;
    uint32_t chunk_capacity = 0;
    uint32_t chunk_last_byte = 0;
    uint32_t max_align = 64;
    uint64_t signature_hash = 0;

    std::vector<Chunk*> chunks;
    std::unordered_map<ComponentId, Archetype*> add_edges;
    std::unordered_map<ComponentId, Archetype*> remove_edges;

    Archetype() = default;
    ~Archetype();

    Archetype(const Archetype&) = delete;
    Archetype& operator=(const Archetype&) = delete;
    Archetype(Archetype&&) = delete;
    Archetype& operator=(Archetype&&) = delete;

    void init_layout(std::vector<ComponentMeta> sorted_metas);

    [[nodiscard]] int32_t column_index(ComponentId id) const noexcept;

    [[nodiscard]] bool has_component(ComponentId id) const noexcept {
        return column_index(id) >= 0;
    }

    template <size_t N>
    [[nodiscard]] bool has_all(const std::array<ComponentId, N>& ids) const noexcept {
        for (ComponentId id : ids) {
            if (column_index(id) < 0) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] Chunk* allocate_chunk();
    void free_chunk(Chunk* c) noexcept;
    void reclaim_empty_chunk(Chunk* c) noexcept;
    [[nodiscard]] Chunk* ensure_chunk_with_space();
    void release_all_chunks() noexcept;
};

inline Entity* Chunk::entities() noexcept {
    assert(archetype != nullptr);
    return reinterpret_cast<Entity*>(raw_bytes() + archetype->entities_offset);
}

inline const Entity* Chunk::entities() const noexcept {
    assert(archetype != nullptr);
    return reinterpret_cast<const Entity*>(raw_bytes() + archetype->entities_offset);
}

inline void* Chunk::column_raw(uint32_t col_idx) noexcept {
    assert(archetype != nullptr);
    assert(col_idx < archetype->col_offsets.size());
    return raw_bytes() + archetype->col_offsets[col_idx];
}

inline const void* Chunk::column_raw(uint32_t col_idx) const noexcept {
    assert(archetype != nullptr);
    assert(col_idx < archetype->col_offsets.size());
    return raw_bytes() + archetype->col_offsets[col_idx];
}

[[nodiscard]] uint64_t hash_component_signature(const std::vector<ComponentId>& sorted_ids) noexcept;

} // namespace stratum::ecs
