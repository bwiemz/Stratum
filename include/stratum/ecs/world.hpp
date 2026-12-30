#pragma once

#include "stratum/ecs/archetype.hpp"
#include "stratum/ecs/component.hpp"
#include "stratum/ecs/entity.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stratum::ecs {

class World {
public:
    World();
    ~World();

    World(const World&) = delete;
    World& operator=(const World&) = delete;
    World(World&&) noexcept = default;
    World& operator=(World&&) noexcept = default;

    [[nodiscard]] Entity create_entity();
    void destroy_entity(Entity e);
    [[nodiscard]] bool is_alive(Entity e) const noexcept;

    template <typename T>
    void register_component() {
        using CleanT = std::remove_cvref_t<T>;
        const ComponentId id = component_id<CleanT>();
        if (component_metas_.find(id) == component_metas_.end()) {
            component_metas_.emplace(id, make_component_meta<CleanT>());
        }
    }

    template <typename T>
    T& add_component(Entity e, T value = {}) {
        using CleanT = std::remove_cvref_t<T>;
        assert(is_alive(e) && "add_component called on dead/invalid entity");
        register_component<CleanT>();

        const ComponentId id = component_id<CleanT>();
        EntitySlot& slot = slots_[e.index];
        Archetype* src_arch = slot.archetype;

        if (const int32_t existing_col = src_arch->column_index(id); existing_col >= 0) {
            CleanT* dst = slot.chunk->column<CleanT>(static_cast<uint32_t>(existing_col)) + slot.row_index;
            *dst = std::move(value);
            return *dst;
        }

        Archetype* dst_arch = find_or_create_add_archetype(src_arch, component_metas_.at(id));
        Chunk* dst_chunk = dst_arch->ensure_chunk_with_space();
        const uint32_t dst_row = dst_chunk->count++;
        dst_chunk->entities()[dst_row] = e;

        Chunk* src_chunk = slot.chunk;
        const uint32_t src_row = slot.row_index;

        move_shared_columns(dst_arch, dst_chunk, dst_row, src_arch, src_chunk, src_row);

        const int32_t new_col = dst_arch->column_index(id);
        assert(new_col >= 0);
        CleanT* new_ptr = dst_chunk->column<CleanT>(static_cast<uint32_t>(new_col)) + dst_row;
        std::construct_at(new_ptr, std::move(value));

        compact_moved_out_row(src_arch, src_chunk, src_row);

        slot.archetype = dst_arch;
        slot.chunk = dst_chunk;
        slot.row_index = dst_row;

        return *new_ptr;
    }

    template <typename T>
    void remove_component(Entity e) {
        using CleanT = std::remove_cvref_t<T>;
        if (!is_alive(e)) {
            return;
        }
        const ComponentId id = component_id<CleanT>();
        EntitySlot& slot = slots_[e.index];
        Archetype* src_arch = slot.archetype;
        const int32_t remove_col = src_arch->column_index(id);
        if (remove_col < 0) {
            return;
        }

        Archetype* dst_arch = find_or_create_remove_archetype(src_arch, id);
        Chunk* dst_chunk = dst_arch->ensure_chunk_with_space();
        const uint32_t dst_row = dst_chunk->count++;
        dst_chunk->entities()[dst_row] = e;

        Chunk* src_chunk = slot.chunk;
        const uint32_t src_row = slot.row_index;

        move_shared_columns(dst_arch, dst_chunk, dst_row, src_arch, src_chunk, src_row);

        // Destroy the removed component at src_row before compacting
        const ComponentMeta& removed_meta = src_arch->metas[static_cast<size_t>(remove_col)];
        if (!removed_meta.is_trivially_relocatable && removed_meta.destruct_fn) {
            uint8_t* ptr = static_cast<uint8_t*>(src_chunk->column_raw(static_cast<uint32_t>(remove_col))) +
                           static_cast<size_t>(src_row) * removed_meta.size;
            removed_meta.destruct_fn(ptr, 1);
        }

        compact_moved_out_row(src_arch, src_chunk, src_row);

        slot.archetype = dst_arch;
        slot.chunk = dst_chunk;
        slot.row_index = dst_row;
    }

    template <typename T>
    [[nodiscard]] T* get(Entity e) noexcept {
        using CleanT = std::remove_cvref_t<T>;
        if (!is_alive(e)) {
            return nullptr;
        }
        const EntitySlot& slot = slots_[e.index];
        const int32_t col = slot.archetype->column_index(component_id<CleanT>());
        if (col < 0) {
            return nullptr;
        }
        return slot.chunk->column<CleanT>(static_cast<uint32_t>(col)) + slot.row_index;
    }

    template <typename T>
    [[nodiscard]] const T* get(Entity e) const noexcept {
        using CleanT = std::remove_cvref_t<T>;
        if (!is_alive(e)) {
            return nullptr;
        }
        const EntitySlot& slot = slots_[e.index];
        const int32_t col = slot.archetype->column_index(component_id<CleanT>());
        if (col < 0) {
            return nullptr;
        }
        return slot.chunk->column<CleanT>(static_cast<uint32_t>(col)) + slot.row_index;
    }

    template <typename T>
    [[nodiscard]] bool has(Entity e) const noexcept {
        using CleanT = std::remove_cvref_t<T>;
        if (!is_alive(e)) {
            return false;
        }
        return slots_[e.index].archetype->has_component(component_id<CleanT>());
    }

    template <typename... Ts, typename Fn>
    void each(Fn&& fn) {
        static_assert(sizeof...(Ts) > 0, "World::each requires at least one component type");
        const std::array<ComponentId, sizeof...(Ts)> ids{component_id<std::remove_const_t<Ts>>()...};

        for (size_t a = 0; a < archetypes_.size(); ++a) {
            Archetype* arch = archetypes_[a].get();
            if (!arch->has_all(ids)) {
                continue;
            }
            const std::array<uint32_t, sizeof...(Ts)> cols{
                static_cast<uint32_t>(arch->column_index(component_id<std::remove_const_t<Ts>>()))...
            };
            each_impl<Ts...>(arch, cols, fn, std::index_sequence_for<Ts...>{});
        }
    }

    template <typename... Ts, typename Fn>
    void each(Fn&& fn) const {
        static_assert(sizeof...(Ts) > 0, "World::each requires at least one component type");
        const std::array<ComponentId, sizeof...(Ts)> ids{component_id<std::remove_const_t<Ts>>()...};

        for (size_t a = 0; a < archetypes_.size(); ++a) {
            const Archetype* arch = archetypes_[a].get();
            if (!arch->has_all(ids)) {
                continue;
            }
            const std::array<uint32_t, sizeof...(Ts)> cols{
                static_cast<uint32_t>(arch->column_index(component_id<std::remove_const_t<Ts>>()))...
            };
            each_const_impl<Ts...>(arch, cols, fn, std::index_sequence_for<Ts...>{});
        }
    }

    template <typename... Ts, typename Fn>
    void each_chunk(Fn&& fn) {
        static_assert(sizeof...(Ts) > 0, "World::each_chunk requires at least one component type");
        const std::array<ComponentId, sizeof...(Ts)> ids{component_id<std::remove_const_t<Ts>>()...};

        for (size_t a = 0; a < archetypes_.size(); ++a) {
            Archetype* arch = archetypes_[a].get();
            if (!arch->has_all(ids)) {
                continue;
            }
            const std::array<uint32_t, sizeof...(Ts)> cols{
                static_cast<uint32_t>(arch->column_index(component_id<std::remove_const_t<Ts>>()))...
            };
            each_chunk_impl<Ts...>(arch, cols, fn, std::index_sequence_for<Ts...>{});
        }
    }

    template <typename... Ts, typename Fn>
    void each_chunk(Fn&& fn) const {
        static_assert(sizeof...(Ts) > 0, "World::each_chunk requires at least one component type");
        const std::array<ComponentId, sizeof...(Ts)> ids{component_id<std::remove_const_t<Ts>>()...};

        for (size_t a = 0; a < archetypes_.size(); ++a) {
            const Archetype* arch = archetypes_[a].get();
            if (!arch->has_all(ids)) {
                continue;
            }
            const std::array<uint32_t, sizeof...(Ts)> cols{
                static_cast<uint32_t>(arch->column_index(component_id<std::remove_const_t<Ts>>()))...
            };
            each_chunk_const_impl<Ts...>(arch, cols, fn, std::index_sequence_for<Ts...>{});
        }
    }

    // Returns true if any non-empty chunk in any archetype contains component T.
    template <typename T>
    [[nodiscard]] bool has_any() const noexcept {
        const ComponentId cid = component_id<std::remove_cvref_t<T>>();
        for (size_t a = 0; a < archetypes_.size(); ++a) {
            const Archetype* arch = archetypes_[a].get();
            if (!arch->has_component(cid)) {
                continue;
            }
            for (size_t c = 0; c < arch->chunks.size(); ++c) {
                if (arch->chunks[c]->count > 0) {
                    return true;
                }
            }
        }
        return false;
    }

    // Chunk iteration over RequiredTs... with an optional component column OptT resolved
    // once per archetype (passes nullptr when the archetype lacks OptT).
    template <typename OptT, typename... RequiredTs, typename Fn>
    void each_chunk_opt(Fn&& fn) const {
        static_assert(sizeof...(RequiredTs) > 0, "World::each_chunk_opt requires at least one required component");
        using CleanOpt = std::remove_const_t<OptT>;
        const std::array<ComponentId, sizeof...(RequiredTs)> ids{
            component_id<std::remove_const_t<RequiredTs>>()...
        };
        const ComponentId opt_id = component_id<CleanOpt>();

        for (size_t a = 0; a < archetypes_.size(); ++a) {
            const Archetype* arch = archetypes_[a].get();
            if (!arch->has_all(ids)) {
                continue;
            }
            const std::array<uint32_t, sizeof...(RequiredTs)> cols{
                static_cast<uint32_t>(arch->column_index(component_id<std::remove_const_t<RequiredTs>>()))...
            };
            const int32_t opt_col = arch->column_index(opt_id);
            each_chunk_opt_const_impl<CleanOpt, RequiredTs...>(
                arch, cols, opt_col, fn, std::index_sequence_for<RequiredTs...>{});
        }
    }

    [[nodiscard]] uint32_t alive_count() const noexcept { return alive_count_; }
    [[nodiscard]] uint32_t slot_capacity() const noexcept { return static_cast<uint32_t>(slots_.size()); }
    [[nodiscard]] uint64_t recycled_count() const noexcept { return recycled_count_; }
    [[nodiscard]] uint32_t max_generation() const noexcept { return max_generation_; }
    [[nodiscard]] size_t archetype_count() const noexcept { return archetypes_.size(); }
    [[nodiscard]] const Archetype* entity_archetype(Entity e) const noexcept;
    [[nodiscard]] const Chunk* entity_chunk(Entity e) const noexcept;

    void clear() noexcept;

private:
    struct EntitySlot {
        uint32_t generation = 0;
        uint32_t row_index = 0;
        bool alive = false;
        Archetype* archetype = nullptr;
        Chunk* chunk = nullptr;
    };

    template <typename... Ts, typename Fn, size_t... Is>
    static void each_impl(Archetype* arch,
                          const std::array<uint32_t, sizeof...(Ts)>& cols,
                          Fn& fn,
                          std::index_sequence<Is...>) {
        for (size_t c = 0; c < arch->chunks.size(); ++c) {
            Chunk* chunk = arch->chunks[c];
            const uint32_t n = chunk->count;
            if (n == 0) {
                continue;
            }
            Entity* entities = chunk->entities();
            auto ptrs = std::tuple<std::remove_const_t<Ts>*...>{
                chunk->column<std::remove_const_t<Ts>>(cols[Is])...
            };
            for (uint32_t i = 0; i < n; ++i) {
                fn(entities[i], static_cast<Ts&>(std::get<Is>(ptrs)[i])...);
            }
        }
    }

    template <typename... Ts, typename Fn, size_t... Is>
    static void each_const_impl(const Archetype* arch,
                                const std::array<uint32_t, sizeof...(Ts)>& cols,
                                Fn& fn,
                                std::index_sequence<Is...>) {
        for (size_t c = 0; c < arch->chunks.size(); ++c) {
            const Chunk* chunk = arch->chunks[c];
            const uint32_t n = chunk->count;
            if (n == 0) {
                continue;
            }
            const Entity* entities = chunk->entities();
            auto ptrs = std::tuple<const std::remove_const_t<Ts>*...>{
                chunk->column<std::remove_const_t<Ts>>(cols[Is])...
            };
            for (uint32_t i = 0; i < n; ++i) {
                fn(entities[i], std::get<Is>(ptrs)[i]...);
            }
        }
    }

    template <typename... Ts, typename Fn, size_t... Is>
    static void each_chunk_impl(Archetype* arch,
                                const std::array<uint32_t, sizeof...(Ts)>& cols,
                                Fn& fn,
                                std::index_sequence<Is...>) {
        for (size_t c = 0; c < arch->chunks.size(); ++c) {
            Chunk* chunk = arch->chunks[c];
            const uint32_t n = chunk->count;
            if (n == 0) {
                continue;
            }
            std::span<Entity> entities(chunk->entities(), n);
            fn(entities,
               std::span<Ts>(chunk->column<std::remove_const_t<Ts>>(cols[Is]), n)...);
        }
    }

    template <typename... Ts, typename Fn, size_t... Is>
    static void each_chunk_const_impl(const Archetype* arch,
                                      const std::array<uint32_t, sizeof...(Ts)>& cols,
                                      Fn& fn,
                                      std::index_sequence<Is...>) {
        for (size_t c = 0; c < arch->chunks.size(); ++c) {
            const Chunk* chunk = arch->chunks[c];
            const uint32_t n = chunk->count;
            if (n == 0) {
                continue;
            }
            std::span<const Entity> entities(chunk->entities(), n);
            fn(entities,
               std::span<const std::remove_const_t<Ts>>(
                   chunk->column<std::remove_const_t<Ts>>(cols[Is]), n)...);
        }
    }

    template <typename OptT, typename... RequiredTs, typename Fn, size_t... Is>
    static void each_chunk_opt_const_impl(const Archetype* arch,
                                          const std::array<uint32_t, sizeof...(RequiredTs)>& cols,
                                          int32_t opt_col,
                                          Fn& fn,
                                          std::index_sequence<Is...>) {
        for (size_t c = 0; c < arch->chunks.size(); ++c) {
            const Chunk* chunk = arch->chunks[c];
            const uint32_t n = chunk->count;
            if (n == 0) {
                continue;
            }
            std::span<const Entity> entities(chunk->entities(), n);
            const OptT* opt_ptr = (opt_col >= 0)
                ? chunk->column<OptT>(static_cast<uint32_t>(opt_col))
                : nullptr;
            fn(entities,
               std::span<const std::remove_const_t<RequiredTs>>(
                   chunk->column<std::remove_const_t<RequiredTs>>(cols[Is]), n)...,
               opt_ptr);
        }
    }

    [[nodiscard]] Archetype* find_or_create_archetype(std::vector<ComponentMeta> sorted_metas);
    [[nodiscard]] Archetype* find_or_create_add_archetype(Archetype* src, const ComponentMeta& added);
    [[nodiscard]] Archetype* find_or_create_remove_archetype(Archetype* src, ComponentId removed_id);

    void move_shared_columns(Archetype* dst_arch, Chunk* dst_chunk, uint32_t dst_row,
                             Archetype* src_arch, Chunk* src_chunk, uint32_t src_row);
    void compact_moved_out_row(Archetype* arch, Chunk* chunk, uint32_t removed_row);

    std::vector<EntitySlot> slots_;
    std::vector<uint32_t> free_indices_;
    uint32_t alive_count_ = 0;
    uint64_t recycled_count_ = 0ULL;
    uint32_t max_generation_ = 0u;

    std::unordered_map<ComponentId, ComponentMeta> component_metas_;
    std::vector<std::unique_ptr<Archetype>> archetypes_;
    std::unordered_map<uint64_t, std::vector<Archetype*>> signature_buckets_;
    Archetype* empty_archetype_ = nullptr;
};

} // namespace stratum::ecs
