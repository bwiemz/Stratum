#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

namespace stratum::ecs {

struct Entity {
    uint32_t index = UINT32_MAX;
    uint32_t generation = 0;

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return index != UINT32_MAX;
    }

    [[nodiscard]] static constexpr Entity null() noexcept {
        return Entity{UINT32_MAX, 0};
    }

    [[nodiscard]] constexpr uint64_t packed() const noexcept {
        return (static_cast<uint64_t>(generation) << 32) | static_cast<uint64_t>(index);
    }

    [[nodiscard]] constexpr bool operator==(const Entity&) const noexcept = default;
};

static_assert(sizeof(Entity) == 8);

} // namespace stratum::ecs

template <>
struct std::hash<stratum::ecs::Entity> {
    [[nodiscard]] constexpr size_t operator()(stratum::ecs::Entity e) const noexcept {
        return static_cast<size_t>(e.packed());
    }
};
