#pragma once

#include "stratum/core/hash.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>

namespace stratum::ecs {

using ComponentId = uint32_t;

namespace detail {

template <typename T>
[[nodiscard]] constexpr std::string_view type_name() noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return __PRETTY_FUNCTION__;
#elif defined(_MSC_VER)
    return __FUNCSIG__;
#else
    return "";
#endif
}

// Only the type's own name, such as "stratum::ecs::TransformComponent". The text around it differs between compilers.
template <typename T>
[[nodiscard]] constexpr std::string_view plain_type_name() noexcept {
    std::string_view s = type_name<T>();
#if defined(__clang__) || defined(__GNUC__)
    // GCC: "... [with T = X; std::string_view = ...]", Clang: "... [T = X]"
    s.remove_prefix(s.find("T = ") + 4u);
    s = s.substr(0u, s.rfind(']'));
    return s.substr(0u, s.find("; std::string_view = "));
#elif defined(_MSC_VER)
    // "... type_name<struct X>(void) noexcept"
    s.remove_prefix(s.find("type_name<") + 10u);
    s = s.substr(0u, s.rfind(">(void)"));
    for (const std::string_view kind : {std::string_view("struct "), std::string_view("class "), std::string_view("enum "),
                                        std::string_view("union ")}) {
        if (s.starts_with(kind)) return s.substr(kind.size());
    }
    return s;
#else
    return s;
#endif
}

template <typename T>
void construct_default_impl(void* dst) {
    std::construct_at(static_cast<T*>(dst));
}

template <typename T>
void move_relocate_impl(void* dst, void* src, uint32_t count) {
    auto* d = static_cast<T*>(dst);
    auto* s = static_cast<T*>(src);
    if constexpr (std::is_trivially_copyable_v<T>) {
        if (count > 0) {
            std::memmove(d, s, static_cast<size_t>(count) * sizeof(T));
        }
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            std::construct_at(d + i, std::move(s[i]));
            std::destroy_at(s + i);
        }
    }
}

template <typename T>
void destruct_impl(void* ptr, uint32_t count) {
    if constexpr (!std::is_trivially_destructible_v<T>) {
        auto* p = static_cast<T*>(ptr);
        for (uint32_t i = 0; i < count; ++i) {
            std::destroy_at(p + i);
        }
    } else {
        (void)ptr;
        (void)count;
    }
}

} // namespace detail

template <typename T>
[[nodiscard]] constexpr ComponentId component_id() noexcept {
    using CleanT = std::remove_cvref_t<T>;
    const uint64_t h = stratum::fnv1a_64(detail::plain_type_name<CleanT>());
    const uint32_t folded = static_cast<uint32_t>((h >> 32) ^ (h & 0xFFFFFFFFULL));
    return folded == 0 ? 1u : folded;
}

struct ComponentMeta {
    ComponentId id = 0;
    uint32_t size = 0;
    uint32_t align = 0;
    bool is_trivially_relocatable = true;
    void (*construct_fn)(void* dst) = nullptr;
    void (*move_fn)(void* dst, void* src, uint32_t count) = nullptr;
    void (*destruct_fn)(void* ptr, uint32_t count) = nullptr;
};

template <typename T>
[[nodiscard]] constexpr ComponentMeta make_component_meta() noexcept {
    using CleanT = std::remove_cvref_t<T>;
    return ComponentMeta{
        .id = component_id<CleanT>(),
        .size = static_cast<uint32_t>(sizeof(CleanT)),
        .align = static_cast<uint32_t>(alignof(CleanT)),
        .is_trivially_relocatable = std::is_trivially_copyable_v<CleanT>,
        .construct_fn = &detail::construct_default_impl<CleanT>,
        .move_fn = &detail::move_relocate_impl<CleanT>,
        .destruct_fn = &detail::destruct_impl<CleanT>,
    };
}

} // namespace stratum::ecs
