#include "stratum/core/cpp_heap.hpp"

#include <atomic>

namespace stratum::core {

namespace {
// Constant-initialized, so the counter's own static initializer can set it at any time
constinit std::atomic<detail::CppHeapQuery> g_query{nullptr};
} // namespace

void detail::set_cpp_heap_query(CppHeapQuery query) noexcept {
    g_query.store(query, std::memory_order_release);
}

std::optional<uint64_t> query_cpp_heap_bytes() noexcept {
    const detail::CppHeapQuery query = g_query.load(std::memory_order_acquire);
    if (query == nullptr) {
        return std::nullopt;
    }
    return query();
}

} // namespace stratum::core
