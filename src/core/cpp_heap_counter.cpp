// Replaces the global operator new and operator delete of one program to count the bytes they hold. Not part of any
// library: a program opts in by compiling this file (stratum_count_cpp_heap in CMake).
#include "stratum/core/cpp_heap.hpp"

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    #define STRATUM_COUNT_CPP_HEAP 0 // Sanitizers bring their own operator new
#elif defined(__has_feature)
    #if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
        #define STRATUM_COUNT_CPP_HEAP 0
    #endif
#endif
#ifndef STRATUM_COUNT_CPP_HEAP
    #if defined(__linux__) && !defined(__ANDROID__)
        #define STRATUM_COUNT_CPP_HEAP 1
    #else
        #define STRATUM_COUNT_CPP_HEAP 0
    #endif
#endif

#if STRATUM_COUNT_CPP_HEAP

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <malloc.h>
#include <new>

namespace {

// One counter per group of threads keeps threads from slowing each other down. A single counter can go below zero when
// another thread frees the memory; only the sum means something.
struct alignas(64) Shard {
    std::atomic<int64_t> bytes{0};
};
constinit std::array<Shard, 16> g_shards{};
constinit std::atomic<uint32_t> g_next_shard{0u};

Shard& this_thread_shard() noexcept {
    constexpr uint32_t kUnset = ~0u;
    static thread_local constinit uint32_t index = kUnset;
    if (index == kUnset) {
        index = g_next_shard.fetch_add(1u, std::memory_order_relaxed) % static_cast<uint32_t>(g_shards.size());
    }
    return g_shards[index];
}

void* count_new(void* p) noexcept {
    if (p != nullptr) {
        this_thread_shard().bytes.fetch_add(static_cast<int64_t>(::malloc_usable_size(p)), std::memory_order_relaxed);
    }
    return p;
}

void count_and_free(void* p) noexcept {
    if (p != nullptr) {
        this_thread_shard().bytes.fetch_sub(static_cast<int64_t>(::malloc_usable_size(p)), std::memory_order_relaxed);
        std::free(p);
    }
}

// Calls the installed new-handler until memory is available, as the standard asks of operator new
template <typename Alloc>
void* allocate_or_throw(Alloc&& alloc) {
    for (;;) {
        if (void* p = alloc()) {
            return count_new(p);
        }
        const std::new_handler handler = std::get_new_handler();
        if (handler == nullptr) {
            throw std::bad_alloc();
        }
        handler();
    }
}

uint64_t live_bytes() noexcept {
    int64_t sum = 0;
    for (const Shard& s : g_shards) {
        sum += s.bytes.load(std::memory_order_relaxed);
    }
    return static_cast<uint64_t>(std::max<int64_t>(sum, 0));
}

[[maybe_unused]] const bool g_registered = [] {
    stratum::core::detail::set_cpp_heap_query(&live_bytes);
    return true;
}();

} // namespace

// The array, nothrow and sized forms of the standard library all end up in these
void* operator new(std::size_t size) {
    return allocate_or_throw([size] { return std::malloc(std::max<std::size_t>(size, 1u)); });
}

void* operator new(std::size_t size, std::align_val_t align) {
    return allocate_or_throw([size, align] {
        const auto a = std::max(static_cast<std::size_t>(align), sizeof(void*));
        void* p = nullptr;
        return ::posix_memalign(&p, a, std::max<std::size_t>(size, 1u)) == 0 ? p : nullptr;
    });
}

void operator delete(void* p) noexcept { count_and_free(p); }
void operator delete(void* p, std::size_t) noexcept { count_and_free(p); }
void operator delete(void* p, std::align_val_t) noexcept { count_and_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { count_and_free(p); }

#endif
