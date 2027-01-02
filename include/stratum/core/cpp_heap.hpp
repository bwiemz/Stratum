#pragma once

#include <cstdint>
#include <optional>

namespace stratum::core {

// Bytes that C++ code in this process holds through operator new. Process memory (RSS) also contains what a GPU driver
// allocates for itself, for example when it recompiles shaders in the background. The NVIDIA driver uses malloc for that
// and is not counted. Mesa's drivers use operator new, so their share counts as the engine's.
//
// Only programs that call stratum_count_cpp_heap(<target>) in CMake count, in the engine's build as well as with an
// installed SDK. Empty in all other programs, in sanitizer builds and outside Linux.
[[nodiscard]] std::optional<uint64_t> query_cpp_heap_bytes() noexcept;

namespace detail {
using CppHeapQuery = uint64_t (*)() noexcept;
void set_cpp_heap_query(CppHeapQuery query) noexcept;
} // namespace detail

} // namespace stratum::core
