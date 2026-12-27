#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace stratum {

inline constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;

[[nodiscard]] constexpr uint64_t fnv1a_64(std::string_view sv,
                                          uint64_t seed = kFnv1a64OffsetBasis) noexcept {
    uint64_t h = seed;
    for (char ch : sv) {
        h ^= static_cast<uint64_t>(static_cast<unsigned char>(ch));
        h *= kFnv1a64Prime;
    }
    return h;
}

[[nodiscard]] inline uint64_t hash_bytes(const void* data, size_t size,
                                         uint64_t seed = kFnv1a64OffsetBasis) noexcept {
    uint64_t h = seed;
    if (!data || size == 0) {
        return h;
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= kFnv1a64Prime;
    }
    return h;
}

[[nodiscard]] constexpr uint64_t hash_combine(uint64_t h, uint64_t value) noexcept {
    h ^= value + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

} // namespace stratum

namespace stratum::core {
using stratum::fnv1a_64;
using stratum::hash_bytes;
using stratum::hash_combine;
} // namespace stratum::core
