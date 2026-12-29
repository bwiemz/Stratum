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

// Deterministically derives a canonical RFC-4122-stamped 128-bit persistent ID
// from (domain, path), matching scene::EntityId::from_path(domain, path) bit-for-bit.
inline void derive_entity_id_from_path(std::string_view domain,
                                       std::string_view path,
                                       uint64_t& out_hi,
                                       uint64_t& out_lo) noexcept {
    auto splitmix64 = [](uint64_t& state) noexcept -> uint64_t {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    };
    const uint64_t sep = 0x1F2E3D4C5B6A7988ULL;
    uint64_t h1 = kFnv1a64OffsetBasis;
    h1 = hash_bytes(domain.data(), domain.size(), h1);
    h1 = hash_bytes(&sep, sizeof(sep), h1);
    h1 = hash_bytes(path.data(), path.size(), h1);

    const uint64_t dom_sz = static_cast<uint64_t>(domain.size());
    const uint64_t path_sz = static_cast<uint64_t>(path.size());
    uint64_t h2 = 0x517CC1B727220A95ULL;
    h2 = hash_bytes(path.data(), path.size(), h2);
    h2 = hash_bytes(&dom_sz, sizeof(dom_sz), h2);
    h2 = hash_bytes(domain.data(), domain.size(), h2);
    h2 = hash_bytes(&path_sz, sizeof(path_sz), h2);

    uint64_t a = h1 ^ 0xA0761D6478BD642FULL;
    uint64_t b = h2 ^ 0xE7037ED1A0B428DBULL;
    const uint64_t hi = splitmix64(a) ^ splitmix64(b);
    const uint64_t lo = splitmix64(b) ^ splitmix64(a);
    out_hi = (hi & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
    out_lo = (lo & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
}

// Canonical persistent ID derivation for named dynamic entities without PersistentIdComponent,
// matching SaveGameData's `EntityId::from_path("stratum.save.dynamic", name)`.
inline void derive_dynamic_persistent_id(std::string_view name,
                                         uint64_t& out_hi,
                                         uint64_t& out_lo) noexcept {
    derive_entity_id_from_path("stratum.save.dynamic", name, out_hi, out_lo);
}

} // namespace stratum

namespace stratum::core {
using stratum::derive_dynamic_persistent_id;
using stratum::derive_entity_id_from_path;
using stratum::fnv1a_64;
using stratum::hash_bytes;
using stratum::hash_combine;
} // namespace stratum::core
