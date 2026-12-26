#pragma once

#include <bit>
#include <cstdint>

namespace stratum {

class Xoroshiro128Plus {
public:
    explicit constexpr Xoroshiro128Plus(uint64_t seed_val = 0x853c49e6748fea9bULL) noexcept {
        seed(seed_val);
    }

    constexpr void seed(uint64_t seed_val) noexcept {
        uint64_t z = seed_val;
        auto splitmix64 = [&z]() constexpr noexcept -> uint64_t {
            z += 0x9e3779b97f4a7c15ULL;
            uint64_t r = z;
            r = (r ^ (r >> 30)) * 0xbf58476d1ce4e5b9ULL;
            r = (r ^ (r >> 27)) * 0x94d049bb133111ebULL;
            return r ^ (r >> 31);
        };
        s_[0] = splitmix64();
        s_[1] = splitmix64();
        if ((s_[0] | s_[1]) == 0ULL) {
            s_[0] = 0x9e3779b97f4a7c15ULL;
            s_[1] = 0xbf58476d1ce4e5b9ULL;
        }
    }

    [[nodiscard]] constexpr uint64_t next_u64() noexcept {
        const uint64_t s0 = s_[0];
        uint64_t s1 = s_[1];
        const uint64_t result = s0 + s1;

        s1 ^= s0;
        s_[0] = std::rotl(s0, 24) ^ s1 ^ (s1 << 16);
        s_[1] = std::rotl(s1, 37);
        return result;
    }

    [[nodiscard]] constexpr uint32_t next_u32() noexcept {
        return static_cast<uint32_t>(next_u64() >> 32);
    }

    [[nodiscard]] constexpr float next_f32() noexcept {
        // 24-bit uniform float in [0.0f, 1.0f)
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }

    [[nodiscard]] constexpr float range_f32(float lo, float hi) noexcept {
        return lo + (hi - lo) * next_f32();
    }

    [[nodiscard]] constexpr int32_t range_i32(int32_t lo, int32_t hi) noexcept {
        if (hi <= lo) {
            return lo;
        }
        const uint64_t span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo) + 1ULL;
        return lo + static_cast<int32_t>(next_u64() % span);
    }

private:
    uint64_t s_[2]{};
};

} // namespace stratum

namespace stratum::core {
using stratum::Xoroshiro128Plus;
} // namespace stratum::core
