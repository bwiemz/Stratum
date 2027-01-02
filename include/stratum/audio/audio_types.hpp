#pragma once

#include "stratum/core/hash.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <vector>

namespace stratum::audio {

inline constexpr uint32_t kCanonicalSampleRate = 48000u;
inline constexpr uint32_t kDefaultBufferFrames = 256u;
inline constexpr uint32_t kMaxVoices = 64u;
inline constexpr uint32_t kStreamChunkBufferBytes = 16384u; // 16 KiB
inline constexpr float kSpeedOfSound = 343.0f;
inline constexpr float kHeadRadiusMeters = 0.0875f;

using VoiceHandle = uint32_t;
inline constexpr VoiceHandle kInvalidVoice = UINT32_MAX;

using ClipId = uint64_t;

[[nodiscard]] constexpr ClipId compute_clip_id(std::string_view uri) noexcept {
    return fnv1a_64(uri);
}

template <typename T>
class AudioAllocator {
public:
    using value_type = T;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::true_type;

    constexpr AudioAllocator() noexcept = default;

    template <typename U>
    constexpr AudioAllocator(const AudioAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        const size_t align = std::max<size_t>(alignof(T), 16);
        return tracked_container_alloc<T>(n * sizeof(T), align, MemoryTag::Audio);
    }

    void deallocate(T* p, size_t n) noexcept {
        tracked_container_free(p, n * sizeof(T), MemoryTag::Audio);
    }

    template <typename U>
    constexpr bool operator==(const AudioAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using AudioVector = std::vector<T, AudioAllocator<T>>;

struct AudioConfig {
    uint32_t sample_rate = kCanonicalSampleRate;
    uint32_t buffer_frames = kDefaultBufferFrames;
    uint32_t max_voices = kMaxVoices;
    float master_volume = 1.0f;
    bool headless = false;
};

struct AudioPose {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 forward{0.0f, 0.0f, -1.0f};
    Vec3 up{0.0f, 1.0f, 0.0f};
    Vec3 velocity{0.0f, 0.0f, 0.0f};
};

struct AudioStats {
    uint32_t active_voices = 0;
    uint32_t streaming_voices = 0;
    uint64_t frames_rendered = 0;
    uint64_t mixer_underruns = 0;
    uint64_t stream_underruns = 0;
    bool hardware_device_active = false;
};

} // namespace stratum::audio
