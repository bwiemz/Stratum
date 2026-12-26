#pragma once

#include "stratum/audio/audio_types.hpp"
#include "stratum/core/error.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string_view>

namespace stratum::audio {

struct AudioClip {
    uint32_t sample_rate = kCanonicalSampleRate;
    uint32_t channels = 1;
    uint64_t frame_count = 0;
    AudioVector<float> samples;

    [[nodiscard]] bool valid() const noexcept {
        return (channels == 1 || channels == 2) &&
               sample_rate == kCanonicalSampleRate &&
               frame_count > 0 &&
               samples.size() == frame_count * channels;
    }

    [[nodiscard]] uint64_t tracked_bytes() const noexcept {
        return static_cast<uint64_t>(samples.capacity()) * sizeof(float);
    }
};

[[nodiscard]] Result<AudioClip> load_wav_from_memory(std::span<const uint8_t> bytes);
[[nodiscard]] Result<AudioClip> load_wav_file(const std::filesystem::path& path);
[[nodiscard]] Result<AudioClip> load_audio_clip(std::string_view uri,
                                                const std::filesystem::path& base_dir = {});

// Pre-allocated 16 KiB SPSC chunk ring buffer for streaming WAV playback.
// prefetch() MUST only be called from the main/update thread.
// read_frames() MUST only be called from the mixer/render thread (zero file I/O, zero heap allocs).
class StreamingAudioSource {
public:
    static constexpr size_t kRingBytes = kStreamChunkBufferBytes; // 16 KiB
    static constexpr size_t kRingFloats = kRingBytes / sizeof(float); // 4096 floats
    static constexpr size_t kPrefetchScratchBytes = 4096u;

    StreamingAudioSource() = default;
    ~StreamingAudioSource();

    StreamingAudioSource(const StreamingAudioSource&) = delete;
    StreamingAudioSource& operator=(const StreamingAudioSource&) = delete;
    StreamingAudioSource(StreamingAudioSource&&) = delete;
    StreamingAudioSource& operator=(StreamingAudioSource&&) = delete;

    [[nodiscard]] Status open(const std::filesystem::path& path,
                              bool looping = false,
                              uint32_t target_sample_rate = kCanonicalSampleRate);
    void close() noexcept;

    // Main thread only: reads chunks from disk, decodes/resamples into SPSC ring buffer.
    void prefetch();

    // Mixer thread only: lock-free, allocation-free, I/O-free read of canonical float32 frames.
    [[nodiscard]] uint32_t read_frames(float* out_interleaved, uint32_t max_frames) noexcept;

    void reset_playback();

    [[nodiscard]] bool is_open() const noexcept { return open_; }
    [[nodiscard]] bool is_looping() const noexcept {
        return looping_.load(std::memory_order_acquire);
    }
    void set_looping(bool looping) noexcept {
        looping_.store(looping, std::memory_order_release);
    }
    [[nodiscard]] uint32_t channels() const noexcept { return channels_; }
    [[nodiscard]] uint32_t source_sample_rate() const noexcept { return src_sample_rate_; }
    [[nodiscard]] uint32_t target_sample_rate() const noexcept { return target_sample_rate_; }
    [[nodiscard]] bool is_eof_reached() const noexcept {
        return eof_reached_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool is_finished() const noexcept;
    [[nodiscard]] uint64_t underrun_count() const noexcept {
        return underruns_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] size_t buffered_frames() const noexcept;

private:
    enum class SampleEncoding : uint8_t {
        Pcm16 = 0,
        Pcm24 = 1,
        Float32 = 2
    };

    [[nodiscard]] size_t ring_write_available_floats() const noexcept;
    void push_ring_frames(const float* interleaved_frames, size_t frame_count) noexcept;
    bool decode_and_push_chunk();

    std::ifstream file_;
    uint64_t data_offset_ = 0;
    uint64_t data_size_ = 0;
    uint64_t cursor_bytes_ = 0;

    uint32_t src_sample_rate_ = kCanonicalSampleRate;
    uint32_t target_sample_rate_ = kCanonicalSampleRate;
    uint32_t channels_ = 1;
    uint32_t bits_per_sample_ = 16;
    uint32_t block_align_ = 2;
    SampleEncoding encoding_ = SampleEncoding::Pcm16;

    bool open_ = false;
    std::atomic<bool> looping_{false};
    std::atomic<bool> eof_reached_{false};

    // Resampler state maintained strictly on main/prefetch thread
    double src_phase_ = 0.0;
    float prev_frame_[2]{0.0f, 0.0f};
    float curr_frame_[2]{0.0f, 0.0f};
    bool has_prev_frame_ = false;
    size_t decoded_pos_ = 0;
    size_t decoded_frames_ = 0;

    // 16 KiB SPSC ring buffer (4096 floats, tracked under MemoryTag::Audio)
    AudioVector<float> ring_;
    alignas(64) std::atomic<uint64_t> write_pos_{0};
    alignas(64) std::atomic<uint64_t> read_pos_{0};
    alignas(64) std::atomic<uint64_t> underruns_{0};

    // Pre-allocated main-thread scratch buffers (allocated in open(), zero alloc in prefetch())
    AudioVector<uint8_t> raw_scratch_;
    AudioVector<float> decoded_scratch_;
    AudioVector<float> resampled_scratch_;
};

} // namespace stratum::audio
