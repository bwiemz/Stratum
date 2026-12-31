#pragma once

#include "stratum/audio/audio_stream.hpp"
#include "stratum/audio/audio_types.hpp"
#include "stratum/audio/spatial_dsp.hpp"
#include "stratum/core/error.hpp"

#include <atomic>
#include <cstdint>
#include <span>

namespace stratum::audio {

class AudioMixer {
public:
    static constexpr uint32_t kCommandRingCapacity = 1024u;
    static constexpr uint32_t kStreamBatchFrames = 64u;

    AudioMixer() = default;
    ~AudioMixer();

    AudioMixer(const AudioMixer&) = delete;
    AudioMixer& operator=(const AudioMixer&) = delete;
    AudioMixer(AudioMixer&&) = delete;
    AudioMixer& operator=(AudioMixer&&) = delete;

    [[nodiscard]] Status init(const AudioConfig& config);
    void shutdown() noexcept;

    // Producer (game/main thread) API — lock-free SPSC command submission
    [[nodiscard]] VoiceHandle play_clip(const AudioClip* clip,
                                        float volume,
                                        float pitch,
                                        bool looping,
                                        bool spatial,
                                        Vec3 position,
                                        Vec3 velocity,
                                        float min_distance,
                                        float max_distance,
                                        double start_playhead_frame = 0.0);

    [[nodiscard]] VoiceHandle play_stream(StreamingAudioSource* stream,
                                          float volume,
                                          float pitch,
                                          bool looping,
                                          bool spatial,
                                          Vec3 position,
                                          Vec3 velocity,
                                          float min_distance,
                                          float max_distance);

    void stop_voice(VoiceHandle handle);
    void update_voice_pose(VoiceHandle handle, Vec3 position, Vec3 velocity);
    void update_voice_gain(VoiceHandle handle, float volume, float pitch);
    void update_voice_spatial_bounds(VoiceHandle handle, float min_distance, float max_distance);
    void set_voice_looping(VoiceHandle handle, bool looping);
    void set_listener_pose(const AudioPose& pose, float gain);
    void set_master_volume(float volume);
    // Atomically shifts the listener and all active 3D spatial voices on the mixer thread.
    void rebase_origin(Vec3 local_shift);

    [[nodiscard]] bool is_voice_active(VoiceHandle handle) const noexcept;
    [[nodiscard]] bool is_stream_referenced(const StreamingAudioSource* stream) const noexcept;
    void reclaim_finished_voices() noexcept;

    // Consumer (audio thread or deterministic headless step) — zero I/O, zero locks, zero heap allocs
    void render_frames(std::span<float> stereo_out, uint32_t frames) noexcept;

    [[nodiscard]] AudioStats stats() const noexcept;
    [[nodiscard]] uint32_t sample_rate() const noexcept { return sample_rate_; }
    [[nodiscard]] uint32_t buffer_frames() const noexcept { return buffer_frames_; }
    [[nodiscard]] uint32_t max_voices() const noexcept { return max_voices_; }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }

private:
    enum class CommandType : uint8_t {
        Play = 0,
        Stop = 1,
        UpdatePose = 2,
        SetGain = 3,
        SetSpatialBounds = 4,
        SetLooping = 5,
        SetListener = 6,
        SetMasterVolume = 7,
        RebaseOrigin = 8
    };

    struct Command {
        CommandType type = CommandType::Play;
        uint32_t slot_idx = 0;
        uint32_t generation = 0;
        const AudioClip* clip = nullptr;
        StreamingAudioSource* stream = nullptr;
        Vec3 vec_a{0.0f, 0.0f, 0.0f};
        Vec3 vec_b{0.0f, 0.0f, 0.0f};
        Vec3 vec_c{0.0f, 1.0f, 0.0f};
        Vec3 vec_d{0.0f, 0.0f, 0.0f};
        float float_a = 1.0f;
        float float_b = 1.0f;
        float float_c = 1.0f;
        float float_d = 50.0f;
        double start_playhead_frame = 0.0;
        bool flag_a = false;
        bool flag_b = true;
    };

    struct ProducerSlot {
        uint32_t generation = 1;
        bool reserved = false;
    };

    struct MixerVoice {
        uint32_t generation = 0;
        bool active = false;
        bool spatial = true;
        bool looping = false;
        bool streamed = false;
        const AudioClip* clip = nullptr;
        StreamingAudioSource* stream = nullptr;
        double playhead_frame = 0.0;
        float volume = 1.0f;
        float pitch = 1.0f;
        float min_distance = 1.0f;
        float max_distance = 50.0f;
        Vec3 position{0.0f, 0.0f, 0.0f};
        Vec3 velocity{0.0f, 0.0f, 0.0f};
        BinauralVoiceDsp dsp{};

        // Stream resampling state on mixer thread
        float stream_prev[2]{0.0f, 0.0f};
        float stream_curr[2]{0.0f, 0.0f};
        double stream_frac = 0.0;
        bool stream_primed = false;
        uint32_t stream_batch_pos = 0;
        uint32_t stream_batch_len = 0;
        float stream_batch[kStreamBatchFrames * 2]{};

        std::atomic<const StreamingAudioSource*> consumer_stream{nullptr};
        std::atomic<bool> finished{false};
    };

    static constexpr uint32_t kSlotBits = 16u;
    static constexpr uint32_t kSlotMask = (1u << kSlotBits) - 1u;

    [[nodiscard]] static VoiceHandle pack_handle(uint32_t slot, uint32_t gen) noexcept {
        return (gen << kSlotBits) | (slot & kSlotMask);
    }

    [[nodiscard]] static uint32_t handle_slot(VoiceHandle h) noexcept {
        return h & kSlotMask;
    }

    [[nodiscard]] static uint32_t handle_gen(VoiceHandle h) noexcept {
        return h >> kSlotBits;
    }

    [[nodiscard]] VoiceHandle allocate_producer_slot() noexcept;
    bool push_command(const Command& cmd) noexcept;
    void drain_commands() noexcept;
    void render_quantum(float* stereo_out, uint32_t frames) noexcept;

    uint32_t sample_rate_ = kCanonicalSampleRate;
    uint32_t buffer_frames_ = kDefaultBufferFrames;
    uint32_t max_voices_ = kMaxVoices;
    bool initialized_ = false;

    // Producer-side state (main/game thread only)
    AudioVector<ProducerSlot> producer_slots_;
    uint32_t next_slot_search_ = 0;

    // Consumer-side state (mixer thread only)
    AudioVector<MixerVoice> voices_;
    AudioPose listener_{};
    float listener_gain_ = 1.0f;
    float master_volume_ = 1.0f;
    AudioVector<float> quantum_mix_buf_;

    // Lock-free SPSC command ring
    AudioVector<Command> cmd_ring_;
    alignas(64) std::atomic<uint32_t> cmd_write_{0};
    alignas(64) std::atomic<uint32_t> cmd_read_{0};

    // Atomic telemetry
    alignas(64) std::atomic<uint32_t> active_voice_count_{0};
    alignas(64) std::atomic<uint32_t> streaming_voice_count_{0};
    alignas(64) std::atomic<uint64_t> frames_rendered_{0};
    alignas(64) std::atomic<uint64_t> mixer_underruns_{0};
    alignas(64) std::atomic<uint64_t> stream_underruns_{0};
};

} // namespace stratum::audio
