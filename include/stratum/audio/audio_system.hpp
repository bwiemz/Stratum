#pragma once

#include "stratum/audio/audio_mixer.hpp"
#include "stratum/audio/audio_stream.hpp"
#include "stratum/audio/audio_types.hpp"
#include "stratum/core/error.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::audio {

// Public header intentionally excludes <SDL3/SDL.h> to preserve vk_abi.hpp isolation.
class AudioSystem {
public:
    AudioSystem() = default;
    ~AudioSystem();

    AudioSystem(const AudioSystem&) = delete;
    AudioSystem& operator=(const AudioSystem&) = delete;
    AudioSystem(AudioSystem&&) = delete;
    AudioSystem& operator=(AudioSystem&&) = delete;

    [[nodiscard]] Status init(const AudioConfig& config = {});
    void shutdown() noexcept;

    // Clip asset management
    [[nodiscard]] Result<ClipId> load_clip(std::string_view uri,
                                           const std::filesystem::path& base_dir = {});
    ClipId register_clip(std::string_view uri, AudioClip clip);
    [[nodiscard]] Result<ClipId> register_stream_asset(std::string_view uri,
                                                       const std::filesystem::path& base_dir = {});
    [[nodiscard]] Result<ClipId> register_stream_path(std::string_view uri,
                                                      const std::filesystem::path& resolved_path);
    [[nodiscard]] const AudioClip* get_clip(ClipId id) const noexcept;
    [[nodiscard]] std::optional<ClipId> find_clip_id(std::string_view uri) const noexcept;
    bool unload_clip(ClipId id) noexcept;
    [[nodiscard]] size_t clip_count() const noexcept { return clips_.size(); }

    // Direct playback API
    [[nodiscard]] VoiceHandle play_clip(ClipId clip_id,
                                        float volume = 1.0f,
                                        float pitch = 1.0f,
                                        bool looping = false,
                                        bool spatial = false,
                                        Vec3 position = Vec3::zero(),
                                        Vec3 velocity = Vec3::zero(),
                                        float min_distance = 1.0f,
                                        float max_distance = 50.0f,
                                        bool emit_stimulus = true,
                                        double start_playhead_frame = 0.0);

    [[nodiscard]] Result<VoiceHandle> play_stream(const std::filesystem::path& wav_path,
                                                  float volume = 1.0f,
                                                  float pitch = 1.0f,
                                                  bool looping = false,
                                                  bool spatial = false,
                                                  Vec3 position = Vec3::zero(),
                                                  Vec3 velocity = Vec3::zero(),
                                                  float min_distance = 1.0f,
                                                  float max_distance = 50.0f,
                                                  bool emit_stimulus = true);

    void stop_voice(VoiceHandle handle);
    void set_voice_pose(VoiceHandle handle, Vec3 position, Vec3 velocity = Vec3::zero());
    void set_voice_gain(VoiceHandle handle, float volume, float pitch = 1.0f);
    void set_listener_pose(const AudioPose& pose, float gain = 1.0f);
    void set_master_volume(float volume);
    // Atomically shifts cached velocity baselines, listener pose, and active 3D emitters on origin rebase.
    void rebase_origin(Vec3 local_shift);
    [[nodiscard]] bool is_voice_active(VoiceHandle handle) const noexcept;

    // Decouples ECS voice completion & playhead progression from OS hardware audio callback jitter.
    void set_deterministic_mode(bool enable) noexcept { deterministic_mode_ = enable; }
    [[nodiscard]] bool is_deterministic_mode() const noexcept { return deterministic_mode_; }
    [[nodiscard]] bool has_active_logical_voices() const noexcept { return !logical_voices_.empty(); }

    // Stops and clears all ECS-bound voices & logical cursors (used before lossless save restore).
    void clear_ecs_voices();

    // Lossless ECS voice cursor capture & stimulus-free restoration for save-load-mid-replay.
    void capture_entity_audio_state(ecs::Entity e,
                                    double& out_playhead_frame,
                                    bool& out_logical_active) const noexcept;
    void restore_entity_audio_state(ecs::World& world,
                                    ecs::Entity e,
                                    double playhead_frame,
                                    bool logical_active);

    // Deterministic 64-bit FNV-1a state hash across active ECS audio voice states.
    [[nodiscard]] uint64_t compute_state_hash(const ecs::World* world = nullptr) const noexcept;

    // ECS synchronization + main-thread streaming prefetch
    void update(ecs::World& world, float dt);

    // Deterministic audio rendering (used in headless mode and unit tests)
    void render_frames(std::span<float> stereo_out, uint32_t frames) noexcept;

    [[nodiscard]] AudioStats stats() const noexcept;
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool is_headless() const noexcept { return headless_; }
    [[nodiscard]] bool is_hardware_device_active() const noexcept { return hardware_active_; }
    [[nodiscard]] uint32_t sample_rate() const noexcept { return sample_rate_; }
    [[nodiscard]] AudioMixer& mixer() noexcept { return mixer_; }
    [[nodiscard]] const AudioMixer& mixer() const noexcept { return mixer_; }

    // Optional spatial sound stimulus hook (e.g. bridging spatial AudioSystem playback -> AiSystem Hearing).
    using SoundStimulusCallback = std::function<void(Vec3 position, float loudness, std::string_view tag)>;
    void set_sound_stimulus_callback(SoundStimulusCallback cb) noexcept {
        on_sound_stimulus_ = std::move(cb);
    }

private:
    struct StreamVoiceEntry {
        VoiceHandle handle = kInvalidVoice;
        std::unique_ptr<StreamingAudioSource> source;
    };

    struct TrackedEntityPos {
        uint64_t entity_packed = 0;
        Vec3 last_pos{0.0f, 0.0f, 0.0f};
    };

    struct LogicalVoiceState {
        ClipId clip_id = 0u;
        bool streamed = false;
        double playhead_frame = 0.0;
        uint64_t duration_frames = 0u;
        bool looping = false;
        bool logical_active = false;
        float volume = 1.0f;
        float pitch = 1.0f;
        bool spatial = true;
    };

    void cleanup_finished_streams() noexcept;

    AudioMixer mixer_;
    void* sdl_device_handle_ = nullptr;
    bool initialized_ = false;
    bool headless_ = false;
    bool hardware_active_ = false;
    bool deterministic_mode_ = false;
    uint32_t sample_rate_ = kCanonicalSampleRate;

    std::unordered_map<ClipId, AudioClip> clips_;
    std::unordered_map<ClipId, std::filesystem::path> stream_paths_;
    std::unordered_map<std::string, ClipId> uri_to_id_;
    std::vector<StreamVoiceEntry> active_streams_;
    std::unordered_map<uint64_t, Vec3> prev_entity_positions_;
    std::unordered_map<uint64_t, VoiceHandle> ecs_voices_;
    std::unordered_map<uint64_t, LogicalVoiceState> logical_voices_;
    SoundStimulusCallback on_sound_stimulus_;
};

} // namespace stratum::audio
