#include "stratum/audio/audio_system.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/core/log.hpp"

#include <algorithm>

namespace stratum::audio {

namespace detail {
bool open_sdl3_audio_device(AudioMixer* mixer,
                            uint32_t sample_rate,
                            uint32_t buffer_frames,
                            void** out_handle);
void close_sdl3_audio_device(void* handle) noexcept;
} // namespace detail

AudioSystem::~AudioSystem() {
    shutdown();
}

Status AudioSystem::init(const AudioConfig& config) {
    shutdown();

    auto mixer_status = mixer_.init(config);
    if (!mixer_status) {
        return mixer_status;
    }

    headless_ = config.headless;
    sample_rate_ = config.sample_rate;
    hardware_active_ = false;
    sdl_device_handle_ = nullptr;

    if (!headless_) {
        void* handle = nullptr;
        if (detail::open_sdl3_audio_device(&mixer_,
                                           config.sample_rate,
                                           config.buffer_frames,
                                           &handle)) {
            sdl_device_handle_ = handle;
            hardware_active_ = true;
        } else {
            // Graceful fallback to headless null mixer
            hardware_active_ = false;
        }
    }

    initialized_ = true;
    return {};
}

void AudioSystem::shutdown() noexcept {
    // 1. Stop and destroy SDL3 audio stream BEFORE freeing mixer buffers, clips, or streams.
    if (sdl_device_handle_) {
        detail::close_sdl3_audio_device(sdl_device_handle_);
        sdl_device_handle_ = nullptr;
    }
    hardware_active_ = false;

    // 2. Shutdown mixer before freeing clips and streaming sources.
    mixer_.shutdown();

    // 3. Close and release streaming sources and cached clips.
    for (auto& entry : active_streams_) {
        if (entry.source) {
            entry.source->close();
        }
    }
    active_streams_.clear();
    clips_.clear();
    stream_paths_.clear();
    uri_to_id_.clear();
    prev_entity_positions_.clear();
    ecs_voices_.clear();
    on_sound_stimulus_ = nullptr;

    initialized_ = false;
    headless_ = false;
}

Result<ClipId> AudioSystem::load_clip(std::string_view uri,
                                      const std::filesystem::path& base_dir) {
    if (auto it = uri_to_id_.find(std::string(uri)); it != uri_to_id_.end()) {
        return it->second;
    }

    auto clip_res = load_audio_clip(uri, base_dir);
    if (!clip_res) {
        return std::unexpected(clip_res.error());
    }
    return register_clip(uri, std::move(*clip_res));
}

ClipId AudioSystem::register_clip(std::string_view uri, AudioClip clip) {
    const ClipId id = compute_clip_id(uri);
    if (auto it = clips_.find(id); it != clips_.end()) {
        const AudioClip& existing = it->second;
        if (existing.sample_rate == clip.sample_rate &&
            existing.channels == clip.channels &&
            existing.frame_count == clip.frame_count &&
            existing.samples == clip.samples) {
            uri_to_id_.insert_or_assign(std::string(uri), id);
            return id;
        }
    }
    clips_.insert_or_assign(id, std::move(clip));
    uri_to_id_.insert_or_assign(std::string(uri), id);
    return id;
}

Result<ClipId> AudioSystem::register_stream_asset(std::string_view uri,
                                                  const std::filesystem::path& base_dir) {
    std::string_view path_sv = uri;
    if (path_sv.starts_with("file://")) {
        path_sv.remove_prefix(7);
    }
    if (path_sv.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Empty streaming audio URI"));
    }
    std::filesystem::path p(path_sv);
    if (p.is_relative() && !base_dir.empty()) {
        p = base_dir / p;
    }
    if (!std::filesystem::exists(p)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Streaming audio file not found: " + p.string()));
    }
    const ClipId id = compute_clip_id(uri);
    stream_paths_.insert_or_assign(id, p);
    uri_to_id_.insert_or_assign(std::string(uri), id);
    return id;
}

Result<ClipId> AudioSystem::register_stream_path(std::string_view uri,
                                                 const std::filesystem::path& resolved_path) {
    if (uri.empty() || resolved_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Empty streaming audio URI or path"));
    }
    if (!std::filesystem::exists(resolved_path)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Streaming audio file not found: " + resolved_path.string()));
    }
    const ClipId id = compute_clip_id(uri);
    stream_paths_.insert_or_assign(id, resolved_path);
    uri_to_id_.insert_or_assign(std::string(uri), id);
    return id;
}

const AudioClip* AudioSystem::get_clip(ClipId id) const noexcept {
    auto it = clips_.find(id);
    if (it == clips_.end()) {
        return nullptr;
    }
    return &it->second;
}

std::optional<ClipId> AudioSystem::find_clip_id(std::string_view uri) const noexcept {
    auto it = uri_to_id_.find(std::string(uri));
    if (it == uri_to_id_.end()) {
        return std::nullopt;
    }
    return it->second;
}

bool AudioSystem::unload_clip(ClipId id) noexcept {
    auto it = clips_.find(id);
    if (it == clips_.end()) {
        return false;
    }
    clips_.erase(it);
    for (auto uit = uri_to_id_.begin(); uit != uri_to_id_.end();) {
        if (uit->second == id) {
            uit = uri_to_id_.erase(uit);
        } else {
            ++uit;
        }
    }
    return true;
}

VoiceHandle AudioSystem::play_clip(ClipId clip_id,
                                   float volume,
                                   float pitch,
                                   bool looping,
                                   bool spatial,
                                   Vec3 position,
                                   Vec3 velocity,
                                   float min_distance,
                                   float max_distance) {
    if (!initialized_) {
        return kInvalidVoice;
    }
    const AudioClip* clip = get_clip(clip_id);
    if (!clip) {
        return kInvalidVoice;
    }
    const VoiceHandle vh = mixer_.play_clip(clip,
                                            volume,
                                            pitch,
                                            looping,
                                            spatial,
                                            position,
                                            velocity,
                                            min_distance,
                                            max_distance);
    if (vh != kInvalidVoice && spatial && volume > 0.0f && on_sound_stimulus_) {
        on_sound_stimulus_(position, volume, "audio_clip");
    }
    return vh;
}

Result<VoiceHandle> AudioSystem::play_stream(const std::filesystem::path& wav_path,
                                             float volume,
                                             float pitch,
                                             bool looping,
                                             bool spatial,
                                             Vec3 position,
                                             Vec3 velocity,
                                             float min_distance,
                                             float max_distance) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::AudioError,
                                          "AudioSystem not initialized"));
    }
    cleanup_finished_streams();

    auto src = std::make_unique<StreamingAudioSource>();
    auto status = src->open(wav_path, looping, sample_rate_);
    if (!status) {
        return std::unexpected(status.error());
    }

    const VoiceHandle handle = mixer_.play_stream(src.get(),
                                                  volume,
                                                  pitch,
                                                  looping,
                                                  spatial,
                                                  position,
                                                  velocity,
                                                  min_distance,
                                                  max_distance);
    if (handle == kInvalidVoice) {
        src->close();
        return std::unexpected(make_error(ErrorCode::AudioError,
                                          "No free voice slot for streaming audio"));
    }

    active_streams_.push_back(StreamVoiceEntry{
        .handle = handle,
        .source = std::move(src),
    });
    if (spatial && volume > 0.0f && on_sound_stimulus_) {
        on_sound_stimulus_(position, volume, "audio_stream");
    }
    return handle;
}

void AudioSystem::stop_voice(VoiceHandle handle) {
    if (!initialized_ || handle == kInvalidVoice) {
        return;
    }
    mixer_.stop_voice(handle);
    for (auto it = active_streams_.begin(); it != active_streams_.end(); ++it) {
        if (it->handle == handle) {
            // Note: if hardware device is active, keep source until mixer processes Stop or wait?
            // Wait: mixer might still be mid-quantum on audio thread! Do not destroy StreamingAudioSource
            // until mixer voice reports finished or device is stopped.
            // So just mark handle invalid or let cleanup_finished_streams() reclaim once mixer finishes!
            break;
        }
    }
}

void AudioSystem::set_voice_pose(VoiceHandle handle, Vec3 position, Vec3 velocity) {
    mixer_.update_voice_pose(handle, position, velocity);
}

void AudioSystem::set_voice_gain(VoiceHandle handle, float volume, float pitch) {
    mixer_.update_voice_gain(handle, volume, pitch);
}

void AudioSystem::set_listener_pose(const AudioPose& pose, float gain) {
    mixer_.set_listener_pose(pose, gain);
}

void AudioSystem::set_master_volume(float volume) {
    mixer_.set_master_volume(volume);
}

bool AudioSystem::is_voice_active(VoiceHandle handle) const noexcept {
    return mixer_.is_voice_active(handle);
}

void AudioSystem::cleanup_finished_streams() noexcept {
    mixer_.reclaim_finished_voices();
    for (auto it = active_streams_.begin(); it != active_streams_.end();) {
        if (!mixer_.is_voice_active(it->handle) &&
            !mixer_.is_stream_referenced(it->source.get())) {
            if (it->source) {
                it->source->close();
            }
            it = active_streams_.erase(it);
        } else {
            ++it;
        }
    }
}

void AudioSystem::update(ecs::World& world, float dt) {
    STRATUM_PROFILE_CAT("AudioSystem::update", "audio");
    if (!initialized_) {
        return;
    }

    cleanup_finished_streams();

    // Reap ECS-owned voices whose entity died, lost AudioSourceComponent, or replaced its voice
    for (auto it = ecs_voices_.begin(); it != ecs_voices_.end();) {
        const uint64_t packed = it->first;
        const ecs::Entity e{
            static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
            static_cast<uint32_t>(packed >> 32)
        };
        const auto* src = world.is_alive(e) ? world.get<ecs::AudioSourceComponent>(e) : nullptr;
        if (!src || src->voice_handle != it->second) {
            stop_voice(it->second);
            it = ecs_voices_.erase(it);
        } else if (!mixer_.is_voice_active(it->second)) {
            it = ecs_voices_.erase(it);
        } else {
            ++it;
        }
    }

    // Reap cached velocity positions for destroyed entities
    for (auto it = prev_entity_positions_.begin(); it != prev_entity_positions_.end();) {
        const uint64_t packed = it->first;
        const ecs::Entity e{
            static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
            static_cast<uint32_t>(packed >> 32)
        };
        if (!world.is_alive(e)) {
            it = prev_entity_positions_.erase(it);
        } else {
            ++it;
        }
    }

    auto estimate_velocity = [&](ecs::Entity e, const ecs::TransformComponent& tf) -> Vec3 {
        if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(e)) {
            prev_entity_positions_[e.packed()] = Vec3(tf.position);
            return Vec3(rb->linear_velocity);
        }
        const Vec3 cur(tf.position);
        const uint64_t key = e.packed();
        auto it = prev_entity_positions_.find(key);
        if (it == prev_entity_positions_.end()) {
            prev_entity_positions_.emplace(key, cur);
            return Vec3::zero();
        }
        const Vec3 prev = it->second;
        it->second = cur;
        if (dt > 1e-5f) {
            return (cur - prev) * (1.0f / dt);
        }
        return Vec3::zero();
    };

    // 1. Sync AudioListenerComponent
    bool found_listener = false;
    AudioPose listener_pose{};
    float listener_gain = 1.0f;

    world.each<ecs::AudioListenerComponent>([&](ecs::Entity e, const ecs::AudioListenerComponent& listener) {
        if (found_listener && !listener.primary) {
            return;
        }
        AudioPose pose{};
        if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
            pose.position = Vec3(tf->position);
            pose.forward = tf->rotation.rotate(Vec3(0.0f, 0.0f, -1.0f));
            pose.up = tf->rotation.rotate(Vec3(0.0f, 1.0f, 0.0f));
            pose.velocity = estimate_velocity(e, *tf);
        }
        listener_pose = pose;
        listener_gain = std::max(0.0f, listener.gain);
        found_listener = true;
    });

    if (found_listener) {
        mixer_.set_listener_pose(listener_pose, listener_gain);
    }

    // 2. Sync AudioSourceComponent
    world.each<ecs::AudioSourceComponent>([&](ecs::Entity e, ecs::AudioSourceComponent& src) {
        Vec3 pos = Vec3::zero();
        Vec3 vel = Vec3::zero();
        if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
            pos = Vec3(tf->position);
            vel = estimate_velocity(e, *tf);
        }

        if (src.playing) {
            if (src.voice_handle == kInvalidVoice) {
                if (src.streamed) {
                    auto sit = stream_paths_.find(src.clip_id);
                    if (sit != stream_paths_.end()) {
                        auto res = play_stream(sit->second,
                                               src.volume,
                                               src.pitch,
                                               src.looping,
                                               src.spatial,
                                               pos,
                                               vel,
                                               src.min_distance,
                                               src.max_distance);
                        if (res) {
                            src.voice_handle = *res;
                            ecs_voices_[e.packed()] = src.voice_handle;
                        } else {
                            src.playing = false;
                        }
                    } else {
                        src.playing = false;
                    }
                } else {
                    const VoiceHandle h = play_clip(src.clip_id,
                                                    src.volume,
                                                    src.pitch,
                                                    src.looping,
                                                    src.spatial,
                                                    pos,
                                                    vel,
                                                    src.min_distance,
                                                    src.max_distance);
                    if (h != kInvalidVoice) {
                        src.voice_handle = h;
                        ecs_voices_[e.packed()] = src.voice_handle;
                    } else {
                        src.playing = false;
                    }
                }
            } else if (!mixer_.is_voice_active(src.voice_handle)) {
                ecs_voices_.erase(e.packed());
                src.voice_handle = kInvalidVoice;
                src.playing = false;
            } else {
                ecs_voices_[e.packed()] = src.voice_handle;
                mixer_.update_voice_pose(src.voice_handle, pos, vel);
                mixer_.update_voice_gain(src.voice_handle, src.volume, src.pitch);
                mixer_.update_voice_spatial_bounds(src.voice_handle,
                                                   src.min_distance,
                                                   src.max_distance);
                if (src.streamed) {
                    for (auto& entry : active_streams_) {
                        if (entry.handle == src.voice_handle && entry.source) {
                            entry.source->set_looping(src.looping);
                            break;
                        }
                    }
                } else {
                    mixer_.set_voice_looping(src.voice_handle, src.looping);
                }
            }
        } else {
            if (src.voice_handle != kInvalidVoice) {
                stop_voice(src.voice_handle);
                ecs_voices_.erase(e.packed());
                src.voice_handle = kInvalidVoice;
            }
        }
    });

    // 3. Prefetch streaming WAV chunks strictly on the main/update thread
    for (auto& entry : active_streams_) {
        if (entry.source && entry.source->is_open() && mixer_.is_voice_active(entry.handle)) {
            entry.source->prefetch();
        }
    }
}

void AudioSystem::render_frames(std::span<float> stereo_out, uint32_t frames) noexcept {
    mixer_.render_frames(stereo_out, frames);
}

AudioStats AudioSystem::stats() const noexcept {
    AudioStats st = mixer_.stats();
    st.hardware_device_active = hardware_active_;
    return st;
}

} // namespace stratum::audio
