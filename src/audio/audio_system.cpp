#include "stratum/audio/audio_system.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/core/log.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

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
    logical_voices_.clear();
    on_sound_stimulus_ = nullptr;

    initialized_ = false;
    headless_ = false;
    deterministic_mode_ = false;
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
                                   float max_distance,
                                   bool emit_stimulus,
                                   double start_playhead_frame) {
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
                                            max_distance,
                                            start_playhead_frame);
    if (emit_stimulus && vh != kInvalidVoice && spatial && volume > 0.0f && on_sound_stimulus_) {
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
                                             float max_distance,
                                             bool emit_stimulus) {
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
    if (emit_stimulus && spatial && volume > 0.0f && on_sound_stimulus_) {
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

void AudioSystem::rebase_origin(Vec3 local_shift) {
    if (!initialized_) {
        return;
    }
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }
    for (auto& [_, prev_pos] : prev_entity_positions_) {
        prev_pos += local_shift;
    }
    mixer_.rebase_origin(local_shift);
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
    const bool use_det_clock = deterministic_mode_ || headless_;
    for (auto it = ecs_voices_.begin(); it != ecs_voices_.end();) {
        const uint64_t packed = it->first;
        const ecs::Entity e{
            static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
            static_cast<uint32_t>(packed >> 32)
        };
        const auto* src = world.is_alive(e) ? world.get<ecs::AudioSourceComponent>(e) : nullptr;
        if (!src || src->voice_handle != it->second) {
            stop_voice(it->second);
            logical_voices_.erase(packed);
            it = ecs_voices_.erase(it);
        } else if (!use_det_clock && !mixer_.is_voice_active(it->second)) {
            logical_voices_.erase(packed);
            it = ecs_voices_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = logical_voices_.begin(); it != logical_voices_.end();) {
        const uint64_t packed = it->first;
        const ecs::Entity e{
            static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
            static_cast<uint32_t>(packed >> 32)
        };
        if (!world.is_alive(e) || !world.has<ecs::AudioSourceComponent>(e)) {
            it = logical_voices_.erase(it);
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

    // 2. Sync AudioSourceComponent in canonical persistent-ID order
    std::vector<ecs::Entity> ordered_sources;
    world.each<ecs::AudioSourceComponent>([&](ecs::Entity e, const ecs::AudioSourceComponent&) {
        ordered_sources.push_back(e);
    });
    std::sort(ordered_sources.begin(), ordered_sources.end(),
              [&](ecs::Entity a, ecs::Entity b) noexcept {
                  const auto* pa = world.get<ecs::PersistentIdComponent>(a);
                  const auto* pb = world.get<ecs::PersistentIdComponent>(b);
                  const bool a_pid = (pa != nullptr && pa->is_valid());
                  const bool b_pid = (pb != nullptr && pb->is_valid());
                  if (a_pid != b_pid) return a_pid;
                  if (a_pid) {
                      if (pa->hi != pb->hi) return pa->hi < pb->hi;
                      if (pa->lo != pb->lo) return pa->lo < pb->lo;
                  }
                  const auto* na = world.get<ecs::NameComponent>(a);
                  const auto* nb = world.get<ecs::NameComponent>(b);
                  const bool a_nm = (na != nullptr && !na->view().empty());
                  const bool b_nm = (nb != nullptr && !nb->view().empty());
                  if (a_nm != b_nm) return a_nm;
                  if (a_nm && na->view() != nb->view()) return na->view() < nb->view();
                  return (a.index != b.index) ? (a.index < b.index) : (a.generation < b.generation);
              });

    const double safe_dt = (std::isfinite(dt) && dt > 0.0f) ? static_cast<double>(dt) : 0.0;

    for (ecs::Entity e : ordered_sources) {
        auto* src_ptr = world.get<ecs::AudioSourceComponent>(e);
        if (!src_ptr) continue;
        ecs::AudioSourceComponent& src = *src_ptr;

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
                                               src.max_distance,
                                               true);
                        if (res) {
                            src.voice_handle = *res;
                            ecs_voices_[e.packed()] = src.voice_handle;
                            LogicalVoiceState lv{};
                            lv.clip_id = src.clip_id;
                            lv.streamed = true;
                            lv.playhead_frame = 0.0;
                            lv.duration_frames = 0u;
                            lv.looping = src.looping;
                            lv.logical_active = true;
                            lv.volume = src.volume;
                            lv.pitch = src.pitch;
                            lv.spatial = src.spatial;
                            logical_voices_[e.packed()] = lv;
                        } else {
                            src.playing = false;
                            logical_voices_.erase(e.packed());
                        }
                    } else {
                        src.playing = false;
                        logical_voices_.erase(e.packed());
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
                                                    src.max_distance,
                                                    true,
                                                    0.0);
                    if (h != kInvalidVoice) {
                        src.voice_handle = h;
                        ecs_voices_[e.packed()] = src.voice_handle;
                        const AudioClip* clip = get_clip(src.clip_id);
                        LogicalVoiceState lv{};
                        lv.clip_id = src.clip_id;
                        lv.streamed = false;
                        lv.playhead_frame = 0.0;
                        lv.duration_frames = clip ? clip->frame_count : 0u;
                        lv.looping = src.looping;
                        lv.logical_active = true;
                        lv.volume = src.volume;
                        lv.pitch = src.pitch;
                        lv.spatial = src.spatial;
                        logical_voices_[e.packed()] = lv;
                    } else {
                        src.playing = false;
                        logical_voices_.erase(e.packed());
                    }
                }
            } else {
                // Advance deterministic logical playback progression using fixed simulation dt
                // so voice completion never depends on OS hardware audio callback jitter.
                LogicalVoiceState& lv = logical_voices_[e.packed()];
                if (!lv.logical_active) {
                    lv.clip_id = src.clip_id;
                    lv.streamed = src.streamed;
                    lv.logical_active = true;
                    if (!src.streamed) {
                        if (const AudioClip* clip = get_clip(src.clip_id)) {
                            lv.duration_frames = clip->frame_count;
                        }
                    }
                }
                lv.looping = src.looping;
                lv.volume = src.volume;
                lv.pitch = src.pitch;
                lv.spatial = src.spatial;

                const double safe_pitch = std::isfinite(src.pitch)
                    ? static_cast<double>(std::clamp(src.pitch, 0.25f, 4.0f))
                    : 1.0;
                const double clip_rate = (!src.streamed && get_clip(src.clip_id))
                    ? static_cast<double>(get_clip(src.clip_id)->sample_rate)
                    : static_cast<double>(sample_rate_);
                lv.playhead_frame += safe_dt * clip_rate * safe_pitch;

                bool finished = false;
                if (use_det_clock) {
                    if (lv.duration_frames > 0u) {
                        const double dur = static_cast<double>(lv.duration_frames);
                        if (src.looping) {
                            lv.playhead_frame = std::fmod(lv.playhead_frame, dur);
                        } else if (lv.playhead_frame >= dur) {
                            finished = true;
                        }
                    } else if (!src.looping && headless_ && !mixer_.is_voice_active(src.voice_handle)) {
                        finished = true;
                    }
                } else if (!mixer_.is_voice_active(src.voice_handle)) {
                    finished = true;
                }

                if (finished) {
                    if (mixer_.is_voice_active(src.voice_handle)) {
                        stop_voice(src.voice_handle);
                    }
                    ecs_voices_.erase(e.packed());
                    logical_voices_.erase(e.packed());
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
            }
        } else {
            if (src.voice_handle != kInvalidVoice) {
                stop_voice(src.voice_handle);
                ecs_voices_.erase(e.packed());
                src.voice_handle = kInvalidVoice;
            }
            logical_voices_.erase(e.packed());
        }
    }

    // 3. Prefetch streaming WAV chunks strictly on the main/update thread
    for (auto& entry : active_streams_) {
        if (entry.source && entry.source->is_open() && mixer_.is_voice_active(entry.handle)) {
            entry.source->prefetch();
        }
    }
}

void AudioSystem::clear_ecs_voices() {
    for (const auto& [packed, vh] : ecs_voices_) {
        (void)packed;
        if (vh != kInvalidVoice) {
            stop_voice(vh);
        }
    }
    ecs_voices_.clear();
    logical_voices_.clear();
    prev_entity_positions_.clear();
}

void AudioSystem::capture_entity_audio_state(ecs::Entity e,
                                             double& out_playhead_frame,
                                             bool& out_logical_active) const noexcept {
    out_playhead_frame = 0.0;
    out_logical_active = false;
    if (!e.is_valid()) return;
    auto it = logical_voices_.find(e.packed());
    if (it != logical_voices_.end() && it->second.logical_active) {
        out_playhead_frame = it->second.playhead_frame;
        out_logical_active = true;
    }
}

void AudioSystem::restore_entity_audio_state(ecs::World& world,
                                             ecs::Entity e,
                                             double playhead_frame,
                                             bool logical_active) {
    if (!initialized_ || !e.is_valid() || !world.is_alive(e)) {
        return;
    }
    auto* src = world.get<ecs::AudioSourceComponent>(e);
    if (!src) {
        logical_voices_.erase(e.packed());
        return;
    }
    if (src->voice_handle != kInvalidVoice) {
        stop_voice(src->voice_handle);
        ecs_voices_.erase(e.packed());
        src->voice_handle = kInvalidVoice;
    }
    if (!src->playing) {
        logical_voices_.erase(e.packed());
        return;
    }
    if (!logical_active) {
        // Playing was flagged true but no voice had started yet (will start on next tick normally).
        logical_voices_.erase(e.packed());
        return;
    }

    Vec3 pos = Vec3::zero();
    Vec3 vel = Vec3::zero();
    if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
        pos = Vec3(tf->position);
        prev_entity_positions_[e.packed()] = pos;
    }
    if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(e)) {
        vel = Vec3(rb->linear_velocity);
    }

    const double safe_cursor = (std::isfinite(playhead_frame) && playhead_frame > 0.0) ? playhead_frame : 0.0;
    if (src->streamed) {
        auto sit = stream_paths_.find(src->clip_id);
        if (sit != stream_paths_.end()) {
            // emit_stimulus = false: do NOT re-inject a duplicate AI hearing stimulus on load!
            auto res = play_stream(sit->second,
                                   src->volume,
                                   src->pitch,
                                   src->looping,
                                   src->spatial,
                                   pos,
                                   vel,
                                   src->min_distance,
                                   src->max_distance,
                                   false);
            if (res) {
                src->voice_handle = *res;
                ecs_voices_[e.packed()] = src->voice_handle;
                LogicalVoiceState lv{};
                lv.clip_id = src->clip_id;
                lv.streamed = true;
                lv.playhead_frame = safe_cursor;
                lv.duration_frames = 0u;
                lv.looping = src->looping;
                lv.logical_active = true;
                lv.volume = src->volume;
                lv.pitch = src->pitch;
                lv.spatial = src->spatial;
                logical_voices_[e.packed()] = lv;
            }
        }
    } else {
        // emit_stimulus = false: restore active voice silently at saved cursor!
        const VoiceHandle h = play_clip(src->clip_id,
                                        src->volume,
                                        src->pitch,
                                        src->looping,
                                        src->spatial,
                                        pos,
                                        vel,
                                        src->min_distance,
                                        src->max_distance,
                                        false,
                                        safe_cursor);
        if (h != kInvalidVoice) {
            src->voice_handle = h;
            ecs_voices_[e.packed()] = src->voice_handle;
            const AudioClip* clip = get_clip(src->clip_id);
            LogicalVoiceState lv{};
            lv.clip_id = src->clip_id;
            lv.streamed = false;
            lv.playhead_frame = safe_cursor;
            lv.duration_frames = clip ? clip->frame_count : 0u;
            lv.looping = src->looping;
            lv.logical_active = true;
            lv.volume = src->volume;
            lv.pitch = src->pitch;
            lv.spatial = src->spatial;
            logical_voices_[e.packed()] = lv;
        }
    }
}

uint64_t AudioSystem::compute_state_hash(const ecs::World* world) const noexcept {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    uint64_t h = kFnvOffset;
    auto mix_u8 = [&](uint8_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= kFnvPrime;
    };
    auto mix_u32 = [&](uint32_t v) noexcept {
        for (unsigned s = 0u; s < 32u; s += 8u) {
            mix_u8(static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_u64 = [&](uint64_t v) noexcept {
        for (unsigned s = 0u; s < 64u; s += 8u) {
            mix_u8(static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_f32 = [&](float v) noexcept {
        if (v == 0.0f) v = 0.0f;
        mix_u32(std::bit_cast<uint32_t>(v));
    };
    auto mix_f64 = [&](double v) noexcept {
        if (v == 0.0) v = 0.0;
        mix_u64(std::bit_cast<uint64_t>(v));
    };
    auto mix_str = [&](std::string_view sv) noexcept {
        mix_u64(static_cast<uint64_t>(sv.size()));
        for (char c : sv) mix_u8(static_cast<uint8_t>(c));
    };

    mix_u8(initialized_ ? 1u : 0u);
    if (!initialized_) return h;

    try {
        struct AudioHashEntry {
            uint8_t id_kind = 2u;
            uint64_t pid_hi = 0ULL;
            uint64_t pid_lo = 0ULL;
            std::string_view name;
            uint64_t packed = 0ULL;
            const LogicalVoiceState* lv = nullptr;
        };
        std::vector<AudioHashEntry> entries;
        entries.reserve(logical_voices_.size());
        for (const auto& [packed, lv] : logical_voices_) {
            if (!lv.logical_active) continue;
            AudioHashEntry ae{};
            ae.packed = packed;
            ae.lv = &lv;
            if (world != nullptr) {
                const ecs::Entity ent{
                    static_cast<uint32_t>(packed & 0xFFFFFFFFULL),
                    static_cast<uint32_t>(packed >> 32u)
                };
                if (!world->is_alive(ent)) {
                    continue;
                }
                if (const auto* pid = world->get<ecs::PersistentIdComponent>(ent); pid && pid->is_valid()) {
                    ae.id_kind = 0u;
                    ae.pid_hi = pid->hi;
                    ae.pid_lo = pid->lo;
                } else if (const auto* nc = world->get<ecs::NameComponent>(ent); nc && !nc->view().empty()) {
                    ae.id_kind = 0u;
                    derive_dynamic_persistent_id(nc->view(), ae.pid_hi, ae.pid_lo);
                }
            }
            entries.push_back(ae);
        }
        std::sort(entries.begin(), entries.end(),
                  [](const AudioHashEntry& a, const AudioHashEntry& b) noexcept {
                      if (a.id_kind != b.id_kind) return a.id_kind < b.id_kind;
                      if (a.id_kind == 0u) {
                          if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
                          if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
                      } else if (a.id_kind == 1u) {
                          if (a.name != b.name) return a.name < b.name;
                      }
                      return a.packed < b.packed;
                  });

        mix_u64(static_cast<uint64_t>(entries.size()));
        for (const AudioHashEntry& ae : entries) {
            mix_u8(ae.id_kind);
            if (ae.id_kind == 0u) {
                mix_u64(ae.pid_hi);
                mix_u64(ae.pid_lo);
            } else if (ae.id_kind == 1u) {
                mix_str(ae.name);
            } else {
                mix_u64(ae.packed);
            }
            mix_u64(ae.lv->clip_id);
            mix_u8(ae.lv->streamed ? 1u : 0u);
            mix_u8(ae.lv->looping ? 1u : 0u);
            mix_u8(ae.lv->spatial ? 1u : 0u);
            mix_f32(ae.lv->volume);
            mix_f32(ae.lv->pitch);
            mix_f64(ae.lv->playhead_frame);
        }
    } catch (...) {
    }
    return h;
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
