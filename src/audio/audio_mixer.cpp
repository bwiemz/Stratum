#include "stratum/audio/audio_mixer.hpp"
#include "stratum/core/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
#include <immintrin.h>
#define STRATUM_AUDIO_HAS_SIMD 1
#else
#define STRATUM_AUDIO_HAS_SIMD 0
#endif

namespace stratum::audio {

namespace {

[[nodiscard]] inline Vec3 sanitize_vec3(Vec3 v, Vec3 fallback = Vec3::zero()) noexcept {
    return (std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z)) ? v : fallback;
}

[[nodiscard]] inline float sanitize_gain(float g) noexcept {
    return std::isfinite(g) ? std::max(0.0f, g) : 0.0f;
}

[[nodiscard]] inline float sanitize_pitch(float p) noexcept {
    return std::isfinite(p) ? std::clamp(p, 0.25f, 4.0f) : 1.0f;
}

[[nodiscard]] inline float sanitize_min_dist(float d) noexcept {
    return std::isfinite(d) ? std::max(d, 1e-4f) : 1.0f;
}

[[nodiscard]] inline float sanitize_max_dist(float d, float safe_min) noexcept {
    return std::isfinite(d) ? std::max(d, safe_min + 1e-4f)
                            : std::max(50.0f, safe_min + 1e-4f);
}

inline void simd_apply_gain_and_soft_limit(const float* src,
                                           float* dst,
                                           size_t count,
                                           float master_gain) noexcept {
    constexpr float kKnee = 0.85f;
    constexpr float kHeadroom = 0.15f;
    const float safe_gain = sanitize_gain(master_gain);

    size_t i = 0;
#if STRATUM_AUDIO_HAS_SIMD && defined(__AVX2__)
    const __m256 vgain = _mm256_set1_ps(safe_gain);
    const __m256 vsign_mask = _mm256_set1_ps(-0.0f);
    const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 vknee = _mm256_set1_ps(kKnee);
    const __m256 vhead = _mm256_set1_ps(kHeadroom);
    const __m256 vinv_head = _mm256_set1_ps(1.0f / kHeadroom);
    const __m256 vone = _mm256_set1_ps(1.0f);

    for (; i + 8 <= count; i += 8) {
        __m256 x = _mm256_mul_ps(_mm256_loadu_ps(src + i), vgain);
        // Zero out any NaN lanes before clamping/limiting
        x = _mm256_and_ps(x, _mm256_cmp_ps(x, x, _CMP_EQ_OQ));
        const __m256 ax = _mm256_and_ps(x, vabs_mask);
        const __m256 mask = _mm256_cmp_ps(ax, vknee, _CMP_GT_OQ);
        if (_mm256_movemask_ps(mask) != 0) {
            const __m256 u = _mm256_mul_ps(_mm256_sub_ps(ax, vknee), vinv_head);
            const __m256 shaped = _mm256_add_ps(vknee, _mm256_mul_ps(vhead, _mm256_div_ps(u, _mm256_add_ps(vone, u))));
            const __m256 sign = _mm256_and_ps(x, vsign_mask);
            const __m256 limited = _mm256_or_ps(sign, shaped);
            x = _mm256_blendv_ps(x, limited, mask);
        }
        _mm256_storeu_ps(dst + i, x);
    }
#endif
    for (; i < count; ++i) {
        float x = src[i] * safe_gain;
        if (!std::isfinite(x)) {
            x = 0.0f;
        }
        const float ax = std::abs(x);
        if (ax > kKnee) {
            const float u = (ax - kKnee) / kHeadroom;
            const float shaped = kKnee + kHeadroom * (u / (1.0f + u));
            x = (x < 0.0f) ? -shaped : shaped;
        }
        dst[i] = x;
    }
}

} // namespace

AudioMixer::~AudioMixer() {
    shutdown();
}

Status AudioMixer::init(const AudioConfig& config) {
    shutdown();

    if (config.sample_rate < 8000u || config.sample_rate > 384000u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "AudioConfig sample_rate out of range"));
    }
    if (config.buffer_frames == 0 || config.buffer_frames > 4096u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "AudioConfig buffer_frames out of range"));
    }
    if (config.max_voices == 0 || config.max_voices > 512u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "AudioConfig max_voices out of range"));
    }

    sample_rate_ = config.sample_rate;
    buffer_frames_ = config.buffer_frames;
    max_voices_ = config.max_voices;
    master_volume_ = sanitize_gain(config.master_volume);
    listener_ = AudioPose{};
    listener_gain_ = 1.0f;

    producer_slots_.assign(max_voices_, ProducerSlot{});
    voices_ = AudioVector<MixerVoice>(max_voices_);
    quantum_mix_buf_.assign(static_cast<size_t>(buffer_frames_) * 2u, 0.0f);
    cmd_ring_.assign(kCommandRingCapacity, Command{});

    cmd_write_.store(0, std::memory_order_relaxed);
    cmd_read_.store(0, std::memory_order_relaxed);
    active_voice_count_.store(0, std::memory_order_relaxed);
    streaming_voice_count_.store(0, std::memory_order_relaxed);
    frames_rendered_.store(0, std::memory_order_relaxed);
    mixer_underruns_.store(0, std::memory_order_relaxed);
    stream_underruns_.store(0, std::memory_order_relaxed);
    next_slot_search_ = 0;

    initialized_ = true;
    return {};
}

void AudioMixer::shutdown() noexcept {
    initialized_ = false;
    voices_ = AudioVector<MixerVoice>{};  // MixerVoice holds atomics, so shrink_to_fit() is not available
    producer_slots_.clear();
    producer_slots_.shrink_to_fit();
    quantum_mix_buf_.clear();
    quantum_mix_buf_.shrink_to_fit();
    cmd_ring_.clear();
    cmd_ring_.shrink_to_fit();
    active_voice_count_.store(0, std::memory_order_relaxed);
    streaming_voice_count_.store(0, std::memory_order_relaxed);
}

void AudioMixer::reclaim_finished_voices() noexcept {
    if (!initialized_) {
        return;
    }
    for (uint32_t i = 0; i < max_voices_; ++i) {
        if (producer_slots_[i].reserved &&
            voices_[i].finished.load(std::memory_order_acquire)) {
            producer_slots_[i].reserved = false;
        }
    }
}

VoiceHandle AudioMixer::allocate_producer_slot() noexcept {
    if (!initialized_) {
        return kInvalidVoice;
    }
    reclaim_finished_voices();

    for (uint32_t offset = 0; offset < max_voices_; ++offset) {
        const uint32_t idx = (next_slot_search_ + offset) % max_voices_;
        if (!producer_slots_[idx].reserved) {
            producer_slots_[idx].reserved = true;
            uint32_t gen = producer_slots_[idx].generation + 1u;
            if (gen == 0 || gen >= 0xFFFFu) {
                gen = 1u;
            }
            producer_slots_[idx].generation = gen;
            voices_[idx].finished.store(false, std::memory_order_release);
            next_slot_search_ = (idx + 1u) % max_voices_;
            return pack_handle(idx, gen);
        }
    }
    return kInvalidVoice;
}

bool AudioMixer::push_command(const Command& cmd) noexcept {
    if (!initialized_) {
        return false;
    }
    const uint32_t wp = cmd_write_.load(std::memory_order_relaxed);
    const uint32_t rp = cmd_read_.load(std::memory_order_acquire);
    if (wp - rp >= kCommandRingCapacity) {
        log_warn("audio", "AudioMixer SPSC command ring full; dropping command");
        return false;
    }
    cmd_ring_[wp & (kCommandRingCapacity - 1u)] = cmd;
    cmd_write_.store(wp + 1u, std::memory_order_release);
    return true;
}

VoiceHandle AudioMixer::play_clip(const AudioClip* clip,
                                  float volume,
                                  float pitch,
                                  bool looping,
                                  bool spatial,
                                  Vec3 position,
                                  Vec3 velocity,
                                  float min_distance,
                                  float max_distance,
                                  double start_playhead_frame) {
    if (!initialized_ || !clip || !clip->valid()) {
        return kInvalidVoice;
    }
    const VoiceHandle handle = allocate_producer_slot();
    if (handle == kInvalidVoice) {
        return kInvalidVoice;
    }

    const float safe_min = sanitize_min_dist(min_distance);
    Command cmd{};
    cmd.type = CommandType::Play;
    cmd.slot_idx = handle_slot(handle);
    cmd.generation = handle_gen(handle);
    cmd.clip = clip;
    cmd.stream = nullptr;
    cmd.vec_a = sanitize_vec3(position);
    cmd.vec_b = sanitize_vec3(velocity);
    cmd.float_a = sanitize_gain(volume);
    cmd.float_b = sanitize_pitch(pitch);
    cmd.float_c = safe_min;
    cmd.float_d = sanitize_max_dist(max_distance, safe_min);
    cmd.start_playhead_frame =
        (std::isfinite(start_playhead_frame) && start_playhead_frame > 0.0)
            ? start_playhead_frame
            : 0.0;
    cmd.flag_a = looping;
    cmd.flag_b = spatial;

    if (!push_command(cmd)) {
        producer_slots_[cmd.slot_idx].reserved = false;
        return kInvalidVoice;
    }
    return handle;
}

VoiceHandle AudioMixer::play_stream(StreamingAudioSource* stream,
                                    float volume,
                                    float pitch,
                                    bool looping,
                                    bool spatial,
                                    Vec3 position,
                                    Vec3 velocity,
                                    float min_distance,
                                    float max_distance) {
    if (!initialized_ || !stream || !stream->is_open()) {
        return kInvalidVoice;
    }
    const VoiceHandle handle = allocate_producer_slot();
    if (handle == kInvalidVoice) {
        return kInvalidVoice;
    }

    const float safe_min = sanitize_min_dist(min_distance);
    Command cmd{};
    cmd.type = CommandType::Play;
    cmd.slot_idx = handle_slot(handle);
    cmd.generation = handle_gen(handle);
    cmd.clip = nullptr;
    cmd.stream = stream;
    cmd.vec_a = sanitize_vec3(position);
    cmd.vec_b = sanitize_vec3(velocity);
    cmd.float_a = sanitize_gain(volume);
    cmd.float_b = sanitize_pitch(pitch);
    cmd.float_c = safe_min;
    cmd.float_d = sanitize_max_dist(max_distance, safe_min);
    cmd.flag_a = looping;
    cmd.flag_b = spatial;

    if (!push_command(cmd)) {
        producer_slots_[cmd.slot_idx].reserved = false;
        return kInvalidVoice;
    }
    return handle;
}

void AudioMixer::stop_voice(VoiceHandle handle) {
    if (!initialized_ || handle == kInvalidVoice) {
        return;
    }
    const uint32_t idx = handle_slot(handle);
    const uint32_t gen = handle_gen(handle);
    if (idx >= max_voices_ || !producer_slots_[idx].reserved ||
        producer_slots_[idx].generation != gen) {
        return;
    }
    Command cmd{};
    cmd.type = CommandType::Stop;
    cmd.slot_idx = idx;
    cmd.generation = gen;
    (void)push_command(cmd);
    producer_slots_[idx].reserved = false;
}

void AudioMixer::update_voice_pose(VoiceHandle handle, Vec3 position, Vec3 velocity) {
    if (!initialized_ || handle == kInvalidVoice) {
        return;
    }
    const uint32_t idx = handle_slot(handle);
    const uint32_t gen = handle_gen(handle);
    if (idx >= max_voices_ || !producer_slots_[idx].reserved ||
        producer_slots_[idx].generation != gen) {
        return;
    }
    Command cmd{};
    cmd.type = CommandType::UpdatePose;
    cmd.slot_idx = idx;
    cmd.generation = gen;
    cmd.vec_a = sanitize_vec3(position);
    cmd.vec_b = sanitize_vec3(velocity);
    (void)push_command(cmd);
}

void AudioMixer::update_voice_gain(VoiceHandle handle, float volume, float pitch) {
    if (!initialized_ || handle == kInvalidVoice) {
        return;
    }
    const uint32_t idx = handle_slot(handle);
    const uint32_t gen = handle_gen(handle);
    if (idx >= max_voices_ || !producer_slots_[idx].reserved ||
        producer_slots_[idx].generation != gen) {
        return;
    }
    Command cmd{};
    cmd.type = CommandType::SetGain;
    cmd.slot_idx = idx;
    cmd.generation = gen;
    cmd.float_a = sanitize_gain(volume);
    cmd.float_b = sanitize_pitch(pitch);
    (void)push_command(cmd);
}

void AudioMixer::update_voice_spatial_bounds(VoiceHandle handle,
                                             float min_distance,
                                             float max_distance) {
    if (!initialized_ || handle == kInvalidVoice) {
        return;
    }
    const uint32_t idx = handle_slot(handle);
    const uint32_t gen = handle_gen(handle);
    if (idx >= max_voices_ || !producer_slots_[idx].reserved ||
        producer_slots_[idx].generation != gen) {
        return;
    }
    const float safe_min = sanitize_min_dist(min_distance);
    Command cmd{};
    cmd.type = CommandType::SetSpatialBounds;
    cmd.slot_idx = idx;
    cmd.generation = gen;
    cmd.float_c = safe_min;
    cmd.float_d = sanitize_max_dist(max_distance, safe_min);
    (void)push_command(cmd);
}

void AudioMixer::set_voice_looping(VoiceHandle handle, bool looping) {
    if (!initialized_ || handle == kInvalidVoice) {
        return;
    }
    const uint32_t idx = handle_slot(handle);
    const uint32_t gen = handle_gen(handle);
    if (idx >= max_voices_ || !producer_slots_[idx].reserved ||
        producer_slots_[idx].generation != gen) {
        return;
    }
    Command cmd{};
    cmd.type = CommandType::SetLooping;
    cmd.slot_idx = idx;
    cmd.generation = gen;
    cmd.flag_a = looping;
    (void)push_command(cmd);
}

void AudioMixer::set_listener_pose(const AudioPose& pose, float gain) {
    if (!initialized_) {
        return;
    }
    Command cmd{};
    cmd.type = CommandType::SetListener;
    cmd.vec_a = sanitize_vec3(pose.position);
    cmd.vec_b = sanitize_vec3(pose.forward, Vec3(0.0f, 0.0f, -1.0f));
    cmd.vec_c = sanitize_vec3(pose.up, Vec3(0.0f, 1.0f, 0.0f));
    cmd.vec_d = sanitize_vec3(pose.velocity);
    cmd.float_a = sanitize_gain(gain);
    (void)push_command(cmd);
}

void AudioMixer::set_master_volume(float volume) {
    if (!initialized_) {
        return;
    }
    Command cmd{};
    cmd.type = CommandType::SetMasterVolume;
    cmd.float_a = sanitize_gain(volume);
    (void)push_command(cmd);
}

void AudioMixer::rebase_origin(Vec3 local_shift) {
    if (!initialized_) {
        return;
    }
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }
    Command cmd{};
    cmd.type = CommandType::RebaseOrigin;
    cmd.vec_a = local_shift;
    (void)push_command(cmd);
}

bool AudioMixer::is_voice_active(VoiceHandle handle) const noexcept {
    if (!initialized_ || handle == kInvalidVoice) {
        return false;
    }
    const uint32_t idx = handle_slot(handle);
    const uint32_t gen = handle_gen(handle);
    if (idx >= max_voices_ || !producer_slots_[idx].reserved ||
        producer_slots_[idx].generation != gen) {
        return false;
    }
    return !voices_[idx].finished.load(std::memory_order_acquire);
}

bool AudioMixer::is_stream_referenced(const StreamingAudioSource* stream) const noexcept {
    if (!initialized_ || !stream) {
        return false;
    }
    for (uint32_t i = 0; i < max_voices_; ++i) {
        if (voices_[i].consumer_stream.load(std::memory_order_acquire) == stream) {
            return true;
        }
    }
    return false;
}

void AudioMixer::drain_commands() noexcept {
    uint32_t rp = cmd_read_.load(std::memory_order_relaxed);
    const uint32_t wp = cmd_write_.load(std::memory_order_acquire);

    while (rp != wp) {
        const Command& cmd = cmd_ring_[rp & (kCommandRingCapacity - 1u)];
        switch (cmd.type) {
            case CommandType::Play: {
                if (cmd.slot_idx < max_voices_) {
                    MixerVoice& v = voices_[cmd.slot_idx];
                    v.generation = cmd.generation;
                    v.active = true;
                    v.spatial = cmd.flag_b;
                    v.looping = cmd.flag_a;
                    v.streamed = (cmd.stream != nullptr);
                    v.clip = cmd.clip;
                    v.stream = cmd.stream;
                    double init_playhead = (std::isfinite(cmd.start_playhead_frame) && cmd.start_playhead_frame > 0.0)
                        ? cmd.start_playhead_frame
                        : 0.0;
                    if (v.clip && v.clip->frame_count > 0u) {
                        const double dur = static_cast<double>(v.clip->frame_count);
                        if (v.looping) {
                            init_playhead = std::fmod(init_playhead, dur);
                        } else if (init_playhead >= dur) {
                            init_playhead = std::max(0.0, dur - 1.0);
                        }
                    }
                    v.playhead_frame = init_playhead;
                    v.volume = cmd.float_a;
                    v.pitch = cmd.float_b;
                    v.min_distance = cmd.float_c;
                    v.max_distance = cmd.float_d;
                    v.position = cmd.vec_a;
                    v.velocity = cmd.vec_b;
                    v.dsp.reset();
                    v.stream_prev[0] = v.stream_prev[1] = 0.0f;
                    v.stream_curr[0] = v.stream_curr[1] = 0.0f;
                    v.stream_frac = 0.0;
                    v.stream_primed = false;
                    v.stream_batch_pos = 0;
                    v.stream_batch_len = 0;
                    v.consumer_stream.store(cmd.stream, std::memory_order_release);
                    v.finished.store(false, std::memory_order_release);
                }
                break;
            }
            case CommandType::Stop: {
                if (cmd.slot_idx < max_voices_) {
                    MixerVoice& v = voices_[cmd.slot_idx];
                    if (v.generation == cmd.generation) {
                        v.active = false;
                        v.clip = nullptr;
                        v.stream = nullptr;
                        v.consumer_stream.store(nullptr, std::memory_order_release);
                        v.finished.store(true, std::memory_order_release);
                    }
                }
                break;
            }
            case CommandType::UpdatePose: {
                if (cmd.slot_idx < max_voices_) {
                    MixerVoice& v = voices_[cmd.slot_idx];
                    if (v.active && v.generation == cmd.generation) {
                        v.position = cmd.vec_a;
                        v.velocity = cmd.vec_b;
                    }
                }
                break;
            }
            case CommandType::SetGain: {
                if (cmd.slot_idx < max_voices_) {
                    MixerVoice& v = voices_[cmd.slot_idx];
                    if (v.active && v.generation == cmd.generation) {
                        v.volume = cmd.float_a;
                        v.pitch = cmd.float_b;
                    }
                }
                break;
            }
            case CommandType::SetSpatialBounds: {
                if (cmd.slot_idx < max_voices_) {
                    MixerVoice& v = voices_[cmd.slot_idx];
                    if (v.active && v.generation == cmd.generation) {
                        v.min_distance = cmd.float_c;
                        v.max_distance = cmd.float_d;
                    }
                }
                break;
            }
            case CommandType::SetLooping: {
                if (cmd.slot_idx < max_voices_) {
                    MixerVoice& v = voices_[cmd.slot_idx];
                    if (v.active && v.generation == cmd.generation && !v.streamed) {
                        v.looping = cmd.flag_a;
                    }
                }
                break;
            }
            case CommandType::SetListener: {
                listener_.position = cmd.vec_a;
                listener_.forward = cmd.vec_b;
                listener_.up = cmd.vec_c;
                listener_.velocity = cmd.vec_d;
                listener_gain_ = cmd.float_a;
                break;
            }
            case CommandType::SetMasterVolume: {
                master_volume_ = cmd.float_a;
                break;
            }
            case CommandType::RebaseOrigin: {
                listener_.position += cmd.vec_a;
                for (MixerVoice& v : voices_) {
                    if (v.active && v.spatial) {
                        v.position += cmd.vec_a;
                    }
                }
                break;
            }
        }
        ++rp;
    }

    cmd_read_.store(rp, std::memory_order_release);
}

void AudioMixer::render_quantum(float* stereo_out, uint32_t frames) noexcept {
    drain_commands();

    const size_t mix_floats = static_cast<size_t>(frames) * 2u;
    std::memset(quantum_mix_buf_.data(), 0, mix_floats * sizeof(float));

    uint32_t active_voices = 0;
    uint32_t streaming_voices = 0;

    for (uint32_t vi = 0; vi < max_voices_; ++vi) {
        MixerVoice& v = voices_[vi];
        if (!v.active) {
            continue;
        }

        SpatialParams sp{};
        float rate_scale = v.pitch;
        if (v.spatial) {
            sp = compute_spatial_gains(listener_.position,
                                       listener_.forward,
                                       listener_.up,
                                       listener_.velocity,
                                       v.position,
                                       v.velocity,
                                       v.min_distance,
                                       v.max_distance,
                                       sample_rate_);
            rate_scale = std::clamp(v.pitch * sp.doppler_pitch, 0.25f, 4.0f);
        } else {
            sp.attenuation = 1.0f;
            sp.left_gain = 1.0f;
            sp.right_gain = 1.0f;
            sp.doppler_pitch = 1.0f;
            sp.itd_left_samples = 0.0f;
            sp.itd_right_samples = 0.0f;
            sp.ild_left_lp_alpha = 1.0f;
            sp.ild_right_lp_alpha = 1.0f;
            sp.elevation_lp_alpha = 1.0f;
        }

        const float voice_vol = v.volume;

        if (!v.streamed) {
            const AudioClip* clip = v.clip;
            if (!clip || !clip->valid()) {
                v.active = false;
                v.finished.store(true, std::memory_order_release);
                continue;
            }

            const double clip_rate_ratio = static_cast<double>(clip->sample_rate) /
                                           static_cast<double>(sample_rate_);
            const double step = static_cast<double>(rate_scale) * clip_rate_ratio;
            const uint64_t fcount = clip->frame_count;
            const uint32_t ch = clip->channels;
            const float* samples = clip->samples.data();

            for (uint32_t f = 0; f < frames; ++f) {
                if (v.playhead_frame >= static_cast<double>(fcount)) {
                    if (v.looping) {
                        v.playhead_frame = std::fmod(v.playhead_frame,
                                                     static_cast<double>(fcount));
                    } else {
                        v.active = false;
                        v.finished.store(true, std::memory_order_release);
                        break;
                    }
                }

                const uint64_t idx0 = static_cast<uint64_t>(v.playhead_frame);
                const uint64_t idx1 = v.looping ? ((idx0 + 1) % fcount)
                                                : std::min(idx0 + 1, fcount - 1);
                const float frac = static_cast<float>(
                    v.playhead_frame - static_cast<double>(idx0));

                float s_l = 0.0f;
                float s_r = 0.0f;
                if (ch == 1) {
                    const float mono = samples[idx0] * (1.0f - frac) + samples[idx1] * frac;
                    s_l = mono;
                    s_r = mono;
                } else {
                    const float l0 = samples[idx0 * 2u + 0u];
                    const float l1 = samples[idx1 * 2u + 0u];
                    const float r0 = samples[idx0 * 2u + 1u];
                    const float r1 = samples[idx1 * 2u + 1u];
                    s_l = l0 * (1.0f - frac) + l1 * frac;
                    s_r = r0 * (1.0f - frac) + r1 * frac;
                }

                float out_l = 0.0f;
                float out_r = 0.0f;
                if (v.spatial) {
                    const float mono = (ch == 1) ? s_l : 0.5f * (s_l + s_r);
                    v.dsp.process_sample(mono * voice_vol,
                                         mono * voice_vol,
                                         sp,
                                         out_l,
                                         out_r);
                } else {
                    out_l = s_l * voice_vol;
                    out_r = s_r * voice_vol;
                }

                quantum_mix_buf_[f * 2u + 0u] += out_l;
                quantum_mix_buf_[f * 2u + 1u] += out_r;
                v.playhead_frame += step;
            }
        } else {
            StreamingAudioSource* stream = v.stream;
            if (!stream || !stream->is_open()) {
                v.active = false;
                v.stream = nullptr;
                v.consumer_stream.store(nullptr, std::memory_order_release);
                v.finished.store(true, std::memory_order_release);
                continue;
            }
            ++streaming_voices;

            const uint32_t ch = stream->channels();
            const double step = static_cast<double>(rate_scale) *
                                (static_cast<double>(stream->target_sample_rate()) /
                                 static_cast<double>(sample_rate_));

            auto pull_one_stream_frame = [&](float& fl, float& fr) noexcept -> bool {
                if (v.stream_batch_pos >= v.stream_batch_len) {
                    v.stream_batch_pos = 0;
                    v.stream_batch_len = stream->read_frames(v.stream_batch, kStreamBatchFrames);
                    if (v.stream_batch_len == 0) {
                        return false;
                    }
                }
                const uint32_t pos = v.stream_batch_pos++;
                if (ch == 1) {
                    fl = v.stream_batch[pos];
                    fr = fl;
                } else {
                    fl = v.stream_batch[pos * 2u + 0u];
                    fr = v.stream_batch[pos * 2u + 1u];
                }
                return true;
            };

            if (!v.stream_primed) {
                if (pull_one_stream_frame(v.stream_prev[0], v.stream_prev[1])) {
                    if (!pull_one_stream_frame(v.stream_curr[0], v.stream_curr[1])) {
                        v.stream_curr[0] = v.stream_prev[0];
                        v.stream_curr[1] = v.stream_prev[1];
                    }
                    v.stream_primed = true;
                }
            }

            for (uint32_t f = 0; f < frames; ++f) {
                if (!v.stream_primed) {
                    if (stream->is_finished()) {
                        v.active = false;
                        v.stream = nullptr;
                        v.consumer_stream.store(nullptr, std::memory_order_release);
                        v.finished.store(true, std::memory_order_release);
                    }
                    break;
                }

                while (v.stream_frac >= 1.0) {
                    v.stream_prev[0] = v.stream_curr[0];
                    v.stream_prev[1] = v.stream_curr[1];
                    if (!pull_one_stream_frame(v.stream_curr[0], v.stream_curr[1])) {
                        if (stream->is_finished()) {
                            v.active = false;
                            v.stream = nullptr;
                            v.consumer_stream.store(nullptr, std::memory_order_release);
                            v.finished.store(true, std::memory_order_release);
                        } else {
                            stream_underruns_.fetch_add(1, std::memory_order_relaxed);
                        }
                        break;
                    }
                    v.stream_frac -= 1.0;
                }

                if (!v.active) {
                    break;
                }

                const float frac = static_cast<float>(std::clamp(v.stream_frac, 0.0, 1.0));
                const float s_l = v.stream_prev[0] * (1.0f - frac) + v.stream_curr[0] * frac;
                const float s_r = v.stream_prev[1] * (1.0f - frac) + v.stream_curr[1] * frac;

                float out_l = 0.0f;
                float out_r = 0.0f;
                if (v.spatial) {
                    const float mono = (ch == 1) ? s_l : 0.5f * (s_l + s_r);
                    v.dsp.process_sample(mono * voice_vol,
                                         mono * voice_vol,
                                         sp,
                                         out_l,
                                         out_r);
                } else {
                    out_l = s_l * voice_vol;
                    out_r = s_r * voice_vol;
                }

                quantum_mix_buf_[f * 2u + 0u] += out_l;
                quantum_mix_buf_[f * 2u + 1u] += out_r;
                v.stream_frac += step;
            }
        }

        if (v.active) {
            ++active_voices;
        }
    }

    const float total_gain = master_volume_ * listener_gain_;
    simd_apply_gain_and_soft_limit(quantum_mix_buf_.data(), stereo_out, mix_floats, total_gain);

    active_voice_count_.store(active_voices, std::memory_order_relaxed);
    streaming_voice_count_.store(streaming_voices, std::memory_order_relaxed);
    frames_rendered_.fetch_add(frames, std::memory_order_relaxed);
}

void AudioMixer::render_frames(std::span<float> stereo_out, uint32_t frames) noexcept {
    if (!initialized_ || frames == 0) {
        return;
    }
    const size_t required = static_cast<size_t>(frames) * 2u;
    if (stereo_out.size() < required) {
        return;
    }

    uint32_t offset_frames = 0;
    while (offset_frames < frames) {
        const uint32_t chunk = std::min(frames - offset_frames, buffer_frames_);
        render_quantum(stereo_out.data() + static_cast<size_t>(offset_frames) * 2u, chunk);
        offset_frames += chunk;
    }
}

AudioStats AudioMixer::stats() const noexcept {
    return AudioStats{
        .active_voices = active_voice_count_.load(std::memory_order_relaxed),
        .streaming_voices = streaming_voice_count_.load(std::memory_order_relaxed),
        .frames_rendered = frames_rendered_.load(std::memory_order_relaxed),
        .mixer_underruns = mixer_underruns_.load(std::memory_order_relaxed),
        .stream_underruns = stream_underruns_.load(std::memory_order_relaxed),
        .hardware_device_active = false,
    };
}

} // namespace stratum::audio
