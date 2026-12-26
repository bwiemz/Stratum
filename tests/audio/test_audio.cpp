#include "stratum/audio/audio_mixer.hpp"
#include "stratum/audio/audio_stream.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/audio/audio_types.hpp"
#include "stratum/audio/spatial_dsp.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum::audio;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static uint64_t seq = 0;
        path = fs::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(stratum::core::os_pid()) +
                "_" + std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void append_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void append_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void append_tag(std::vector<uint8_t>& out, const char tag[4]) {
    out.insert(out.end(), tag, tag + 4);
}

std::vector<uint8_t> build_wav_bytes(uint16_t audio_format,
                                     uint16_t channels,
                                     uint32_t sample_rate,
                                     uint16_t bits_per_sample,
                                     const std::vector<float>& interleaved_samples) {
    const uint16_t block_align = static_cast<uint16_t>(channels * (bits_per_sample / 8u));
    const uint32_t byte_rate = sample_rate * block_align;
    const uint32_t data_bytes =
        static_cast<uint32_t>(interleaved_samples.size()) * (bits_per_sample / 8u);

    std::vector<uint8_t> buf;
    buf.reserve(44u + data_bytes);
    append_tag(buf, "RIFF");
    append_u32_le(buf, 36u + data_bytes);
    append_tag(buf, "WAVE");

    append_tag(buf, "fmt ");
    append_u32_le(buf, 16u);
    append_u16_le(buf, audio_format);
    append_u16_le(buf, channels);
    append_u32_le(buf, sample_rate);
    append_u32_le(buf, byte_rate);
    append_u16_le(buf, block_align);
    append_u16_le(buf, bits_per_sample);

    append_tag(buf, "data");
    append_u32_le(buf, data_bytes);

    for (float s : interleaved_samples) {
        const float clamped = std::clamp(s, -1.0f, 1.0f);
        if (audio_format == 1u && bits_per_sample == 16u) {
            const int32_t q = static_cast<int32_t>(std::lround(clamped * 32767.0f));
            append_u16_le(buf, static_cast<uint16_t>(static_cast<int16_t>(std::clamp(q, -32768, 32767))));
        } else if (audio_format == 1u && bits_per_sample == 24u) {
            const int32_t q = static_cast<int32_t>(std::lround(clamped * 8388607.0f));
            const uint32_t u = static_cast<uint32_t>(std::clamp(q, -8388608, 8388607));
            buf.push_back(static_cast<uint8_t>(u & 0xFFu));
            buf.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
            buf.push_back(static_cast<uint8_t>((u >> 16) & 0xFFu));
        } else if (audio_format == 3u && bits_per_sample == 32u) {
            uint32_t bits = 0;
            std::memcpy(&bits, &s, sizeof(bits));
            append_u32_le(buf, bits);
        }
    }
    return buf;
}

void write_binary_file(const fs::path& p, const std::vector<uint8_t>& bytes) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

double compute_rms(const float* samples, size_t count, size_t stride = 1, size_t offset = 0) {
    if (count == 0) return 0.0;
    double sum_sq = 0.0;
    size_t n = 0;
    for (size_t i = offset; i < count; i += stride) {
        const double v = samples[i];
        sum_sq += v * v;
        ++n;
    }
    return n > 0 ? std::sqrt(sum_sq / static_cast<double>(n)) : 0.0;
}

} // namespace

STRATUM_TEST(procedural_and_wav_decoding) {
    TempDirGuard tmp("audio_decode");

    {
        // 1. Procedural clips
        const char* uris[] = {"audio://sine/440", "audio://pulse", "audio://noise"};
        for (const char* uri : uris) {
            auto clip_res = load_audio_clip(uri);
            STRATUM_EXPECT_TRUE(clip_res.has_value());
            if (clip_res) {
                STRATUM_EXPECT_TRUE(clip_res->valid());
                STRATUM_EXPECT_EQ(clip_res->sample_rate, kCanonicalSampleRate);
                STRATUM_EXPECT_EQ(clip_res->channels, 1u);
                STRATUM_EXPECT_TRUE(clip_res->frame_count > 0u);
                const double rms = compute_rms(clip_res->samples.data(), clip_res->samples.size());
                STRATUM_EXPECT_TRUE(rms > 0.01);
            }
        }
        STRATUM_EXPECT_FALSE(load_audio_clip("audio://invalid_synth").has_value());

        // 2. PCM 16-bit mono @ 48 kHz
        std::vector<float> mono16(480);
        for (size_t i = 0; i < mono16.size(); ++i) {
            mono16[i] = 0.5f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f *
                                        static_cast<float>(i) / 48000.0f);
        }
        const auto wav16 = build_wav_bytes(1u, 1u, 48000u, 16u, mono16);
        auto res16 = load_wav_from_memory(wav16);
        STRATUM_EXPECT_TRUE(res16.has_value());
        if (res16) {
            STRATUM_EXPECT_TRUE(res16->valid());
            STRATUM_EXPECT_EQ(res16->channels, 1u);
            STRATUM_EXPECT_EQ(res16->frame_count, 480u);
            STRATUM_EXPECT_NEAR(res16->samples[10], mono16[10], 1e-3);
        }

        // 3. PCM 24-bit stereo @ 48 kHz
        std::vector<float> stereo24(240 * 2);
        for (size_t i = 0; i < 240; ++i) {
            stereo24[i * 2 + 0] = 0.25f;
            stereo24[i * 2 + 1] = -0.75f;
        }
        const auto wav24 = build_wav_bytes(1u, 2u, 48000u, 24u, stereo24);
        auto res24 = load_wav_from_memory(wav24);
        STRATUM_EXPECT_TRUE(res24.has_value());
        if (res24) {
            STRATUM_EXPECT_TRUE(res24->valid());
            STRATUM_EXPECT_EQ(res24->channels, 2u);
            STRATUM_EXPECT_EQ(res24->frame_count, 240u);
            STRATUM_EXPECT_NEAR(res24->samples[0], 0.25f, 1e-4);
            STRATUM_EXPECT_NEAR(res24->samples[1], -0.75f, 1e-4);
        }

        // 4. Float32 mono @ 24 kHz -> resampled to 48 kHz (~2x frames) + file load
        std::vector<float> mono24k(240);
        for (size_t i = 0; i < mono24k.size(); ++i) {
            mono24k[i] = 0.6f * std::sin(2.0f * std::numbers::pi_v<float> * 300.0f *
                                         static_cast<float>(i) / 24000.0f);
        }
        const auto wav32f = build_wav_bytes(3u, 1u, 24000u, 32u, mono24k);
        const fs::path wav_path = tmp.path / "tone24k.wav";
        write_binary_file(wav_path, wav32f);

        auto res32f = load_audio_clip("tone24k.wav", tmp.path);
        STRATUM_EXPECT_TRUE(res32f.has_value());
        if (res32f) {
            STRATUM_EXPECT_TRUE(res32f->valid());
            STRATUM_EXPECT_EQ(res32f->sample_rate, kCanonicalSampleRate);
            STRATUM_EXPECT_EQ(res32f->frame_count, 480u);
            STRATUM_EXPECT_TRUE(compute_rms(res32f->samples.data(), res32f->samples.size()) > 0.2);
        }

        // 5. Invalid channel counts (0 and > 2) & malformed WAVs
        const auto zero_ch = build_wav_bytes(1u, 0u, 48000u, 16u, {});
        STRATUM_EXPECT_FALSE(load_wav_from_memory(zero_ch).has_value());

        const auto six_ch = build_wav_bytes(1u, 6u, 48000u, 16u, std::vector<float>(60, 0.1f));
        STRATUM_EXPECT_FALSE(load_wav_from_memory(six_ch).has_value());

        // Truncated header
        std::vector<uint8_t> trunc(wav16.begin(), wav16.begin() + 20);
        STRATUM_EXPECT_FALSE(load_wav_from_memory(trunc).has_value());

        // Bad magic
        auto bad_magic = wav16;
        bad_magic[0] = 'X';
        STRATUM_EXPECT_FALSE(load_wav_from_memory(bad_magic).has_value());

        // Out-of-bounds / huge data chunk size
        auto oob_chunk = wav16;
        oob_chunk[40] = 0xFF;
        oob_chunk[41] = 0xFF;
        oob_chunk[42] = 0xFF;
        oob_chunk[43] = 0x7F;
        STRATUM_EXPECT_FALSE(load_wav_from_memory(oob_chunk).has_value());
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(streaming_audio_source_chunked_playback) {
    TempDirGuard tmp("audio_stream");

    {
        // Generate a 24 kHz 16-bit mono WAV (~1.0s = 24000 src frames -> 48000 resampled frames,
        // ~192 KB output > 11x 16 KiB SPSC ring buffer) to exercise multi-window chunking + resampling.
        constexpr uint32_t kSrcRate = 24000u;
        constexpr uint32_t kSrcFrames = 24000u;
        std::vector<float> src_samples(kSrcFrames);
        for (uint32_t i = 0; i < kSrcFrames; ++i) {
            src_samples[i] = 0.5f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f *
                                             static_cast<float>(i) / static_cast<float>(kSrcRate));
        }
        const fs::path stream_wav = tmp.path / "long_stream.wav";
        write_binary_file(stream_wav, build_wav_bytes(1u, 1u, kSrcRate, 16u, src_samples));

        StreamingAudioSource source;
        STRATUM_EXPECT_TRUE(source.open(stream_wav, false, kCanonicalSampleRate).has_value());
        STRATUM_EXPECT_TRUE(source.is_open());
        STRATUM_EXPECT_EQ(source.channels(), 1u);
        STRATUM_EXPECT_EQ(source.source_sample_rate(), kSrcRate);
        STRATUM_EXPECT_EQ(source.target_sample_rate(), kCanonicalSampleRate);

        std::vector<float> all_read;
        std::vector<float> chunk(512, 0.0f);
        uint32_t windows = 0;
        while (!source.is_finished() && windows < 1000u) {
            source.prefetch();
            const uint32_t got = source.read_frames(chunk.data(), static_cast<uint32_t>(chunk.size()));
            if (got > 0) {
                all_read.insert(all_read.end(), chunk.begin(), chunk.begin() + got);
                ++windows;
            } else if (source.is_eof_reached()) {
                break;
            }
        }

        STRATUM_EXPECT_TRUE(windows > 10u);
        STRATUM_EXPECT_TRUE(source.is_eof_reached());
        STRATUM_EXPECT_TRUE(source.is_finished());
        STRATUM_EXPECT_EQ(source.underrun_count(), 0u);
        STRATUM_EXPECT_EQ(all_read.size(), 48000u);

        const double rms = compute_rms(all_read.data(), all_read.size());
        STRATUM_EXPECT_NEAR(rms, 0.5 / std::sqrt(2.0), 0.03);

        source.close();
        STRATUM_EXPECT_FALSE(source.is_open());
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(spatial_3d_attenuation_doppler_and_hrtf) {
    const stratum::Vec3 listener_pos(0.0f, 0.0f, 0.0f);
    const stratum::Vec3 listener_fwd(0.0f, 0.0f, -1.0f);
    const stratum::Vec3 listener_up(0.0f, 1.0f, 0.0f);
    const stratum::Vec3 zero_vel(0.0f, 0.0f, 0.0f);

    // 1. Distance attenuation rolloff
    const auto p_near = compute_spatial_gains(listener_pos, listener_fwd, listener_up, zero_vel,
                                              stratum::Vec3(0.0f, 0.0f, -0.5f), zero_vel, 1.0f, 50.0f);
    const auto p_mid = compute_spatial_gains(listener_pos, listener_fwd, listener_up, zero_vel,
                                             stratum::Vec3(0.0f, 0.0f, -5.0f), zero_vel, 1.0f, 50.0f);
    const auto p_far = compute_spatial_gains(listener_pos, listener_fwd, listener_up, zero_vel,
                                             stratum::Vec3(0.0f, 0.0f, -45.0f), zero_vel, 1.0f, 50.0f);
    const auto p_beyond = compute_spatial_gains(listener_pos, listener_fwd, listener_up, zero_vel,
                                                stratum::Vec3(0.0f, 0.0f, -60.0f), zero_vel, 1.0f, 50.0f);

    STRATUM_EXPECT_NEAR(p_near.attenuation, 1.0f, 1e-4);
    STRATUM_EXPECT_TRUE(p_near.attenuation > p_mid.attenuation);
    STRATUM_EXPECT_TRUE(p_mid.attenuation > p_far.attenuation);
    STRATUM_EXPECT_TRUE(p_far.attenuation > p_beyond.attenuation);
    STRATUM_EXPECT_NEAR(p_beyond.attenuation, 0.0f, 1e-5);

    // 2. Doppler pitch shift (> 1 approaching, == 1 stationary, < 1 receding)
    const auto p_approach = compute_spatial_gains(listener_pos, listener_fwd, listener_up, zero_vel,
                                                  stratum::Vec3(0.0f, 0.0f, -10.0f),
                                                  stratum::Vec3(0.0f, 0.0f, 30.0f),
                                                  1.0f, 50.0f);
    const auto p_static = compute_spatial_gains(listener_pos, listener_fwd, listener_up, zero_vel,
                                                stratum::Vec3(0.0f, 0.0f, -10.0f), zero_vel,
                                                1.0f, 50.0f);
    const auto p_recede = compute_spatial_gains(listener_pos, listener_fwd, listener_up, zero_vel,
                                                stratum::Vec3(0.0f, 0.0f, -10.0f),
                                                stratum::Vec3(0.0f, 0.0f, -30.0f),
                                                1.0f, 50.0f);

    STRATUM_EXPECT_TRUE(p_approach.doppler_pitch > 1.05f);
    STRATUM_EXPECT_NEAR(p_static.doppler_pitch, 1.0f, 1e-5);
    STRATUM_EXPECT_TRUE(p_recede.doppler_pitch < 0.95f);

    // 3. HRTF ITD & ILD asymmetry (source to right of listener: +X)
    const auto p_right = compute_spatial_gains(listener_pos, listener_fwd, listener_up, zero_vel,
                                               stratum::Vec3(5.0f, 0.0f, 0.0f), zero_vel,
                                               1.0f, 50.0f);
    STRATUM_EXPECT_TRUE(p_right.right_gain > p_right.left_gain);
    STRATUM_EXPECT_TRUE(p_right.itd_left_samples > p_right.itd_right_samples);
    STRATUM_EXPECT_TRUE(p_right.ild_left_lp_alpha < p_right.ild_right_lp_alpha);

    // Verify DSP waveform arrival time & RMS asymmetry on a high-frequency burst
    BinauralVoiceDsp dsp;
    constexpr uint32_t kSamples = 128u;
    std::vector<float> out_l(kSamples, 0.0f);
    std::vector<float> out_r(kSamples, 0.0f);
    for (uint32_t i = 0; i < kSamples; ++i) {
        const float src = (i >= 4u && i < 20u)
            ? std::sin(2.0f * std::numbers::pi_v<float> * 6000.0f * static_cast<float>(i) / 48000.0f)
            : 0.0f;
        dsp.process_sample(src, src, p_right, out_l[i], out_r[i]);
    }

    auto find_onset = [](const std::vector<float>& buf) -> uint32_t {
        for (uint32_t i = 0; i < buf.size(); ++i) {
            if (std::abs(buf[i]) > 1e-3f) return i;
        }
        return static_cast<uint32_t>(buf.size());
    };
    const uint32_t onset_r = find_onset(out_r);
    const uint32_t onset_l = find_onset(out_l);
    STRATUM_EXPECT_TRUE(onset_r < onset_l);
    STRATUM_EXPECT_TRUE(compute_rms(out_r.data(), out_r.size()) >
                        compute_rms(out_l.data(), out_l.size()));

    // Mirror check: source to left of listener (-X)
    const auto p_left = compute_spatial_gains(listener_pos, listener_fwd, listener_up, zero_vel,
                                              stratum::Vec3(-5.0f, 0.0f, 0.0f), zero_vel,
                                              1.0f, 50.0f);
    STRATUM_EXPECT_TRUE(p_left.left_gain > p_left.right_gain);
    STRATUM_EXPECT_TRUE(p_left.itd_right_samples > p_left.itd_left_samples);
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(mixer_and_headless_ecs_integration) {
    TempDirGuard tmp("audio_ecs");

    {
        // Prepare a streaming WAV for ECS stream playback testing
        std::vector<float> stream_pcm(12000);
        for (size_t i = 0; i < stream_pcm.size(); ++i) {
            stream_pcm[i] = 0.25f * std::sin(2.0f * std::numbers::pi_v<float> * 220.0f *
                                             static_cast<float>(i) / 48000.0f);
        }
        const fs::path stream_wav = tmp.path / "ecs_stream.wav";
        write_binary_file(stream_wav, build_wav_bytes(1u, 1u, 48000u, 16u, stream_pcm));

        AudioSystem audio;
        AudioConfig cfg{};
        cfg.sample_rate = kCanonicalSampleRate;
        cfg.buffer_frames = kDefaultBufferFrames;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(audio.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(audio.is_initialized());
        STRATUM_EXPECT_TRUE(audio.is_headless());
        STRATUM_EXPECT_FALSE(audio.is_hardware_device_active());

        auto sine_id_res = audio.load_clip("audio://sine/440");
        STRATUM_EXPECT_TRUE(sine_id_res.has_value());
        const ClipId sine_id = *sine_id_res;

        auto stream_id_res = audio.register_stream_asset("ecs_stream.wav", tmp.path);
        STRATUM_EXPECT_TRUE(stream_id_res.has_value());
        const ClipId stream_id = *stream_id_res;

        stratum::ecs::World world;

        const auto listener_ent = world.create_entity();
        world.add_component<stratum::ecs::TransformComponent>(
            listener_ent, stratum::ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}});
        world.add_component<stratum::ecs::AudioListenerComponent>(
            listener_ent, stratum::ecs::AudioListenerComponent{.gain = 1.0f, .primary = true});

        const auto right_src_ent = world.create_entity();
        world.add_component<stratum::ecs::TransformComponent>(
            right_src_ent, stratum::ecs::TransformComponent{.position = {6.0f, 0.0f, 0.0f}});
        {
            stratum::ecs::AudioSourceComponent src{};
            src.clip_id = sine_id;
            src.volume = 0.8f;
            src.looping = true;
            src.spatial = true;
            src.playing = true;
            src.min_distance = 1.0f;
            src.max_distance = 40.0f;
            world.add_component<stratum::ecs::AudioSourceComponent>(right_src_ent, src);
        }

        stratum::ecs::propagate_transforms(world);

        std::vector<float> stereo(kDefaultBufferFrames * 2u, 0.0f);

        // Render several 256-frame quanta while source is on the right (+X)
        double right_ch_energy = 0.0;
        double left_ch_energy = 0.0;
        for (int step = 0; step < 6; ++step) {
            audio.update(world, 1.0f / 60.0f);
            audio.render_frames(stereo, kDefaultBufferFrames);
            for (float s : stereo) {
                STRATUM_EXPECT_TRUE(std::isfinite(s));
                STRATUM_EXPECT_TRUE(s >= -1.0f && s <= 1.0f);
            }
            left_ch_energy += compute_rms(stereo.data(), stereo.size(), 2u, 0u);
            right_ch_energy += compute_rms(stereo.data(), stereo.size(), 2u, 1u);
        }
        STRATUM_EXPECT_TRUE(right_ch_energy > left_ch_energy);
        const auto* r_src_ptr = world.get<stratum::ecs::AudioSourceComponent>(right_src_ent);
        STRATUM_EXPECT_TRUE(r_src_ptr != nullptr);
        const VoiceHandle right_handle = r_src_ptr ? r_src_ptr->voice_handle : kInvalidVoice;
        STRATUM_EXPECT_NE(right_handle, kInvalidVoice);
        STRATUM_EXPECT_TRUE(audio.is_voice_active(right_handle));

        const AudioStats st_mid = audio.stats();
        STRATUM_EXPECT_EQ(st_mid.active_voices, 1u);
        STRATUM_EXPECT_EQ(st_mid.frames_rendered, static_cast<uint64_t>(6u * kDefaultBufferFrames));
        STRATUM_EXPECT_EQ(st_mid.mixer_underruns, 0u);

        // Move source to the left (-X) and verify stereo balance flips
        if (auto* r_tf = world.get<stratum::ecs::TransformComponent>(right_src_ent)) {
            r_tf->position = {-6.0f, 0.0f, 0.0f};
            r_tf->dirty = true;
        }
        stratum::ecs::propagate_transforms(world);

        double flipped_l = 0.0;
        double flipped_r = 0.0;
        for (int step = 0; step < 6; ++step) {
            audio.update(world, 1.0f / 60.0f);
            audio.render_frames(stereo, kDefaultBufferFrames);
            flipped_l += compute_rms(stereo.data(), stereo.size(), 2u, 0u);
            flipped_r += compute_rms(stereo.data(), stereo.size(), 2u, 1u);
        }
        STRATUM_EXPECT_TRUE(flipped_l > flipped_r);

        // Stop spatial source and start streamed source via ECS
        if (auto* r_src = world.get<stratum::ecs::AudioSourceComponent>(right_src_ent)) {
            r_src->playing = false;
        }
        const auto stream_ent = world.create_entity();
        world.add_component<stratum::ecs::TransformComponent>(stream_ent);
        {
            stratum::ecs::AudioSourceComponent s_src{};
            s_src.clip_id = stream_id;
            s_src.spatial = false;
            s_src.looping = false;
            s_src.playing = true;
            s_src.streamed = true;
            world.add_component<stratum::ecs::AudioSourceComponent>(stream_ent, s_src);
        }
        stratum::ecs::propagate_transforms(world);

        audio.update(world, 1.0f / 60.0f);
        audio.render_frames(stereo, kDefaultBufferFrames);
        STRATUM_EXPECT_FALSE(audio.is_voice_active(right_handle));
        const auto* s_src_ptr = world.get<stratum::ecs::AudioSourceComponent>(stream_ent);
        STRATUM_EXPECT_TRUE(s_src_ptr != nullptr);
        if (s_src_ptr) {
            STRATUM_EXPECT_NE(s_src_ptr->voice_handle, kInvalidVoice);
        }
        STRATUM_EXPECT_EQ(audio.stats().streaming_voices, 1u);

        world.clear();
        audio.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(regression_spatial_nan_inf_guard_and_96k_downsampling) {
    TempDirGuard tmp("audio_reg");

    {
        // 1. compute_spatial_gains with NaN/Inf positions & velocities stays finite
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const auto sp_nan = compute_spatial_gains(
            stratum::Vec3(qnan, 0.0f, 0.0f),
            stratum::Vec3(0.0f, 0.0f, -1.0f),
            stratum::Vec3(0.0f, 1.0f, 0.0f),
            stratum::Vec3(pinf, 0.0f, 0.0f),
            stratum::Vec3(1.0f, qnan, 0.0f),
            stratum::Vec3(0.0f, -pinf, 0.0f),
            1.0f, 50.0f);
        STRATUM_EXPECT_TRUE(std::isfinite(sp_nan.attenuation));
        STRATUM_EXPECT_TRUE(std::isfinite(sp_nan.left_gain));
        STRATUM_EXPECT_TRUE(std::isfinite(sp_nan.right_gain));
        STRATUM_EXPECT_TRUE(std::isfinite(sp_nan.doppler_pitch));
        STRATUM_EXPECT_TRUE(std::isfinite(sp_nan.itd_left_samples));
        STRATUM_EXPECT_TRUE(std::isfinite(sp_nan.itd_right_samples));

        // 2. AudioMixer::play_clip with NaN pos/vel & Inf pitch never poisons render_frames with NaN
        auto clip_res = load_audio_clip("audio://sine/440");
        STRATUM_EXPECT_TRUE(clip_res.has_value());
        AudioMixer mixer;
        STRATUM_EXPECT_TRUE(mixer.init(AudioConfig{.headless = true}).has_value());
        const VoiceHandle vh = mixer.play_clip(
            &(*clip_res), 0.8f, pinf, true, true,
            stratum::Vec3(qnan, 1.0f, 0.0f),
            stratum::Vec3(pinf, 0.0f, 0.0f),
            1.0f, 50.0f);
        STRATUM_EXPECT_NE(vh, kInvalidVoice);
        std::vector<float> out(kDefaultBufferFrames * 2u, 0.0f);
        for (int i = 0; i < 4; ++i) {
            mixer.render_frames(out, kDefaultBufferFrames);
            for (float s : out) {
                STRATUM_EXPECT_TRUE(std::isfinite(s));
            }
        }
        mixer.shutdown();

        // 3. Downsampled streaming WAV (96 kHz -> 48 kHz) preserves full resampled frame count
        constexpr uint32_t kSrcRate = 96000u;
        constexpr uint32_t kSrcFrames = 24000u; // 0.25s -> 12000 frames @ 48 kHz
        std::vector<float> src96(kSrcFrames);
        for (uint32_t i = 0; i < kSrcFrames; ++i) {
            src96[i] = 0.4f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f *
                                        static_cast<float>(i) / static_cast<float>(kSrcRate));
        }
        const fs::path wav96 = tmp.path / "down96k.wav";
        write_binary_file(wav96, build_wav_bytes(1u, 1u, kSrcRate, 16u, src96));

        StreamingAudioSource stream96;
        STRATUM_EXPECT_TRUE(stream96.open(wav96, false, kCanonicalSampleRate).has_value());
        std::vector<float> decoded;
        std::vector<float> win(256, 0.0f);
        uint32_t guard = 0;
        while (!stream96.is_finished() && guard++ < 500u) {
            stream96.prefetch();
            const uint32_t got = stream96.read_frames(win.data(), static_cast<uint32_t>(win.size()));
            if (got > 0) {
                decoded.insert(decoded.end(), win.begin(), win.begin() + got);
            } else if (stream96.is_eof_reached()) {
                break;
            }
        }
        STRATUM_EXPECT_TRUE(stream96.is_finished());
        STRATUM_EXPECT_EQ(decoded.size(), 12000u);
        stream96.close();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0u);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
