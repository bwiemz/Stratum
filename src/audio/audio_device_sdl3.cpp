#include "stratum/audio/audio_mixer.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"

#ifndef STRATUM_NO_SDL3
#include <SDL3/SDL.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <new>
#include <span>

namespace stratum::audio::detail {

namespace {

std::atomic<uint32_t> g_sdl_audio_refcount{0};

struct Sdl3AudioDeviceState {
    SDL_AudioStream* stream = nullptr;
    AudioMixer* mixer = nullptr;
    uint32_t sample_rate = kCanonicalSampleRate;
    uint32_t buffer_frames = kDefaultBufferFrames;
    bool sdl_audio_acquired = false;
};

void SDLCALL sdl3_audio_callback(void* userdata,
                                 SDL_AudioStream* stream,
                                 int additional_amount,
                                 int /*total_amount*/) {
    if (!userdata || !stream || additional_amount <= 0) {
        return;
    }
    auto* state = static_cast<Sdl3AudioDeviceState*>(userdata);
    if (!state->mixer || !state->mixer->is_initialized()) {
        return;
    }

    constexpr uint32_t kMaxChunkFrames = 256u;
    float scratch[kMaxChunkFrames * 2u]{};

    const uint32_t bytes_per_frame = 2u * static_cast<uint32_t>(sizeof(float));
    uint32_t frames_needed =
        (static_cast<uint32_t>(additional_amount) + bytes_per_frame - 1u) / bytes_per_frame;

    while (frames_needed > 0) {
        const uint32_t chunk = std::min(frames_needed, kMaxChunkFrames);
        state->mixer->render_frames(std::span<float>(scratch, chunk * 2u), chunk);
        SDL_PutAudioStreamData(stream,
                               scratch,
                               static_cast<int>(chunk * bytes_per_frame));
        frames_needed -= chunk;
    }
}

void release_sdl_audio_subsystem(bool& acquired) noexcept {
    if (acquired) {
        if (g_sdl_audio_refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            SDL_QuitSubSystem(SDL_INIT_AUDIO);
            if (SDL_WasInit(0) == 0) {
                SDL_Quit();
            }
        }
        acquired = false;
    }
}

} // namespace

bool open_sdl3_audio_device(AudioMixer* mixer,
                            uint32_t sample_rate,
                            uint32_t buffer_frames,
                            void** out_handle) {
    if (!mixer || !out_handle) {
        return false;
    }
    *out_handle = nullptr;

    bool acquired = false;
    if (g_sdl_audio_refcount.fetch_add(1, std::memory_order_acq_rel) == 0) {
        if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
            g_sdl_audio_refcount.fetch_sub(1, std::memory_order_acq_rel);
            log_warn("audio",
                     "SDL_InitSubSystem(AUDIO) failed ({}); falling back to headless null mixer",
                     SDL_GetError());
            return false;
        }
    }
    acquired = true;

    void* mem = tracked_alloc(sizeof(Sdl3AudioDeviceState),
                              alignof(Sdl3AudioDeviceState),
                              MemoryTag::Audio);
    auto* state = std::construct_at(static_cast<Sdl3AudioDeviceState*>(mem));
    state->mixer = mixer;
    state->sample_rate = sample_rate;
    state->buffer_frames = buffer_frames;
    state->sdl_audio_acquired = acquired;

    SDL_AudioSpec spec{};
    spec.format = SDL_AUDIO_F32;
    spec.channels = 2;
    spec.freq = static_cast<int>(sample_rate);

    SDL_AudioStream* stream = SDL_OpenAudioDeviceStream(
        SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK,
        &spec,
        sdl3_audio_callback,
        state);

    if (!stream) {
        log_warn("audio",
                 "SDL_OpenAudioDeviceStream failed ({}); falling back to headless null mixer",
                 SDL_GetError());
        bool acq = state->sdl_audio_acquired;
        std::destroy_at(state);
        tracked_free(state, sizeof(Sdl3AudioDeviceState), MemoryTag::Audio);
        release_sdl_audio_subsystem(acq);
        return false;
    }

    if (!SDL_ResumeAudioStreamDevice(stream)) {
        log_warn("audio",
                 "SDL_ResumeAudioStreamDevice failed ({}); falling back to headless null mixer",
                 SDL_GetError());
        SDL_DestroyAudioStream(stream);
        bool acq = state->sdl_audio_acquired;
        std::destroy_at(state);
        tracked_free(state, sizeof(Sdl3AudioDeviceState), MemoryTag::Audio);
        release_sdl_audio_subsystem(acq);
        return false;
    }

    state->stream = stream;
    *out_handle = state;
    return true;
}

void close_sdl3_audio_device(void* handle) noexcept {
    if (!handle) {
        return;
    }
    auto* state = static_cast<Sdl3AudioDeviceState*>(handle);
    if (state->stream) {
        SDL_PauseAudioStreamDevice(state->stream);
        SDL_DestroyAudioStream(state->stream);
        state->stream = nullptr;
    }
    bool acq = state->sdl_audio_acquired;
    std::destroy_at(state);
    tracked_free(state, sizeof(Sdl3AudioDeviceState), MemoryTag::Audio);
    release_sdl_audio_subsystem(acq);
}

} // namespace stratum::audio::detail
#else
#include <cstdint>

namespace stratum::audio::detail {

bool open_sdl3_audio_device(AudioMixer* /*mixer*/,
                            uint32_t /*sample_rate*/,
                            uint32_t /*buffer_frames*/,
                            void** out_handle) {
    if (out_handle) {
        *out_handle = nullptr;
    }
    return false;
}

void close_sdl3_audio_device(void* /*handle*/) noexcept {}

} // namespace stratum::audio::detail
#endif
