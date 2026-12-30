#include "stratum/audio/audio_stream.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/rng.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace stratum::audio {

namespace {

inline constexpr uint64_t kMaxDecodedClipFrames = 48000ULL * 3600ULL; // 1 hour safety cap

[[nodiscard]] uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u));
}

[[nodiscard]] uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

[[nodiscard]] bool checked_add(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    return core::checked_add(a, b, out);
}

[[nodiscard]] bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    return core::checked_mul(a, b, out);
}

struct WavFormatInfo {
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t block_align = 0;
    uint16_t bits_per_sample = 0;
    uint16_t encoding = 0; // 1 = PCM, 3 = IEEE float
    uint64_t data_offset = 0;
    uint64_t data_size = 0;
};

[[nodiscard]] Result<WavFormatInfo> parse_wav_chunks(std::span<const uint8_t> bytes) {
    if (bytes.size() < 12) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "WAV header truncated (< 12 bytes)"));
    }
    if (std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Invalid RIFF/WAVE signature"));
    }

    WavFormatInfo info{};
    bool has_fmt = false;
    bool has_data = false;

    uint64_t offset = 12;
    const uint64_t total_size = bytes.size();
    while (offset + 8 <= total_size) {
        const uint8_t* hdr = bytes.data() + offset;
        const uint32_t chunk_size = read_u32_le(hdr + 4);
        uint64_t payload_offset = 0;
        uint64_t chunk_end = 0;
        if (!checked_add(offset, 8, payload_offset) ||
            !checked_add(payload_offset, chunk_size, chunk_end) ||
            chunk_end > total_size) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "WAV chunk extends past EOF or overflows"));
        }

        if (std::memcmp(hdr, "fmt ", 4) == 0) {
            if (chunk_size < 16) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "WAV fmt chunk smaller than 16 bytes"));
            }
            const uint8_t* fmt = bytes.data() + payload_offset;
            uint16_t format_tag = read_u16_le(fmt + 0);
            const uint16_t channels = read_u16_le(fmt + 2);
            const uint32_t sample_rate = read_u32_le(fmt + 4);
            const uint16_t block_align = read_u16_le(fmt + 12);
            const uint16_t bits_per_sample = read_u16_le(fmt + 14);

            if (format_tag == 0xFFFEu) {
                if (chunk_size < 40) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                                                      "WAV extensible fmt chunk truncated"));
                }
                format_tag = read_u16_le(fmt + 24);
            }

            if (channels != 1 && channels != 2) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Unsupported WAV channel count (expected 1 or 2)"));
            }
            if (sample_rate < 1000 || sample_rate > 384000) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "WAV sample rate out of supported range"));
            }
            const bool valid_pcm = (format_tag == 1) && (bits_per_sample == 16 || bits_per_sample == 24);
            const bool valid_f32 = (format_tag == 3) && (bits_per_sample == 32);
            if (!valid_pcm && !valid_f32) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Unsupported WAV sample format (expected PCM 16/24 or Float32)"));
            }

            const uint16_t expected_align = static_cast<uint16_t>(channels * (bits_per_sample / 8u));
            if (block_align != expected_align || block_align == 0) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Invalid WAV block_align"));
            }

            info.channels = channels;
            info.sample_rate = sample_rate;
            info.block_align = block_align;
            info.bits_per_sample = bits_per_sample;
            info.encoding = format_tag;
            has_fmt = true;
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            info.data_offset = payload_offset;
            info.data_size = chunk_size;
            has_data = true;
        }

        uint64_t next_offset = chunk_end;
        if (chunk_size & 1u) {
            if (!checked_add(next_offset, 1, next_offset)) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "WAV chunk padding overflow"));
            }
        }
        offset = next_offset;
    }

    if (!has_fmt || !has_data) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "WAV missing fmt or data chunk"));
    }
    if (info.data_size < info.block_align) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "WAV data chunk contains no audio frames"));
    }
    return info;
}

inline void decode_samples(const uint8_t* src,
                           uint64_t sample_count,
                           uint16_t encoding,
                           uint16_t bits_per_sample,
                           float* dst) noexcept {
    if (encoding == 1 && bits_per_sample == 16) {
        for (uint64_t i = 0; i < sample_count; ++i) {
            const uint8_t* p = src + i * 2;
            const int16_t s = static_cast<int16_t>(static_cast<uint16_t>(p[0]) |
                                                   (static_cast<uint16_t>(p[1]) << 8));
            dst[i] = static_cast<float>(s) * (1.0f / 32768.0f);
        }
    } else if (encoding == 1 && bits_per_sample == 24) {
        for (uint64_t i = 0; i < sample_count; ++i) {
            const uint8_t* p = src + i * 3;
            uint32_t raw = static_cast<uint32_t>(p[0]) |
                           (static_cast<uint32_t>(p[1]) << 8) |
                           (static_cast<uint32_t>(p[2]) << 16);
            if (raw & 0x800000u) {
                raw |= 0xFF000000u;
            }
            const int32_t s = static_cast<int32_t>(raw);
            dst[i] = static_cast<float>(s) * (1.0f / 8388608.0f);
        }
    } else if (encoding == 3 && bits_per_sample == 32) {
        for (uint64_t i = 0; i < sample_count; ++i) {
            float f = 0.0f;
            std::memcpy(&f, src + i * 4, sizeof(float));
            if (!std::isfinite(f)) {
                f = 0.0f;
            }
            dst[i] = std::clamp(f, -1.0f, 1.0f);
        }
    }
}

[[nodiscard]] Result<AudioClip> generate_synth_clip(std::string_view uri) {
    // Supported:
    //   audio://sine/<freq> (default 440 Hz)
    //   audio://pulse or audio://pulse/<freq> (default 220 Hz)
    //   audio://noise
    constexpr std::string_view kPrefix = "audio://";
    std::string_view spec = uri.substr(kPrefix.size());

    auto parse_freq = [](std::string_view s, float fallback) -> float {
        if (s.empty()) {
            return fallback;
        }
        float val = fallback;
        const auto [ptr, ec] = stratum::core::from_chars_fp(s.data(), s.data() + s.size(), val);
        if (ec != std::errc{} || ptr != s.data() + s.size() || !std::isfinite(val)) {
            return -1.0f;
        }
        return std::clamp(val, 20.0f, 20000.0f);
    };

    AudioClip clip;
    clip.sample_rate = kCanonicalSampleRate;
    clip.channels = 1;
    clip.frame_count = kCanonicalSampleRate; // 1 second
    clip.samples.resize(clip.frame_count);

    if (spec == "sine" || spec.starts_with("sine/")) {
        const std::string_view arg = (spec.size() > 5) ? spec.substr(5) : std::string_view{};
        const float freq = parse_freq(arg, 440.0f);
        if (freq < 0.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid frequency in audio://sine URI"));
        }
        for (uint64_t i = 0; i < clip.frame_count; ++i) {
            const double phase = (static_cast<double>(freq) * static_cast<double>(i)) /
                                 static_cast<double>(kCanonicalSampleRate);
            clip.samples[i] = 0.5f * static_cast<float>(std::sin(kTwoPi * phase));
        }
        return clip;
    }

    if (spec == "pulse" || spec.starts_with("pulse/")) {
        const std::string_view arg = (spec.size() > 6) ? spec.substr(6) : std::string_view{};
        const float freq = parse_freq(arg, 220.0f);
        if (freq < 0.0f) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid frequency in audio://pulse URI"));
        }
        for (uint64_t i = 0; i < clip.frame_count; ++i) {
            const double phase = std::fmod(
                (static_cast<double>(freq) * static_cast<double>(i)) /
                    static_cast<double>(kCanonicalSampleRate),
                1.0);
            clip.samples[i] = (phase < 0.5) ? 0.4f : -0.4f;
        }
        return clip;
    }

    if (spec == "noise") {
        Xoroshiro128Plus rng(0x4E4F495345ULL);
        for (uint64_t i = 0; i < clip.frame_count; ++i) {
            clip.samples[i] = rng.range_f32(-0.35f, 0.35f);
        }
        return clip;
    }

    return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                      "Unknown procedural audio URI: " + std::string(uri)));
}

} // namespace

Result<AudioClip> load_wav_from_memory(std::span<const uint8_t> bytes) {
    auto fmt_res = parse_wav_chunks(bytes);
    if (!fmt_res) {
        return std::unexpected(fmt_res.error());
    }
    const WavFormatInfo& info = *fmt_res;

    const uint64_t src_frames = info.data_size / info.block_align;
    if (src_frames == 0 || src_frames > kMaxDecodedClipFrames) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "WAV frame count out of bounds"));
    }

    uint64_t src_samples = 0;
    if (!checked_mul(src_frames, info.channels, src_samples)) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "WAV sample count overflow"));
    }

    AudioVector<float> decoded(src_samples);
    decode_samples(bytes.data() + info.data_offset,
                   src_samples,
                   info.encoding,
                   info.bits_per_sample,
                   decoded.data());

    AudioClip clip;
    clip.sample_rate = kCanonicalSampleRate;
    clip.channels = info.channels;

    if (info.sample_rate == kCanonicalSampleRate) {
        clip.frame_count = src_frames;
        clip.samples = std::move(decoded);
        return clip;
    }

    // Linear resample to canonical 48 kHz
    const double ratio = static_cast<double>(kCanonicalSampleRate) /
                         static_cast<double>(info.sample_rate);
    const double dst_frames_d = std::max(1.0, std::round(static_cast<double>(src_frames) * ratio));
    const uint64_t dst_frames = static_cast<uint64_t>(dst_frames_d);
    if (dst_frames > kMaxDecodedClipFrames) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Resampled WAV exceeds max clip duration"));
    }

    uint64_t dst_samples = 0;
    if (!checked_mul(dst_frames, info.channels, dst_samples)) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Resampled WAV sample count overflow"));
    }

    clip.frame_count = dst_frames;
    clip.samples.resize(dst_samples);

    const double step = static_cast<double>(info.sample_rate) /
                        static_cast<double>(kCanonicalSampleRate);
    const uint32_t ch = info.channels;
    for (uint64_t i = 0; i < dst_frames; ++i) {
        const double src_pos = static_cast<double>(i) * step;
        const uint64_t idx0 = std::min(static_cast<uint64_t>(src_pos), src_frames - 1);
        const uint64_t idx1 = std::min(idx0 + 1, src_frames - 1);
        const float frac = static_cast<float>(src_pos - static_cast<double>(idx0));
        for (uint32_t c = 0; c < ch; ++c) {
            const float s0 = decoded[idx0 * ch + c];
            const float s1 = decoded[idx1 * ch + c];
            clip.samples[i * ch + c] = s0 * (1.0f - frac) + s1 * frac;
        }
    }
    return clip;
}

Result<AudioClip> load_wav_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open WAV file: " + path.string()));
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0 || static_cast<uint64_t>(sz) > 512ULL * 1024ULL * 1024ULL) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Invalid WAV file size: " + path.string()));
    }
    ifs.seekg(0, std::ios::beg);
    AudioVector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to read WAV file: " + path.string()));
    }
    return load_wav_from_memory(std::span<const uint8_t>(buf.data(), buf.size()));
}

Result<AudioClip> load_audio_clip(std::string_view uri,
                                  const std::filesystem::path& base_dir) {
    if (uri.starts_with("audio://")) {
        return generate_synth_clip(uri);
    }

    std::string_view path_sv = uri;
    if (path_sv.starts_with("file://")) {
        path_sv.remove_prefix(7);
    }
    if (path_sv.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Empty audio clip URI"));
    }

    std::filesystem::path p(path_sv);
    if (p.is_relative() && !base_dir.empty()) {
        p = base_dir / p;
    }
    return load_wav_file(p);
}

// --- StreamingAudioSource ---

StreamingAudioSource::~StreamingAudioSource() {
    close();
}

Status StreamingAudioSource::open(const std::filesystem::path& path,
                                  bool looping,
                                  uint32_t target_sample_rate) {
    close();

    if (target_sample_rate < 8000u || target_sample_rate > 384000u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Invalid streaming target sample rate"));
    }

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open streaming WAV: " + path.string()));
    }

    const std::streamoff end_pos = ifs.tellg();
    if (end_pos < 44) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Streaming WAV file too small"));
    }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    ifs.seekg(0, std::ios::beg);

    uint8_t riff_hdr[12]{};
    if (!ifs.read(reinterpret_cast<char*>(riff_hdr), 12) ||
        std::memcmp(riff_hdr, "RIFF", 4) != 0 ||
        std::memcmp(riff_hdr + 8, "WAVE", 4) != 0) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Invalid RIFF/WAVE header in streaming WAV"));
    }

    bool has_fmt = false;
    bool has_data = false;
    uint64_t offset = 12;

    while (offset + 8 <= file_size) {
        ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        uint8_t chunk_hdr[8]{};
        if (!ifs.read(reinterpret_cast<char*>(chunk_hdr), 8)) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed reading WAV chunk header"));
        }
        const uint32_t chunk_size = read_u32_le(chunk_hdr + 4);
        uint64_t payload_offset = 0;
        uint64_t chunk_end = 0;
        if (!checked_add(offset, 8, payload_offset) ||
            !checked_add(payload_offset, chunk_size, chunk_end) ||
            chunk_end > file_size) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Streaming WAV chunk out of bounds"));
        }

        if (std::memcmp(chunk_hdr, "fmt ", 4) == 0) {
            if (chunk_size < 16) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Streaming WAV fmt chunk < 16 bytes"));
            }
            uint8_t fmt_buf[64]{};
            const uint32_t to_read = std::min<uint32_t>(chunk_size, sizeof(fmt_buf));
            if (!ifs.read(reinterpret_cast<char*>(fmt_buf), to_read)) {
                return std::unexpected(make_error(ErrorCode::IoError,
                                                  "Failed reading streaming WAV fmt"));
            }
            uint16_t format_tag = read_u16_le(fmt_buf + 0);
            const uint16_t ch = read_u16_le(fmt_buf + 2);
            const uint32_t sr = read_u32_le(fmt_buf + 4);
            const uint16_t ba = read_u16_le(fmt_buf + 12);
            const uint16_t bps = read_u16_le(fmt_buf + 14);
            if (format_tag == 0xFFFEu) {
                if (to_read < 40) {
                    return std::unexpected(make_error(ErrorCode::ParseError,
                                                      "Streaming WAV extensible fmt truncated"));
                }
                format_tag = read_u16_le(fmt_buf + 24);
            }
            if (ch != 1 && ch != 2) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Streaming WAV channel count must be 1 or 2"));
            }
            if (sr < 1000 || sr > 384000) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Streaming WAV sample rate out of range"));
            }
            if (format_tag == 1 && bps == 16) {
                encoding_ = SampleEncoding::Pcm16;
            } else if (format_tag == 1 && bps == 24) {
                encoding_ = SampleEncoding::Pcm24;
            } else if (format_tag == 3 && bps == 32) {
                encoding_ = SampleEncoding::Float32;
            } else {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Unsupported streaming WAV sample encoding"));
            }
            const uint16_t expected_align = static_cast<uint16_t>(ch * (bps / 8u));
            if (ba != expected_align || ba == 0) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Invalid streaming WAV block_align"));
            }
            channels_ = ch;
            src_sample_rate_ = sr;
            block_align_ = ba;
            bits_per_sample_ = bps;
            has_fmt = true;
        } else if (std::memcmp(chunk_hdr, "data", 4) == 0) {
            data_offset_ = payload_offset;
            data_size_ = chunk_size;
            has_data = true;
        }

        uint64_t next_offset = chunk_end;
        if (chunk_size & 1u) {
            if (!checked_add(next_offset, 1, next_offset)) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Streaming WAV chunk alignment overflow"));
            }
        }
        offset = next_offset;
    }

    if (!has_fmt || !has_data || data_size_ < block_align_) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Streaming WAV missing valid fmt or data chunk"));
    }

    // Align data_size_ down to whole frames
    data_size_ -= (data_size_ % block_align_);

    file_ = std::move(ifs);
    cursor_bytes_ = 0;
    target_sample_rate_ = target_sample_rate;
    looping_.store(looping, std::memory_order_release);
    eof_reached_.store(false, std::memory_order_release);
    write_pos_.store(0, std::memory_order_relaxed);
    read_pos_.store(0, std::memory_order_relaxed);
    underruns_.store(0, std::memory_order_relaxed);

    src_phase_ = 0.0;
    prev_frame_[0] = prev_frame_[1] = 0.0f;
    curr_frame_[0] = curr_frame_[1] = 0.0f;
    has_prev_frame_ = false;
    decoded_pos_ = 0;
    decoded_frames_ = 0;

    // Pre-allocate exact 16 KiB SPSC ring buffer and prefetch scratch buffers under MemoryTag::Audio
    ring_.assign(kRingFloats, 0.0f);
    raw_scratch_.resize(kPrefetchScratchBytes);
    decoded_scratch_.resize((kPrefetchScratchBytes / block_align_) * channels_);
    resampled_scratch_.resize(kRingFloats);

    file_.clear();
    file_.seekg(static_cast<std::streamoff>(data_offset_), std::ios::beg);
    open_ = true;

    // Prime ring buffer immediately on open so first render_frames() has data ready
    prefetch();
    return {};
}

void StreamingAudioSource::close() noexcept {
    open_ = false;
    if (file_.is_open()) {
        file_.close();
    }
    ring_.clear();
    ring_.shrink_to_fit();
    raw_scratch_.clear();
    raw_scratch_.shrink_to_fit();
    decoded_scratch_.clear();
    decoded_scratch_.shrink_to_fit();
    resampled_scratch_.clear();
    resampled_scratch_.shrink_to_fit();
    write_pos_.store(0, std::memory_order_relaxed);
    read_pos_.store(0, std::memory_order_relaxed);
    eof_reached_.store(false, std::memory_order_relaxed);
    data_offset_ = 0;
    data_size_ = 0;
    cursor_bytes_ = 0;
    has_prev_frame_ = false;
    decoded_pos_ = 0;
    decoded_frames_ = 0;
}

void StreamingAudioSource::reset_playback() {
    if (!open_) {
        return;
    }
    cursor_bytes_ = 0;
    src_phase_ = 0.0;
    has_prev_frame_ = false;
    decoded_pos_ = 0;
    decoded_frames_ = 0;
    eof_reached_.store(false, std::memory_order_release);
    read_pos_.store(0, std::memory_order_relaxed);
    write_pos_.store(0, std::memory_order_release);
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(data_offset_), std::ios::beg);
    prefetch();
}

size_t StreamingAudioSource::ring_write_available_floats() const noexcept {
    const uint64_t rp = read_pos_.load(std::memory_order_acquire);
    const uint64_t wp = write_pos_.load(std::memory_order_relaxed);
    const uint64_t used = wp - rp;
    return (used >= kRingFloats) ? 0u : static_cast<size_t>(kRingFloats - used);
}

size_t StreamingAudioSource::buffered_frames() const noexcept {
    if (!open_ || channels_ == 0) {
        return 0;
    }
    const uint64_t wp = write_pos_.load(std::memory_order_acquire);
    const uint64_t rp = read_pos_.load(std::memory_order_acquire);
    return static_cast<size_t>((wp - rp) / channels_);
}

bool StreamingAudioSource::is_finished() const noexcept {
    if (!open_) {
        return true;
    }
    return is_eof_reached() && buffered_frames() == 0;
}

void StreamingAudioSource::push_ring_frames(const float* interleaved_frames,
                                            size_t frame_count) noexcept {
    const size_t floats_to_push = frame_count * channels_;
    uint64_t wp = write_pos_.load(std::memory_order_relaxed);
    constexpr size_t kMask = kRingFloats - 1u;

    for (size_t i = 0; i < floats_to_push; ++i) {
        ring_[(wp + i) & kMask] = interleaved_frames[i];
    }
    write_pos_.store(wp + floats_to_push, std::memory_order_release);
}

bool StreamingAudioSource::decode_and_push_chunk() {
    const size_t free_floats = ring_write_available_floats();
    const size_t free_frames = free_floats / channels_;
    if (free_frames == 0) {
        return false;
    }

    const bool looping = looping_.load(std::memory_order_acquire);

    if (decoded_pos_ >= decoded_frames_) {
        if (cursor_bytes_ >= data_size_) {
            if (!looping) {
                eof_reached_.store(true, std::memory_order_release);
                return false;
            }
            cursor_bytes_ = 0;
            file_.clear();
            file_.seekg(static_cast<std::streamoff>(data_offset_), std::ios::beg);
        }

        const uint64_t remaining_bytes = data_size_ - cursor_bytes_;
        size_t max_src_frames = raw_scratch_.size() / block_align_;
        if (src_sample_rate_ == target_sample_rate_) {
            max_src_frames = std::min(max_src_frames, free_frames);
        }
        if (max_src_frames == 0) {
            return false;
        }

        const uint64_t bytes_to_read = std::min<uint64_t>(
            remaining_bytes, static_cast<uint64_t>(max_src_frames) * block_align_);
        const size_t aligned_bytes = static_cast<size_t>(bytes_to_read - (bytes_to_read % block_align_));
        if (aligned_bytes == 0) {
            return false;
        }

        if (!file_.read(reinterpret_cast<char*>(raw_scratch_.data()),
                        static_cast<std::streamsize>(aligned_bytes))) {
            eof_reached_.store(true, std::memory_order_release);
            return false;
        }
        cursor_bytes_ += aligned_bytes;

        const uint64_t src_frames = aligned_bytes / block_align_;
        const uint16_t enc = (encoding_ == SampleEncoding::Float32) ? 3u : 1u;
        decode_samples(raw_scratch_.data(),
                       src_frames * channels_,
                       enc,
                       static_cast<uint16_t>(bits_per_sample_),
                       decoded_scratch_.data());
        decoded_pos_ = 0;
        decoded_frames_ = static_cast<size_t>(src_frames);
    }

    if (src_sample_rate_ == target_sample_rate_) {
        const size_t avail = decoded_frames_ - decoded_pos_;
        const size_t to_push = std::min(avail, free_frames);
        if (to_push > 0) {
            push_ring_frames(decoded_scratch_.data() + decoded_pos_ * channels_, to_push);
            decoded_pos_ += to_push;
        }
        if (cursor_bytes_ >= data_size_ && decoded_pos_ >= decoded_frames_ && !looping) {
            eof_reached_.store(true, std::memory_order_release);
        }
        return to_push > 0;
    }

    // Streaming linear resampler into resampled_scratch_ (zero heap allocation, zero dropped samples)
    const double step = static_cast<double>(src_sample_rate_) /
                        static_cast<double>(target_sample_rate_);
    size_t out_frames = 0;

    if (!has_prev_frame_ && decoded_pos_ < decoded_frames_) {
        for (uint32_t c = 0; c < channels_; ++c) {
            prev_frame_[c] = decoded_scratch_[decoded_pos_ * channels_ + c];
            curr_frame_[c] = decoded_scratch_[decoded_pos_ * channels_ + c];
        }
        has_prev_frame_ = true;
        ++decoded_pos_;
        src_phase_ = 0.0;
    }

    while (out_frames < free_frames) {
        while (src_phase_ >= 1.0 && decoded_pos_ < decoded_frames_) {
            for (uint32_t c = 0; c < channels_; ++c) {
                prev_frame_[c] = curr_frame_[c];
                curr_frame_[c] = decoded_scratch_[decoded_pos_ * channels_ + c];
            }
            ++decoded_pos_;
            src_phase_ -= 1.0;
        }
        if (src_phase_ >= 1.0 && decoded_pos_ >= decoded_frames_) {
            break;
        }
        const float frac = static_cast<float>(src_phase_);
        for (uint32_t c = 0; c < channels_; ++c) {
            resampled_scratch_[out_frames * channels_ + c] =
                prev_frame_[c] * (1.0f - frac) + curr_frame_[c] * frac;
        }
        ++out_frames;
        src_phase_ += step;
    }

    if (out_frames > 0) {
        push_ring_frames(resampled_scratch_.data(), out_frames);
    }
    if (cursor_bytes_ >= data_size_ && decoded_pos_ >= decoded_frames_ &&
        src_phase_ >= 1.0 && !looping) {
        eof_reached_.store(true, std::memory_order_release);
    }
    return out_frames > 0 || decoded_pos_ < decoded_frames_ || cursor_bytes_ < data_size_;
}

void StreamingAudioSource::prefetch() {
    if (!open_) {
        return;
    }
    // Keep ring buffer full up to capacity without blocking or allocating
    for (int iter = 0; iter < 64; ++iter) {
        if (ring_write_available_floats() < channels_ * 16u) {
            break;
        }
        if (!decode_and_push_chunk()) {
            break;
        }
    }
}

uint32_t StreamingAudioSource::read_frames(float* out_interleaved,
                                           uint32_t max_frames) noexcept {
    if (!open_ || !out_interleaved || max_frames == 0 || channels_ == 0) {
        return 0;
    }

    const uint64_t wp = write_pos_.load(std::memory_order_acquire);
    const uint64_t rp = read_pos_.load(std::memory_order_relaxed);
    const uint64_t avail_frames = (wp - rp) / channels_;
    const uint32_t to_read = static_cast<uint32_t>(
        std::min<uint64_t>(max_frames, avail_frames));

    constexpr size_t kMask = kRingFloats - 1u;
    const size_t floats_to_read = static_cast<size_t>(to_read) * channels_;
    for (size_t i = 0; i < floats_to_read; ++i) {
        out_interleaved[i] = ring_[(rp + i) & kMask];
    }

    read_pos_.store(rp + floats_to_read, std::memory_order_release);

    if (to_read < max_frames && !eof_reached_.load(std::memory_order_acquire)) {
        underruns_.fetch_add(1, std::memory_order_relaxed);
    }
    return to_read;
}

} // namespace stratum::audio
