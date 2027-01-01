#include "stratum/assets/texture_compress.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace stratum::assets {

namespace {

struct SrgbLut {
    std::array<float, 256> to_lin{};

    SrgbLut() {
        for (int i = 0; i < 256; ++i) {
            const float c = static_cast<float>(i) / 255.0f;
            to_lin[static_cast<size_t>(i)] = (c <= 0.04045f)
                ? (c / 12.92f)
                : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
    }
};

const SrgbLut& srgb_lut() {
    static const SrgbLut lut;
    return lut;
}

inline uint8_t linear_to_srgb_u8(float x) noexcept {
    const float c = std::clamp(x, 0.0f, 1.0f);
    const float s = (c <= 0.0031308f)
        ? (c * 12.92f)
        : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0L, 255L));
}

inline uint8_t float_to_u8(float x) noexcept {
    return static_cast<uint8_t>(std::clamp(std::lround(x * 255.0f), 0L, 255L));
}

inline uint16_t pack_rgb565(uint8_t r, uint8_t g, uint8_t b) noexcept {
    const uint16_t r5 = static_cast<uint16_t>((static_cast<uint32_t>(r) * 31u + 127u) / 255u);
    const uint16_t g6 = static_cast<uint16_t>((static_cast<uint32_t>(g) * 63u + 127u) / 255u);
    const uint16_t b5 = static_cast<uint16_t>((static_cast<uint32_t>(b) * 31u + 127u) / 255u);
    return static_cast<uint16_t>((r5 << 11) | (g6 << 5) | b5);
}

inline void unpack_rgb565(uint16_t c, uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
    const uint32_t r5 = (c >> 11) & 0x1Fu;
    const uint32_t g6 = (c >> 5) & 0x3Fu;
    const uint32_t b5 = c & 0x1Fu;
    r = static_cast<uint8_t>((r5 << 3) | (r5 >> 2));
    g = static_cast<uint8_t>((g6 << 2) | (g6 >> 4));
    b = static_cast<uint8_t>((b5 << 3) | (b5 >> 2));
}

inline void write_le16(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void write_le32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint16_t read_le16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8u));
}

inline uint32_t read_le32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

// Encodes a 4x4 opaque RGB block into 8-byte BC1 (4-color mode, c0 >= c1)
// using principal-axis projection + 1-step least-squares endpoint refinement.
void encode_bc1_block_opaque(const uint8_t block_rgba[16 * 4], uint8_t out[8]) noexcept {
    float pts[16][3];
    float mean[3] = {0.0f, 0.0f, 0.0f};
    uint8_t min_rgb[3] = {255, 255, 255};
    uint8_t max_rgb[3] = {0, 0, 0};

    for (int i = 0; i < 16; ++i) {
        const uint8_t r = block_rgba[i * 4 + 0];
        const uint8_t g = block_rgba[i * 4 + 1];
        const uint8_t b = block_rgba[i * 4 + 2];
        pts[i][0] = static_cast<float>(r);
        pts[i][1] = static_cast<float>(g);
        pts[i][2] = static_cast<float>(b);
        mean[0] += pts[i][0];
        mean[1] += pts[i][1];
        mean[2] += pts[i][2];
        min_rgb[0] = std::min(min_rgb[0], r);
        min_rgb[1] = std::min(min_rgb[1], g);
        min_rgb[2] = std::min(min_rgb[2], b);
        max_rgb[0] = std::max(max_rgb[0], r);
        max_rgb[1] = std::max(max_rgb[1], g);
        max_rgb[2] = std::max(max_rgb[2], b);
    }
    mean[0] /= 16.0f;
    mean[1] /= 16.0f;
    mean[2] /= 16.0f;

    // Constant block fast path
    if (min_rgb[0] == max_rgb[0] && min_rgb[1] == max_rgb[1] && min_rgb[2] == max_rgb[2]) {
        const uint16_t c = pack_rgb565(min_rgb[0], min_rgb[1], min_rgb[2]);
        write_le16(out + 0, c);
        write_le16(out + 2, c);
        write_le32(out + 4, 0u);
        return;
    }

    // 3x3 symmetric covariance matrix for dominant color axis
    float cov[6] = {0, 0, 0, 0, 0, 0}; // xx, xy, xz, yy, yz, zz
    for (int i = 0; i < 16; ++i) {
        const float dx = pts[i][0] - mean[0];
        const float dy = pts[i][1] - mean[1];
        const float dz = pts[i][2] - mean[2];
        cov[0] += dx * dx;
        cov[1] += dx * dy;
        cov[2] += dx * dz;
        cov[3] += dy * dy;
        cov[4] += dy * dz;
        cov[5] += dz * dz;
    }

    float axis[3] = {
        static_cast<float>(max_rgb[0] - min_rgb[0]),
        static_cast<float>(max_rgb[1] - min_rgb[1]),
        static_cast<float>(max_rgb[2] - min_rgb[2])
    };
    for (int iter = 0; iter < 4; ++iter) {
        const float nx = cov[0] * axis[0] + cov[1] * axis[1] + cov[2] * axis[2];
        const float ny = cov[1] * axis[0] + cov[3] * axis[1] + cov[4] * axis[2];
        const float nz = cov[2] * axis[0] + cov[4] * axis[1] + cov[5] * axis[2];
        const float len_sq = nx * nx + ny * ny + nz * nz;
        if (len_sq <= 1e-8f) break;
        const float inv = 1.0f / std::sqrt(len_sq);
        axis[0] = nx * inv;
        axis[1] = ny * inv;
        axis[2] = nz * inv;
    }

    float min_proj = std::numeric_limits<float>::max();
    float max_proj = std::numeric_limits<float>::lowest();
    int min_i = 0;
    int max_i = 0;
    for (int i = 0; i < 16; ++i) {
        const float d = (pts[i][0] - mean[0]) * axis[0] +
                        (pts[i][1] - mean[1]) * axis[1] +
                        (pts[i][2] - mean[2]) * axis[2];
        if (d < min_proj) { min_proj = d; min_i = i; }
        if (d > max_proj) { max_proj = d; max_i = i; }
    }

    auto evaluate_and_pack = [&](uint16_t raw_c0, uint16_t raw_c1,
                                 uint32_t& out_indices, uint64_t& out_err) -> std::pair<uint16_t, uint16_t> {
        uint16_t c0 = raw_c0;
        uint16_t c1 = raw_c1;
        if (c0 < c1) {
            std::swap(c0, c1);
        }
        uint8_t pal[4][3]{};
        unpack_rgb565(c0, pal[0][0], pal[0][1], pal[0][2]);
        unpack_rgb565(c1, pal[1][0], pal[1][1], pal[1][2]);
        if (c0 > c1) {
            for (int k = 0; k < 3; ++k) {
                pal[2][k] = static_cast<uint8_t>((2u * pal[0][k] + pal[1][k] + 1u) / 3u);
                pal[3][k] = static_cast<uint8_t>((pal[0][k] + 2u * pal[1][k] + 1u) / 3u);
            }
        } else {
            for (int k = 0; k < 3; ++k) {
                pal[2][k] = pal[0][k];
                pal[3][k] = pal[0][k];
            }
        }

        uint32_t indices = 0;
        uint64_t err = 0;
        const int num_entries = (c0 > c1) ? 4 : 1;
        for (int i = 0; i < 16; ++i) {
            const int r = block_rgba[i * 4 + 0];
            const int g = block_rgba[i * 4 + 1];
            const int b = block_rgba[i * 4 + 2];
            uint32_t best_k = 0;
            uint64_t best_d = UINT64_MAX;
            for (int k = 0; k < num_entries; ++k) {
                const int dr = r - pal[k][0];
                const int dg = g - pal[k][1];
                const int db = b - pal[k][2];
                const uint64_t d = static_cast<uint64_t>(dr * dr + dg * dg + db * db);
                if (d < best_d) {
                    best_d = d;
                    best_k = static_cast<uint32_t>(k);
                }
            }
            indices |= (best_k << (i * 2));
            err += best_d;
        }
        out_indices = indices;
        out_err = err;
        return {c0, c1};
    };

    uint16_t best_c0 = pack_rgb565(
        block_rgba[max_i * 4 + 0], block_rgba[max_i * 4 + 1], block_rgba[max_i * 4 + 2]);
    uint16_t best_c1 = pack_rgb565(
        block_rgba[min_i * 4 + 0], block_rgba[min_i * 4 + 1], block_rgba[min_i * 4 + 2]);
    uint32_t best_idx = 0;
    uint64_t best_err = UINT64_MAX;
    std::tie(best_c0, best_c1) = evaluate_and_pack(best_c0, best_c1, best_idx, best_err);

    // Also try bounding-box corners and keep better result
    {
        uint32_t bb_idx = 0;
        uint64_t bb_err = UINT64_MAX;
        auto [c0, c1] = evaluate_and_pack(
            pack_rgb565(max_rgb[0], max_rgb[1], max_rgb[2]),
            pack_rgb565(min_rgb[0], min_rgb[1], min_rgb[2]),
            bb_idx, bb_err);
        if (bb_err < best_err) {
            best_c0 = c0;
            best_c1 = c1;
            best_idx = bb_idx;
            best_err = bb_err;
        }
    }

    // 1-step least-squares endpoint optimization (2x2 linear system on weights w0, w1)
    if (best_c0 > best_c1) {
        static constexpr float kW0[4] = {1.0f, 0.0f, 2.0f / 3.0f, 1.0f / 3.0f};
        static constexpr float kW1[4] = {0.0f, 1.0f, 1.0f / 3.0f, 2.0f / 3.0f};
        float a00 = 0.0f, a01 = 0.0f, a11 = 0.0f;
        float b0[3] = {0.0f, 0.0f, 0.0f};
        float b1[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 16; ++i) {
            const uint32_t k = (best_idx >> (i * 2)) & 3u;
            const float w0 = kW0[k];
            const float w1 = kW1[k];
            a00 += w0 * w0;
            a01 += w0 * w1;
            a11 += w1 * w1;
            for (int c = 0; c < 3; ++c) {
                b0[c] += w0 * pts[i][c];
                b1[c] += w1 * pts[i][c];
            }
        }
        const float det = a00 * a11 - a01 * a01;
        if (std::abs(det) > 1e-4f) {
            const float inv_det = 1.0f / det;
            uint8_t opt0[3]{};
            uint8_t opt1[3]{};
            for (int c = 0; c < 3; ++c) {
                const float v0 = (a11 * b0[c] - a01 * b1[c]) * inv_det;
                const float v1 = (a00 * b1[c] - a01 * b0[c]) * inv_det;
                opt0[c] = static_cast<uint8_t>(std::clamp(std::lround(v0), 0L, 255L));
                opt1[c] = static_cast<uint8_t>(std::clamp(std::lround(v1), 0L, 255L));
            }
            uint32_t ls_idx = 0;
            uint64_t ls_err = UINT64_MAX;
            auto [c0, c1] = evaluate_and_pack(
                pack_rgb565(opt0[0], opt0[1], opt0[2]),
                pack_rgb565(opt1[0], opt1[1], opt1[2]),
                ls_idx, ls_err);
            if (ls_err < best_err) {
                best_c0 = c0;
                best_c1 = c1;
                best_idx = ls_idx;
            }
        }
    }

    write_le16(out + 0, best_c0);
    write_le16(out + 2, best_c1);
    write_le32(out + 4, best_idx);
}

// Encodes 16 single-channel 8-bit values into an 8-byte BC4 block (used by BC3 alpha & BC5 R/G).
void encode_bc4_block(const uint8_t values[16], uint8_t out[8]) noexcept {
    uint8_t min_all = 255;
    uint8_t max_all = 0;
    uint8_t min_mid = 255;
    uint8_t max_mid = 0;
    bool has_mid = false;

    for (int i = 0; i < 16; ++i) {
        const uint8_t v = values[i];
        min_all = std::min(min_all, v);
        max_all = std::max(max_all, v);
        if (v > 0 && v < 255) {
            min_mid = std::min(min_mid, v);
            max_mid = std::max(max_mid, v);
            has_mid = true;
        }
    }

    auto eval_mode = [&](uint8_t a0, uint8_t a1, uint64_t& out_bits, uint64_t& out_err) {
        uint8_t pal[8]{};
        pal[0] = a0;
        pal[1] = a1;
        if (a0 > a1) {
            for (uint32_t k = 1u; k <= 6u; ++k) {
                pal[1u + k] = static_cast<uint8_t>(
                    ((7u - k) * static_cast<uint32_t>(a0) + k * static_cast<uint32_t>(a1) + 3u) / 7u);
            }
        } else {
            for (uint32_t k = 1u; k <= 4u; ++k) {
                pal[1u + k] = static_cast<uint8_t>(
                    ((5u - k) * static_cast<uint32_t>(a0) + k * static_cast<uint32_t>(a1) + 2u) / 5u);
            }
            pal[6] = 0;
            pal[7] = 255;
        }

        uint64_t bits = 0;
        uint64_t err = 0;
        for (int i = 0; i < 16; ++i) {
            const int v = values[i];
            uint32_t best_k = 0;
            uint32_t best_d = UINT32_MAX;
            for (uint32_t k = 0; k < 8u; ++k) {
                const int d = v - pal[k];
                const uint32_t sq = static_cast<uint32_t>(d * d);
                if (sq < best_d) {
                    best_d = sq;
                    best_k = k;
                }
            }
            bits |= (static_cast<uint64_t>(best_k) << (i * 3));
            err += best_d;
        }
        out_bits = bits;
        out_err = err;
    };

    uint8_t best_a0 = max_all;
    uint8_t best_a1 = min_all;
    uint64_t best_bits = 0;
    uint64_t best_err = UINT64_MAX;
    eval_mode(best_a0, best_a1, best_bits, best_err);

    // Try 6-step + explicit 0/255 mode when extreme endpoints exist alongside interior values
    if (has_mid && (min_all == 0 || max_all == 255)) {
        uint64_t alt_bits = 0;
        uint64_t alt_err = UINT64_MAX;
        eval_mode(min_mid, max_mid, alt_bits, alt_err);
        if (alt_err < best_err) {
            best_a0 = min_mid;
            best_a1 = max_mid;
            best_bits = alt_bits;
        }
    }

    out[0] = best_a0;
    out[1] = best_a1;
    for (int b = 0; b < 6; ++b) {
        out[2 + b] = static_cast<uint8_t>((best_bits >> (b * 8)) & 0xFFu);
    }
}

void decode_bc1_block(const uint8_t in[8], uint8_t out_rgba[16 * 4]) noexcept {
    const uint16_t c0 = read_le16(in + 0);
    const uint16_t c1 = read_le16(in + 2);
    const uint32_t bits = read_le32(in + 4);

    uint8_t pal[4][4]{};
    unpack_rgb565(c0, pal[0][0], pal[0][1], pal[0][2]);
    pal[0][3] = 255;
    unpack_rgb565(c1, pal[1][0], pal[1][1], pal[1][2]);
    pal[1][3] = 255;

    if (c0 > c1) {
        for (int k = 0; k < 3; ++k) {
            pal[2][k] = static_cast<uint8_t>((2u * pal[0][k] + pal[1][k] + 1u) / 3u);
            pal[3][k] = static_cast<uint8_t>((pal[0][k] + 2u * pal[1][k] + 1u) / 3u);
        }
        pal[2][3] = 255;
        pal[3][3] = 255;
    } else {
        for (int k = 0; k < 3; ++k) {
            pal[2][k] = static_cast<uint8_t>((static_cast<uint32_t>(pal[0][k]) + pal[1][k]) / 2u);
            pal[3][k] = 0;
        }
        pal[2][3] = 255;
        pal[3][3] = 0;
    }

    for (int i = 0; i < 16; ++i) {
        const uint32_t idx = (bits >> (i * 2)) & 3u;
        out_rgba[i * 4 + 0] = pal[idx][0];
        out_rgba[i * 4 + 1] = pal[idx][1];
        out_rgba[i * 4 + 2] = pal[idx][2];
        out_rgba[i * 4 + 3] = pal[idx][3];
    }
}

void decode_bc4_block(const uint8_t in[8], uint8_t out_vals[16]) noexcept {
    const uint8_t a0 = in[0];
    const uint8_t a1 = in[1];
    uint8_t pal[8]{};
    pal[0] = a0;
    pal[1] = a1;
    if (a0 > a1) {
        for (uint32_t k = 1u; k <= 6u; ++k) {
            pal[1u + k] = static_cast<uint8_t>(
                ((7u - k) * static_cast<uint32_t>(a0) + k * static_cast<uint32_t>(a1) + 3u) / 7u);
        }
    } else {
        for (uint32_t k = 1u; k <= 4u; ++k) {
            pal[1u + k] = static_cast<uint8_t>(
                ((5u - k) * static_cast<uint32_t>(a0) + k * static_cast<uint32_t>(a1) + 2u) / 5u);
        }
        pal[6] = 0;
        pal[7] = 255;
    }

    uint64_t bits = 0;
    for (int b = 0; b < 6; ++b) {
        bits |= static_cast<uint64_t>(in[2 + b]) << (b * 8);
    }
    for (int i = 0; i < 16; ++i) {
        out_vals[i] = pal[(bits >> (i * 3)) & 7u];
    }
}

void extract_4x4_block(std::span<const uint8_t> rgba8,
                       uint32_t width,
                       uint32_t height,
                       uint32_t bx,
                       uint32_t by,
                       uint8_t out[16 * 4]) noexcept {
    for (uint32_t ly = 0; ly < 4; ++ly) {
        const uint32_t sy = std::min(by * 4u + ly, height - 1u);
        for (uint32_t lx = 0; lx < 4; ++lx) {
            const uint32_t sx = std::min(bx * 4u + lx, width - 1u);
            const size_t src_off = (static_cast<size_t>(sy) * width + sx) * 4u;
            const size_t dst_off = (static_cast<size_t>(ly) * 4u + lx) * 4u;
            out[dst_off + 0] = rgba8[src_off + 0];
            out[dst_off + 1] = rgba8[src_off + 1];
            out[dst_off + 2] = rgba8[src_off + 2];
            out[dst_off + 3] = rgba8[src_off + 3];
        }
    }
}

TextureData downsample_rgba8_box(const TextureData& src,
                                 uint32_t dst_w,
                                 uint32_t dst_h,
                                 bool is_normal_map) {
    TextureData dst{};
    dst.width = dst_w;
    dst.height = dst_h;
    dst.mip_levels = 1u;
    dst.srgb = src.srgb;
    dst.format = TextureFormat::RGBA8;
    dst.rgba8.resize(static_cast<size_t>(dst_w) * dst_h * 4u);

    const auto& lut = srgb_lut().to_lin;
    const bool use_srgb = src.srgb && !is_normal_map;

    for (uint32_t y = 0; y < dst_h; ++y) {
        const uint32_t y0 = (y * src.height) / dst_h;
        const uint32_t y1 = std::max(y0 + 1u, ((y + 1u) * src.height) / dst_h);
        for (uint32_t x = 0; x < dst_w; ++x) {
            const uint32_t x0 = (x * src.width) / dst_w;
            const uint32_t x1 = std::max(x0 + 1u, ((x + 1u) * src.width) / dst_w);

            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t count = 0;
            for (uint32_t sy = y0; sy < y1; ++sy) {
                for (uint32_t sx = x0; sx < x1; ++sx) {
                    const size_t i = (static_cast<size_t>(sy) * src.width + sx) * 4u;
                    if (is_normal_map) {
                        sum[0] += (static_cast<float>(src.rgba8[i + 0]) / 255.0f) * 2.0f - 1.0f;
                        sum[1] += (static_cast<float>(src.rgba8[i + 1]) / 255.0f) * 2.0f - 1.0f;
                        sum[2] += (static_cast<float>(src.rgba8[i + 2]) / 255.0f) * 2.0f - 1.0f;
                        sum[3] += static_cast<float>(src.rgba8[i + 3]) / 255.0f;
                    } else if (use_srgb) {
                        sum[0] += lut[src.rgba8[i + 0]];
                        sum[1] += lut[src.rgba8[i + 1]];
                        sum[2] += lut[src.rgba8[i + 2]];
                        sum[3] += static_cast<float>(src.rgba8[i + 3]) / 255.0f;
                    } else {
                        sum[0] += static_cast<float>(src.rgba8[i + 0]) / 255.0f;
                        sum[1] += static_cast<float>(src.rgba8[i + 1]) / 255.0f;
                        sum[2] += static_cast<float>(src.rgba8[i + 2]) / 255.0f;
                        sum[3] += static_cast<float>(src.rgba8[i + 3]) / 255.0f;
                    }
                    ++count;
                }
            }

            const float inv = (count > 0) ? (1.0f / static_cast<float>(count)) : 1.0f;
            const size_t o = (static_cast<size_t>(y) * dst_w + x) * 4u;
            if (is_normal_map) {
                float nx = sum[0] * inv;
                float ny = sum[1] * inv;
                float nz = sum[2] * inv;
                const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (len > 1e-6f) {
                    nx /= len;
                    ny /= len;
                    nz /= len;
                } else {
                    nx = 0.0f;
                    ny = 0.0f;
                    nz = 1.0f;
                }
                dst.rgba8[o + 0] = float_to_u8(nx * 0.5f + 0.5f);
                dst.rgba8[o + 1] = float_to_u8(ny * 0.5f + 0.5f);
                dst.rgba8[o + 2] = float_to_u8(nz * 0.5f + 0.5f);
                dst.rgba8[o + 3] = float_to_u8(sum[3] * inv);
            } else if (use_srgb) {
                dst.rgba8[o + 0] = linear_to_srgb_u8(sum[0] * inv);
                dst.rgba8[o + 1] = linear_to_srgb_u8(sum[1] * inv);
                dst.rgba8[o + 2] = linear_to_srgb_u8(sum[2] * inv);
                dst.rgba8[o + 3] = float_to_u8(sum[3] * inv);
            } else {
                dst.rgba8[o + 0] = float_to_u8(sum[0] * inv);
                dst.rgba8[o + 1] = float_to_u8(sum[1] * inv);
                dst.rgba8[o + 2] = float_to_u8(sum[2] * inv);
                dst.rgba8[o + 3] = float_to_u8(sum[3] * inv);
            }
        }
    }
    return dst;
}

} // namespace

size_t compute_mip_byte_size(uint32_t width, uint32_t height, TextureFormat fmt) noexcept {
    if (width == 0 || height == 0) {
        return 0;
    }
    switch (fmt) {
        case TextureFormat::RGBA8:
            return static_cast<size_t>(width) * height * 4u;
        case TextureFormat::BC1: {
            const size_t bx = (static_cast<size_t>(width) + 3u) / 4u;
            const size_t by = (static_cast<size_t>(height) + 3u) / 4u;
            return bx * by * 8u;
        }
        case TextureFormat::BC3:
        case TextureFormat::BC5: {
            const size_t bx = (static_cast<size_t>(width) + 3u) / 4u;
            const size_t by = (static_cast<size_t>(height) + 3u) / 4u;
            return bx * by * 16u;
        }
    }
    return 0;
}

size_t compute_mipchain_byte_size(uint32_t width,
                                  uint32_t height,
                                  uint32_t mip_levels,
                                  TextureFormat fmt) noexcept {
    if (width == 0 || height == 0 || mip_levels == 0) {
        return 0;
    }
    size_t total = 0;
    uint32_t mw = width;
    uint32_t mh = height;
    for (uint32_t m = 0; m < mip_levels; ++m) {
        total += compute_mip_byte_size(mw, mh, fmt);
        mw = std::max(1u, mw / 2u);
        mh = std::max(1u, mh / 2u);
    }
    return total;
}

TextureFormat compression_to_texture_format(TextureCompression comp) noexcept {
    switch (comp) {
        case TextureCompression::BC1:  return TextureFormat::BC1;
        case TextureCompression::BC3:  return TextureFormat::BC3;
        case TextureCompression::BC5:  return TextureFormat::BC5;
        case TextureCompression::None:
        default:                       return TextureFormat::RGBA8;
    }
}

TextureCompression texture_format_to_compression(TextureFormat fmt) noexcept {
    switch (fmt) {
        case TextureFormat::BC1:   return TextureCompression::BC1;
        case TextureFormat::BC3:   return TextureCompression::BC3;
        case TextureFormat::BC5:   return TextureCompression::BC5;
        case TextureFormat::RGBA8:
        default:                   return TextureCompression::None;
    }
}

Result<TextureData> preprocess_texture(const TextureData& src,
                                       const TextureImportSettings& settings) {
    TextureData base{};
    if (src.is_block_compressed()) {
        auto dec = decompress_texture_to_rgba8(src, settings.is_normal_map);
        if (!dec) {
            return std::unexpected(dec.error());
        }
        base = std::move(*dec);
    } else {
        if (src.width == 0 || src.height == 0 ||
            src.rgba8.size() != static_cast<size_t>(src.width) * src.height * 4u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid RGBA8 source texture for preprocess_texture"));
        }
        base = src;
        base.compressed_data.clear();
        base.mips.clear();
        base.format = TextureFormat::RGBA8;
    }

    base.srgb = (settings.compression == TextureCompression::BC5 || settings.is_normal_map)
        ? false
        : settings.srgb;

    if (settings.flip_y && base.height > 1u) {
        const size_t row_bytes = static_cast<size_t>(base.width) * 4u;
        std::vector<uint8_t> tmp_row(row_bytes);
        for (uint32_t y = 0; y < base.height / 2u; ++y) {
            uint8_t* top = base.rgba8.data() + static_cast<size_t>(y) * row_bytes;
            uint8_t* bot = base.rgba8.data() + static_cast<size_t>(base.height - 1u - y) * row_bytes;
            std::memcpy(tmp_row.data(), top, row_bytes);
            std::memcpy(top, bot, row_bytes);
            std::memcpy(bot, tmp_row.data(), row_bytes);
        }
    }

    if (settings.max_size > 0u && (base.width > settings.max_size || base.height > settings.max_size)) {
        const double scale = static_cast<double>(settings.max_size) /
                             static_cast<double>(std::max(base.width, base.height));
        const uint32_t nw = std::max(1u, static_cast<uint32_t>(std::lround(base.width * scale)));
        const uint32_t nh = std::max(1u, static_cast<uint32_t>(std::lround(base.height * scale)));
        base = downsample_rgba8_box(base, nw, nh, settings.is_normal_map);
    }

    base.mip_levels = settings.generate_mipmaps
        ? compute_mip_levels(base.width, base.height)
        : 1u;
    return base;
}

Result<std::vector<TextureData>> generate_mipchain_rgba8(const TextureData& base,
                                                         bool is_normal_map) {
    if (base.width == 0 || base.height == 0 ||
        base.rgba8.size() != static_cast<size_t>(base.width) * base.height * 4u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Invalid base texture for mipchain generation"));
    }

    const uint32_t levels = compute_mip_levels(base.width, base.height);
    std::vector<TextureData> chain;
    chain.reserve(levels);

    TextureData m0{};
    m0.width = base.width;
    m0.height = base.height;
    m0.mip_levels = 1u;
    m0.srgb = base.srgb;
    m0.format = TextureFormat::RGBA8;
    m0.rgba8 = base.rgba8;
    chain.push_back(std::move(m0));

    while (chain.back().width > 1u || chain.back().height > 1u) {
        const TextureData& prev = chain.back();
        const uint32_t nw = std::max(1u, prev.width / 2u);
        const uint32_t nh = std::max(1u, prev.height / 2u);
        chain.push_back(downsample_rgba8_box(prev, nw, nh, is_normal_map));
    }

    return chain;
}

std::vector<uint8_t> encode_bc1_mip(std::span<const uint8_t> rgba8,
                                    uint32_t width,
                                    uint32_t height) {
    if (width == 0 || height == 0 || rgba8.size() < static_cast<size_t>(width) * height * 4u) {
        return {};
    }
    const uint32_t bx_count = (width + 3u) / 4u;
    const uint32_t by_count = (height + 3u) / 4u;
    std::vector<uint8_t> out(static_cast<size_t>(bx_count) * by_count * 8u);
    uint8_t blk[16 * 4]{};

    for (uint32_t by = 0; by < by_count; ++by) {
        for (uint32_t bx = 0; bx < bx_count; ++bx) {
            extract_4x4_block(rgba8, width, height, bx, by, blk);
            const size_t dst = (static_cast<size_t>(by) * bx_count + bx) * 8u;
            encode_bc1_block_opaque(blk, out.data() + dst);
        }
    }
    return out;
}

std::vector<uint8_t> encode_bc3_mip(std::span<const uint8_t> rgba8,
                                    uint32_t width,
                                    uint32_t height) {
    if (width == 0 || height == 0 || rgba8.size() < static_cast<size_t>(width) * height * 4u) {
        return {};
    }
    const uint32_t bx_count = (width + 3u) / 4u;
    const uint32_t by_count = (height + 3u) / 4u;
    std::vector<uint8_t> out(static_cast<size_t>(bx_count) * by_count * 16u);
    uint8_t blk[16 * 4]{};
    uint8_t alpha[16]{};

    for (uint32_t by = 0; by < by_count; ++by) {
        for (uint32_t bx = 0; bx < bx_count; ++bx) {
            extract_4x4_block(rgba8, width, height, bx, by, blk);
            for (int i = 0; i < 16; ++i) {
                alpha[i] = blk[i * 4 + 3];
            }
            const size_t dst = (static_cast<size_t>(by) * bx_count + bx) * 16u;
            encode_bc4_block(alpha, out.data() + dst);
            encode_bc1_block_opaque(blk, out.data() + dst + 8u);
        }
    }
    return out;
}

std::vector<uint8_t> encode_bc5_mip(std::span<const uint8_t> rgba8,
                                    uint32_t width,
                                    uint32_t height) {
    if (width == 0 || height == 0 || rgba8.size() < static_cast<size_t>(width) * height * 4u) {
        return {};
    }
    const uint32_t bx_count = (width + 3u) / 4u;
    const uint32_t by_count = (height + 3u) / 4u;
    std::vector<uint8_t> out(static_cast<size_t>(bx_count) * by_count * 16u);
    uint8_t blk[16 * 4]{};
    uint8_t ch_r[16]{};
    uint8_t ch_g[16]{};

    for (uint32_t by = 0; by < by_count; ++by) {
        for (uint32_t bx = 0; bx < bx_count; ++bx) {
            extract_4x4_block(rgba8, width, height, bx, by, blk);
            for (int i = 0; i < 16; ++i) {
                ch_r[i] = blk[i * 4 + 0];
                ch_g[i] = blk[i * 4 + 1];
            }
            const size_t dst = (static_cast<size_t>(by) * bx_count + bx) * 16u;
            encode_bc4_block(ch_r, out.data() + dst);
            encode_bc4_block(ch_g, out.data() + dst + 8u);
        }
    }
    return out;
}

Result<std::vector<uint8_t>> decode_bc_mip(std::span<const uint8_t> bc_bytes,
                                           uint32_t width,
                                           uint32_t height,
                                           TextureFormat fmt,
                                           bool reconstruct_normal_z) {
    if (width == 0 || height == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid BC decode dimensions"));
    }
    const size_t expected = compute_mip_byte_size(width, height, fmt);
    if (bc_bytes.size() < expected) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated BC block payload"));
    }
    if (fmt == TextureFormat::RGBA8) {
        return std::vector<uint8_t>(bc_bytes.begin(), bc_bytes.begin() + static_cast<std::ptrdiff_t>(expected));
    }

    const uint32_t bx_count = (width + 3u) / 4u;
    const uint32_t by_count = (height + 3u) / 4u;
    std::vector<uint8_t> out(static_cast<size_t>(width) * height * 4u, 0);

    uint8_t blk_rgba[16 * 4]{};
    uint8_t ch0[16]{};
    uint8_t ch1[16]{};

    for (uint32_t by = 0; by < by_count; ++by) {
        for (uint32_t bx = 0; bx < bx_count; ++bx) {
            if (fmt == TextureFormat::BC1) {
                const size_t src = (static_cast<size_t>(by) * bx_count + bx) * 8u;
                decode_bc1_block(bc_bytes.data() + src, blk_rgba);
            } else if (fmt == TextureFormat::BC3) {
                const size_t src = (static_cast<size_t>(by) * bx_count + bx) * 16u;
                decode_bc4_block(bc_bytes.data() + src, ch0);
                decode_bc1_block(bc_bytes.data() + src + 8u, blk_rgba);
                for (int i = 0; i < 16; ++i) {
                    blk_rgba[i * 4 + 3] = ch0[i];
                }
            } else if (fmt == TextureFormat::BC5) {
                const size_t src = (static_cast<size_t>(by) * bx_count + bx) * 16u;
                decode_bc4_block(bc_bytes.data() + src, ch0);
                decode_bc4_block(bc_bytes.data() + src + 8u, ch1);
                for (int i = 0; i < 16; ++i) {
                    blk_rgba[i * 4 + 0] = ch0[i];
                    blk_rgba[i * 4 + 1] = ch1[i];
                    if (reconstruct_normal_z) {
                        const float nx = (static_cast<float>(ch0[i]) / 255.0f) * 2.0f - 1.0f;
                        const float ny = (static_cast<float>(ch1[i]) / 255.0f) * 2.0f - 1.0f;
                        const float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
                        blk_rgba[i * 4 + 2] = float_to_u8(nz * 0.5f + 0.5f);
                    } else {
                        blk_rgba[i * 4 + 2] = 0u;
                    }
                    blk_rgba[i * 4 + 3] = 255u;
                }
            }

            for (uint32_t ly = 0; ly < 4u; ++ly) {
                const uint32_t dy = by * 4u + ly;
                if (dy >= height) continue;
                for (uint32_t lx = 0; lx < 4u; ++lx) {
                    const uint32_t dx = bx * 4u + lx;
                    if (dx >= width) continue;
                    const size_t d_off = (static_cast<size_t>(dy) * width + dx) * 4u;
                    const size_t s_off = (static_cast<size_t>(ly) * 4u + lx) * 4u;
                    out[d_off + 0] = blk_rgba[s_off + 0];
                    out[d_off + 1] = blk_rgba[s_off + 1];
                    out[d_off + 2] = blk_rgba[s_off + 2];
                    out[d_off + 3] = blk_rgba[s_off + 3];
                }
            }
        }
    }

    return out;
}

Result<TextureData> compress_texture_mipchain(const TextureData& src,
                                              const TextureImportSettings& settings) {
    const TextureFormat target_fmt = compression_to_texture_format(settings.compression);
    // Already as asked for, like the textures of an imported model: compressing them again would only lose quality
    const uint32_t wanted_mips = settings.generate_mipmaps ? compute_mip_levels(src.width, src.height) : 1u;
    if (src.is_block_compressed() && src.format == target_fmt && !settings.flip_y &&
        (settings.max_size == 0u || std::max(src.width, src.height) <= settings.max_size) &&
        src.mip_levels == wanted_mips && src.mips.size() == wanted_mips &&
        src.compressed_data.size() == compute_mipchain_byte_size(src.width, src.height, wanted_mips, target_fmt)) {
        TextureData same = src;
        same.rgba8.clear();
        same.srgb = target_fmt != TextureFormat::BC5 && !settings.is_normal_map && settings.srgb;
        return same;
    }

    auto pre_res = preprocess_texture(src, settings);
    if (!pre_res) {
        return std::unexpected(pre_res.error());
    }
    TextureData base = std::move(*pre_res);

    if (target_fmt == TextureFormat::RGBA8) {
        return base;
    }

    std::vector<TextureData> mips_rgba;
    if (settings.generate_mipmaps) {
        auto chain_res = generate_mipchain_rgba8(
            base, settings.is_normal_map || target_fmt == TextureFormat::BC5);
        if (!chain_res) {
            return std::unexpected(chain_res.error());
        }
        mips_rgba = std::move(*chain_res);
    } else {
        mips_rgba.push_back(std::move(base));
    }

    TextureData out{};
    out.width = mips_rgba[0].width;
    out.height = mips_rgba[0].height;
    out.mip_levels = static_cast<uint32_t>(mips_rgba.size());
    out.srgb = (target_fmt == TextureFormat::BC5) ? false : mips_rgba[0].srgb;
    out.format = target_fmt;

    const size_t total_bytes = compute_mipchain_byte_size(out.width, out.height, out.mip_levels, target_fmt);
    out.compressed_data.reserve(total_bytes);
    out.mips.reserve(mips_rgba.size());

    for (const TextureData& mip : mips_rgba) {
        std::vector<uint8_t> encoded;
        if (target_fmt == TextureFormat::BC1) {
            encoded = encode_bc1_mip(mip.rgba8, mip.width, mip.height);
        } else if (target_fmt == TextureFormat::BC3) {
            encoded = encode_bc3_mip(mip.rgba8, mip.width, mip.height);
        } else if (target_fmt == TextureFormat::BC5) {
            encoded = encode_bc5_mip(mip.rgba8, mip.width, mip.height);
        }

        const uint32_t off = static_cast<uint32_t>(out.compressed_data.size());
        const uint32_t sz = static_cast<uint32_t>(encoded.size());
        out.mips.push_back(MipSlice{mip.width, mip.height, off, sz});
        out.compressed_data.insert(out.compressed_data.end(), encoded.begin(), encoded.end());
    }

    return out;
}

Result<TextureData> decompress_texture_to_rgba8(const TextureData& src,
                                                bool reconstruct_normal_z) {
    if (!src.is_block_compressed()) {
        return src;
    }
    if (src.width == 0 || src.height == 0 || src.compressed_data.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Empty block-compressed texture for decompression"));
    }

    TextureData out{};
    out.width = src.width;
    out.height = src.height;
    out.mip_levels = std::max(1u, src.mip_levels);
    out.srgb = (src.format == TextureFormat::BC5) ? false : src.srgb;
    out.format = TextureFormat::RGBA8;

    std::vector<MipSlice> src_mips = src.mips;
    if (src_mips.empty()) {
        uint32_t mw = src.width;
        uint32_t mh = src.height;
        uint32_t off = 0;
        for (uint32_t m = 0; m < out.mip_levels; ++m) {
            const uint32_t sz = static_cast<uint32_t>(compute_mip_byte_size(mw, mh, src.format));
            src_mips.push_back(MipSlice{mw, mh, off, sz});
            off += sz;
            mw = std::max(1u, mw / 2u);
            mh = std::max(1u, mh / 2u);
        }
    }

    out.mips.reserve(src_mips.size());
    for (size_t i = 0; i < src_mips.size(); ++i) {
        const MipSlice& ms = src_mips[i];
        if (static_cast<size_t>(ms.data_offset) + ms.data_size > src.compressed_data.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Mip slice out of bounds in compressed texture"));
        }
        auto dec = decode_bc_mip(
            std::span<const uint8_t>(src.compressed_data.data() + ms.data_offset, ms.data_size),
            ms.width, ms.height, src.format, reconstruct_normal_z);
        if (!dec) {
            return std::unexpected(dec.error());
        }
        if (i == 0) {
            out.rgba8 = *dec;
        }
        const uint32_t off = static_cast<uint32_t>(out.compressed_data.size());
        const uint32_t sz = static_cast<uint32_t>(dec->size());
        out.mips.push_back(MipSlice{ms.width, ms.height, off, sz});
        out.compressed_data.insert(out.compressed_data.end(), dec->begin(), dec->end());
    }

    return out;
}

double compute_rgba8_psnr_db(std::span<const uint8_t> ref_rgba8,
                             std::span<const uint8_t> test_rgba8,
                             uint32_t channel_count) noexcept {
    if (ref_rgba8.empty() || ref_rgba8.size() != test_rgba8.size() || (ref_rgba8.size() % 4u) != 0u) {
        return 0.0;
    }
    const uint32_t ch = std::clamp(channel_count, 1u, 4u);
    const size_t pixels = ref_rgba8.size() / 4u;
    double mse_sum = 0.0;
    for (size_t p = 0; p < pixels; ++p) {
        for (uint32_t c = 0; c < ch; ++c) {
            const double d = static_cast<double>(ref_rgba8[p * 4u + c]) -
                             static_cast<double>(test_rgba8[p * 4u + c]);
            mse_sum += d * d;
        }
    }
    const double mse = mse_sum / static_cast<double>(pixels * ch);
    if (mse <= 1e-12) {
        return 100.0;
    }
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

} // namespace stratum::assets
