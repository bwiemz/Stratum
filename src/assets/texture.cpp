#include "stratum/assets/texture.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>

namespace stratum::assets {

namespace {

inline constexpr uint32_t kMaxTexDim = 16384u;
inline constexpr size_t kMaxUncompressedBytes = 256ULL * 1024ULL * 1024ULL;

[[nodiscard]] uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

[[nodiscard]] uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u));
}

[[nodiscard]] bool checked_rgba_size(uint32_t w, uint32_t h, size_t& out_bytes) noexcept {
    if (w == 0 || h == 0 || w > kMaxTexDim || h > kMaxTexDim) {
        return false;
    }
    uint64_t pixels = 0;
    if (!core::checked_mul(static_cast<uint64_t>(w), static_cast<uint64_t>(h), pixels)) {
        return false;
    }
    uint64_t total = 0;
    if (!core::checked_mul(pixels, uint64_t{4}, total)) {
        return false;
    }
    if (total > kMaxUncompressedBytes) {
        return false;
    }
    out_bytes = static_cast<size_t>(total);
    return true;
}

[[nodiscard]] uint32_t png_crc32(std::span<const uint8_t> data) noexcept {
    static const auto table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (uint32_t k = 0u; k < 8u; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (uint8_t b : data) {
        c = table[(c ^ b) & 0xFFu] ^ (c >> 8u);
    }
    return c ^ 0xFFFFFFFFu;
}

[[nodiscard]] uint32_t zlib_adler32(std::span<const uint8_t> data) noexcept {
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    for (uint8_t b : data) {
        s1 += b;
        if (s1 >= 65521u) s1 -= 65521u;
        s2 += s1;
        if (s2 >= 65521u) s2 -= 65521u;
    }
    return (s2 << 16u) | s1;
}

Result<std::vector<uint8_t>> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open texture file: " + path.string()));
    }
    const std::streampos end_pos = ifs.tellg();
    if (end_pos < 0) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to size texture file: " + path.string()));
    }
    const size_t size = static_cast<size_t>(end_pos);
    std::vector<uint8_t> data(size);
    ifs.seekg(0, std::ios::beg);
    if (size > 0 && !ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size))) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to read texture file: " + path.string()));
    }
    return data;
}

// --- Original RFC 1950/1951 DEFLATE Inflate Engine ---

struct BitReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t byte_pos = 0;
    uint32_t bit_buf = 0;
    uint32_t bit_cnt = 0;

    void fill(uint32_t needed) noexcept {
        while (bit_cnt < needed && byte_pos < size) {
            bit_buf |= static_cast<uint32_t>(data[byte_pos++]) << bit_cnt;
            bit_cnt += 8;
        }
    }

    [[nodiscard]] bool read_bits(uint32_t n, uint32_t& out) noexcept {
        if (n == 0) {
            out = 0;
            return true;
        }
        fill(n);
        if (bit_cnt < n) {
            return false;
        }
        out = bit_buf & ((1u << n) - 1u);
        bit_buf >>= n;
        bit_cnt -= n;
        return true;
    }

    void align_to_byte() noexcept {
        const uint32_t discard = bit_cnt & 7u;
        bit_buf >>= discard;
        bit_cnt -= discard;
    }

    [[nodiscard]] bool read_aligned_bytes(uint8_t* dst, size_t len) noexcept {
        align_to_byte();
        while (bit_cnt >= 8 && len > 0) {
            *dst++ = static_cast<uint8_t>(bit_buf & 0xFFu);
            bit_buf >>= 8;
            bit_cnt -= 8;
            --len;
        }
        if (byte_pos + len > size) {
            return false;
        }
        if (len > 0) {
            std::memcpy(dst, data + byte_pos, len);
            byte_pos += len;
        }
        return true;
    }
};

struct HuffmanTree {
    static constexpr uint32_t kMaxBits = 15;
    static constexpr uint32_t kMaxSyms = 320;
    std::array<uint16_t, kMaxBits + 1> counts{};
    std::array<uint16_t, kMaxSyms> symbols{};
    uint32_t max_len = 0;

    [[nodiscard]] bool build(std::span<const uint8_t> lengths) noexcept {
        counts.fill(0);
        max_len = 0;
        if (lengths.size() > kMaxSyms) {
            return false;
        }
        for (uint8_t len : lengths) {
            if (len > kMaxBits) {
                return false;
            }
            if (len > 0) {
                ++counts[len];
                if (len > max_len) {
                    max_len = len;
                }
            }
        }
        if (max_len == 0) {
            return true;
        }

        // Validate Kraft inequality (no over-subscribed code space)
        int32_t left = 1;
        for (uint32_t b = 1; b <= kMaxBits; ++b) {
            left <<= 1;
            left -= static_cast<int32_t>(counts[b]);
            if (left < 0) {
                return false;
            }
        }

        std::array<uint16_t, kMaxBits + 1> offsets{};
        for (uint32_t b = 1; b < kMaxBits; ++b) {
            offsets[b + 1] = static_cast<uint16_t>(offsets[b] + counts[b]);
        }
        for (uint32_t i = 0; i < lengths.size(); ++i) {
            const uint8_t len = lengths[i];
            if (len != 0) {
                symbols[offsets[len]++] = static_cast<uint16_t>(i);
            }
        }
        return true;
    }

    [[nodiscard]] bool decode(BitReader& br, uint32_t& out_sym) const noexcept {
        if (max_len == 0) {
            return false;
        }
        int32_t code = 0;
        int32_t first = 0;
        int32_t index = 0;
        for (uint32_t len = 1; len <= max_len; ++len) {
            uint32_t bit = 0;
            if (!br.read_bits(1, bit)) {
                return false;
            }
            code |= static_cast<int32_t>(bit);
            const int32_t count = static_cast<int32_t>(counts[len]);
            if (code - count < first) {
                out_sym = symbols[static_cast<size_t>(index + (code - first))];
                return true;
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        return false;
    }
};

Result<std::vector<uint8_t>> inflate_zlib(std::span<const uint8_t> zlib_bytes, size_t expected_hint) {
    if (zlib_bytes.size() < 6) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated zlib stream"));
    }
    const uint8_t cmf = zlib_bytes[0];
    const uint8_t flg = zlib_bytes[1];
    if ((cmf & 0x0Fu) != 8u || (cmf >> 4) > 7u) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Unsupported zlib compression method"));
    }
    if (((static_cast<uint32_t>(cmf) << 8) | flg) % 31u != 0u) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid zlib FCHECK header"));
    }
    if ((flg & 0x20u) != 0u) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "Preset zlib dictionary not supported"));
    }

    BitReader br{};
    br.data = zlib_bytes.data() + 2;
    br.size = zlib_bytes.size() - 2;

    std::vector<uint8_t> out;
    out.reserve(std::min(expected_hint, kMaxUncompressedBytes));

    static constexpr uint16_t kLenBase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
        35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr uint8_t kLenExtra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,
        3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr uint16_t kDistBase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
        257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr uint8_t kDistExtra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,
        7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static constexpr uint8_t kCodeLenOrder[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    uint32_t bfinal = 0;
    do {
        uint32_t btype = 0;
        if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated DEFLATE block header"));
        }

        if (btype == 0) {
            uint8_t hdr[4]{};
            if (!br.read_aligned_bytes(hdr, 4)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Truncated stored DEFLATE block"));
            }
            const uint16_t len = read_le16(hdr);
            const uint16_t nlen = read_le16(hdr + 2);
            if (static_cast<uint16_t>(len ^ 0xFFFFu) != nlen) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt stored DEFLATE block length"));
            }
            if (out.size() + len > kMaxUncompressedBytes) {
                return std::unexpected(make_error(ErrorCode::ParseError, "DEFLATE output exceeds size limit"));
            }
            const size_t old_sz = out.size();
            out.resize(old_sz + len);
            if (!br.read_aligned_bytes(out.data() + old_sz, len)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Truncated stored DEFLATE payload"));
            }
        } else if (btype == 1 || btype == 2) {
            HuffmanTree lit_tree{};
            HuffmanTree dist_tree{};

            if (btype == 1) {
                std::array<uint8_t, 288> lit_lens{};
                for (size_t i = 0; i <= 143; ++i) lit_lens[i] = 8;
                for (size_t i = 144; i <= 255; ++i) lit_lens[i] = 9;
                for (size_t i = 256; i <= 279; ++i) lit_lens[i] = 7;
                for (size_t i = 280; i <= 287; ++i) lit_lens[i] = 8;
                std::array<uint8_t, 32> dist_lens{};
                dist_lens.fill(5);
                if (!lit_tree.build(lit_lens) || !dist_tree.build(dist_lens)) {
                    return std::unexpected(make_error(ErrorCode::Internal, "Failed building fixed Huffman tables"));
                }
            } else {
                uint32_t hlit = 0, hdist = 0, hclen = 0;
                if (!br.read_bits(5, hlit) || !br.read_bits(5, hdist) || !br.read_bits(4, hclen)) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Truncated dynamic Huffman header"));
                }
                const uint32_t num_lit = hlit + 257u;
                const uint32_t num_dist = hdist + 1u;
                const uint32_t num_cl = hclen + 4u;
                if (num_lit > 286u || num_dist > 30u || num_cl > 19u) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid dynamic Huffman counts"));
                }

                std::array<uint8_t, 19> cl_lens{};
                for (uint32_t i = 0; i < num_cl; ++i) {
                    uint32_t v = 0;
                    if (!br.read_bits(3, v)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated code-length table"));
                    }
                    cl_lens[kCodeLenOrder[i]] = static_cast<uint8_t>(v);
                }

                HuffmanTree cl_tree{};
                if (!cl_tree.build(cl_lens)) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid code-length Huffman tree"));
                }

                std::array<uint8_t, 320> all_lens{};
                const uint32_t total_codes = num_lit + num_dist;
                uint32_t idx = 0;
                while (idx < total_codes) {
                    uint32_t sym = 0;
                    if (!cl_tree.decode(br, sym)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Bad code-length symbol"));
                    }
                    if (sym < 16u) {
                        all_lens[idx++] = static_cast<uint8_t>(sym);
                    } else {
                        uint32_t rep = 0;
                        uint8_t val = 0;
                        if (sym == 16u) {
                            if (idx == 0 || !br.read_bits(2, rep)) {
                                return std::unexpected(make_error(ErrorCode::ParseError, "Bad repeat symbol 16"));
                            }
                            rep += 3u;
                            val = all_lens[idx - 1u];
                        } else if (sym == 17u) {
                            if (!br.read_bits(3, rep)) {
                                return std::unexpected(make_error(ErrorCode::ParseError, "Bad repeat symbol 17"));
                            }
                            rep += 3u;
                        } else if (sym == 18u) {
                            if (!br.read_bits(7, rep)) {
                                return std::unexpected(make_error(ErrorCode::ParseError, "Bad repeat symbol 18"));
                            }
                            rep += 11u;
                        }
                        if (idx + rep > total_codes) {
                            return std::unexpected(make_error(ErrorCode::ParseError, "Huffman code lengths overflow"));
                        }
                        for (uint32_t r = 0; r < rep; ++r) {
                            all_lens[idx++] = val;
                        }
                    }
                }

                if (!lit_tree.build(std::span<const uint8_t>(all_lens.data(), num_lit)) ||
                    !dist_tree.build(std::span<const uint8_t>(all_lens.data() + num_lit, num_dist))) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid dynamic Huffman tree"));
                }
            }

            while (true) {
                uint32_t sym = 0;
                if (!lit_tree.decode(br, sym)) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Truncated DEFLATE literal/length"));
                }
                if (sym < 256u) {
                    if (out.size() >= kMaxUncompressedBytes) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "DEFLATE output exceeds size limit"));
                    }
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256u) {
                    break;
                } else {
                    const uint32_t len_idx = sym - 257u;
                    if (len_idx >= 29u) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid DEFLATE length code"));
                    }
                    uint32_t extra = 0;
                    if (!br.read_bits(kLenExtra[len_idx], extra)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated DEFLATE length extra bits"));
                    }
                    const uint32_t match_len = kLenBase[len_idx] + extra;

                    uint32_t dist_sym = 0;
                    if (!dist_tree.decode(br, dist_sym) || dist_sym >= 30u) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid DEFLATE distance code"));
                    }
                    uint32_t dist_extra = 0;
                    if (!br.read_bits(kDistExtra[dist_sym], dist_extra)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated DEFLATE distance extra bits"));
                    }
                    const uint32_t dist = kDistBase[dist_sym] + dist_extra;
                    if (dist == 0 || dist > out.size()) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "DEFLATE back-reference out of bounds"));
                    }
                    if (out.size() + match_len > kMaxUncompressedBytes) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "DEFLATE output exceeds size limit"));
                    }
                    for (uint32_t k = 0; k < match_len; ++k) {
                        out.push_back(out[out.size() - dist]);
                    }
                }
            }
        } else {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid DEFLATE BTYPE=3"));
        }
    } while (bfinal == 0);

    uint8_t adler_bytes[4] = {};
    if (!br.read_aligned_bytes(adler_bytes, 4)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated zlib Adler-32 trailer"));
    }
    const uint32_t expected_adler = read_be32(adler_bytes);
    const uint32_t actual_adler = zlib_adler32(out);
    if (actual_adler != expected_adler) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Zlib Adler-32 checksum mismatch"));
    }

    return out;
}

uint8_t paeth_predictor(uint8_t a, uint8_t b, uint8_t c) noexcept {
    const int32_t ia = a;
    const int32_t ib = b;
    const int32_t ic = c;
    const int32_t p = ia + ib - ic;
    const int32_t pa = std::abs(p - ia);
    const int32_t pb = std::abs(p - ib);
    const int32_t pc = std::abs(p - ic);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

Status unfilter_scanlines(std::span<const uint8_t> raw,
                          uint32_t w,
                          uint32_t h,
                          uint32_t bpp_bits,
                          std::vector<uint8_t>& out_unfiltered) {
    if (w == 0 || h == 0) {
        return {};
    }
    const uint64_t row_bits = static_cast<uint64_t>(w) * bpp_bits;
    const size_t stride = static_cast<size_t>((row_bits + 7ULL) / 8ULL);
    const size_t filter_bpp = std::max<size_t>(1, (bpp_bits + 7u) / 8u);
    const size_t expected = static_cast<size_t>(h) * (stride + 1);
    if (raw.size() < expected) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated PNG scanline data"));
    }

    out_unfiltered.assign(static_cast<size_t>(h) * stride, 0);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* src = raw.data() + static_cast<size_t>(y) * (stride + 1);
        const uint8_t ftype = src[0];
        const uint8_t* payload = src + 1;
        uint8_t* dst = out_unfiltered.data() + static_cast<size_t>(y) * stride;
        const uint8_t* prev = (y > 0) ? (out_unfiltered.data() + static_cast<size_t>(y - 1) * stride) : nullptr;

        for (size_t x = 0; x < stride; ++x) {
            const uint8_t a = (x >= filter_bpp) ? dst[x - filter_bpp] : 0;
            const uint8_t b = prev ? prev[x] : 0;
            const uint8_t c = (prev && x >= filter_bpp) ? prev[x - filter_bpp] : 0;
            const uint8_t r = payload[x];
            switch (ftype) {
                case 0: dst[x] = r; break;
                case 1: dst[x] = static_cast<uint8_t>(r + a); break;
                case 2: dst[x] = static_cast<uint8_t>(r + b); break;
                case 3: dst[x] = static_cast<uint8_t>(r + ((static_cast<uint32_t>(a) + b) >> 1)); break;
                case 4: dst[x] = static_cast<uint8_t>(r + paeth_predictor(a, b, c)); break;
                default:
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid PNG scanline filter type"));
            }
        }
    }
    return {};
}

uint8_t extract_sample_8bit(const uint8_t* row, uint32_t x, uint32_t bit_depth, uint32_t comp_idx, uint32_t comps) noexcept {
    const uint32_t sample_idx = x * comps + comp_idx;
    if (bit_depth == 8) {
        return row[sample_idx];
    }
    if (bit_depth == 16) {
        return row[sample_idx * 2];
    }
    const uint32_t per_byte = 8u / bit_depth;
    const uint32_t byte_i = sample_idx / per_byte;
    const uint32_t shift = (per_byte - 1u - (sample_idx % per_byte)) * bit_depth;
    const uint32_t mask = (1u << bit_depth) - 1u;
    const uint32_t v = (row[byte_i] >> shift) & mask;
    return static_cast<uint8_t>((v * 255u) / mask);
}

uint8_t extract_raw_index(const uint8_t* row, uint32_t x, uint32_t bit_depth) noexcept {
    if (bit_depth == 8) return row[x];
    const uint32_t per_byte = 8u / bit_depth;
    const uint32_t byte_i = x / per_byte;
    const uint32_t shift = (per_byte - 1u - (x % per_byte)) * bit_depth;
    const uint32_t mask = (1u << bit_depth) - 1u;
    return static_cast<uint8_t>((row[byte_i] >> shift) & mask);
}

void write_png_pixel(uint32_t x, uint32_t y, uint32_t width,
                     const uint8_t* row, uint32_t src_x,
                     uint8_t bit_depth, uint8_t color_type,
                     std::span<const uint8_t> plte,
                     std::span<const uint8_t> trns,
                     std::vector<uint8_t>& rgba) noexcept {
    const size_t out_off = (static_cast<size_t>(y) * width + x) * 4;
    uint8_t r = 0, g = 0, b = 0, a = 255;

    if (color_type == 0) {
        const uint8_t gray = extract_sample_8bit(row, src_x, bit_depth, 0, 1);
        r = g = b = gray;
        if (trns.size() >= 2) {
            const uint16_t key = static_cast<uint16_t>(
                (static_cast<uint32_t>(trns[0]) << 8u) | static_cast<uint32_t>(trns[1]));
            const uint32_t raw_v = (bit_depth == 16)
                ? ((static_cast<uint32_t>(row[src_x * 2]) << 8) | row[src_x * 2 + 1])
                : extract_raw_index(row, src_x, bit_depth);
            if (raw_v == key) a = 0;
        }
    } else if (color_type == 2) {
        r = extract_sample_8bit(row, src_x, bit_depth, 0, 3);
        g = extract_sample_8bit(row, src_x, bit_depth, 1, 3);
        b = extract_sample_8bit(row, src_x, bit_depth, 2, 3);
        if (trns.size() >= 6) {
            const uint16_t kr = static_cast<uint16_t>(
                (static_cast<uint32_t>(trns[0]) << 8u) | static_cast<uint32_t>(trns[1]));
            const uint16_t kg = static_cast<uint16_t>(
                (static_cast<uint32_t>(trns[2]) << 8u) | static_cast<uint32_t>(trns[3]));
            const uint16_t kb = static_cast<uint16_t>(
                (static_cast<uint32_t>(trns[4]) << 8u) | static_cast<uint32_t>(trns[5]));
            uint32_t rr = r, gg = g, bb = b;
            if (bit_depth == 16) {
                rr = (static_cast<uint32_t>(row[src_x * 6 + 0]) << 8) | row[src_x * 6 + 1];
                gg = (static_cast<uint32_t>(row[src_x * 6 + 2]) << 8) | row[src_x * 6 + 3];
                bb = (static_cast<uint32_t>(row[src_x * 6 + 4]) << 8) | row[src_x * 6 + 5];
            }
            if (rr == kr && gg == kg && bb == kb) a = 0;
        }
    } else if (color_type == 3) {
        const uint8_t idx = extract_raw_index(row, src_x, bit_depth);
        if (static_cast<size_t>(idx) * 3u + 2u < plte.size()) {
            const size_t base = static_cast<size_t>(idx) * 3u;
            r = plte[base + 0u];
            g = plte[base + 1u];
            b = plte[base + 2u];
        }
        if (idx < trns.size()) {
            a = trns[idx];
        }
    } else if (color_type == 4) {
        r = g = b = extract_sample_8bit(row, src_x, bit_depth, 0, 2);
        a = extract_sample_8bit(row, src_x, bit_depth, 1, 2);
    } else if (color_type == 6) {
        r = extract_sample_8bit(row, src_x, bit_depth, 0, 4);
        g = extract_sample_8bit(row, src_x, bit_depth, 1, 4);
        b = extract_sample_8bit(row, src_x, bit_depth, 2, 4);
        a = extract_sample_8bit(row, src_x, bit_depth, 3, 4);
    }

    rgba[out_off + 0] = r;
    rgba[out_off + 1] = g;
    rgba[out_off + 2] = b;
    rgba[out_off + 3] = a;
}

} // namespace

uint32_t compute_mip_levels(uint32_t width, uint32_t height) noexcept {
    const uint32_t m = std::max(width, height);
    if (m <= 1u) return 1u;
    return 1u + (static_cast<uint32_t>(std::bit_width(m)) - 1u);
}

bool is_supported_procedural_texture_uri(std::string_view uri) noexcept {
    return uri == "tex://white" ||
           uri == "tex://black" ||
           uri == "tex://flat_normal" ||
           uri == "tex://default_orm" ||
           uri == "tex://checker" ||
           uri == "tex://grid_orm" ||
           uri == "tex://brick_normal";
}

Result<TextureData> generate_procedural_texture(std::string_view uri) {
    TextureData tex{};
    if (uri == "tex://white") {
        tex.width = 1;
        tex.height = 1;
        tex.mip_levels = 1;
        tex.srgb = true;
        tex.rgba8 = {255, 255, 255, 255};
        return tex;
    }
    if (uri == "tex://black") {
        tex.width = 1;
        tex.height = 1;
        tex.mip_levels = 1;
        tex.srgb = true;
        tex.rgba8 = {0, 0, 0, 255};
        return tex;
    }
    if (uri == "tex://flat_normal") {
        tex.width = 1;
        tex.height = 1;
        tex.mip_levels = 1;
        tex.srgb = false;
        tex.rgba8 = {128, 128, 255, 255};
        return tex;
    }
    if (uri == "tex://default_orm") {
        tex.width = 1;
        tex.height = 1;
        tex.mip_levels = 1;
        tex.srgb = false;
        tex.rgba8 = {255, 255, 0, 255};
        return tex;
    }
    if (uri == "tex://checker") {
        constexpr uint32_t S = 64;
        tex.width = S;
        tex.height = S;
        tex.mip_levels = compute_mip_levels(S, S);
        tex.srgb = true;
        tex.rgba8.resize(S * S * 4);
        for (uint32_t y = 0; y < S; ++y) {
            for (uint32_t x = 0; x < S; ++x) {
                const bool light = (((x / 8) + (y / 8)) & 1u) == 0u;
                const size_t i = (static_cast<size_t>(y) * S + x) * 4;
                if (light) {
                    tex.rgba8[i + 0] = 235;
                    tex.rgba8[i + 1] = 215;
                    tex.rgba8[i + 2] = 185;
                } else {
                    tex.rgba8[i + 0] = 45;
                    tex.rgba8[i + 1] = 75;
                    tex.rgba8[i + 2] = 140;
                }
                tex.rgba8[i + 3] = 255;
            }
        }
        return tex;
    }
    if (uri == "tex://grid_orm") {
        constexpr uint32_t S = 64;
        tex.width = S;
        tex.height = S;
        tex.mip_levels = compute_mip_levels(S, S);
        tex.srgb = false;
        tex.rgba8.resize(S * S * 4);
        for (uint32_t y = 0; y < S; ++y) {
            for (uint32_t x = 0; x < S; ++x) {
                const bool border = (x % 16) < 2 || (y % 16) < 2;
                const bool metal_tile = (((x / 16) + (y / 16)) & 1u) == 0u;
                const size_t i = (static_cast<size_t>(y) * S + x) * 4;
                tex.rgba8[i + 0] = border ? 140 : 255; // AO (R)
                tex.rgba8[i + 1] = border ? 220 : (metal_tile ? 48 : 185); // Roughness (G)
                tex.rgba8[i + 2] = border ? 0 : (metal_tile ? 235 : 20); // Metallic (B)
                tex.rgba8[i + 3] = 255;
            }
        }
        return tex;
    }
    if (uri == "tex://brick_normal") {
        constexpr uint32_t S = 64;
        tex.width = S;
        tex.height = S;
        tex.mip_levels = compute_mip_levels(S, S);
        tex.srgb = false;
        tex.rgba8.resize(S * S * 4);
        for (uint32_t y = 0; y < S; ++y) {
            const uint32_t row = y / 16;
            const uint32_t ly = y % 16;
            const uint32_t x_shift = (row & 1u) ? 16u : 0u;
            for (uint32_t x = 0; x < S; ++x) {
                const uint32_t lx = (x + x_shift) % 32;
                float nx = 0.0f;
                float ny = 0.0f;
                const float nz = 1.0f;
                if (lx < 3) nx = -0.55f;
                else if (lx >= 29) nx = 0.55f;
                if (ly < 2) ny = -0.55f;
                else if (ly >= 14) ny = 0.55f;
                const float inv = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
                const size_t i = (static_cast<size_t>(y) * S + x) * 4;
                tex.rgba8[i + 0] = static_cast<uint8_t>(std::clamp((nx * inv * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                tex.rgba8[i + 1] = static_cast<uint8_t>(std::clamp((ny * inv * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                tex.rgba8[i + 2] = static_cast<uint8_t>(std::clamp((nz * inv * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                tex.rgba8[i + 3] = 255;
            }
        }
        return tex;
    }

    return std::unexpected(make_error(ErrorCode::Unsupported,
                                      "Unknown procedural texture URI: " + std::string(uri)));
}

Status save_sttex(const std::filesystem::path& path, const TextureData& tex) {
    if (tex.width == 0 || tex.height == 0 || tex.width > kMaxTexDim || tex.height > kMaxTexDim) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid TextureData dimensions for save_sttex"));
    }

    auto calc_mip_bytes = [](uint32_t w, uint32_t h, TextureFormat fmt) noexcept -> size_t {
        if (fmt == TextureFormat::RGBA8) {
            return static_cast<size_t>(w) * h * 4u;
        }
        const size_t bx = (static_cast<size_t>(w) + 3u) / 4u;
        const size_t by = (static_cast<size_t>(h) + 3u) / 4u;
        return bx * by * (fmt == TextureFormat::BC1 ? 8u : 16u);
    };

    const bool write_v2 = tex.is_block_compressed() || !tex.compressed_data.empty();
    const uint32_t max_mips = compute_mip_levels(tex.width, tex.height);
    const uint32_t mips = std::clamp(std::max(1u, tex.mip_levels), 1u, max_mips);

    StTexHeader hdr{};
    hdr.magic = kStTexMagic;
    hdr.width = tex.width;
    hdr.height = tex.height;
    hdr.mip_levels = mips;

    const uint8_t* payload_ptr = nullptr;
    size_t payload_bytes = 0;

    if (!write_v2) {
        size_t expected_bytes = 0;
        if (!checked_rgba_size(tex.width, tex.height, expected_bytes) || tex.rgba8.size() != expected_bytes) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid RGBA8 TextureData for save_sttex"));
        }
        hdr.version = kStTexVersion;
        hdr.flags = tex.srgb ? 1u : 0u;
        payload_ptr = tex.rgba8.data();
        payload_bytes = tex.rgba8.size();
    } else {
        size_t expected_chain = 0;
        uint32_t mw = tex.width;
        uint32_t mh = tex.height;
        for (uint32_t m = 0; m < mips; ++m) {
            expected_chain += calc_mip_bytes(mw, mh, tex.format);
            mw = std::max(1u, mw / 2u);
            mh = std::max(1u, mh / 2u);
        }
        if (tex.compressed_data.size() != expected_chain || expected_chain == 0 ||
            expected_chain > kMaxUncompressedBytes) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                              "Invalid mipchain payload size for save_sttex v2"));
        }
        const bool eff_srgb = (tex.format == TextureFormat::BC5) ? false : tex.srgb;
        hdr.version = kStTexVersionV2;
        hdr.flags = (eff_srgb ? 1u : 0u) |
                    ((static_cast<uint32_t>(tex.format) & 0x7u) << 1) |
                    0x10u; // bit 4: full mipchain payload
        payload_ptr = tex.compressed_data.data();
        payload_bytes = tex.compressed_data.size();
    }

    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating parent dir for sttex: " + ec.message()));
        }
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to open sttex for writing: " + path.string()));
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(payload_ptr), static_cast<std::streamsize>(payload_bytes));
    if (!ofs.good()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed writing sttex: " + path.string()));
    }
    return {};
}

Result<TextureData> parse_sttex(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(StTexHeader)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "sttex file truncated"));
    }
    StTexHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    if (hdr.magic != kStTexMagic) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sttex magic"));
    }
    if (hdr.width == 0 || hdr.height == 0 || hdr.width > kMaxTexDim || hdr.height > kMaxTexDim) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sttex dimensions"));
    }

    if (hdr.version == kStTexVersion) {
        size_t expected = 0;
        if (!checked_rgba_size(hdr.width, hdr.height, expected)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sttex dimensions"));
        }
        if (bytes.size() != sizeof(StTexHeader) + expected) {
            return std::unexpected(make_error(ErrorCode::ParseError, "sttex payload size mismatch"));
        }

        TextureData tex{};
        tex.width = hdr.width;
        tex.height = hdr.height;
        tex.mip_levels = std::max(1u, hdr.mip_levels);
        tex.srgb = (hdr.flags & 1u) != 0u;
        tex.format = TextureFormat::RGBA8;
        tex.rgba8.resize(expected);
        std::memcpy(tex.rgba8.data(), bytes.data() + sizeof(StTexHeader), expected);
        return tex;
    }

    if (hdr.version == kStTexVersionV2) {
        const uint32_t fmt_raw = (hdr.flags >> 1) & 0x7u;
        if (fmt_raw > static_cast<uint32_t>(TextureFormat::BC5)) {
            return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported sttex v2 texture format"));
        }
        const TextureFormat fmt = static_cast<TextureFormat>(fmt_raw);
        const bool has_mipchain = (hdr.flags & 0x10u) != 0u;
        const uint32_t max_mips = compute_mip_levels(hdr.width, hdr.height);
        if (hdr.mip_levels == 0 || hdr.mip_levels > max_mips) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid sttex v2 mip_levels"));
        }

        auto calc_mip_bytes = [](uint32_t w, uint32_t h, TextureFormat f) noexcept -> size_t {
            if (f == TextureFormat::RGBA8) {
                return static_cast<size_t>(w) * h * 4u;
            }
            const size_t bx = (static_cast<size_t>(w) + 3u) / 4u;
            const size_t by = (static_cast<size_t>(h) + 3u) / 4u;
            return bx * by * (f == TextureFormat::BC1 ? 8u : 16u);
        };

        const uint32_t stored_mips = has_mipchain ? hdr.mip_levels : 1u;
        std::vector<MipSlice> slices;
        slices.reserve(stored_mips);
        size_t expected = 0;
        uint32_t mw = hdr.width;
        uint32_t mh = hdr.height;
        for (uint32_t m = 0; m < stored_mips; ++m) {
            const size_t sz = calc_mip_bytes(mw, mh, fmt);
            if (expected + sz > kMaxUncompressedBytes) {
                return std::unexpected(make_error(ErrorCode::ParseError, "sttex v2 payload exceeds size limit"));
            }
            slices.push_back(MipSlice{mw, mh, static_cast<uint32_t>(expected), static_cast<uint32_t>(sz)});
            expected += sz;
            mw = std::max(1u, mw / 2u);
            mh = std::max(1u, mh / 2u);
        }

        if (bytes.size() != sizeof(StTexHeader) + expected) {
            return std::unexpected(make_error(ErrorCode::ParseError, "sttex v2 payload size mismatch"));
        }

        TextureData tex{};
        tex.width = hdr.width;
        tex.height = hdr.height;
        tex.mip_levels = hdr.mip_levels;
        tex.srgb = (fmt == TextureFormat::BC5) ? false : ((hdr.flags & 1u) != 0u);
        tex.format = fmt;
        if (fmt == TextureFormat::RGBA8 && !has_mipchain) {
            tex.rgba8.resize(expected);
            std::memcpy(tex.rgba8.data(), bytes.data() + sizeof(StTexHeader), expected);
        } else {
            tex.compressed_data.resize(expected);
            std::memcpy(tex.compressed_data.data(), bytes.data() + sizeof(StTexHeader), expected);
            tex.mips = std::move(slices);
            if (fmt == TextureFormat::RGBA8 && !tex.mips.empty()) {
                tex.rgba8.assign(tex.compressed_data.begin(),
                                 tex.compressed_data.begin() + static_cast<std::ptrdiff_t>(tex.mips[0].data_size));
            }
        }
        return tex;
    }

    return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported sttex version"));
}

Result<TextureData> load_sttex(const std::filesystem::path& path) {
    auto bytes = read_file_bytes(path);
    if (!bytes) return std::unexpected(bytes.error());
    return parse_sttex(*bytes);
}

Result<TextureData> parse_tga(std::span<const uint8_t> bytes, bool srgb) {
    if (bytes.size() < 18) {
        return std::unexpected(make_error(ErrorCode::ParseError, "TGA header truncated"));
    }
    const uint8_t id_len = bytes[0];
    const uint8_t color_map_type = bytes[1];
    const uint8_t image_type = bytes[2];
    const uint16_t cmap_len = read_le16(bytes.data() + 5);
    const uint8_t cmap_depth = bytes[7];
    const uint16_t width = read_le16(bytes.data() + 12);
    const uint16_t height = read_le16(bytes.data() + 14);
    const uint8_t bpp = bytes[16];
    const uint8_t descriptor = bytes[17];

    size_t rgba_bytes = 0;
    if (!checked_rgba_size(width, height, rgba_bytes)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid TGA dimensions"));
    }
    if (color_map_type != 0 || (image_type != 2 && image_type != 3 && image_type != 10 && image_type != 11)) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported TGA image type"));
    }
    if (bpp != 8 && bpp != 24 && bpp != 32) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported TGA bit depth"));
    }

    const size_t cmap_bytes = (color_map_type == 1)
        ? (static_cast<size_t>(cmap_len) * ((cmap_depth + 7u) / 8u))
        : 0;
    const size_t data_off = 18ULL + id_len + cmap_bytes;
    if (data_off > bytes.size()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "TGA pixel offset out of bounds"));
    }

    const size_t px_bytes = bpp / 8u;
    const size_t pixel_count = static_cast<size_t>(width) * height;
    const bool rle = (image_type == 10 || image_type == 11);
    const bool top_origin = (descriptor & 0x20u) != 0u;

    TextureData tex{};
    tex.width = width;
    tex.height = height;
    tex.mip_levels = compute_mip_levels(width, height);
    tex.srgb = srgb;
    tex.rgba8.resize(rgba_bytes);

    auto write_px = [&](size_t seq_idx, const uint8_t* p) noexcept {
        const uint32_t x = static_cast<uint32_t>(seq_idx % width);
        const uint32_t raw_y = static_cast<uint32_t>(seq_idx / width);
        const uint32_t y = top_origin ? raw_y : (height - 1u - raw_y);
        const size_t dst = (static_cast<size_t>(y) * width + x) * 4;
        if (bpp == 8) {
            tex.rgba8[dst + 0] = p[0];
            tex.rgba8[dst + 1] = p[0];
            tex.rgba8[dst + 2] = p[0];
            tex.rgba8[dst + 3] = 255;
        } else if (bpp == 24) {
            tex.rgba8[dst + 0] = p[2];
            tex.rgba8[dst + 1] = p[1];
            tex.rgba8[dst + 2] = p[0];
            tex.rgba8[dst + 3] = 255;
        } else {
            tex.rgba8[dst + 0] = p[2];
            tex.rgba8[dst + 1] = p[1];
            tex.rgba8[dst + 2] = p[0];
            tex.rgba8[dst + 3] = p[3];
        }
    };

    size_t pos = data_off;
    if (!rle) {
        if (pos + pixel_count * px_bytes > bytes.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated uncompressed TGA data"));
        }
        for (size_t i = 0; i < pixel_count; ++i) {
            write_px(i, bytes.data() + pos + i * px_bytes);
        }
    } else {
        size_t i = 0;
        while (i < pixel_count) {
            if (pos >= bytes.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Truncated RLE TGA packet"));
            }
            const uint8_t pkt = bytes[pos++];
            const size_t run = static_cast<size_t>(pkt & 0x7Fu) + 1u;
            if (i + run > pixel_count) {
                return std::unexpected(make_error(ErrorCode::ParseError, "TGA RLE run overflows image"));
            }
            if ((pkt & 0x80u) != 0u) {
                if (pos + px_bytes > bytes.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Truncated RLE TGA pixel"));
                }
                for (size_t r = 0; r < run; ++r) {
                    write_px(i++, bytes.data() + pos);
                }
                pos += px_bytes;
            } else {
                if (pos + run * px_bytes > bytes.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Truncated raw TGA packet"));
                }
                for (size_t r = 0; r < run; ++r) {
                    write_px(i++, bytes.data() + pos);
                    pos += px_bytes;
                }
            }
        }
    }

    return tex;
}

Result<TextureData> load_tga(const std::filesystem::path& path, bool srgb) {
    auto bytes = read_file_bytes(path);
    if (!bytes) return std::unexpected(bytes.error());
    return parse_tga(*bytes, srgb);
}

Result<TextureData> parse_ppm(std::span<const uint8_t> bytes, bool srgb) {
    size_t pos = 0;
    auto next_token = [&]() -> Result<std::string> {
        while (pos < bytes.size()) {
            const char c = static_cast<char>(bytes[pos]);
            if (c == '#') {
                while (pos < bytes.size() && bytes[pos] != '\n') ++pos;
            } else if (std::isspace(static_cast<unsigned char>(c))) {
                ++pos;
            } else {
                break;
            }
        }
        if (pos >= bytes.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated PPM header"));
        }
        std::string tok;
        while (pos < bytes.size() && !std::isspace(bytes[pos]) && bytes[pos] != '#') {
            tok.push_back(static_cast<char>(bytes[pos++]));
        }
        return tok;
    };

    auto magic = next_token();
    if (!magic) return std::unexpected(magic.error());
    if (*magic != "P6" && *magic != "P3") {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid PPM magic (expected P3 or P6)"));
    }
    auto w_tok = next_token();
    auto h_tok = next_token();
    auto max_tok = next_token();
    if (!w_tok || !h_tok || !max_tok) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Incomplete PPM header"));
    }

    auto parse_strict_uint32 = [](std::string_view sv, uint32_t& out) noexcept -> bool {
        if (sv.empty()) {
            return false;
        }
        for (char ch : sv) {
            const unsigned char c = static_cast<unsigned char>(ch);
            if (c < '0' || c > '9') {
                return false;
            }
        }
        uint32_t val = 0;
        const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val, 10);
        if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
            return false;
        }
        out = val;
        return true;
    };

    uint32_t w = 0, h = 0, max_v = 0;
    if (!parse_strict_uint32(*w_tok, w) ||
        !parse_strict_uint32(*h_tok, h) ||
        !parse_strict_uint32(*max_tok, max_v)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid PPM header integer"));
    }
    if (max_v == 0 || max_v > 65535u) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid PPM maxval"));
    }

    size_t rgba_bytes = 0;
    if (!checked_rgba_size(w, h, rgba_bytes)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid PPM dimensions"));
    }

    TextureData tex{};
    tex.width = w;
    tex.height = h;
    tex.mip_levels = compute_mip_levels(w, h);
    tex.srgb = srgb;
    tex.rgba8.resize(rgba_bytes);

    const size_t px_count = static_cast<size_t>(w) * h;
    if (*magic == "P6") {
        if (pos >= bytes.size() || !std::isspace(static_cast<unsigned char>(bytes[pos]))) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Missing whitespace after PPM maxval"));
        }
        ++pos;
        const size_t bytes_per_sample = (max_v > 255u) ? 2u : 1u;
        const size_t needed = px_count * 3u * bytes_per_sample;
        if (needed > bytes.size() - pos) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated P6 PPM pixels"));
        }
        if (bytes_per_sample == 1u) {
            for (size_t i = 0; i < px_count; ++i) {
                tex.rgba8[i * 4 + 0] = static_cast<uint8_t>((bytes[pos + i * 3 + 0] * 255u) / max_v);
                tex.rgba8[i * 4 + 1] = static_cast<uint8_t>((bytes[pos + i * 3 + 1] * 255u) / max_v);
                tex.rgba8[i * 4 + 2] = static_cast<uint8_t>((bytes[pos + i * 3 + 2] * 255u) / max_v);
                tex.rgba8[i * 4 + 3] = 255;
            }
        } else {
            for (size_t i = 0; i < px_count; ++i) {
                for (size_t c = 0; c < 3; ++c) {
                    const size_t off = pos + (i * 3 + c) * 2;
                    const uint32_t s = (static_cast<uint32_t>(bytes[off]) << 8) | bytes[off + 1];
                    tex.rgba8[i * 4 + c] = static_cast<uint8_t>((std::min(s, max_v) * 255u) / max_v);
                }
                tex.rgba8[i * 4 + 3] = 255;
            }
        }
    } else {
        for (size_t i = 0; i < px_count; ++i) {
            for (size_t c = 0; c < 3u; ++c) {
                auto vt = next_token();
                if (!vt) return std::unexpected(vt.error());
                uint32_t v = 0;
                if (!parse_strict_uint32(*vt, v) || v > max_v) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid or out-of-range P3 PPM sample"));
                }
                tex.rgba8[i * 4u + c] = static_cast<uint8_t>((v * 255u) / max_v);
            }
            tex.rgba8[i * 4u + 3u] = 255;
        }
    }

    return tex;
}

Result<TextureData> load_ppm(const std::filesystem::path& path, bool srgb) {
    auto bytes = read_file_bytes(path);
    if (!bytes) return std::unexpected(bytes.error());
    return parse_ppm(*bytes, srgb);
}

Result<TextureData> parse_png(std::span<const uint8_t> bytes, bool srgb) {
    static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (bytes.size() < 8 + 25 || std::memcmp(bytes.data(), kSig, 8) != 0) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid PNG signature"));
    }

    size_t pos = 8;
    bool seen_ihdr = false;
    bool seen_iend = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint8_t bit_depth = 0;
    uint8_t color_type = 0;
    uint8_t interlace = 0;

    std::vector<uint8_t> plte;
    std::vector<uint8_t> trns;
    std::vector<uint8_t> idat;

    while (pos + 12 <= bytes.size()) {
        const uint32_t len = read_be32(bytes.data() + pos);
        const uint8_t* type = bytes.data() + pos + 4;
        pos += 8;
        if (static_cast<uint64_t>(len) + 4ULL > bytes.size() - pos) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated PNG chunk"));
        }
        const std::span<const uint8_t> payload(bytes.data() + pos, len);
        const uint32_t expected_crc = read_be32(bytes.data() + pos + len);
        const uint32_t actual_crc = png_crc32(std::span<const uint8_t>(type, 4u + static_cast<size_t>(len)));
        if (actual_crc != expected_crc) {
            return std::unexpected(make_error(ErrorCode::ParseError, "PNG chunk CRC32 mismatch"));
        }
        pos += static_cast<size_t>(len) + 4u;

        const bool is_ihdr = (std::memcmp(type, "IHDR", 4) == 0);
        if (!seen_ihdr && !is_ihdr) {
            return std::unexpected(make_error(ErrorCode::ParseError, "PNG chunk appeared before IHDR"));
        }

        if (is_ihdr) {
            if (seen_ihdr || payload.size() != 13) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid PNG IHDR chunk"));
            }
            seen_ihdr = true;
            width = read_be32(payload.data());
            height = read_be32(payload.data() + 4);
            bit_depth = payload[8];
            color_type = payload[9];
            const uint8_t compression = payload[10];
            const uint8_t filter = payload[11];
            interlace = payload[12];
            if (compression != 0 || filter != 0 || interlace > 1) {
                return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported PNG IHDR encoding"));
            }
            size_t dummy = 0;
            if (!checked_rgba_size(width, height, dummy)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid PNG dimensions"));
            }
            bool valid_fmt = false;
            switch (color_type) {
                case 0: valid_fmt = (bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8 || bit_depth == 16); break;
                case 2: valid_fmt = (bit_depth == 8 || bit_depth == 16); break;
                case 3: valid_fmt = (bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8); break;
                case 4: valid_fmt = (bit_depth == 8 || bit_depth == 16); break;
                case 6: valid_fmt = (bit_depth == 8 || bit_depth == 16); break;
                default: break;
            }
            if (!valid_fmt) {
                return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported PNG color_type/bit_depth"));
            }
        } else if (std::memcmp(type, "PLTE", 4) == 0) {
            if (!seen_ihdr || len == 0 || (len % 3u) != 0u || len > 768u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid PNG PLTE chunk"));
            }
            plte.assign(payload.begin(), payload.end());
        } else if (std::memcmp(type, "tRNS", 4) == 0) {
            if (!seen_ihdr || len > 256u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid PNG tRNS chunk"));
            }
            trns.assign(payload.begin(), payload.end());
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            if (!seen_ihdr) {
                return std::unexpected(make_error(ErrorCode::ParseError, "PNG IDAT before IHDR"));
            }
            if (idat.size() + payload.size() > kMaxUncompressedBytes) {
                return std::unexpected(make_error(ErrorCode::ParseError, "PNG IDAT exceeds size limit"));
            }
            idat.insert(idat.end(), payload.begin(), payload.end());
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            if (len != 0u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Non-empty PNG IEND chunk"));
            }
            seen_iend = true;
            break;
        }
    }

    if (!seen_ihdr || !seen_iend || idat.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Incomplete PNG chunk stream"));
    }
    if (color_type == 3 && plte.empty()) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Indexed PNG missing PLTE"));
    }

    uint32_t comps = 1;
    if (color_type == 2) comps = 3;
    else if (color_type == 4) comps = 2;
    else if (color_type == 6) comps = 4;
    const uint32_t bpp_bits = comps * bit_depth;

    const size_t approx_row = (static_cast<size_t>(width) * bpp_bits + 7u) / 8u + 1u;
    auto raw_res = inflate_zlib(idat, approx_row * height);
    if (!raw_res) {
        return std::unexpected(raw_res.error());
    }
    const std::vector<uint8_t>& raw = *raw_res;

    size_t rgba_bytes = 0;
    if (!checked_rgba_size(width, height, rgba_bytes)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "PNG output size overflow"));
    }

    TextureData tex{};
    tex.width = width;
    tex.height = height;
    tex.mip_levels = compute_mip_levels(width, height);
    tex.srgb = srgb;
    tex.rgba8.resize(rgba_bytes, 0);

    if (interlace == 0) {
        std::vector<uint8_t> unfilt;
        if (auto st = unfilter_scanlines(raw, width, height, bpp_bits, unfilt); !st) {
            return std::unexpected(st.error());
        }
        const size_t stride = (static_cast<size_t>(width) * bpp_bits + 7u) / 8u;
        for (uint32_t y = 0; y < height; ++y) {
            const uint8_t* row = unfilt.data() + static_cast<size_t>(y) * stride;
            for (uint32_t x = 0; x < width; ++x) {
                write_png_pixel(x, y, width, row, x, bit_depth, color_type, plte, trns, tex.rgba8);
            }
        }
    } else {
        // Adam7 7-pass interlacing
        static constexpr uint32_t kXStart[7] = {0, 4, 0, 2, 0, 1, 0};
        static constexpr uint32_t kYStart[7] = {0, 0, 4, 0, 2, 0, 1};
        static constexpr uint32_t kXStep[7]  = {8, 8, 4, 4, 2, 2, 1};
        static constexpr uint32_t kYStep[7]  = {8, 8, 8, 4, 4, 2, 2};

        size_t raw_off = 0;
        for (int p = 0; p < 7; ++p) {
            if (width <= kXStart[p] || height <= kYStart[p]) {
                continue;
            }
            const uint32_t pw = (width - kXStart[p] + kXStep[p] - 1u) / kXStep[p];
            const uint32_t ph = (height - kYStart[p] + kYStep[p] - 1u) / kYStep[p];
            const size_t p_stride = (static_cast<size_t>(pw) * bpp_bits + 7u) / 8u;
            const size_t p_bytes = static_cast<size_t>(ph) * (p_stride + 1u);
            if (raw_off + p_bytes > raw.size()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Truncated Adam7 PNG pass"));
            }
            std::vector<uint8_t> unfilt;
            if (auto st = unfilter_scanlines(std::span<const uint8_t>(raw.data() + raw_off, p_bytes),
                                             pw, ph, bpp_bits, unfilt); !st) {
                return std::unexpected(st.error());
            }
            raw_off += p_bytes;
            for (uint32_t py = 0; py < ph; ++py) {
                const uint8_t* row = unfilt.data() + static_cast<size_t>(py) * p_stride;
                const uint32_t dst_y = kYStart[p] + py * kYStep[p];
                for (uint32_t px = 0; px < pw; ++px) {
                    const uint32_t dst_x = kXStart[p] + px * kXStep[p];
                    write_png_pixel(dst_x, dst_y, width, row, px, bit_depth, color_type, plte, trns, tex.rgba8);
                }
            }
        }
    }

    return tex;
}

Result<TextureData> load_png(const std::filesystem::path& path, bool srgb) {
    auto bytes = read_file_bytes(path);
    if (!bytes) return std::unexpected(bytes.error());
    return parse_png(*bytes, srgb);
}

namespace {

void append_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

struct DeflateBitWriter {
    std::vector<uint8_t>& out;
    uint32_t buf = 0u;
    uint32_t bits = 0u;

    void write_lsb(uint32_t val, uint32_t n) {
        buf |= (val << bits);
        bits += n;
        while (bits >= 8u) {
            out.push_back(static_cast<uint8_t>(buf & 0xFFu));
            buf >>= 8u;
            bits -= 8u;
        }
    }

    void write_msb(uint32_t code, uint32_t n) {
        uint32_t rev = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            rev = (rev << 1u) | ((code >> i) & 1u);
        }
        write_lsb(rev, n);
    }

    void flush_zero() {
        if (bits > 0u) {
            out.push_back(static_cast<uint8_t>(buf & 0xFFu));
            buf = 0u;
            bits = 0u;
        }
    }
};

void emit_fixed_litlen(DeflateBitWriter& bw, uint32_t sym) {
    if (sym <= 143u) {
        bw.write_msb(0x30u + sym, 8u);
    } else if (sym <= 255u) {
        bw.write_msb(0x190u + (sym - 144u), 9u);
    } else if (sym <= 279u) {
        bw.write_msb(sym - 256u, 7u);
    } else {
        bw.write_msb(0xC0u + (sym - 280u), 8u);
    }
}

void emit_fixed_match(DeflateBitWriter& bw, uint32_t length, uint32_t dist) {
    static constexpr std::array<uint16_t, 29> kLenBase = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr std::array<uint8_t, 29> kLenExtra = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr std::array<uint16_t, 30> kDistBase = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static constexpr std::array<uint8_t, 30> kDistExtra = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };

    uint32_t lcode = 28u;
    if (length < 258u) {
        for (uint32_t i = 0u; i < 28u; ++i) {
            if (length < kLenBase[i + 1u]) {
                lcode = i;
                break;
            }
        }
    }
    emit_fixed_litlen(bw, 257u + lcode);
    if (kLenExtra[lcode] > 0u) {
        bw.write_lsb(length - kLenBase[lcode], kLenExtra[lcode]);
    }

    uint32_t dcode = 29u;
    for (uint32_t i = 0u; i < 29u; ++i) {
        if (dist < kDistBase[i + 1u]) {
            dcode = i;
            break;
        }
    }
    bw.write_msb(dcode, 5u);
    if (kDistExtra[dcode] > 0u) {
        bw.write_lsb(dist - kDistBase[dcode], kDistExtra[dcode]);
    }
}

std::vector<uint8_t> zlib_compress_fixed_lz77(std::span<const uint8_t> raw) {
    std::vector<uint8_t> out;
    out.reserve(raw.size() / 2u + 64u);
    // RFC 1950 zlib header: CMF=0x78 (DEFLATE 32K), FLG=0x01 (fastest, checksum valid)
    out.push_back(0x78u);
    out.push_back(0x01u);

    DeflateBitWriter bw{out, 0u, 0u};
    // BFINAL=1, BTYPE=01 (fixed Huffman) -> 3 bits LSB-first: 1, 1, 0 = 0b011
    bw.write_lsb(0b011u, 3u);

    constexpr size_t kHashBits = 13u;
    constexpr size_t kHashSize = 1u << kHashBits;
    constexpr size_t kChainMask = 32767u;
    std::vector<int32_t> head(kHashSize, -1);
    std::vector<int32_t> prev(32768u, -1);

    auto hash3 = [&](size_t pos) noexcept -> size_t {
        const uint32_t v = (static_cast<uint32_t>(raw[pos]) << 16u) |
                           (static_cast<uint32_t>(raw[pos + 1u]) << 8u) |
                           static_cast<uint32_t>(raw[pos + 2u]);
        return ((v * 2654435761u) >> (32u - kHashBits)) & (kHashSize - 1u);
    };

    auto insert_pos = [&](size_t pos) noexcept {
        if (pos + 2u < raw.size()) {
            const size_t h = hash3(pos);
            prev[pos & kChainMask] = head[h];
            head[h] = static_cast<int32_t>(pos);
        }
    };

    size_t i = 0u;
    const size_t n = raw.size();
    while (i < n) {
        uint32_t best_len = 0u;
        uint32_t best_dist = 0u;
        if (i + 2u < n) {
            const size_t h = hash3(i);
            int32_t cand = head[h];
            const size_t max_len = std::min<size_t>(258u, n - i);
            uint32_t steps = 0u;
            while (cand >= 0 && steps < 24u) {
                const size_t cpos = static_cast<size_t>(cand);
                if (i <= cpos || (i - cpos) > 32768u) {
                    break;
                }
                if (raw[cpos] == raw[i] && raw[cpos + 1u] == raw[i + 1u] && raw[cpos + 2u] == raw[i + 2u]) {
                    size_t len = 3u;
                    while (len < max_len && raw[cpos + len] == raw[i + len]) {
                        ++len;
                    }
                    if (len > best_len) {
                        best_len = static_cast<uint32_t>(len);
                        best_dist = static_cast<uint32_t>(i - cpos);
                        if (best_len >= 64u) {
                            break;
                        }
                    }
                }
                const int32_t next_cand = prev[cpos & kChainMask];
                if (next_cand >= cand) {
                    break;
                }
                cand = next_cand;
                ++steps;
            }
        }

        if (best_len >= 3u) {
            emit_fixed_match(bw, best_len, best_dist);
            for (uint32_t k = 0u; k < best_len; ++k) {
                insert_pos(i + k);
            }
            i += best_len;
        } else {
            insert_pos(i);
            emit_fixed_litlen(bw, raw[i]);
            ++i;
        }
    }

    // End-of-block symbol 256
    emit_fixed_litlen(bw, 256u);
    bw.flush_zero();

    append_be32(out, zlib_adler32(raw));
    return out;
}

void append_png_chunk(std::vector<uint8_t>& out,
                      const char type[4],
                      std::span<const uint8_t> payload) {
    append_be32(out, static_cast<uint32_t>(payload.size()));
    const size_t type_off = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    const uint32_t crc = png_crc32(std::span<const uint8_t>(out.data() + type_off, 4u + payload.size()));
    append_be32(out, crc);
}

Result<std::vector<uint8_t>> encode_png_impl(std::span<const uint8_t> pixels,
                                             uint32_t width,
                                             uint32_t height,
                                             uint32_t bpp,
                                             uint8_t color_type) {
    size_t rgba_cap_check = 0u;
    if (!checked_rgba_size(width, height, rgba_cap_check)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid PNG dimensions"));
    }
    const size_t stride = static_cast<size_t>(width) * static_cast<size_t>(bpp);
    const size_t expected = stride * static_cast<size_t>(height);
    if (pixels.size() != expected) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Pixel buffer size mismatch for PNG encode"));
    }

    // Adaptive PNG scanline filtering (None, Sub, Up, Average, Paeth)
    std::vector<uint8_t> filtered;
    filtered.reserve((stride + 1u) * static_cast<size_t>(height));
    std::vector<uint8_t> cand_rows[5];
    for (auto& r : cand_rows) r.resize(stride);

    for (uint32_t y = 0u; y < height; ++y) {
        const uint8_t* cur = pixels.data() + static_cast<size_t>(y) * stride;
        const uint8_t* prev_row = (y > 0u) ? (pixels.data() + static_cast<size_t>(y - 1u) * stride) : nullptr;

        uint64_t best_score = UINT64_MAX;
        uint8_t best_f = 0u;

        for (uint8_t f = 0u; f < 5u; ++f) {
            uint64_t score = 0ULL;
            auto& dst = cand_rows[f];
            for (size_t x = 0u; x < stride; ++x) {
                const int a = (x >= bpp) ? static_cast<int>(cur[x - bpp]) : 0;
                const int b = prev_row ? static_cast<int>(prev_row[x]) : 0;
                const int c = (prev_row && x >= bpp) ? static_cast<int>(prev_row[x - bpp]) : 0;
                int pred = 0;
                switch (f) {
                    case 0u: pred = 0; break;
                    case 1u: pred = a; break;
                    case 2u: pred = b; break;
                    case 3u: pred = (a + b) >> 1; break;
                    case 4u: {
                        const int p = a + b - c;
                        const int pa = std::abs(p - a);
                        const int pb = std::abs(p - b);
                        const int pc = std::abs(p - c);
                        pred = (pa <= pb && pa <= pc) ? a : ((pb <= pc) ? b : c);
                        break;
                    }
                    default: pred = 0; break;
                }
                const uint8_t diff = static_cast<uint8_t>((static_cast<int>(cur[x]) - pred) & 0xFF);
                dst[x] = diff;
                const int8_t sdiff = static_cast<int8_t>(diff);
                score += static_cast<uint64_t>(sdiff < 0 ? -static_cast<int>(sdiff) : static_cast<int>(sdiff));
            }
            if (score < best_score) {
                best_score = score;
                best_f = f;
            }
        }
        filtered.push_back(best_f);
        filtered.insert(filtered.end(), cand_rows[best_f].begin(), cand_rows[best_f].end());
    }

    const std::vector<uint8_t> compressed = zlib_compress_fixed_lz77(filtered);

    std::vector<uint8_t> png;
    png.reserve(compressed.size() + 64u);
    static constexpr uint8_t kSig[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    png.insert(png.end(), kSig, kSig + 8);

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13u);
    append_be32(ihdr, width);
    append_be32(ihdr, height);
    ihdr.push_back(8u);          // bit depth
    ihdr.push_back(color_type);  // 2=RGB, 6=RGBA
    ihdr.push_back(0u);          // compression=DEFLATE
    ihdr.push_back(0u);          // filter=adaptive
    ihdr.push_back(0u);          // interlace=none
    append_png_chunk(png, "IHDR", ihdr);
    append_png_chunk(png, "IDAT", compressed);
    append_png_chunk(png, "IEND", {});
    return png;
}

Status write_bytes_to_file(const std::filesystem::path& path, std::span<const uint8_t> bytes) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to open PNG output path: " + path.string()));
    }
    if (!bytes.empty()) {
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    if (!ofs.good()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed writing PNG file: " + path.string()));
    }
    return {};
}

} // namespace

Result<std::vector<uint8_t>> encode_png_rgb24(std::span<const uint8_t> rgb24,
                                              uint32_t width,
                                              uint32_t height) {
    return encode_png_impl(rgb24, width, height, 3u, 2u);
}

Result<std::vector<uint8_t>> encode_png_rgba8(std::span<const uint8_t> rgba8,
                                              uint32_t width,
                                              uint32_t height) {
    return encode_png_impl(rgba8, width, height, 4u, 6u);
}

Status save_png_rgb24(const std::filesystem::path& path,
                      std::span<const uint8_t> rgb24,
                      uint32_t width,
                      uint32_t height) {
    auto encoded = encode_png_rgb24(rgb24, width, height);
    if (!encoded) {
        return std::unexpected(encoded.error());
    }
    return write_bytes_to_file(path, *encoded);
}

Status save_png(const std::filesystem::path& path, const TextureData& tex) {
    if (tex.rgba8.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "TextureData has no RGBA8 payload"));
    }
    auto encoded = encode_png_impl(tex.rgba8, tex.width, tex.height, 4u, 6u);
    if (!encoded) {
        return std::unexpected(encoded.error());
    }
    return write_bytes_to_file(path, *encoded);
}

} // namespace stratum::assets
