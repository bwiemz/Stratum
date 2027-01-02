#include "stratum/ui/font_atlas.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace stratum::ui {

namespace {

// Original MIT 8x8 ASCII 32..126 master glyph table (MSB = left pixel).
constexpr std::array<uint8_t, FontAtlas::kGlyphCount * 8> kMasterGlyphs8x8 = {
    // 32 ' '
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 33 '!'
    0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00,
    // 34 '"'
    0x6C, 0x6C, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 35 '#'
    0x24, 0x7E, 0x24, 0x24, 0x7E, 0x24, 0x00, 0x00,
    // 36 '$'
    0x18, 0x3E, 0x58, 0x3C, 0x1A, 0x7C, 0x18, 0x00,
    // 37 '%'
    0x62, 0x64, 0x08, 0x10, 0x26, 0x46, 0x00, 0x00,
    // 38 '&'
    0x30, 0x48, 0x30, 0x4A, 0x44, 0x3A, 0x00, 0x00,
    // 39 '\''
    0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 40 '('
    0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00,
    // 41 ')'
    0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00,
    // 42 '*'
    0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00,
    // 43 '+'
    0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00,
    // 44 ','
    0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30,
    // 45 '-'
    0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00,
    // 46 '.'
    0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00,
    // 47 '/'
    0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x00, 0x00,
    // 48 '0'
    0x3C, 0x46, 0x4A, 0x52, 0x62, 0x3C, 0x00, 0x00,
    // 49 '1'
    0x18, 0x38, 0x18, 0x18, 0x18, 0x7E, 0x00, 0x00,
    // 50 '2'
    0x3C, 0x42, 0x0C, 0x30, 0x40, 0x7E, 0x00, 0x00,
    // 51 '3'
    0x3C, 0x42, 0x1C, 0x02, 0x42, 0x3C, 0x00, 0x00,
    // 52 '4'
    0x0C, 0x1C, 0x2C, 0x4C, 0x7E, 0x0C, 0x00, 0x00,
    // 53 '5'
    0x7E, 0x40, 0x7C, 0x02, 0x42, 0x3C, 0x00, 0x00,
    // 54 '6'
    0x3C, 0x40, 0x7C, 0x42, 0x42, 0x3C, 0x00, 0x00,
    // 55 '7'
    0x7E, 0x02, 0x04, 0x08, 0x10, 0x10, 0x00, 0x00,
    // 56 '8'
    0x3C, 0x42, 0x3C, 0x42, 0x42, 0x3C, 0x00, 0x00,
    // 57 '9'
    0x3C, 0x42, 0x42, 0x3E, 0x02, 0x3C, 0x00, 0x00,
    // 58 ':'
    0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00,
    // 59 ';'
    0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x30, 0x00,
    // 60 '<'
    0x06, 0x18, 0x60, 0x18, 0x06, 0x00, 0x00, 0x00,
    // 61 '='
    0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00,
    // 62 '>'
    0x60, 0x18, 0x06, 0x18, 0x60, 0x00, 0x00, 0x00,
    // 63 '?'
    0x3C, 0x42, 0x0C, 0x18, 0x00, 0x18, 0x00, 0x00,
    // 64 '@'
    0x3C, 0x42, 0x5E, 0x56, 0x40, 0x3C, 0x00, 0x00,
    // 65 'A'
    0x18, 0x24, 0x42, 0x7E, 0x42, 0x42, 0x00, 0x00,
    // 66 'B'
    0x7C, 0x42, 0x7C, 0x42, 0x42, 0x7C, 0x00, 0x00,
    // 67 'C'
    0x3C, 0x42, 0x40, 0x40, 0x42, 0x3C, 0x00, 0x00,
    // 68 'D'
    0x78, 0x44, 0x42, 0x42, 0x44, 0x78, 0x00, 0x00,
    // 69 'E'
    0x7E, 0x40, 0x7C, 0x40, 0x40, 0x7E, 0x00, 0x00,
    // 70 'F'
    0x7E, 0x40, 0x7C, 0x40, 0x40, 0x40, 0x00, 0x00,
    // 71 'G'
    0x3C, 0x42, 0x40, 0x4E, 0x42, 0x3C, 0x00, 0x00,
    // 72 'H'
    0x42, 0x42, 0x7E, 0x42, 0x42, 0x42, 0x00, 0x00,
    // 73 'I'
    0x3C, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00,
    // 74 'J'
    0x1E, 0x04, 0x04, 0x44, 0x44, 0x38, 0x00, 0x00,
    // 75 'K'
    0x44, 0x48, 0x70, 0x48, 0x44, 0x42, 0x00, 0x00,
    // 76 'L'
    0x40, 0x40, 0x40, 0x40, 0x40, 0x7E, 0x00, 0x00,
    // 77 'M'
    0x42, 0x66, 0x5A, 0x42, 0x42, 0x42, 0x00, 0x00,
    // 78 'N'
    0x42, 0x62, 0x52, 0x4A, 0x46, 0x42, 0x00, 0x00,
    // 79 'O'
    0x3C, 0x42, 0x42, 0x42, 0x42, 0x3C, 0x00, 0x00,
    // 80 'P'
    0x7C, 0x42, 0x42, 0x7C, 0x40, 0x40, 0x00, 0x00,
    // 81 'Q'
    0x3C, 0x42, 0x42, 0x4A, 0x44, 0x3A, 0x00, 0x00,
    // 82 'R'
    0x7C, 0x42, 0x42, 0x7C, 0x48, 0x44, 0x00, 0x00,
    // 83 'S'
    0x3C, 0x40, 0x3C, 0x02, 0x42, 0x3C, 0x00, 0x00,
    // 84 'T'
    0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00,
    // 85 'U'
    0x42, 0x42, 0x42, 0x42, 0x42, 0x3C, 0x00, 0x00,
    // 86 'V'
    0x42, 0x42, 0x42, 0x24, 0x24, 0x18, 0x00, 0x00,
    // 87 'W'
    0x42, 0x42, 0x42, 0x5A, 0x66, 0x42, 0x00, 0x00,
    // 88 'X'
    0x42, 0x24, 0x18, 0x18, 0x24, 0x42, 0x00, 0x00,
    // 89 'Y'
    0x42, 0x24, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00,
    // 90 'Z'
    0x7E, 0x04, 0x08, 0x10, 0x20, 0x7E, 0x00, 0x00,
    // 91 '['
    0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00,
    // 92 '\\'
    0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x00, 0x00,
    // 93 ']'
    0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00,
    // 94 '^'
    0x18, 0x24, 0x42, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 95 '_'
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00,
    // 96 '`'
    0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 97 'a'
    0x00, 0x00, 0x3C, 0x02, 0x3E, 0x42, 0x3E, 0x00,
    // 98 'b'
    0x40, 0x40, 0x7C, 0x42, 0x42, 0x42, 0x7C, 0x00,
    // 99 'c'
    0x00, 0x00, 0x3C, 0x40, 0x40, 0x42, 0x3C, 0x00,
    // 100 'd'
    0x02, 0x02, 0x3E, 0x42, 0x42, 0x42, 0x3E, 0x00,
    // 101 'e'
    0x00, 0x00, 0x3C, 0x42, 0x7E, 0x40, 0x3C, 0x00,
    // 102 'f'
    0x1C, 0x22, 0x20, 0x7C, 0x20, 0x20, 0x20, 0x00,
    // 103 'g'
    0x00, 0x00, 0x3E, 0x42, 0x42, 0x3E, 0x02, 0x3C,
    // 104 'h'
    0x40, 0x40, 0x7C, 0x42, 0x42, 0x42, 0x42, 0x00,
    // 105 'i'
    0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00,
    // 106 'j'
    0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0x4C, 0x38, 0x00,
    // 107 'k'
    0x40, 0x40, 0x44, 0x48, 0x70, 0x48, 0x44, 0x00,
    // 108 'l'
    0x30, 0x10, 0x10, 0x10, 0x10, 0x10, 0x38, 0x00,
    // 109 'm'
    0x00, 0x00, 0x6C, 0x52, 0x52, 0x52, 0x42, 0x00,
    // 110 'n'
    0x00, 0x00, 0x7C, 0x42, 0x42, 0x42, 0x42, 0x00,
    // 111 'o'
    0x00, 0x00, 0x3C, 0x42, 0x42, 0x42, 0x3C, 0x00,
    // 112 'p'
    0x00, 0x00, 0x7C, 0x42, 0x42, 0x7C, 0x40, 0x40,
    // 113 'q'
    0x00, 0x00, 0x3E, 0x42, 0x42, 0x3E, 0x02, 0x02,
    // 114 'r'
    0x00, 0x00, 0x5C, 0x62, 0x40, 0x40, 0x40, 0x00,
    // 115 's'
    0x00, 0x00, 0x3E, 0x40, 0x3C, 0x02, 0x7C, 0x00,
    // 116 't'
    0x20, 0x20, 0x7C, 0x20, 0x20, 0x22, 0x1C, 0x00,
    // 117 'u'
    0x00, 0x00, 0x42, 0x42, 0x42, 0x42, 0x3E, 0x00,
    // 118 'v'
    0x00, 0x00, 0x42, 0x42, 0x24, 0x24, 0x18, 0x00,
    // 119 'w'
    0x00, 0x00, 0x42, 0x42, 0x5A, 0x5A, 0x24, 0x00,
    // 120 'x'
    0x00, 0x00, 0x42, 0x24, 0x18, 0x24, 0x42, 0x00,
    // 121 'y'
    0x00, 0x00, 0x42, 0x42, 0x3E, 0x02, 0x3C, 0x00,
    // 122 'z'
    0x00, 0x00, 0x7E, 0x04, 0x18, 0x20, 0x7E, 0x00,
    // 123 '{'
    0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00,
    // 124 '|'
    0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00,
    // 125 '}'
    0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00,
    // 126 '~'
    0x32, 0x4C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

constexpr float kEdtInf = 1e12f;

// 1D exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012, O(n)).
void edt_1d(const float* f, uint32_t n, float* out, std::vector<int32_t>& v, std::vector<float>& z) {
    v[0] = 0;
    z[0] = -kEdtInf;
    z[1] = +kEdtInf;
    int32_t k = 0;

    for (uint32_t q = 1; q < n; ++q) {
        const float fq = f[q];
        const float qf = static_cast<float>(q);
        float s = 0.0f;
        while (true) {
            const int32_t vk = v[static_cast<size_t>(k)];
            const float vkf = static_cast<float>(vk);
            s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0f * (qf - vkf));
            if (s <= z[static_cast<size_t>(k)] && k > 0) {
                --k;
            } else {
                break;
            }
        }
        ++k;
        v[static_cast<size_t>(k)] = static_cast<int32_t>(q);
        z[static_cast<size_t>(k)] = s;
        z[static_cast<size_t>(k + 1)] = +kEdtInf;
    }

    k = 0;
    for (uint32_t q = 0; q < n; ++q) {
        const float qf = static_cast<float>(q);
        while (z[static_cast<size_t>(k + 1)] < qf) {
            ++k;
        }
        const int32_t vk = v[static_cast<size_t>(k)];
        const float diff = qf - static_cast<float>(vk);
        out[q] = diff * diff + f[vk];
    }
}

void compute_2d_edt(const std::vector<uint8_t>& mask,
                    uint32_t w,
                    uint32_t h,
                    bool target_val,
                    std::vector<float>& out_sq_dist) {
    out_sq_dist.assign(static_cast<size_t>(w) * h, kEdtInf);
    const uint32_t max_dim = std::max(w, h);
    std::vector<float> tmp(static_cast<size_t>(w) * h, kEdtInf);
    std::vector<float> f(max_dim, kEdtInf);
    std::vector<float> d(max_dim, kEdtInf);
    std::vector<int32_t> v(max_dim, 0);
    std::vector<float> z(max_dim + 1u, 0.0f);

    // Transform columns (Y)
    for (uint32_t x = 0; x < w; ++x) {
        for (uint32_t y = 0; y < h; ++y) {
            const bool inside = (mask[static_cast<size_t>(y) * w + x] != 0u);
            f[y] = (inside == target_val) ? 0.0f : kEdtInf;
        }
        edt_1d(f.data(), h, d.data(), v, z);
        for (uint32_t y = 0; y < h; ++y) {
            tmp[static_cast<size_t>(y) * w + x] = d[y];
        }
    }

    // Transform rows (X)
    for (uint32_t y = 0; y < h; ++y) {
        const float* row = tmp.data() + static_cast<size_t>(y) * w;
        edt_1d(row, w, d.data(), v, z);
        for (uint32_t x = 0; x < w; ++x) {
            out_sq_dist[static_cast<size_t>(y) * w + x] = d[x];
        }
    }
}

} // namespace

FontAtlas::FontAtlas(FontAtlas&& other) noexcept
    : width_(std::exchange(other.width_, 0u)),
      height_(std::exchange(other.height_, 0u)),
      cell_size_(std::exchange(other.cell_size_, 32u)),
      spread_px_(std::exchange(other.spread_px_, 5.0f)),
      line_height_em_(std::exchange(other.line_height_em_, 1.0f)),
      built_(std::exchange(other.built_, false)),
      glyphs_(other.glyphs_),
      sdf_r8_(std::move(other.sdf_r8_)),
      tracked_bytes_(std::exchange(other.tracked_bytes_, 0ULL)) {}

FontAtlas& FontAtlas::operator=(FontAtlas&& other) noexcept {
    if (this != &other) {
        clear();
        width_ = std::exchange(other.width_, 0u);
        height_ = std::exchange(other.height_, 0u);
        cell_size_ = std::exchange(other.cell_size_, 32u);
        spread_px_ = std::exchange(other.spread_px_, 5.0f);
        line_height_em_ = std::exchange(other.line_height_em_, 1.0f);
        built_ = std::exchange(other.built_, false);
        glyphs_ = other.glyphs_;
        sdf_r8_ = std::move(other.sdf_r8_);
        tracked_bytes_ = std::exchange(other.tracked_bytes_, 0ULL);
    }
    return *this;
}

void FontAtlas::clear() noexcept {
    if (tracked_bytes_ > 0) {
        MemoryTracker::record_free(MemoryTag::UI, static_cast<size_t>(tracked_bytes_));
        tracked_bytes_ = 0;
    }
    sdf_r8_.clear();
    sdf_r8_.shrink_to_fit();
    width_ = 0;
    height_ = 0;
    built_ = false;
}

Status FontAtlas::build_default_sdf(uint32_t cell_size, float spread_px) {
    if (cell_size < 16u || cell_size > 128u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "FontAtlas cell_size must be in [16, 128]"));
    }
    if (!std::isfinite(spread_px) || spread_px < 1.5f) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "FontAtlas spread_px must be finite and >= 1.5"));
    }

    clear();

    constexpr uint32_t kCols = 16u;
    constexpr uint32_t kRows = 6u; // 96 slots -> 95 ASCII glyphs (32..126) + 1 spare
    cell_size_ = cell_size;
    spread_px_ = spread_px;
    width_ = kCols * cell_size;
    height_ = kRows * cell_size;
    line_height_em_ = 1.0f;

    const size_t total_bytes = static_cast<size_t>(width_) * height_;
    sdf_r8_.assign(total_bytes, 0u);
    MemoryTracker::record_alloc(MemoryTag::UI, total_bytes);
    tracked_bytes_ = static_cast<uint64_t>(total_bytes);

    // Reserve clean padding around the 8x8 glyph inside each cell so the SDF falloff never clips
    const uint32_t pad = std::clamp<uint32_t>(cell_size / 6u, 3u, cell_size / 4u);
    const uint32_t inner = cell_size - pad * 2u;
    std::vector<uint8_t> cell_mask(static_cast<size_t>(cell_size) * cell_size, 0u);
    std::vector<float> dist_out;
    std::vector<float> dist_in;

    for (uint32_t gi = 0; gi < kGlyphCount; ++gi) {
        const uint8_t* bits = kMasterGlyphs8x8.data() + static_cast<size_t>(gi) * 8u;
        std::fill(cell_mask.begin(), cell_mask.end(), uint8_t{0});

        int min_col = 8;
        int max_col = -1;
        bool has_ink = false;
        for (int r = 0; r < 8; ++r) {
            const uint8_t row_bits = bits[r];
            for (int c = 0; c < 8; ++c) {
                if ((row_bits & (0x80u >> c)) != 0u) {
                    min_col = std::min(min_col, c);
                    max_col = std::max(max_col, c);
                    has_ink = true;
                }
            }
        }

        // Rasterize upsampled glyph into cell_mask with smooth diagonal corner beveling
        if (has_ink) {
            const auto bit_at = [&](int r, int c) -> bool {
                if (r < 0 || r >= 8 || c < 0 || c >= 8) return false;
                return (bits[r] & (0x80u >> c)) != 0u;
            };
            for (uint32_t cy = pad; cy < pad + inner; ++cy) {
                const float gy = ((static_cast<float>(cy - pad) + 0.5f) / static_cast<float>(inner)) * 8.0f;
                const int r = std::clamp(static_cast<int>(std::floor(gy)), 0, 7);
                const float fy = gy - static_cast<float>(r);
                for (uint32_t cx = pad; cx < pad + inner; ++cx) {
                    const float gx = ((static_cast<float>(cx - pad) + 0.5f) / static_cast<float>(inner)) * 8.0f;
                    const int c = std::clamp(static_cast<int>(std::floor(gx)), 0, 7);
                    const float fx = gx - static_cast<float>(c);

                    bool on = bit_at(r, c);
                    // Connect 45-degree diagonal stroke pixels cleanly so 'A','V','X','/','\' stay continuous
                    if (!on) {
                        if (fx < 0.35f && fy < 0.35f && bit_at(r - 1, c) && bit_at(r, c - 1)) on = true;
                        else if (fx > 0.65f && fy < 0.35f && bit_at(r - 1, c) && bit_at(r, c + 1)) on = true;
                        else if (fx < 0.35f && fy > 0.65f && bit_at(r + 1, c) && bit_at(r, c - 1)) on = true;
                        else if (fx > 0.65f && fy > 0.65f && bit_at(r + 1, c) && bit_at(r, c + 1)) on = true;
                    }
                    cell_mask[static_cast<size_t>(cy) * cell_size + cx] = on ? 1u : 0u;
                }
            }
        }

        const uint32_t gx_cell = gi % kCols;
        const uint32_t gy_cell = gi / kCols;
        const uint32_t dst_x0 = gx_cell * cell_size;
        const uint32_t dst_y0 = gy_cell * cell_size;

        if (has_ink) {
            compute_2d_edt(cell_mask, cell_size, cell_size, true, dist_out);
            compute_2d_edt(cell_mask, cell_size, cell_size, false, dist_in);

            for (uint32_t cy = 0; cy < cell_size; ++cy) {
                for (uint32_t cx = 0; cx < cell_size; ++cx) {
                    const size_t idx = static_cast<size_t>(cy) * cell_size + cx;
                    const bool inside = (cell_mask[idx] != 0u);
                    const float sd = inside
                        ? (std::sqrt(dist_in[idx]) - 0.5f)
                        : -(std::sqrt(dist_out[idx]) - 0.5f);
                    const float norm = std::clamp(0.5f + sd / (2.0f * spread_px_), 0.0f, 1.0f);
                    const uint8_t encoded = static_cast<uint8_t>(std::lround(norm * 255.0f));
                    sdf_r8_[static_cast<size_t>(dst_y0 + cy) * width_ + (dst_x0 + cx)] = encoded;
                }
            }
        }

        GlyphMetrics gm{};
        gm.codepoint = static_cast<char>(kFirstChar + gi);
        gm.has_ink = has_ink;
        gm.u0 = static_cast<float>(dst_x0) / static_cast<float>(width_);
        gm.v0 = static_cast<float>(dst_y0) / static_cast<float>(height_);
        gm.u1 = static_cast<float>(dst_x0 + cell_size) / static_cast<float>(width_);
        gm.v1 = static_cast<float>(dst_y0 + cell_size) / static_cast<float>(height_);

        // Full quad spans cell_size relative to inner glyph em box so SDF spread aligns seamlessly
        const float cell_to_em = static_cast<float>(cell_size) / static_cast<float>(inner);
        const float pad_em = static_cast<float>(pad) / static_cast<float>(inner);
        gm.width_em = cell_to_em;
        gm.height_em = cell_to_em;
        gm.bearing_y_em = -pad_em;

        if (!has_ink) {
            gm.bearing_x_em = 0.0f;
            gm.advance_em = 0.42f; // Space width
        } else {
            const float ink_left_em = static_cast<float>(min_col) / 8.0f;
            const float ink_w_em = static_cast<float>(max_col - min_col + 1) / 8.0f;
            gm.bearing_x_em = -pad_em - ink_left_em;
            gm.advance_em = std::clamp(ink_w_em + 0.14f, 0.28f, 0.96f);
        }
        glyphs_[gi] = gm;
    }

    built_ = true;
    return {};
}

std::vector<uint8_t> FontAtlas::to_rgba8() const {
    std::vector<uint8_t> out(sdf_r8_.size() * 4u, 0u);
    for (size_t i = 0; i < sdf_r8_.size(); ++i) {
        const uint8_t v = sdf_r8_[i];
        out[i * 4u + 0u] = v;
        out[i * 4u + 1u] = v;
        out[i * 4u + 2u] = v;
        out[i * 4u + 3u] = v;
    }
    return out;
}

const GlyphMetrics& FontAtlas::glyph(char c) const noexcept {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (uc >= kFirstChar && uc <= kLastChar) {
        return glyphs_[uc - kFirstChar];
    }
    return glyphs_['?' - kFirstChar];
}

float FontAtlas::kerning_em(char prev, char next) const noexcept {
    if ((prev == 'A' && (next == 'V' || next == 'W' || next == 'T' || next == 'Y')) ||
        ((prev == 'V' || prev == 'W' || prev == 'T' || prev == 'Y') && next == 'A')) {
        return -0.06f;
    }
    if ((prev == 'T' || prev == 'V' || prev == 'W' || prev == 'Y') &&
        (next == 'o' || next == 'e' || next == 'a' || next == 'u')) {
        return -0.04f;
    }
    return 0.0f;
}

std::vector<WrappedTextLine> FontAtlas::wrap_text(std::string_view text,
                                                  float font_size_px,
                                                  float max_width_px) const {
    std::vector<WrappedTextLine> lines;
    if (text.empty()) {
        return lines;
    }
    const float sz = (std::isfinite(font_size_px) && font_size_px >= 1.0f) ? font_size_px : 1.0f;
    const float limit_w = (std::isfinite(max_width_px) && max_width_px > 0.0f) ? max_width_px : 0.0f;

    auto measure_run = [&](std::string_view run) -> float {
        float w = 0.0f;
        char prev = 0;
        for (char c : run) {
            if (prev != 0) w += kerning_em(prev, c) * sz;
            w += glyph(c).advance_em * sz;
            prev = c;
        }
        return w;
    };

    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        const std::string_view para = (nl == std::string_view::npos)
            ? text.substr(pos)
            : text.substr(pos, nl - pos);

        if (limit_w <= 0.0f || measure_run(para) <= limit_w) {
            lines.push_back(WrappedTextLine{std::string(para), measure_run(para)});
        } else {
            // Greedy word wrap with character fallback for overly long single words
            std::string cur;
            float cur_w = 0.0f;
            auto append_long_word = [&](std::string_view word) {
                for (char ch : word) {
                    const float cw = glyph(ch).advance_em * sz;
                    if (!cur.empty() && cur_w + cw > limit_w) {
                        lines.push_back(WrappedTextLine{cur, cur_w});
                        cur.clear();
                        cur_w = 0.0f;
                    }
                    cur.push_back(ch);
                    cur_w += cw;
                }
            };
            size_t i = 0;
            while (i < para.size()) {
                while (i < para.size() && para[i] == ' ' && cur.empty()) {
                    ++i;
                }
                if (i >= para.size()) break;
                const size_t word_start = i;
                while (i < para.size() && para[i] != ' ') ++i;
                const std::string_view word = para.substr(word_start, i - word_start);
                const float word_w = measure_run(word);
                const float space_w = cur.empty() ? 0.0f : (glyph(' ').advance_em * sz);

                if (cur.empty()) {
                    if (word_w <= limit_w) {
                        cur.assign(word);
                        cur_w = word_w;
                    } else {
                        append_long_word(word);
                    }
                } else if (cur_w + space_w + word_w <= limit_w) {
                    cur.push_back(' ');
                    cur.append(word);
                    cur_w = measure_run(cur);
                } else {
                    lines.push_back(WrappedTextLine{cur, cur_w});
                    cur.clear();
                    cur_w = 0.0f;
                    if (word_w <= limit_w) {
                        cur.assign(word);
                        cur_w = word_w;
                    } else {
                        append_long_word(word);
                    }
                }
                while (i < para.size() && para[i] == ' ') ++i;
            }
            if (!cur.empty()) {
                lines.push_back(WrappedTextLine{cur, cur_w});
            }
        }

        if (nl == std::string_view::npos) break;
        pos = nl + 1u;
    }

    return lines;
}

TextMeasurement FontAtlas::measure_text(std::string_view text,
                                        float font_size_px,
                                        float max_width_px,
                                        float line_spacing) const {
    if (text.empty()) {
        return TextMeasurement{0.0f, 0.0f, 0u};
    }
    const float sz = (std::isfinite(font_size_px) && font_size_px >= 1.0f) ? font_size_px : 1.0f;
    const float ls = (std::isfinite(line_spacing) && line_spacing >= 0.5f) ? line_spacing : 0.5f;
    const auto lines = wrap_text(text, sz, max_width_px);
    float max_w = 0.0f;
    for (const auto& l : lines) {
        max_w = std::max(max_w, l.width);
    }
    const uint32_t n = static_cast<uint32_t>(lines.size());
    const float step_y = sz * line_height_em_ * ls;
    const float total_h = (n > 0u) ? (sz * line_height_em_ + static_cast<float>(n - 1u) * step_y) : 0.0f;
    return TextMeasurement{max_w, total_h, n};
}

void FontAtlas::emit_text_quads(UiDrawList& draw_list,
                                std::string_view text,
                                const UiRect& bounds,
                                float font_size_px,
                                const UiColor& color,
                                UiTextAlignH align_h,
                                UiTextAlignV align_v,
                                bool wrap,
                                const UiRect& clip_rect,
                                int32_t z_order,
                                float line_spacing) const {
    if (!built_ || text.empty() || color.a <= 1e-4f || clip_rect.empty()) {
        return;
    }
    const float sz = (std::isfinite(font_size_px) && font_size_px >= 1.0f) ? font_size_px : 1.0f;
    const float ls = (std::isfinite(line_spacing) && line_spacing >= 0.5f) ? line_spacing : 0.5f;
    const auto lines = wrap_text(text, sz, wrap ? std::max(1.0f, bounds.w) : 0.0f);
    if (lines.empty()) {
        return;
    }

    const float step_y = sz * line_height_em_ * ls;
    const float total_h = sz * line_height_em_ + static_cast<float>(lines.size() - 1u) * step_y;

    float y = bounds.y;
    if (align_v == UiTextAlignV::Center) {
        y = bounds.y + (bounds.h - total_h) * 0.5f;
    } else if (align_v == UiTextAlignV::Bottom) {
        y = bounds.bottom() - total_h;
    }

    const uint32_t packed_col = color.pack_rgba8();

    for (const WrappedTextLine& line : lines) {
        float x = bounds.x;
        if (align_h == UiTextAlignH::Center) {
            x = bounds.x + (bounds.w - line.width) * 0.5f;
        } else if (align_h == UiTextAlignH::Right) {
            x = bounds.right() - line.width;
        }

        char prev = 0;
        for (char c : line.text) {
            if (prev != 0) {
                x += kerning_em(prev, c) * sz;
            }
            const GlyphMetrics& gm = glyph(c);
            if (gm.has_ink) {
                const UiRect qrect{
                    x + gm.bearing_x_em * sz,
                    y + gm.bearing_y_em * sz,
                    gm.width_em * sz,
                    gm.height_em * sz
                };
                draw_list.push_quad(
                    qrect,
                    Float4{gm.u0, gm.v0, gm.u1, gm.v1},
                    packed_col,
                    kUiFlagSdfGlyph,
                    clip_rect,
                    0ULL,
                    z_order);
            }
            x += gm.advance_em * sz;
            prev = c;
        }
        y += step_y;
    }
}

} // namespace stratum::ui
